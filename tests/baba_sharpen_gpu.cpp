// GPU test for the Neural (BaBa) sharpening shader (OptiScaler/shaders/rcas/precompile/baba_neural_sharpen.hlsl), no
// game. Runs the shader on D3D11 WARP and checks:
//   sdr        0..1 pictures (sizes that are not a multiple of the 16x16 group, so the tile borders are hit): the shader
//              matches a CPU copy of the original ReShade maths (BaBa_Sharpen_Neural.fx: BT.601 luma, both models, edge
//              response, both debug views) within 1e-6, which is the localScale = 1 path of the shader
//   hue        scene-linear HDR picture up to 100 and up to 5000: every channel of a pixel is scaled by the same amount
//              (ratio spread below 1e-4), nothing NaN or infinite
//   highlight  nearly flat HDR highlights (Y = 1 .. 5000 with a 2 % texture): the luma stays within a few % of the input,
//              no darkening of bright values and no blow up next to them (an encode with a ceiling gave Y = 1000 -> 90)
//   bright     a textured highlight (2..6): still sharpened, clearly more than the raw maths on linear values (which
//              reads it as aliasing); dark texture (0.01..0.05): the change stays a bounded fraction of the pixel
//   nonfinite  an Inf or NaN pixel: it and the pixels whose 3x3 neighbourhood holds it pass through unchanged, the rest
//              of the picture is still sharpened
//   negative   scRGB pixels with a negative channel (SDR and HDR path): the negative value is kept, not floored to 0
//   flat       flat dark patches get nothing added
//   point      one bright pixel (100 / 1000 / 5000) in a flat 1.0 picture, both models, shader strength 0.8 and 2.0, HDR
//              path and SDR-flagged path: no neighbour (the diagonal ones included) changes by more than 15 % at 0.8.
//              Also run with the tap limit at 2 / 4 / 8 and removed, to show the numbers and that the old code fails
//   sdrabove   SDR-flagged input above 1 (grey 0..20): the change stays within min(localScale, max(luma, 1)) of the
//              network's bound; ClampOutput 0 keeps values above 1, ClampOutput 1 clamps to 1
//   alpha      alpha comes through exactly on the HDR path, with Inf / NaN pixels, and when nothing is sharpened
//   motion     motion adaptive sharpness with a motion texture of another size than the picture (half width): the
//              sharpening map matches a CPU copy of the shader's mapping, scales per axis
//   weights    the weight arrays in the shader are the ones copied from the original (checksum of their text)
//
//   vcvars64, then from the repo root:
//   cl /std:c++20 /EHsc /O2 tests\baba_sharpen_gpu.cpp d3d11.lib d3dcompiler.lib
//   baba_sharpen_gpu.exe            (exit 1 on a miss)

#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d11.h>
#include <d3dcompiler.h>
#include <wrl/client.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace
{

const char* kShaderPath = "OptiScaler\\shaders\\rcas\\precompile\\baba_neural_sharpen.hlsl";

struct Constants
{
    float Sharpness;
    float EdgeResponse;
    int Model;
    int ViewMode;
    int ClampOutput;
    int DynamicSharpenEnabled;
    int DisplaySizeMV;
    int Debug;
    float MotionSharpness;
    float MvScaleX;
    float MvScaleY;
    float MotionThreshold;
    float MotionScaleLimit;
    int DisplayWidth;
    int DisplayHeight;
    int MotionWidth;
    int MotionHeight;
    int HdrInput;
    int Padding0;
    float pad[13];
};
static_assert(sizeof(Constants) % 16 == 0);

std::string ReadFile(const char* path)
{
    std::ifstream f(path, std::ios::binary);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

// "static const float4 A_Local_W[27] = { float4(...), ... };" -> floats
std::map<std::string, std::vector<float>> ParseWeights(const std::string& src)
{
    std::map<std::string, std::vector<float>> out;
    size_t pos = 0;

    while ((pos = src.find("static const float", pos)) != std::string::npos)
    {
        size_t nameStart = src.find(' ', pos + 18) + 1;
        size_t nameEnd = src.find_first_of("[ =", nameStart);
        std::string name = src.substr(nameStart, nameEnd - nameStart);
        size_t end = src.find(';', nameEnd);

        if (name.rfind("A_", 0) == 0 || name.rfind("B_", 0) == 0)
        {
            std::string body = src.substr(src.find('=', nameEnd) + 1, end - src.find('=', nameEnd) - 1);
            std::vector<float> v;
            const char* p = body.c_str();

            while (*p)
            {
                if ((*p == '-' || (*p >= '0' && *p <= '9')) && !(p > body.c_str() && (isalnum(p[-1]))))
                {
                    char* e = nullptr;
                    v.push_back(strtof(p, &e));
                    p = e;
                }
                else
                {
                    p++;
                }
            }

            out[name] = v;
        }

        pos = end;
    }

    return out;
}

std::map<std::string, std::vector<float>> W;

float RunNetCpu(const char* m, const float taps[9])
{
    auto& lw = W[std::string(m) + "Local_W"];
    auto& lb = W[std::string(m) + "Local_B"];
    auto& la = W[std::string(m) + "Local_A"];
    auto& mw = W[std::string(m) + "Mix_W"];
    auto& mb = W[std::string(m) + "Mix_B"];
    auto& ma = W[std::string(m) + "Mix_A"];
    auto& ow = W[std::string(m) + "Out_W"];
    float ob = W[std::string(m) + "Out_Bias"][0];

    float l1[12], l2[12];
    for (int c = 0; c < 12; c++)
        l1[c] = lb[c];
    // Local_W row r = tap*3 + group, 4 channels each -> channel group*4 + k
    for (int t = 0; t < 9; t++)
        for (int g = 0; g < 3; g++)
            for (int k = 0; k < 4; k++)
                l1[g * 4 + k] += taps[t] * lw[(t * 3 + g) * 4 + k];
    for (int c = 0; c < 12; c++)
        l1[c] = std::max(0.0f, l1[c]) + std::min(0.0f, l1[c]) * la[c];

    // L2[g].comp += dot(L1[i], Mix_W[g*12 + i*4 + comp])
    for (int c = 0; c < 12; c++)
        l2[c] = mb[c];
    for (int g = 0; g < 3; g++)
        for (int i = 0; i < 3; i++)
            for (int comp = 0; comp < 4; comp++)
            {
                float d = 0;
                for (int k = 0; k < 4; k++)
                    d += l1[i * 4 + k] * mw[(g * 12 + i * 4 + comp) * 4 + k];
                l2[g * 4 + comp] += d;
            }
    for (int c = 0; c < 12; c++)
        l2[c] = std::max(0.0f, l2[c]) + std::min(0.0f, l2[c]) * ma[c];

    float r = ob;
    for (int c = 0; c < 12; c++)
        r += l2[c] * ow[c];
    return r;
}

float Saturate(float v) { return std::clamp(v, 0.0f, 1.0f); }

// The original PS_Apply, for 0..1 pictures (HdrInput 0)
// intensity: optional shader strength per pixel (motion adaptive sharpness), k.Sharpness for all when not given
void ReferenceSdr(const std::vector<float>& in, int w, int h, const Constants& k, std::vector<float>& out,
                  const std::vector<float>* intensity = nullptr)
{
    out.assign(in.size(), 0.0f);
    auto luma = [&](int x, int y)
    {
        x = std::clamp(x, 0, w - 1);
        y = std::clamp(y, 0, h - 1);
        const float* p = &in[(y * w + x) * 4];
        return p[0] * 0.299f + p[1] * 0.587f + p[2] * 0.114f;
    };

    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
        {
            const float* c = &in[(y * w + x) * 4];
            float* o = &out[(y * w + x) * 4];
            const float sharp = intensity ? (*intensity)[y * w + x] : k.Sharpness;
            float taps[9];
            for (int t = 0; t < 9; t++)
                taps[t] = luma(x + t % 3 - 1, y + t / 3 - 1);

            // The shader subtracts the network's answer for a flat patch at the local mean
            float mean = 0;
            for (int t = 0; t < 9; t++)
                mean += taps[t];
            mean /= 9.0f;
            const float flatTaps[9] = { mean, mean, mean, mean, mean, mean, mean, mean, mean };
            const char* net = k.Model == 0 ? "A_" : "B_";
            float raw = RunNetCpu(net, taps) - RunNetCpu(net, flatTaps);
            float nr = Saturate(std::abs(raw) * 2.63f);

            if (k.ViewMode == 2)
            {
                o[0] = o[1] = o[2] = nr;
                o[3] = 1;
                continue;
            }

            float res = std::clamp(raw, -0.5f, 0.5f) * 0.22f;
            float mask = 1.0f;
            if (k.EdgeResponse < 0)
                mask = 1.0f + (1.0f - nr - 1.0f) * std::abs(k.EdgeResponse);
            else if (k.EdgeResponse > 0)
                mask = 1.0f + (1.0f + nr - 1.0f) * k.EdgeResponse;
            if (std::abs(k.EdgeResponse) > 0.001f)
                res *= mask;

            if (k.ViewMode == 1)
            {
                o[0] = o[1] = o[2] = 0.5f + res * sharp;
                o[3] = 1;
                continue;
            }

            float lc = c[0] * 0.299f + c[1] * 0.587f + c[2] * 0.114f;
            float mx = std::max(std::max(taps[1], taps[7]), std::max(taps[5], taps[3]));
            float mn = std::min(std::min(taps[1], taps[7]), std::min(taps[5], taps[3]));
            float alias = Saturate((mx - mn - 0.25f) * 4.0f);
            float spike = std::max(std::max(0.0f, lc - mx), std::max(0.0f, mn - lc));
            float ff = Saturate((spike - 0.1f) * 6.0f);
            res *= 1.0f - Saturate(alias + ff);

            float cb = (c[2] - lc) * 0.564f + 0.5f - 0.5f;
            float cr = (c[0] - lc) * 0.713f + 0.5f - 0.5f;
            float yy = std::max(0.0f, lc + res * sharp);
            float rgb[3] = { yy + 1.403f * cr, yy - 0.344f * cb - 0.714f * cr, yy + 1.770f * cb };
            for (int i = 0; i < 3; i++)
                o[i] = Saturate(std::max(0.0f, rgb[i]));
            o[3] = 1;
        }
}

// The PR's maths on linear HDR values (luma added as is), for the "bright"/"dark" comparison: returns the luma change
float RawLinearChange(const std::vector<float>& in, int w, int h, int x, int y, float sharpness)
{
    auto luma = [&](int xx, int yy)
    {
        xx = std::clamp(xx, 0, w - 1);
        yy = std::clamp(yy, 0, h - 1);
        const float* p = &in[(yy * w + xx) * 4];
        return p[0] * 0.299f + p[1] * 0.587f + p[2] * 0.114f;
    };
    float taps[9];
    for (int t = 0; t < 9; t++)
        taps[t] = luma(x + t % 3 - 1, y + t / 3 - 1);
    float res = std::clamp(RunNetCpu("A_", taps), -0.5f, 0.5f) * 0.22f;
    float mx = std::max(std::max(taps[1], taps[7]), std::max(taps[5], taps[3]));
    float mn = std::min(std::min(taps[1], taps[7]), std::min(taps[5], taps[3]));
    float alias = Saturate((mx - mn - 0.25f) * 4.0f);
    float spike = std::max(std::max(0.0f, taps[4] - mx), std::max(0.0f, mn - taps[4]));
    res *= 1.0f - Saturate(alias + Saturate((spike - 0.1f) * 6.0f));
    return res * sharpness;
}

// FNV-1a 64 of the weight arrays' text (name and body, white space removed), to pin them against an accidental edit
uint64_t WeightsChecksum(const std::string& src)
{
    uint64_t h = 1469598103934665603ull;
    size_t pos = 0;

    while ((pos = src.find("static const float", pos)) != std::string::npos)
    {
        size_t nameStart = src.find(' ', pos + 18) + 1;
        size_t nameEnd = src.find_first_of("[ =", nameStart);
        size_t end = src.find(';', nameEnd);
        std::string name = src.substr(nameStart, nameEnd - nameStart);

        if (name.rfind("A_", 0) == 0 || name.rfind("B_", 0) == 0)
            for (char ch : src.substr(nameStart, end - nameStart))
                if (!isspace((unsigned char) ch))
                {
                    h ^= (unsigned char) ch;
                    h *= 1099511628211ull;
                }

        pos = end;
    }

    return h;
}

struct Gpu
{
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    ComPtr<ID3D11ComputeShader> cs;

    // tapLimit: the BABA_TAP_LIMIT value as shader text, nullptr keeps the shader's own default
    bool Init(const char* tapLimit = nullptr, const char* path = kShaderPath, const char* optiModel = nullptr)
    {
        if (FAILED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION, &dev,
                                     nullptr, &ctx)))
            return false;

        std::string src = ReadFile(path);
        ComPtr<ID3DBlob> blob, err;
        D3D_SHADER_MACRO macros[] = { { optiModel ? "OPTI_MODEL" : "BABA_TAP_LIMIT", optiModel ? optiModel : tapLimit }, { nullptr, nullptr } };
        if (FAILED(D3DCompile(src.data(), src.size(), path, (tapLimit || optiModel) ? macros : nullptr, nullptr, "CSMain", "cs_5_0",
                              D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &blob, &err)))
        {
            printf("compile failed: %s\n", err ? (const char*) err->GetBufferPointer() : "?");
            return false;
        }
        return SUCCEEDED(dev->CreateComputeShader(blob->GetBufferPointer(), blob->GetBufferSize(), nullptr, &cs));
    }

    // motion: optional motion texture (mw x mh, RG float), zeros of the picture's size when not given
    std::vector<float> Run(const std::vector<float>& in, int w, int h, const Constants& k,
                           const std::vector<float>* motion = nullptr, int mw = 0, int mh = 0)
    {
        D3D11_TEXTURE2D_DESC td {};
        td.Width = w;
        td.Height = h;
        td.MipLevels = td.ArraySize = 1;
        td.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
        td.SampleDesc.Count = 1;
        td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        D3D11_SUBRESOURCE_DATA sd { in.data(), (UINT) (w * 16), 0 };
        ComPtr<ID3D11Texture2D> src, mv, dst, rb;
        dev->CreateTexture2D(&td, &sd, &src);

        std::vector<float> zeros(w * h * 2, 0.0f);
        td.Format = DXGI_FORMAT_R32G32_FLOAT;
        D3D11_SUBRESOURCE_DATA md { zeros.data(), (UINT) (w * 8), 0 };
        if (motion)
        {
            td.Width = mw;
            td.Height = mh;
            md = { motion->data(), (UINT) (mw * 8), 0 };
        }
        dev->CreateTexture2D(&td, &md, &mv);
        td.Width = w;
        td.Height = h;

        td.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
        td.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
        dev->CreateTexture2D(&td, nullptr, &dst);
        td.BindFlags = 0;
        td.Usage = D3D11_USAGE_STAGING;
        td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        dev->CreateTexture2D(&td, nullptr, &rb);

        ComPtr<ID3D11ShaderResourceView> srv, mvSrv;
        ComPtr<ID3D11UnorderedAccessView> uav;
        dev->CreateShaderResourceView(src.Get(), nullptr, &srv);
        dev->CreateShaderResourceView(mv.Get(), nullptr, &mvSrv);
        dev->CreateUnorderedAccessView(dst.Get(), nullptr, &uav);

        D3D11_BUFFER_DESC bd { sizeof(Constants), D3D11_USAGE_DEFAULT, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0 };
        D3D11_SUBRESOURCE_DATA cd { &k, 0, 0 };
        ComPtr<ID3D11Buffer> cb;
        dev->CreateBuffer(&bd, &cd, &cb);

        ID3D11ShaderResourceView* srvs[2] = { srv.Get(), mvSrv.Get() };
        ctx->CSSetShader(cs.Get(), nullptr, 0);
        ctx->CSSetConstantBuffers(0, 1, cb.GetAddressOf());
        ctx->CSSetShaderResources(0, 2, srvs);
        ctx->CSSetUnorderedAccessViews(0, 1, uav.GetAddressOf(), nullptr);
        ctx->Dispatch((w + 15) / 16, (h + 15) / 16, 1);
        ctx->CopyResource(rb.Get(), dst.Get());

        std::vector<float> out(w * h * 4);
        D3D11_MAPPED_SUBRESOURCE m {};
        ctx->Map(rb.Get(), 0, D3D11_MAP_READ, 0, &m);
        for (int y = 0; y < h; y++)
            memcpy(&out[y * w * 4], (char*) m.pData + y * m.RowPitch, w * 16);
        ctx->Unmap(rb.Get(), 0);
        return out;
    }
};

float Hash(int x, int y, int s)
{
    uint32_t v = (uint32_t) x * 374761393u + (uint32_t) y * 668265263u + (uint32_t) s * 2246822519u;
    v = (v ^ (v >> 13)) * 1274126177u;
    v ^= v >> 16;
    return (v & 0xFFFFFF) / 16777215.0f;
}

// Smooth texture + edges + a few fireflies, values lo..hi, slightly coloured
std::vector<float> MakePicture(int w, int h, float lo, float hi, int seed)
{
    std::vector<float> img(w * h * 4);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
        {
            float t = 0.5f + 0.25f * std::sin(x * 0.35f + seed) * std::cos(y * 0.27f) + 0.25f * Hash(x, y, seed);
            if ((x / 9 + y / 7) % 2)
                t *= 0.6f;
            if (Hash(x, y, seed + 7) > 0.995f)
                t = 1.0f;
            float v = lo + (hi - lo) * Saturate(t);
            float* p = &img[(y * w + x) * 4];
            p[0] = v * (0.9f + 0.2f * Hash(x, y, 1));
            p[1] = v;
            p[2] = v * (0.8f + 0.3f * Hash(x, y, 2));
            p[3] = 0.25f + 0.5f * Hash(x, y, 5); // alpha has to come through untouched
        }
    return img;
}

Constants Base(int w, int h)
{
    Constants k {};
    k.Sharpness = 1.0f;
    k.DisplayWidth = k.MotionWidth = w;
    k.DisplayHeight = k.MotionHeight = h;
    k.DisplaySizeMV = 1;
    k.MvScaleX = k.MvScaleY = 1.0f;
    k.MotionScaleLimit = 10.0f;
    return k;
}

} // namespace

int main()
{
    W = ParseWeights(ReadFile(kShaderPath));
    if (W["A_Local_W"].size() != 108 || W["B_Mix_W"].size() != 144 || W["A_Out_Bias"].size() != 1)
    {
        printf("FAIL weights parse (%zu %zu)\n", W["A_Local_W"].size(), W["B_Mix_W"].size());
        return 1;
    }

    Gpu gpu;
    if (!gpu.Init())
    {
        printf("FAIL no WARP device / compile\n");
        return 1;
    }

    int fails = 0;

    // Exercise the three DX11 OptiSharpen presets on odd dimensions, including tile borders.
    for (int preset = 0; preset < 3; ++preset)
    {
        Gpu opti;
        const char* path = preset == 2 ? "OptiScaler/shaders/rcas/precompile/optisharpen_v4s3.hlsl"
                                       : "OptiScaler/shaders/rcas/precompile/optisharpen.hlsl";
        if (!opti.Init(nullptr, path, preset == 1 ? "1" : "0"))
            return 1;
        auto input = MakePicture(33, 17, -0.05f, 2.0f, 19);
        auto constants = Base(33, 17);
        constants.Sharpness = 0.0f;
        bool ok = opti.Run(input, 33, 17, constants) == input;
        constants.Sharpness = 1.0f;
        auto output = opti.Run(input, 33, 17, constants);
        ok = ok && output.size() == input.size() && output != input;
        for (size_t i = 0; i < output.size(); ++i)
            ok = ok && std::isfinite(output[i]) && (i % 4 != 3 || output[i] == input[i]);
        printf("%s OptiSharpen preset %d\n", ok ? "PASS" : "FAIL", preset);
        fails += !ok;
    }

    // sdr
    struct Case
    {
        int w, h, model, view;
        float edge, sharp;
    } cases[] = { { 70, 45, 0, 0, 0.0f, 1.0f },  { 70, 45, 1, 0, 0.0f, 1.0f },  { 33, 17, 0, 0, -0.7f, 2.0f },
                  { 33, 17, 1, 0, 0.6f, 0.5f },  { 64, 32, 0, 1, 0.0f, 1.0f },  { 64, 32, 1, 2, 0.0f, 1.0f },
                  { 17, 50, 0, 0, 1.0f, 1.5f } };

    for (auto& c : cases)
    {
        auto img = MakePicture(c.w, c.h, 0.0f, 1.0f, c.w + c.model);

        // MakePicture colours the channels by up to +10 %: keep every channel in 0..1, a real 0..1 picture
        for (size_t i = 0; i < img.size(); i++)
            if (i % 4 != 3)
                img[i] = Saturate(img[i]);
        auto k = Base(c.w, c.h);
        k.Model = c.model;
        k.ViewMode = c.view;
        k.EdgeResponse = c.edge;
        k.Sharpness = c.sharp;
        k.ClampOutput = 1;

        auto gpuOut = gpu.Run(img, c.w, c.h, k);
        std::vector<float> ref;
        ReferenceSdr(img, c.w, c.h, k, ref);

        float maxDiff = 0, meanChange = 0, alphaDiff = 0;
        for (size_t i = 3; i < ref.size(); i += 4)
            alphaDiff = std::max(alphaDiff, std::abs(gpuOut[i] - img[i]));
        for (size_t i = 0; i < ref.size(); i++)
        {
            if (i % 4 == 3)
                continue;
            maxDiff = std::max(maxDiff, std::abs(gpuOut[i] - ref[i]));
            meanChange += std::abs(gpuOut[i] - img[i]);
        }
        meanChange /= (float) (ref.size() * 3 / 4);

        // 1e-6; the residual map is a difference of two network answers times 2.63, so the CPU and GPU rounding of the
        // model B weights (up to 4) shows there at a few 1e-6
        const float tolerance = c.view == 2 ? 1e-5f : 1e-6f;
        bool ok = maxDiff < tolerance && (c.view != 0 || meanChange > 1e-4f) && alphaDiff == 0.0f;
        fails += !ok;
        printf("%s sdr %dx%d model %c view %d edge %+.1f strength %.1f: max diff %.2e, mean change %.4f\n",
               ok ? "PASS" : "FAIL", c.w, c.h, 'A' + c.model, c.view, c.edge, c.sharp, maxDiff, meanChange);
    }

    // hue + finite, HDR up to 100 and up to 5000
    for (float peak : { 100.0f, 5000.0f })
    {
        int w = 80, h = 48;
        auto img = MakePicture(w, h, 0.002f, peak, 3);
        auto k = Base(w, h);
        k.HdrInput = 1;
        k.Sharpness = 2.0f;
        auto out = gpu.Run(img, w, h, k);

        float spread = 0;
        int nonFinite = 0, changed = 0;
        for (int i = 0; i < w * h; i++)
        {
            const float* a = &img[i * 4];
            const float* b = &out[i * 4];
            for (int c = 0; c < 3; c++)
                nonFinite += !std::isfinite(b[c]);
            float r0 = b[0] / a[0], r1 = b[1] / a[1], r2 = b[2] / a[2];
            spread = std::max(spread, std::max({ r0, r1, r2 }) - std::min({ r0, r1, r2 }));
            changed += std::abs(r1 - 1.0f) > 1e-4f;
        }
        bool ok = spread < 1e-4f && nonFinite == 0 && changed > w * h / 10;
        fails += !ok;
        printf("%s hue up to %.0f: ratio spread %.2e, non-finite %d, changed pixels %d/%d\n", ok ? "PASS" : "FAIL", peak,
               spread, nonFinite, changed, w * h);
    }

    // nearly flat highlights: the luma must stay put whatever the level (a Reinhard encode with a ceiling turned
    // Y = 1000 into 90, and a small change next to its pole exploded: Y = 50 with +0.005 gave 90)
    for (float level : { 1.0f, 10.0f, 50.0f, 100.0f, 1000.0f, 5000.0f })
        for (int model = 0; model < 2; model++)
        {
            int w = 48, h = 48;
            std::vector<float> img(w * h * 4);
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                {
                    float* p = &img[(y * w + x) * 4];
                    float v = level * (1.0f + 0.02f * (Hash(x, y, 21) - 0.5f));
                    p[0] = v * 1.05f;
                    p[1] = v;
                    p[2] = v * 0.9f;
                    p[3] = 1.0f;
                }
            auto k = Base(w, h);
            k.HdrInput = 1;
            k.Model = model;
            auto out = gpu.Run(img, w, h, k);

            double worst = 0, mean = 0;
            int n = 0;
            for (int y = 2; y < h - 2; y++)
                for (int x = 2; x < w - 2; x++)
                {
                    const float* a = &img[(y * w + x) * 4];
                    const float* o = &out[(y * w + x) * 4];
                    double yi = a[0] * 0.299 + a[1] * 0.587 + a[2] * 0.114;
                    double yo = o[0] * 0.299 + o[1] * 0.587 + o[2] * 0.114;
                    worst = std::max(worst, std::abs(yo / yi - 1.0));
                    mean += yo / yi;
                    n++;
                }
            mean /= n;
            bool ok = worst < 0.05 && std::abs(mean - 1.0) < 0.02;
            fails += !ok;
            printf("%s highlight Y %.0f model %c: luma ratio mean %.4f, worst deviation %.4f\n", ok ? "PASS" : "FAIL",
                   level, 'A' + model, mean, worst);
        }

    // bright highlight texture and dark texture, HDR path vs the raw maths on linear values
    {
        int w = 64, h = 64;
        for (int pass = 0; pass < 2; pass++)
        {
            float lo = pass == 0 ? 2.0f : 0.01f, hi = pass == 0 ? 6.0f : 0.05f;
            auto img = MakePicture(w, h, lo, hi, 11);
            auto k = Base(w, h);
            k.HdrInput = 1;
            auto out = gpu.Run(img, w, h, k);

            double oursRel = 0, rawRel = 0, oursMaxRel = 0;
            for (int y = 2; y < h - 2; y++)
                for (int x = 2; x < w - 2; x++)
                {
                    const float* a = &img[(y * w + x) * 4];
                    const float* b = &out[(y * w + x) * 4];
                    float yl = a[0] * 0.299f + a[1] * 0.587f + a[2] * 0.114f;
                    float rel = std::abs(b[1] / a[1] - 1.0f);
                    oursRel += rel;
                    oursMaxRel = std::max(oursMaxRel, (double) rel);
                    rawRel += std::abs(RawLinearChange(img, w, h, x, y, 1.0f)) / yl;
                }
            int n = (w - 4) * (h - 4);
            oursRel /= n;
            rawRel /= n;

            // Bright: ours must sharpen clearly more than the raw maths (measured 2026-11-16: 0.025 vs 0.0017). Dark:
            // the raw maths does not over-sharpen there (it scales with the contrast, measured 0.068 vs ours 0.077),
            // so only check ours stays a bounded fraction of the pixel.
            bool ok = pass == 0 ? (oursRel > 0.005 && oursRel > 5 * rawRel) : (oursMaxRel < 0.5);
            fails += !ok;
            printf("%s %s texture %.2f..%.2f: mean relative change ours %.4f (max %.3f), raw linear maths %.4f\n",
                   ok ? "PASS" : "FAIL", pass == 0 ? "bright" : "dark", lo, hi, oursRel, oursMaxRel, rawRel);
        }
    }

    // an Inf or NaN pixel: it and the 8 pixels around it (their 3x3 holds it) stay as they are, the rest is sharpened
    for (int kind = 0; kind < 2; kind++)
        for (int hdr = 0; hdr < 2; hdr++)
        {
            int w = 40, h = 40;
            auto img = MakePicture(w, h, 0.05f, 0.95f, 31);
            const int bx = 19, by = 21;
            float bad = kind == 0 ? INFINITY : NAN;
            float* bp = &img[(by * w + bx) * 4];
            bp[0] = bp[1] = bp[2] = bad;
            auto k = Base(w, h);
            k.HdrInput = hdr;
            k.Sharpness = 2.0f;
            auto out = gpu.Run(img, w, h, k);

            int movedNear = 0, sharpenedFar = 0, farTotal = 0;
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                {
                    bool adjacent = std::abs(x - bx) <= 1 && std::abs(y - by) <= 1;
                    const float* a = &img[(y * w + x) * 4];
                    const float* o = &out[(y * w + x) * 4];
                    bool same = true;
                    for (int c = 0; c < 4; c++)
                        same = same && (std::memcmp(&a[c], &o[c], 4) == 0);
                    if (adjacent)
                        movedNear += !same;
                    else
                    {
                        farTotal++;
                        sharpenedFar += !same;
                    }
                }
            bool ok = movedNear == 0 && sharpenedFar > farTotal / 2;
            fails += !ok;
            printf("%s %s pixel, %s path: changed next to it %d (must be 0), sharpened elsewhere %d/%d\n",
                   ok ? "PASS" : "FAIL", kind == 0 ? "Inf" : "NaN", hdr ? "HDR" : "SDR", movedNear, sharpenedFar,
                   farTotal);
        }

    // scRGB: a negative channel (wide gamut) is kept, not floored to 0, on both paths and at SDR and HDR levels
    for (int hdr = 0; hdr < 2; hdr++)
        for (float scale : { 1.0f, 30.0f })
        {
            int w = 48, h = 48;
            auto img = MakePicture(w, h, 0.3f * scale, 0.9f * scale, 41);
            int negatives = 0;
            for (int i = 0; i < w * h; i++)
                if (i % 5 == 0)
                {
                    img[i * 4 + 0] = -(0.1f + 0.2f * Hash(i, 3, 9)) * scale; // negative red
                    negatives++;
                }
            auto k = Base(w, h);
            k.HdrInput = hdr;
            k.Sharpness = 2.0f;
            auto out = gpu.Run(img, w, h, k);

            int floored = 0, below = 0, changed = 0, kept = 0, nonFinite = 0;
            for (int i = 0; i < w * h; i++)
            {
                const float in = img[i * 4];
                const float o = out[i * 4];
                nonFinite += !std::isfinite(o);
                if (in >= 0.0f)
                    continue;
                // The sharpening may add to the channel, but a negative result must stay negative (a 0 floor would
                // give exactly 0) and nothing goes under the input's own value
                floored += o == 0.0f;
                below += o < in - 1e-6f * scale;
                kept += o < 0.0f;
                changed += std::abs(o - in) > 1e-6f * scale;
            }
            bool ok = floored == 0 && below == 0 && kept > negatives / 2 && nonFinite == 0 && changed > 0;
            fails += !ok;
            printf("%s negative channel, %s path, level x%.0f: %d pixels, floored to 0: %d, below the input: %d, "
                   "still negative %d, changed %d, non-finite %d\n",
                   ok ? "PASS" : "FAIL", hdr ? "HDR" : "SDR", scale, negatives, floored, below, kept, changed,
                   nonFinite);
        }

    // flat dark patches: nothing to sharpen, so nothing may be added (the network alone answers about +0.007 there,
    // which lifted dark linear values before its flat patch answer was subtracted)
    {
        int w = 40, h = 40;
        for (int model = 0; model < 2; model++)
            for (float level : { 0.0001f, 0.002f, 0.02f, 0.2f })
            {
                std::vector<float> img(w * h * 4);
                for (int i = 0; i < w * h; i++)
                {
                    img[i * 4 + 0] = img[i * 4 + 1] = img[i * 4 + 2] = level;
                    img[i * 4 + 3] = 1.0f;
                }
                auto k = Base(w, h);
                k.HdrInput = 1;
                k.Sharpness = 2.0f;
                k.Model = model;
                auto out = gpu.Run(img, w, h, k);
                float worst = 0;
                for (int i = 0; i < w * h; i++)
                    worst = std::max(worst, std::abs(out[i * 4 + 1] / level - 1.0f));
                bool ok = worst < 1e-3f;
                fails += !ok;
                printf("%s flat patch %.4f model %c: worst relative change %.2e\n", ok ? "PASS" : "FAIL", level,
                       'A' + model, worst);
            }
    }

    // weights: pinned. Source: Barbatos Bachiko, BarbatosAWLS/Reshade-Shaders commit 8ad93fee,
    // Includes/Sharpen_Neural/ModelAB_weights.fxh (MIT). A changed weight is a different network, update the constant
    // only with the weights from there.
    {
        const uint64_t kExpected = 0xfec7e66cbe33c50eull;
        uint64_t sum = WeightsChecksum(ReadFile(kShaderPath));
        bool ok = sum == kExpected;
        fails += !ok;
        printf("%s weights checksum %016llx (expected %016llx)\n", ok ? "PASS" : "FAIL", (unsigned long long) sum,
               (unsigned long long) kExpected);
    }

    // point: one bright pixel in a flat 1.0 picture. The neighbours must not move by 2-4x (the diagonal ones went to
    // 2.68 or 0.38 before the tap limit). Worst change of any non-highlight pixel, with the tap limit at 2 / 4 / 8 and
    // removed (the old code)
    {
        struct Limit
        {
            const char* text;
            const char* label;
        } limits[] = { { "2.0", "limit 2" }, { "4.0", "limit 4" }, { "8.0", "limit 8" }, { "1e30", "no limit (old)" } };
        Gpu gpus[4];
        for (int i = 0; i < 4; i++)
            if (!gpus[i].Init(limits[i].text))
            {
                printf("FAIL compile with BABA_TAP_LIMIT %s\n", limits[i].text);
                return 1;
            }

        const int w = 32, h = 32, hx = 16, hy = 16;
        int oldFails = 0, oldCases = 0;

        for (int hdr = 1; hdr >= 0; hdr--)
            for (int model = 0; model < 2; model++)
                for (float peak : { 100.0f, 1000.0f, 5000.0f })
                {
                    std::vector<float> img(w * h * 4, 1.0f);
                    for (int i = 0; i < w * h; i++)
                        img[i * 4 + 3] = 0.5f;
                    float* hp = &img[(hy * w + hx) * 4];
                    hp[0] = hp[1] = hp[2] = peak;

                    printf("     %s path model %c highlight %5.0f:", hdr ? "HDR" : "SDR-flagged", 'A' + model, peak);

                    for (int g = 0; g < 4; g++)
                    {
                        double worst08 = 0, worst2 = 0, self08 = 0;
                        for (float sharp : { 0.8f, 2.0f })
                        {
                            auto k = Base(w, h);
                            k.HdrInput = hdr;
                            k.Model = model;
                            k.Sharpness = sharp;
                            auto out = gpus[g].Run(img, w, h, k);
                            double worst = 0;
                            for (int y = 0; y < h; y++)
                                for (int x = 0; x < w; x++)
                                {
                                    const float* o = &out[(y * w + x) * 4];
                                    if (x == hx && y == hy)
                                    {
                                        self08 = sharp == 0.8f ? std::abs(o[1] / peak - 1.0) : self08;
                                        continue;
                                    }
                                    for (int c = 0; c < 3; c++)
                                        worst = std::max(worst, (double) std::abs(o[c] - 1.0f));
                                }
                            (sharp == 0.8f ? worst08 : worst2) = worst;
                        }
                        printf(" | %s: 0.8 %.3f 2.0 %.3f (own %.3f)", limits[g].label, worst08, worst2, self08);

                        if (g == 1)
                        {
                            bool ok = worst08 <= 0.15;
                            fails += !ok;
                            if (!ok)
                                printf(" FAIL");
                        }
                        if (g == 3)
                        {
                            oldCases++;
                            oldFails += worst08 > 0.15;
                        }
                    }
                    printf("\n");
                }
        // The test must fail on the code before the limit, or it guards nothing (HDR path)
        bool power = oldFails > 0;
        fails += !power;
        printf("%s point highlight: tap limit 4 holds every case within 15 %%, without a limit %d of %d cases exceed it\n",
               power ? "PASS" : "FAIL", oldFails, oldCases);
    }

    // sdrabove: SDR-flagged input above 1, grey 0..20 so the BT.601 round trip is exact
    {
        const int w = 64, h = 48;
        std::vector<float> img(w * h * 4);
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
            {
                float v = 20.0f * Saturate(0.5f + 0.5f * std::sin(x * 0.4f) * std::cos(y * 0.3f) + 0.3f * (Hash(x, y, 4) - 0.5f));
                float* p = &img[(y * w + x) * 4];
                p[0] = p[1] = p[2] = v;
                p[3] = 1.0f;
            }
        auto lumaAt = [&](int x, int y)
        {
            x = std::clamp(x, 0, w - 1);
            y = std::clamp(y, 0, h - 1);
            return img[(y * w + x) * 4 + 1];
        };

        for (int model = 0; model < 2; model++)
        {
            auto k = Base(w, h);
            k.Model = model;
            k.Sharpness = 2.0f;
            k.ClampOutput = 0;
            auto out = gpu.Run(img, w, h, k);

            int over = 0, changed = 0, aboveOne = 0;
            double worstRatio = 0;
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                {
                    float tapMax = 1.0f;
                    const float centre = lumaAt(x, y);
                    for (int t = 0; t < 9; t++)
                        tapMax = std::max(tapMax, std::min(lumaAt(x + t % 3 - 1, y + t / 3 - 1), 4.0f * std::max(centre, 1.0f)));
                    // residual at most 0.5 * 0.22, strength 2, and the pixel's own scale
                    const double bound = 0.11 * 2.0 * std::min(tapMax, std::max(centre, 1.0f));
                    const double delta = std::abs(out[(y * w + x) * 4 + 1] - centre);
                    worstRatio = std::max(worstRatio, delta / (bound + 1e-6));
                    over += delta > bound * 1.001 + 1e-4 * centre + 1e-5;
                    changed += delta > 1e-5;
                    aboveOne += centre > 1.0f;
                }
            bool ok = over == 0 && changed > w * h / 4;
            fails += !ok;
            printf("%s SDR-flagged input above 1, model %c: pixels over the bound %d, worst delta/bound %.3f, changed %d/%d "
                   "(%d above 1)\n",
                   ok ? "PASS" : "FAIL", 'A' + model, over, worstRatio, changed, w * h, aboveOne);
        }

        // ClampOutput: 0 keeps the values above 1, 1 clamps to 1
        for (int clamp = 0; clamp < 2; clamp++)
        {
            auto k = Base(w, h);
            k.Sharpness = 1.0f;
            k.ClampOutput = clamp;
            auto out = gpu.Run(img, w, h, k);
            float mx = 0, mn = 1e9f;
            int above = 0;
            for (int i = 0; i < w * h; i++)
                for (int c = 0; c < 3; c++)
                {
                    mx = std::max(mx, out[i * 4 + c]);
                    mn = std::min(mn, out[i * 4 + c]);
                    above += out[i * 4 + c] > 1.0f;
                }
            bool ok = clamp ? (mx <= 1.0f && mn >= 0.0f) : (above > w * h && mx > 10.0f);
            fails += !ok;
            printf("%s ClampOutput=%d, SDR path, input up to 20: output %.3f .. %.3f, channels above 1: %d\n",
                   ok ? "PASS" : "FAIL", clamp, mn, mx, above);
        }
    }

    // alpha: exact on the HDR path, around Inf / NaN pixels, and when the strength is 0 (nothing to add)
    {
        const int w = 40, h = 40;
        for (int hdr = 0; hdr < 2; hdr++)
            for (int variant = 0; variant < 4; variant++)
            {
                auto img = MakePicture(w, h, hdr ? 0.01f : 0.05f, hdr ? 500.0f : 0.95f, 51 + variant);
                if (variant == 1)
                    img[(20 * w + 20) * 4] = img[(20 * w + 20) * 4 + 1] = img[(20 * w + 20) * 4 + 2] = INFINITY;
                if (variant == 2)
                    img[(20 * w + 20) * 4] = img[(20 * w + 20) * 4 + 1] = img[(20 * w + 20) * 4 + 2] = NAN;
                auto k = Base(w, h);
                k.HdrInput = hdr;
                k.Sharpness = variant == 3 ? 0.0f : 1.5f;
                k.ClampOutput = variant & 1;
                auto out = gpu.Run(img, w, h, k);
                int wrong = 0;
                for (int i = 0; i < w * h; i++)
                    wrong += std::memcmp(&out[i * 4 + 3], &img[i * 4 + 3], 4) != 0;
                bool ok = wrong == 0;
                fails += !ok;
                printf("%s alpha, %s path, %s: %d of %d pixels changed their alpha\n", ok ? "PASS" : "FAIL",
                       hdr ? "HDR" : "SDR", variant == 0 ? "plain" : variant == 1 ? "Inf pixel" : variant == 2 ? "NaN pixel" : "strength 0",
                       wrong, w * h);
            }
    }

    // motion: motion adaptive sharpness with a motion texture of half the picture's width. The sharpening map
    // (ViewMode 1 = 0.5 + residual * strength) must equal the CPU copy that picks the texel the way the shader does
    // and scales each axis with its own factor
    {
        const int w = 70, h = 45, mw = 35, mh = 45;
        auto img = MakePicture(w, h, 0.0f, 1.0f, 77);
        for (size_t i = 0; i < img.size(); i++)
            if (i % 4 != 3)
                img[i] = Saturate(img[i]);

        std::vector<float> mv(mw * mh * 2);
        for (int y = 0; y < mh; y++)
            for (int x = 0; x < mw; x++)
            {
                mv[(y * mw + x) * 2 + 0] = 0.4f * x;        // grows to the right
                mv[(y * mw + x) * 2 + 1] = 0.3f * (mh - y); // grows upwards
            }

        for (int axisCase = 0; axisCase < 2; axisCase++)
        {
            auto k = Base(w, h);
            k.ViewMode = 1;
            k.DynamicSharpenEnabled = 1;
            k.DisplaySizeMV = 0;
            k.MotionWidth = mw;
            k.MotionHeight = mh;
            k.Sharpness = 0.6f;
            k.MotionSharpness = 1.2f;
            k.MotionThreshold = 0.5f;
            k.MotionScaleLimit = 12.0f;
            // different scales per axis: a swapped or shared scale would pick other values
            k.MvScaleX = axisCase == 0 ? 0.35f : 1.7f;
            k.MvScaleY = axisCase == 0 ? 1.9f : 0.2f;

            std::vector<float> strength(w * h);
            float lo = 9, hi = -9;
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                {
                    int mx = std::clamp((int) ((x + 0.5f) * ((float) mw / w)), 0, mw - 1);
                    int my = std::clamp((int) ((y + 0.5f) * ((float) mh / h)), 0, mh - 1);
                    float m = std::max(std::abs(mv[(my * mw + mx) * 2] * k.MvScaleX),
                                       std::abs(mv[(my * mw + mx) * 2 + 1] * k.MvScaleY));
                    float add = 0;
                    if (m > k.MotionThreshold)
                        add = (m - k.MotionThreshold) / std::max(k.MotionScaleLimit - k.MotionThreshold, 1e-6f) *
                              k.MotionSharpness;
                    float s = std::clamp(k.Sharpness + std::clamp(add, std::min(0.0f, k.MotionSharpness),
                                                                  std::max(0.0f, k.MotionSharpness)),
                                         0.0f, 2.0f);
                    strength[y * w + x] = s;
                    lo = std::min(lo, s);
                    hi = std::max(hi, s);
                }

            auto out = gpu.Run(img, w, h, k, &mv, mw, mh);
            std::vector<float> ref;
            ReferenceSdr(img, w, h, k, ref, &strength);
            float maxDiff = 0;
            for (size_t i = 0; i < ref.size(); i++)
                if (i % 4 != 3)
                    maxDiff = std::max(maxDiff, std::abs(out[i] - ref[i]));
            // 1e-5: the model A residual from the GPU against the CPU copy
            bool ok = maxDiff < 1e-5f && hi - lo > 0.3f;
            fails += !ok;
            printf("%s motion half-width texture, scale %.2f/%.2f: max diff %.2e, strength range %.2f..%.2f\n",
                   ok ? "PASS" : "FAIL", k.MvScaleX, k.MvScaleY, maxDiff, lo, hi);
        }
    }

    printf("%s (%d failed)\n", fails ? "FAILED" : "ALL PASS", fails);
    return fails ? 1 : 0;
}
