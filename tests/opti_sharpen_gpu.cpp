// GPU test for the OptiSharpen shaders (OptiScaler/shaders/rcas/precompile/opti_sharpen_*.hlsl), no game. Runs the
// committed D3D11 bytecode of both presets on WARP and checks:
//   texture    a textured picture is sharpened (more contrast between neighbours), Crisp differs from Natural, and no
//              channel runs away; sizes that are not a multiple of the 16x16 group, down to 1x1
//   flat       a flat picture, also with a negative channel (scRGB), comes out bit exact
//   scale      the same picture 100 times brighter gives the same result 100 times brighter (SDR and HDR share one
//   path) alpha      alpha comes through exactly nonfinite  an Inf or NaN pixel does not spread: every other pixel
//   stays finite clamp      ClampOutput 1 keeps the result in 0..1 off        strength 0 is the input, bit exact fp16
//   the half precision source gives the fp32 picture within 0.01
//
//   vcvars64, then from the repo root:
//   cl /std:c++20 /EHsc /O2 /I. tests\opti_sharpen_gpu.cpp
//   opti_sharpen_gpu.exe            (exit 1 on a miss)

#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d11.h>
#include <d3dcompiler.h>
#include <wrl/client.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

#include "OptiScaler/shaders/rcas/precompile/opti_sharpen_fp32_natural_Shader_Dx11.h"
#include "OptiScaler/shaders/rcas/precompile/opti_sharpen_fp32_crisp_Shader_Dx11.h"

#pragma comment(lib, "d3d11.lib")
#pragma comment(lib, "d3dcompiler.lib")

using Microsoft::WRL::ComPtr;

namespace
{

// RCAS_Common's InternalConstantsBaba
struct Constants
{
    float Sharpness = 1.0f;
    float EdgeResponse = 0.0f;
    int Model = 0;
    int ViewMode = 0;
    int ClampOutput = 0;
    int DynamicSharpenEnabled = 0;
    int DisplaySizeMV = 1;
    int Debug = 0;
    float MotionSharpness = 0.0f;
    float MvScaleX = 1.0f;
    float MvScaleY = 1.0f;
    float MotionThreshold = 0.0f;
    float MotionScaleLimit = 1.0f;
    int DisplayWidth = 0;
    int DisplayHeight = 0;
    int MotionWidth = 0;
    int MotionHeight = 0;
    int IsHdr = 0;
    int Padding[2] = {};
};
static_assert(sizeof(Constants) % 16 == 0);

using Picture = std::vector<float>; // RGBA

ComPtr<ID3D11Device> g_device;
ComPtr<ID3D11DeviceContext> g_context;
int g_failed = 0;

void Check(bool ok, const char* preset, const char* what)
{
    printf("%s %s: %s\n", ok ? "ok  " : "FAIL", preset, what);
    g_failed += ok ? 0 : 1;
}

Picture Run(ID3D11ComputeShader* shader, const Picture& in, int w, int h, Constants k = {})
{
    k.DisplayWidth = k.MotionWidth = w;
    k.DisplayHeight = k.MotionHeight = h;

    D3D11_TEXTURE2D_DESC td {};
    td.Width = w;
    td.Height = h;
    td.MipLevels = td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
    td.SampleDesc.Count = 1;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    D3D11_SUBRESOURCE_DATA sd { in.data(), (UINT) (w * 16), 0 };
    ComPtr<ID3D11Texture2D> src, dst, readback;
    g_device->CreateTexture2D(&td, &sd, &src);
    td.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
    g_device->CreateTexture2D(&td, nullptr, &dst);
    td.BindFlags = 0;
    td.Usage = D3D11_USAGE_STAGING;
    td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    g_device->CreateTexture2D(&td, nullptr, &readback);

    ComPtr<ID3D11ShaderResourceView> srv;
    ComPtr<ID3D11UnorderedAccessView> uav;
    g_device->CreateShaderResourceView(src.Get(), nullptr, &srv);
    g_device->CreateUnorderedAccessView(dst.Get(), nullptr, &uav);

    D3D11_BUFFER_DESC bd { sizeof(Constants), D3D11_USAGE_DEFAULT, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0 };
    D3D11_SUBRESOURCE_DATA cd { &k, 0, 0 };
    ComPtr<ID3D11Buffer> cb;
    g_device->CreateBuffer(&bd, &cd, &cb);

    // No motion texture: motion adaptive sharpness is off
    g_context->CSSetShader(shader, nullptr, 0);
    g_context->CSSetConstantBuffers(0, 1, cb.GetAddressOf());
    g_context->CSSetShaderResources(0, 1, srv.GetAddressOf());
    g_context->CSSetUnorderedAccessViews(0, 1, uav.GetAddressOf(), nullptr);
    g_context->Dispatch((w + 15) / 16, (h + 15) / 16, 1);
    g_context->CopyResource(readback.Get(), dst.Get());

    Picture out(w * h * 4, std::numeric_limits<float>::quiet_NaN());
    D3D11_MAPPED_SUBRESOURCE m {};
    if (SUCCEEDED(g_context->Map(readback.Get(), 0, D3D11_MAP_READ, 0, &m)))
    {
        for (int y = 0; y < h; y++)
            memcpy(&out[y * w * 4], (const char*) m.pData + y * m.RowPitch, w * 16);
        g_context->Unmap(readback.Get(), 0);
    }
    return out;
}

// Soft blobs plus a little noise, 0.1 .. 0.9
Picture Texture(int w, int h, float scale = 1.0f)
{
    Picture p(w * h * 4);
    uint32_t seed = 1;
    for (int i = 0; i < w * h; i++)
    {
        seed = seed * 1664525u + 1013904223u;
        float noise = (seed >> 16) / 65535.0f;
        float v = 0.45f + 0.3f * std::sin((i % w) * 0.7f) * std::cos((i / w) * 0.6f) + 0.1f * noise;
        p[i * 4 + 0] = v * 1.1f * scale;
        p[i * 4 + 1] = v * scale;
        p[i * 4 + 2] = v * 0.8f * scale;
        p[i * 4 + 3] = noise;
    }
    return p;
}

bool SameBits(const Picture& a, const Picture& b)
{
    return a.size() == b.size() && memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// Largest difference, NaN counts as infinite
float MaxDiff(const Picture& a, const Picture& b, float scaleA = 1.0f)
{
    float worst = 0.0f;
    for (size_t i = 0; i < a.size(); i++)
    {
        float d = std::abs(a[i] * scaleA - b[i]);
        worst = std::isfinite(d) ? std::max(worst, d) : std::numeric_limits<float>::infinity();
    }
    return worst;
}

// Mean difference between horizontal neighbours, green
double Contrast(const Picture& p, int w, int h)
{
    double sum = 0.0;
    for (int y = 0; y < h; y++)
        for (int x = 1; x < w; x++)
            sum += std::abs(p[(y * w + x) * 4 + 1] - p[(y * w + x - 1) * 4 + 1]);
    return sum / (h * (w - 1));
}

void TestPreset(const char* name, ID3D11ComputeShader* fp32, ID3D11ComputeShader* fp16)
{
    const int w = 67, h = 45;
    const Picture in = Texture(w, h);
    const Picture out = Run(fp32, in, w, h);

    Check(MaxDiff(out, in) < 0.5f && Contrast(out, w, h) > Contrast(in, w, h) * 1.02, name, "texture is sharpened");

    bool sizes = true;
    for (auto [sw, sh] : { std::pair { 1, 1 }, { 17, 15 }, { 16, 16 } })
        sizes = sizes && MaxDiff(Run(fp32, Texture(sw, sh), sw, sh), Texture(sw, sh)) < 0.5f;
    Check(sizes, name, "1x1, 17x15 and 16x16 are written in full");

    bool alpha = true;
    for (int i = 0; i < w * h; i++)
        alpha = alpha && out[i * 4 + 3] == in[i * 4 + 3];
    Check(alpha, name, "alpha unchanged");

    Picture flat(w * h * 4);
    for (int i = 0; i < w * h; i++)
    {
        flat[i * 4 + 0] = 1.0f;
        flat[i * 4 + 1] = -0.1f;
        flat[i * 4 + 2] = -0.1f;
        flat[i * 4 + 3] = 0.5f;
    }
    Check(SameBits(Run(fp32, flat, w, h), flat), name, "flat wide gamut colour is bit exact");

    // Alpha scales too in this comparison, so leave it out
    Picture bright = Run(fp32, Texture(w, h, 100.0f), w, h), dim = out;
    for (int i = 0; i < w * h; i++)
        bright[i * 4 + 3] = dim[i * 4 + 3] = 0.0f;
    Check(MaxDiff(bright, dim, 0.01f) < 1e-3f, name, "100x brighter input gives a 100x brighter result");

    bool contained = true;
    for (float bad : { std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN() })
    {
        Picture poisoned = in;
        const int at = 20 * w + 30;
        poisoned[at * 4 + 1] = bad;
        const Picture result = Run(fp32, poisoned, w, h);
        for (int i = 0; i < w * h * 4; i++)
            contained = contained && (i / 4 == at || std::isfinite(result[i]));
    }
    Check(contained, name, "an Inf or NaN pixel does not spread");

    Constants clamped;
    clamped.ClampOutput = 1;
    bool inRange = true;
    for (float v : Run(fp32, Texture(w, h, 2.0f), w, h, clamped))
        inRange = inRange && v >= 0.0f && v <= 1.0f;
    Check(inRange, name, "Clamp Output keeps 0..1");

    Constants off;
    off.Sharpness = 0.0f;
    Check(SameBits(Run(fp32, in, w, h, off), in), name, "strength 0 is bit exact");

    Check(MaxDiff(Run(fp16, in, w, h), out) < 0.01f, name, "half precision matches fp32");
}

ComPtr<ID3D11ComputeShader> FromSource(const wchar_t* path)
{
    ComPtr<ID3DBlob> blob, error;
    ComPtr<ID3D11ComputeShader> shader;
    if (FAILED(D3DCompileFromFile(path, nullptr, D3D_COMPILE_STANDARD_FILE_INCLUDE, "CSMain", "cs_5_0",
                                  D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &blob, &error)))
    {
        printf("%ls does not compile: %s\n", path, error ? (const char*) error->GetBufferPointer() : "not found");
        return nullptr;
    }
    g_device->CreateComputeShader(blob->GetBufferPointer(), blob->GetBufferSize(), nullptr, &shader);
    return shader;
}

} // namespace

int main()
{
    if (FAILED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION, &g_device,
                                 nullptr, &g_context)))
    {
        printf("no WARP device\n");
        return 1;
    }

    ComPtr<ID3D11ComputeShader> natural, crisp;
    g_device->CreateComputeShader(opti_sharpen_fp32_natural_cso, sizeof(opti_sharpen_fp32_natural_cso), nullptr,
                                  &natural);
    g_device->CreateComputeShader(opti_sharpen_fp32_crisp_cso, sizeof(opti_sharpen_fp32_crisp_cso), nullptr, &crisp);
    auto natural16 = FromSource(L"OptiScaler\\shaders\\rcas\\precompile\\opti_sharpen_fp16p_natural.hlsl");
    auto crisp16 = FromSource(L"OptiScaler\\shaders\\rcas\\precompile\\opti_sharpen_fp16p_crisp.hlsl");

    if (!natural || !crisp || !natural16 || !crisp16)
    {
        printf("FAIL shaders could not be made\n");
        return 1;
    }

    TestPreset("Natural", natural.Get(), natural16.Get());
    TestPreset("Crisp", crisp.Get(), crisp16.Get());

    const Picture in = Texture(67, 45);
    Check(MaxDiff(Run(natural.Get(), in, 67, 45), Run(crisp.Get(), in, 67, 45)) > 1e-3f, "both", "presets differ");

    printf(g_failed ? "%d checks FAILED\n" : "all passed\n", g_failed);
    return g_failed ? 1 : 0;
}
