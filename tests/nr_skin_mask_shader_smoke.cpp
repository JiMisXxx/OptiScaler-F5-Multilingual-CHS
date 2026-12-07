// Headless shader test: Windows D3D11 WARP runs dlssnr.hlsl's real resolve for the model's skin mask (t6,
// DlssNr_SkinMask.h). No game and no NVIDIA model: the answer, the frame and the mask are textures the test fills.
//
//   1. The model mask off (DlssNrConstants::SkinMaskModel = 0) is the colour test it always was: the mask texture is
//      never read (two different garbage masks give the same bits), and with a second argument (a copy of
//      dlssnr.hlsl from before this change, git show) the same bits as that shader, for Replace and Composed, SDR and
//      HDR, skin controls on and off, the preview on and off.
//   2. The model mask on: the preview paints the mask itself (white = skin); where the mask is 1 the environment
//      controls change nothing and where it is 0 the skin controls change nothing; a mask in between blends.
//   3. A mask of another size than the frame is read at the same place of the picture (the input styles' case).
//   4. Strengths above 1 (up to kSkinStrengthMax): the shader against a CPU copy of the maths (luma lerp that extrapolates with a
//      floor of half the darker endpoint; chroma extension that fades out on dark pixels with a per-channel floor), at 1
//      and below the same lerp as before, the dark-red case that goes negative without the guard stays positive, the
//      environment side takes the same maths, and the clamp helper (SkinStrength) caps at 2 and turns NaN into 1.
//
// Build: cl /nologo /std:c++20 /EHsc /W3 tests\nr_skin_mask_shader_smoke.cpp /link d3d11.lib d3dcompiler.lib
// Run:   nr_skin_mask_shader_smoke.exe OptiScaler\shaders\dlssnr\precompile\dlssnr.hlsl [<old dlssnr.hlsl>]
#define NOMINMAX
#include <windows.h>
#include <d3d11.h>
#include <d3dcompiler.h>
#include <wrl/client.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <stdexcept>
#include <vector>
#include <string>
#include <string>
#include <vector>
#include "../OptiScaler/shaders/dlssnr/DlssNr_Common.h"
using Microsoft::WRL::ComPtr;

struct Pixel { float r, g, b, a; };
constexpr int N = 6;
using Row = std::array<Pixel, N>;

static void check(HRESULT hr) { if (FAILED(hr)) throw std::runtime_error("D3D call failed"); }
static int fails = 0;
static void expect(bool ok, const std::string& label) { if (!ok) { std::printf("FAIL: %s\n", label.c_str()); ++fails; } }

// #include relative to the including file (the standard handler resolves nested includes against the main file only,
// and the Superior resolve's include chain goes up and down the folders)
struct DirInclude : ID3DInclude
{
    std::vector<std::wstring> dirs;
    explicit DirInclude(const wchar_t* mainPath)
    {
        std::wstring p = mainPath;
        const size_t cut = p.find_last_of(L"\\/");
        dirs.push_back(cut == std::wstring::npos ? L"" : p.substr(0, cut + 1));
    }
    HRESULT STDMETHODCALLTYPE Open(D3D_INCLUDE_TYPE, LPCSTR file, LPCVOID, LPCVOID* data, UINT* bytes) override
    {
        std::wstring full = dirs.back() + std::wstring(file, file + std::strlen(file));
        FILE* f = nullptr;
        if (_wfopen_s(&f, full.c_str(), L"rb") != 0 || f == nullptr) return E_FAIL;
        std::fseek(f, 0, SEEK_END);
        const long size = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        char* buffer = (char*) std::malloc((size_t) size + 1);
        const size_t got = std::fread(buffer, 1, (size_t) size, f);
        std::fclose(f);
        *data = buffer;
        *bytes = (UINT) got;
        const size_t cut = full.find_last_of(L"\\/");
        dirs.push_back(cut == std::wstring::npos ? L"" : full.substr(0, cut + 1));
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE Close(LPCVOID data) override
    {
        std::free(const_cast<void*>(data));
        dirs.pop_back();
        return S_OK;
    }
};

struct Gpu
{
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> ctx;
    ComPtr<ID3D11Buffer> constants;
    ComPtr<ID3D11SamplerState> sampler;

    Gpu()
    {
        check(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION, &device, nullptr, &ctx));
        D3D11_BUFFER_DESC buffer {};
        buffer.ByteWidth = sizeof(DlssNrConstants);
        buffer.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
        check(device->CreateBuffer(&buffer, nullptr, &constants));
        D3D11_SAMPLER_DESC sampling {};
        sampling.Filter = D3D11_FILTER_MIN_MAG_MIP_POINT;
        sampling.AddressU = sampling.AddressV = sampling.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
        sampling.MaxLOD = D3D11_FLOAT32_MAX;
        check(device->CreateSamplerState(&sampling, &sampler));
    }

    // variant 0 = the ordinary build, 1 = Superior Scaling's resolve, 2 = its packed resolve (Compress screen edges)
    ComPtr<ID3D11ComputeShader> Compile(const wchar_t* path, int variant = 0)
    {
        ComPtr<ID3DBlob> code, errors;
        DirInclude include(path);
        const D3D_SHADER_MACRO noMeter[] = { { "DLSSNR_NO_PERCENTILE_METER", "1" }, { nullptr, nullptr } };
        // Superior Scaling's resolves are this file built with these (see tools/compile_nr_interpass.ps1)
        const D3D_SHADER_MACRO hostMacros[] = { { "DLSSNR_SUPERIOR_HOST_RESOLVE", "1" }, { "DLSSNR_SUPERIOR_HOST_SDR", "1" },
                                                { nullptr, nullptr } };
        const D3D_SHADER_MACRO packedMacros[] = { { "DLSSNR_SUPERIOR_HOST_RESOLVE", "1" }, { "DLSSNR_SUPERIOR_HOST_SDR", "1" },
                                                  { "DLSSNR_SUPERIOR_HOST_PACKED", "1" }, { nullptr, nullptr } };
        HRESULT hr = D3DCompileFromFile(path, variant == 2 ? packedMacros : variant == 1 ? hostMacros : noMeter, &include, "CSMain", "cs_5_0",
                                        D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &code, &errors);
        if (errors && FAILED(hr)) std::fprintf(stderr, "%s", (char*) errors->GetBufferPointer());
        check(hr);
        ComPtr<ID3D11ComputeShader> shader;
        check(device->CreateComputeShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, &shader));
        return shader;
    }

    ComPtr<ID3D11Texture2D> Tex(DXGI_FORMAT format, int w, int h, const void* data, UINT pitch, bool uav)
    {
        D3D11_TEXTURE2D_DESC desc {};
        desc.Width = w; desc.Height = h; desc.MipLevels = 1; desc.ArraySize = 1;
        desc.Format = format; desc.SampleDesc.Count = 1; desc.Usage = D3D11_USAGE_DEFAULT;
        desc.BindFlags = D3D11_BIND_SHADER_RESOURCE | (uav ? D3D11_BIND_UNORDERED_ACCESS : 0);
        D3D11_SUBRESOURCE_DATA init { data, pitch, 0 };
        ComPtr<ID3D11Texture2D> t;
        check(device->CreateTexture2D(&desc, data ? &init : nullptr, &t));
        return t;
    }

    Row Read(ID3D11Texture2D* texture)
    {
        D3D11_TEXTURE2D_DESC desc {};
        texture->GetDesc(&desc);
        desc.BindFlags = 0; desc.Usage = D3D11_USAGE_STAGING; desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        ComPtr<ID3D11Texture2D> staging;
        check(device->CreateTexture2D(&desc, nullptr, &staging));
        ctx->CopyResource(staging.Get(), texture);
        D3D11_MAPPED_SUBRESOURCE mapped {};
        check(ctx->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &mapped));
        Row row {};
        std::memcpy(row.data(), mapped.pData, sizeof(Row));
        ctx->Unmap(staging.Get(), 0);
        return row;
    }
};

struct Frames { Row proxy, model, original; };

static DlssNrConstants Constants(uint32_t passthrough, uint32_t curve, bool skin, bool preview, float sd, float sc,
                                 float ed, float ec, uint32_t modelMask)
{
    DlssNrConstants k {};
    k.Mode = DlssNrMode_Resolve;
    k.Width = N; k.Height = 1;
    k.WhitePoint = 1.0f;
    k.TransferStrength = 1.0f; k.ColourStrength = 1.0f;
    k.MaxRatio = 8.0f;
    k.Passthrough = passthrough;
    k.ApplyModel = 1;
    k.ReversibleMode = curve;
    k.DebugScale = 1.0f;
    k.ModelWorkScale = 1.0f;
    k.PassFeedback = 1.0f;
    k.SkinProtection = skin ? 1u : 0u;
    k.ShowSkinMask = preview ? 1u : 0u;
    k.SkinDetail = sd; k.SkinColour = sc; k.EnvironmentDetail = ed; k.EnvironmentColour = ec;
    k.SkinMaskModel = modelMask;
    return k;
}

static Row Resolve(Gpu& gpu, ID3D11ComputeShader* shader, const Frames& fr, const DlssNrConstants& k,
                   const std::vector<float>& mask, int maskW)
{
    auto p = gpu.Tex(DXGI_FORMAT_R32G32B32A32_FLOAT, N, 1, fr.proxy.data(), sizeof(Row), false);
    auto m = gpu.Tex(DXGI_FORMAT_R32G32B32A32_FLOAT, N, 1, fr.model.data(), sizeof(Row), false);
    auto o = gpu.Tex(DXGI_FORMAT_R32G32B32A32_FLOAT, N, 1, fr.original.data(), sizeof(Row), false);
    auto target = gpu.Tex(DXGI_FORMAT_R32G32B32A32_FLOAT, N, 1, nullptr, 0, true);
    auto spare = gpu.Tex(DXGI_FORMAT_R32G32B32A32_FLOAT, N, 1, nullptr, 0, true);
    auto mk = gpu.Tex(DXGI_FORMAT_R32_FLOAT, maskW, 1, mask.data(), maskW * 4, false);
    ComPtr<ID3D11ShaderResourceView> s0, s1, s2, sm;
    check(gpu.device->CreateShaderResourceView(p.Get(), nullptr, &s0));
    check(gpu.device->CreateShaderResourceView(m.Get(), nullptr, &s1));
    check(gpu.device->CreateShaderResourceView(o.Get(), nullptr, &s2));
    check(gpu.device->CreateShaderResourceView(mk.Get(), nullptr, &sm));
    ComPtr<ID3D11UnorderedAccessView> v0, v1;
    check(gpu.device->CreateUnorderedAccessView(target.Get(), nullptr, &v0));
    check(gpu.device->CreateUnorderedAccessView(spare.Get(), nullptr, &v1));
    ID3D11ShaderResourceView* srvs[] = { s0.Get(), s1.Get(), s2.Get(), s0.Get(), s0.Get(), s0.Get(), sm.Get() };
    ID3D11UnorderedAccessView* uavs[] = { v0.Get(), v1.Get() };
    gpu.ctx->UpdateSubresource(gpu.constants.Get(), 0, nullptr, &k, 0, 0);
    gpu.ctx->CSSetShader(shader, nullptr, 0);
    gpu.ctx->CSSetShaderResources(0, 7, srvs);
    gpu.ctx->CSSetUnorderedAccessViews(0, 2, uavs, nullptr);
    gpu.ctx->CSSetConstantBuffers(0, 1, gpu.constants.GetAddressOf());
    gpu.ctx->CSSetSamplers(0, 1, gpu.sampler.GetAddressOf());
    gpu.ctx->Dispatch(1, 1, 1);
    ID3D11ShaderResourceView* noSrvs[7] = {};
    ID3D11UnorderedAccessView* noUavs[2] = {};
    gpu.ctx->CSSetShaderResources(0, 7, noSrvs);
    gpu.ctx->CSSetUnorderedAccessViews(0, 2, noUavs, nullptr);
    return gpu.Read(target.Get());
}

static bool SameBits(const Row& a, const Row& b) { return std::memcmp(a.data(), b.data(), sizeof(Row)) == 0; }

// CPU copy of the skin block's maths in a display-encoded (passthrough, white point 1) frame, before ClampAp1 (which leaves
// a colour with no negative channel as it is). guarded = false is the extension without the dark fade and channel floor,
// to show the case the guard is for.
struct Rgb { float r, g, b; };
static float Lum(Rgb c) { return 0.2126f * std::max(c.r, 0.0f) + 0.7152f * std::max(c.g, 0.0f) + 0.0722f * std::max(c.b, 0.0f); }
static float SrgbLin(float v)
{
    v = std::min(std::max(v, 0.0f), 1.0f);
    return v < 0.04045f ? v / 12.92f : std::pow((v + 0.055f) / 1.055f, 2.4f);
}
static float Smooth(float a, float b, float x)
{
    const float t = std::min(std::max((x - a) / (b - a), 0.0f), 1.0f);
    return t * t * (3.0f - 2.0f * t);
}
static Rgb SkinRef(Rgb base, Rgb edited, float detail, float colour, bool guarded)
{
    const float by = Lum(base), ey = Lum(edited);
    float wantedY = by + (ey - by) * detail;
    const float bc[3] = { base.r / std::max(by, 1e-6f), base.g / std::max(by, 1e-6f), base.b / std::max(by, 1e-6f) };
    const float ec[3] = { edited.r / std::max(ey, 1e-6f), edited.g / std::max(ey, 1e-6f), edited.b / std::max(ey, 1e-6f) };
    float out[3];
    float fade = 1.0f;
    if (guarded && detail > 1.0f)
        wantedY = std::max(wantedY, 0.5f * std::min(by, ey));
    if (guarded && colour > 1.0f)
        fade = Smooth(0.02f, 0.10f, SrgbLin(std::min(by, ey)));
    for (int i = 0; i < 3; ++i)
    {
        float c = bc[i] + (ec[i] - bc[i]) * colour;
        if (colour > 1.0f)
        {
            c = ec[i] + (colour - 1.0f) * fade * (ec[i] - bc[i]);
            if (guarded)
                c = std::max(c, 0.5f * std::min(bc[i], ec[i]));
        }
        out[i] = c * wantedY;
    }
    return { out[0], out[1], out[2] };
}

// A second, independent reference written from the offline study's numpy model (tools/skinmask strength_lib.extrap, STRENGTH.md
// recommendation 1 and 2), not from the shader: per pixel luma lerp with `fd`, chroma-ratio lerp with `fc`, then the guards in
// the study's order -- 'dark' (the colour extension fades with smoothstep(0.02, 0.10) of the darker endpoint luma, in linear
// light relative to the white point: `normScale` divides it, and a display-encoded frame is brought to linear first),
// 'floor' (chroma ratio >= 0.5 x the smaller endpoint) and 'luma' (wanted luma >= 0.5 x the darker endpoint). Guards only act
// where the strength is above 1.
static Rgb ExtrapRef(Rgb base, Rgb edited, float fd, float fc, float normScale, bool displayEncoded)
{
    const float bY = Lum(base), eY = Lum(edited);
    float wY = bY + fd * (eY - bY);
    const float bc[3] = { base.r / std::max(bY, 1e-6f), base.g / std::max(bY, 1e-6f), base.b / std::max(bY, 1e-6f) };
    const float ec[3] = { edited.r / std::max(eY, 1e-6f), edited.g / std::max(eY, 1e-6f), edited.b / std::max(eY, 1e-6f) };
    float cf[3];
    for (int i = 0; i < 3; ++i)
        cf[i] = bc[i] + fc * (ec[i] - bc[i]);
    if (fc > 1.0f)
    {
        float y = std::min(bY, eY) / normScale;
        if (displayEncoded)
            y = SrgbLin(y);
        const float t = std::min(std::max((y - 0.02f) / (0.10f - 0.02f), 0.0f), 1.0f);
        const float w = t * t * (3.0f - 2.0f * t);
        for (int i = 0; i < 3; ++i)
        {
            cf[i] = ec[i] + (fc - 1.0f) * w * (ec[i] - bc[i]); // 'dark'
            cf[i] = std::max(cf[i], 0.5f * std::min(bc[i], ec[i])); // 'floor'
        }
    }
    if (fd > 1.0f)
        wY = std::max(wY, 0.5f * std::min(bY, eY)); // 'luma'
    return { cf[0] * wY, cf[1] * wY, cf[2] * wY };
}

int wmain(int argc, wchar_t** argv) try
{
    // "--host" as the last argument: the same checks again on the Superior Scaling resolve build of the file
    const bool hostBuild = argc >= 3 && std::wstring(argv[argc - 1]) == L"--host";
    if (hostBuild) --argc;
    if (argc < 2 || argc > 3) throw std::runtime_error("Pass <dlssnr.hlsl> [<dlssnr.hlsl from before the model mask>] [--host]");
    static_assert(sizeof(DlssNrConstants) == 512);
    Gpu gpu;
    // Every check runs on the ordinary build and, with "--host", again on Superior Scaling's resolve build
    for (const int variant : { 0, 1, 2 })
    {
    if (variant > 0 && !hostBuild) break;
    std::printf(variant == 2 ? "-- Superior Scaling packed resolve build\n"
                : variant == 1 ? "-- Superior Scaling resolve build\n" : "-- ordinary build\n");
    auto shader = gpu.Compile(argv[1], variant);
    ComPtr<ID3D11ComputeShader> before;
    if (argc == 3) before = gpu.Compile(argv[2], variant);

    Frames fr;
    fr.model = {{ {0.02f, 0.03f, 0.05f, 1}, {0.55f, 0.35f, 0.28f, 1}, {0.5f, 0.45f, 0.4f, 1},
                  {0.9f, 0.85f, 0.8f, 1}, {0.8f, 0.3f, 0.1f, 1}, {0.7f, 0.5f, 0.4f, 1} }};
    fr.proxy = {{ {0.03f, 0.03f, 0.04f, 1}, {0.5f, 0.32f, 0.25f, 1}, {0.45f, 0.45f, 0.45f, 1},
                  {0.85f, 0.85f, 0.85f, 1}, {0.7f, 0.35f, 0.15f, 1}, {0.65f, 0.45f, 0.35f, 1} }};
    fr.original = {{ {0.05f, 0.04f, 0.04f, 1}, {0.6f, 0.42f, 0.33f, 1}, {1.5f, 1.2f, 0.9f, 1},
                     {3.0f, 2.5f, 2.0f, 1}, {2.0f, 0.5f, 0.2f, 1}, {0.75f, 0.52f, 0.42f, 1} }};
    const std::vector<float> garbageA(N, 0.0f), garbageB(N, 1.0f);

    // 1. Model mask off: the colour test it always was
    struct Config { uint32_t passthrough, curve; bool skin, preview; const char* what; };
    const Config configs[] = {
        { 1, 2, false, false, "SDR Replace" },
        { 1, 1, true, false, "SDR Composed with skin controls" },
        { 0, 1, true, false, "HDR Composed with skin controls" },
        { 0, 2, true, false, "HDR Replace with skin controls" },
        { 1, 1, true, true, "mask preview" },
    };
    for (const auto& c : configs)
    {
        const DlssNrConstants k = Constants(c.passthrough, c.curve, c.skin, c.preview, 0.9f, 0.3f, 0.2f, 0.7f, 0);
        const Row now = Resolve(gpu, shader.Get(), fr, k, garbageA, N);
        expect(SameBits(now, Resolve(gpu, shader.Get(), fr, k, garbageB, N)), std::string("mask read while off: ") + c.what);
        if (before)
            expect(SameBits(now, Resolve(gpu, before.Get(), fr, k, garbageA, N)),
                   std::string("differs from the resolve before the model mask: ") + c.what);
    }

    // 2. Model mask on
    const std::vector<float> mask { 0.0f, 1.0f, 0.25f, 0.5f, 0.75f, 1.0f };
    {
        const DlssNrConstants k = Constants(1, 1, true, true, 0.9f, 0.3f, 0.2f, 0.7f, 1);
        const Row preview = Resolve(gpu, shader.Get(), fr, k, mask, N);
        for (int i = 0; i < N; ++i)
            expect(std::fabs(preview[i].r - mask[i]) < 1e-5f && std::fabs(preview[i].g - mask[i]) < 1e-5f,
                   "preview paints the mask at pixel " + std::to_string(i));
    }
    for (uint32_t curve : { 1u, 2u })
    {
        const std::vector<float> ones(N, 1.0f), zeros(N, 0.0f);
        const Row skinA = Resolve(gpu, shader.Get(), fr, Constants(1, curve, true, false, 0.9f, 0.3f, 0.2f, 0.7f, 1), ones, N);
        const Row skinB = Resolve(gpu, shader.Get(), fr, Constants(1, curve, true, false, 0.9f, 0.3f, 0.6f, 0.1f, 1), ones, N);
        expect(SameBits(skinA, skinB), "mask 1: the environment controls change nothing");
        const Row envA = Resolve(gpu, shader.Get(), fr, Constants(1, curve, true, false, 0.9f, 0.3f, 0.2f, 0.7f, 1), zeros, N);
        const Row envB = Resolve(gpu, shader.Get(), fr, Constants(1, curve, true, false, 0.1f, 0.8f, 0.2f, 0.7f, 1), zeros, N);
        expect(SameBits(envA, envB), "mask 0: the skin controls change nothing");
        // Full-strength controls both ways: the same picture as skin protection off
        const Row open = Resolve(gpu, shader.Get(), fr, Constants(1, curve, false, false, 1, 1, 1, 1, 0), zeros, N);
        const Row openMask = Resolve(gpu, shader.Get(), fr, Constants(1, curve, true, false, 1, 1, 1, 1, 1), mask, N);
        bool close = true;
        for (int i = 0; i < N; ++i)
            close &= std::fabs(open[i].r - openMask[i].r) < 1e-4f && std::fabs(open[i].g - openMask[i].g) < 1e-4f &&
                     std::fabs(open[i].b - openMask[i].b) < 1e-4f;
        expect(close, "all controls at 1: the mask changes nothing");
    }
    {
        // Between: skin 1 / environment 0 at mask 0.5 is half way between the two extremes
        const std::vector<float> half(N, 0.5f), ones(N, 1.0f), zeros(N, 0.0f);
        const auto run = [&](const std::vector<float>& m)
        { return Resolve(gpu, shader.Get(), fr, Constants(1, 1, true, false, 1.0f, 1.0f, 0.0f, 0.0f, 1), m, N); };
        const Row a = run(ones), b = run(zeros), h = run(half);
        bool between = true;
        for (int i = 0; i < N; ++i)
        {
            const float lo = std::min(a[i].g, b[i].g) - 1e-4f, hi = std::max(a[i].g, b[i].g) + 1e-4f;
            between &= h[i].g >= lo && h[i].g <= hi;
        }
        expect(between, "mask 0.5 lands between the skin and environment results");
    }

    // 3. A mask of another size is read at the same place of the picture: N/2 wide, value ramps left to right
    {
        const std::vector<float> coarse { 0.0f, 0.5f, 1.0f };
        const Row preview = Resolve(gpu, shader.Get(), fr, Constants(1, 1, true, true, 1, 1, 1, 1, 1), coarse, 3);
        const float want[N] = { 0.0f, 0.0f, 0.5f, 0.5f, 1.0f, 1.0f };
        bool ok = true;
        for (int i = 0; i < N; ++i)
            ok &= std::fabs(preview[i].r - want[i]) < 1e-5f;
        expect(ok, "a coarser mask is read at the same place of the picture");
    }

    // 4. Strengths above 1
    {
        Frames hi;
        hi.original = {{ {0.75f, 0.52f, 0.42f, 1}, {0.60f, 0.42f, 0.33f, 1}, {0.05f, 0.04f, 0.04f, 1},
                         {0.30f, 0.02f, 0.02f, 1}, {0.90f, 0.85f, 0.80f, 1}, {0.80f, 0.80f, 0.80f, 1} }};
        hi.model = {{ {0.80f, 0.53f, 0.41f, 1}, {0.66f, 0.45f, 0.34f, 1}, {0.06f, 0.045f, 0.04f, 1},
                      {0.10f, 0.08f, 0.09f, 1}, {0.95f, 0.80f, 0.78f, 1}, {0.05f, 0.05f, 0.05f, 1} }};
        hi.proxy = hi.model;
        const std::vector<float> ones(N, 1.0f), zeros(N, 0.0f);
        // the edit as the resolve hands it to the skin block: the same frame with the controls off
        const Row edit = Resolve(gpu, shader.Get(), hi, Constants(1, 2, false, false, 1, 1, 1, 1, 1), ones, N);
        const auto rgb = [](const Pixel& p) { return Rgb { p.r, p.g, p.b }; };
        const auto allPositive = [](Rgb c) { return c.r >= 0.0f && c.g >= 0.0f && c.b >= 0.0f; };
        struct Case { float d, c; const char* what; };
        const Case cases[] = { { 0.5f, 0.7f, "below 1" }, { 1.0f, 0.4f, "colour below 1" }, { 0.8f, 1.0f, "detail below 1" },
                               { 1.25f, 1.0f, "detail 1.25" }, { 1.5f, 1.0f, "detail 1.5" }, { 1.0f, 1.25f, "colour 1.25" },
                               { 1.0f, 1.5f, "colour 1.5" }, { 1.5f, 1.5f, "both 1.5" }, { 1.25f, 1.5f, "detail 1.25 colour 1.5" },
                               { 2.0f, 1.0f, "detail 2" }, { 1.0f, 2.0f, "colour 2" }, { 2.0f, 2.0f, "both 2" }, { 1.75f, 2.0f, "detail 1.75 colour 2" } };
        for (const auto& cs : cases)
        {
            // skin side: mask 1 takes the skin controls; the environment side: mask 0 with the same numbers there
            for (const bool skinSide : { true, false })
            {
                const DlssNrConstants k = skinSide ? Constants(1, 2, true, false, cs.d, cs.c, 0.2f, 0.2f, 1)
                                                   : Constants(1, 2, true, false, 0.2f, 0.2f, cs.d, cs.c, 1);
                const Row got = Resolve(gpu, shader.Get(), hi, k, skinSide ? ones : zeros, N);
                for (int i = 0; i < N; ++i)
                {
                    const Rgb want = SkinRef(rgb(hi.original[i]), rgb(edit[i]), cs.d, cs.c, true);
                    if (!allPositive(want))
                    {
                        expect(false, std::string("reference left a negative channel: ") + cs.what + " pixel " + std::to_string(i));
                        continue;
                    }
                    const bool ok = std::fabs(got[i].r - want.r) < 3e-4f && std::fabs(got[i].g - want.g) < 3e-4f &&
                                    std::fabs(got[i].b - want.b) < 3e-4f;
                    expect(ok, std::string("strength above 1 against the CPU maths: ") + cs.what + (skinSide ? " skin" : " non-skin") +
                                   " pixel " + std::to_string(i));
                }
            }
        }
        // The same cases against the study's own formulas (an independent reference), in the display-encoded frame
        for (const auto& cs : cases)
            for (int i = 0; i < N; ++i)
            {
                const Row got = Resolve(gpu, shader.Get(), hi, Constants(1, 2, true, false, cs.d, cs.c, 0.2f, 0.2f, 1), ones, N);
                const Rgb want = ExtrapRef(rgb(hi.original[i]), rgb(edit[i]), cs.d, cs.c, 1.0f, true);
                const bool ok = std::fabs(got[i].r - want.r) < 3e-4f && std::fabs(got[i].g - want.g) < 3e-4f && std::fabs(got[i].b - want.b) < 3e-4f;
                expect(ok, std::string("strength above 1 against the study's formulas (display-encoded): ") + cs.what + " pixel " + std::to_string(i));
            }
        // HDR / not passthrough: the frame is linear light in units of the white point (here 2), so the fade reads the darker
        // luma divided by it and SrgbToLinear is NOT applied. Pixels of `hi` scaled by 2 are the same pixels relative to white.
        {
            constexpr float kWhite = 2.0f;
            Frames hdr = hi;
            for (auto* fr : { &hdr.original, &hdr.model, &hdr.proxy })
                for (auto& p : *fr)
                {
                    p.r *= kWhite;
                    p.g *= kWhite;
                    p.b *= kWhite;
                }
            auto hdrK = [&](bool skin, float d, float c)
            {
                DlssNrConstants k = Constants(0, 0, skin, false, d, c, 0.2f, 0.2f, 1);
                k.WhitePoint = kWhite;
                return k;
            };
            const Row hdrEdit = Resolve(gpu, shader.Get(), hdr, hdrK(false, 1, 1), ones, N);
            bool anyDifferent = false;
            for (const auto& cs : cases)
            {
                const Row got = Resolve(gpu, shader.Get(), hdr, hdrK(true, cs.d, cs.c), ones, N);
                for (int i = 0; i < N; ++i)
                {
                    const Rgb want = ExtrapRef(rgb(hdr.original[i]), rgb(hdrEdit[i]), cs.d, cs.c, kWhite, false);
                    const bool ok = std::fabs(got[i].r - want.r) < 6e-4f && std::fabs(got[i].g - want.g) < 6e-4f &&
                                    std::fabs(got[i].b - want.b) < 6e-4f;
                    expect(ok, std::string("strength above 1, HDR (white point 2), against the study's formulas: ") + cs.what + " pixel " + std::to_string(i));
                    // the sRGB step would change the dark-fade pixels: the same reference WITH it must differ somewhere
                    const Rgb wrong = ExtrapRef(rgb(hdr.original[i]), rgb(hdrEdit[i]), cs.d, cs.c, kWhite, true);
                    anyDifferent |= std::fabs(wrong.r - want.r) > 1e-3f || std::fabs(wrong.g - want.g) > 1e-3f || std::fabs(wrong.b - want.b) > 1e-3f;
                }
            }
            expect(anyDifferent, "test case: the HDR branch is told apart from the display-encoded one by at least one pixel");
        }
        // The case the guard is for (pixel 3: dark red whose chroma swings): the plain extension goes negative at 1.5, the
        // guarded one does not, and the shader's own output is the guarded one
        {
            const Rgb plain = SkinRef(rgb(hi.original[3]), rgb(hi.model[3]), 1.0f, 1.5f, false);
            const Rgb guarded = SkinRef(rgb(hi.original[3]), rgb(hi.model[3]), 1.0f, 1.5f, true);
            expect(!allPositive(plain), "test case: the plain chroma extension goes negative on the dark red pixel");
            expect(allPositive(guarded), "the guarded chroma extension has no negative channel on the dark red pixel");
        }
        // The luma floor (pixel 5: bright to nearly black, detail 1.5 would extrapolate below black)
        {
            const Row got = Resolve(gpu, shader.Get(), hi, Constants(1, 2, true, false, 1.5f, 1.0f, 1, 1, 1), ones, N);
            const float floorY = 0.5f * std::min(Lum(rgb(hi.original[5])), Lum(rgb(edit[5])));
            expect(Lum(rgb(got[5])) >= floorY - 1e-4f && Lum(rgb(got[5])) > 0.0f, "detail above 1 keeps half of the darker luma");
            expect(Lum(rgb(hi.original[5])) + 1.5f * (Lum(rgb(hi.model[5])) - Lum(rgb(hi.original[5]))) < 0.0f,
                   "test case: the plain luma extrapolation would go below black");
        }
        // Strength 2: every channel finite and inside what the pipeline can carry (no NaN, not negative, not huge), on both
        // sides of the mask
        {
            bool sane = true;
            for (const bool skinSide : { true, false })
            {
                const DlssNrConstants k = skinSide ? Constants(1, 2, true, false, 2.0f, 2.0f, 0.2f, 0.2f, 1)
                                                   : Constants(1, 2, true, false, 0.2f, 0.2f, 2.0f, 2.0f, 1);
                const Row got = Resolve(gpu, shader.Get(), hi, k, skinSide ? ones : zeros, N);
                for (int i = 0; i < N; ++i)
                    for (const float v : { got[i].r, got[i].g, got[i].b })
                        sane &= std::isfinite(v) && v >= 0.0f && v < 64.0f;
            }
            expect(sane, "strength 2 on both sides: finite, not negative, bounded");
        }
        // Up to 1 nothing changed: the strengths 1 / 1 leave the edit, and the guard maths is not part of it
        {
            const Row same = Resolve(gpu, shader.Get(), hi, Constants(1, 2, true, false, 1, 1, 1, 1, 1), ones, N);
            expect(SameBits(same, edit), "strengths 1: the edit as it was");
        }
    }
    }

    // the clamp every reader goes through
    expect(SkinStrength(0.0f) == 0.0f && SkinStrength(1.0f) == 1.0f && SkinStrength(1.5f) == 1.5f && SkinStrength(2.0f) == 2.0f, "SkinStrength keeps 0..2");
    expect(SkinStrength(2.1f) == 2.0f && SkinStrength(100.0f) == 2.0f && SkinStrength(-0.5f) == 0.0f, "SkinStrength clamps to 0..2");
    expect(SkinStrength(NAN) == 1.0f && SkinStrength(INFINITY) == 1.0f && SkinStrength(-INFINITY) == 1.0f,
           "SkinStrength: not a number or infinite is the default 1");

    std::printf(fails ? "nr_skin_mask_shader_smoke: %d FAILED\n" : "nr_skin_mask_shader_smoke: all passed\n", fails);
    return fails ? 1 : 0;
}
catch (const std::exception& e)
{
    std::fprintf(stderr, "error: %s\n", e.what());
    return 2;
}
