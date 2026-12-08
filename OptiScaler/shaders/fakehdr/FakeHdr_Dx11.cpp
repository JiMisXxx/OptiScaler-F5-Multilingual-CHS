#include "pch.h"

#include "FakeHdr_Dx11.h"

#include "precompile/FakeHdr_Shader_Dx11.h"

bool FakeHdr_Dx11::CreateBufferResource(ID3D11Device* InDevice, ID3D11Resource* InResource)
{
    return CreateBufferResourceCommon(InDevice, InResource, _buffer, [](D3D11_TEXTURE2D_DESC& desc)
                                      { desc.BindFlags |= D3D11_BIND_UNORDERED_ACCESS | D3D11_BIND_SHADER_RESOURCE; });
}

bool FakeHdr_Dx11::InitializeViews(ID3D11Texture2D* InResource, ID3D11Texture2D* OutResource)
{
    auto resultInput = InitializeSRV(InResource, _currentInResource, _srvInput);
    auto resultOutput = InitializeUAV(OutResource, _currentOutResource, _uavOutput);

    return resultInput && resultOutput;
}

bool FakeHdr_Dx11::Dispatch(ID3D11DeviceContext* InContext, ID3D11Texture2D* InResource, ID3D11Texture2D* OutResource,
                            FakeHdrSettings settings, const FakeHdrRegion& region)
{
    if (!_init || InContext == nullptr || InResource == nullptr || OutResource == nullptr)
        return false;

    LOG_DEBUG("[{0}] Start!", _name);

    ScopedGpuTime_Dx11 scopedGpuTime(GpuTime.get(), InContext);

    if (!InitializeViews(InResource, OutResource))
        return false;

    FakeHdrConstants constants {};
    D3D11_TEXTURE2D_DESC outDesc {};
    OutResource->GetDesc(&outDesc);
    // The dispatch covers the look's rectangle: the whole resource, or the view the caller named
    // (the D3D11-on-D3D12 bridge looks one view of a game texture that holds more than it)
    constants.OutputWidth = region.Width != 0 ? region.Width : outDesc.Width;
    constants.OutputHeight = region.Height != 0 ? region.Height : outDesc.Height;
    constants.OutputOffsetX = region.X;
    constants.OutputOffsetY = region.Y;
    constants.Power = settings.Power;
    constants.Radius1 = settings.Radius1;
    constants.Radius2 = settings.Radius2;
    constants.LinearInput = settings.LinearInput ? 1u : 0u;
    constants.LinearWhite = settings.LinearWhite;

    static bool logged = false;
    if (!logged)
    {
        logged = true;
        LOG_INFO("[{0}] first dispatch: {1}x{2}, Power {3:.2f}, radii {4:.2f}/{5:.2f}", _name, constants.OutputWidth,
                 constants.OutputHeight, constants.Power, constants.Radius1, constants.Radius2);
    }

    D3D11_MAPPED_SUBRESOURCE mappedResource {};
    auto hr = InContext->Map(_constantBuffer, 0, D3D11_MAP_WRITE_DISCARD, 0, &mappedResource);
    if (FAILED(hr))
    {
        LOG_ERROR("[{0}] Map error {1:x}", _name, hr);

        if (hr == DXGI_ERROR_DEVICE_REMOVED && _device != nullptr)
            Util::GetDeviceRemovedReason(_device);

        return false;
    }

    memcpy(mappedResource.pData, &constants, sizeof(constants));
    InContext->Unmap(_constantBuffer, 0);

    InContext->CSSetShader(_computeShader, nullptr, 0);
    InContext->CSSetConstantBuffers(0, 1, &_constantBuffer);
    InContext->CSSetShaderResources(0, 1, &_srvInput);
    InContext->CSSetUnorderedAccessViews(0, 1, &_uavOutput, nullptr);

    UINT dispatchWidth = (constants.OutputWidth + InNumThreadsX - 1) / InNumThreadsX;
    UINT dispatchHeight = (constants.OutputHeight + InNumThreadsY - 1) / InNumThreadsY;

    InContext->Dispatch(dispatchWidth, dispatchHeight, 1);

    ID3D11UnorderedAccessView* nullUAV = nullptr;
    InContext->CSSetUnorderedAccessViews(0, 1, &nullUAV, nullptr);
    ID3D11ShaderResourceView* nullSRV = nullptr;
    InContext->CSSetShaderResources(0, 1, &nullSRV);

    return true;
}

FakeHdr_Dx11::FakeHdr_Dx11(std::string InName, ID3D11Device* InDevice) : Shader_Dx11(InName, InDevice)
{
    if (InDevice == nullptr)
    {
        LOG_ERROR("InDevice is nullptr!");
        return;
    }

    LOG_DEBUG("{0} start!", _name);

    HRESULT result = CreateComputeShader(InDevice, _computeShader, reinterpret_cast<const void*>(fakehdr_cso),
                                         sizeof(fakehdr_cso), nullptr);
    if (FAILED(result))
    {
        LOG_ERROR("[{0}] CreateComputeShader error for fakehdr shader: {1:X}", _name, result);
        return;
    }

    D3D11_BUFFER_DESC cbDesc {};
    cbDesc.Usage = D3D11_USAGE_DYNAMIC;
    cbDesc.ByteWidth = sizeof(FakeHdrConstants);
    cbDesc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    cbDesc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;

    result = InDevice->CreateBuffer(&cbDesc, nullptr, &_constantBuffer);
    if (result != S_OK)
    {
        LOG_ERROR("CreateBuffer error: {0:X}", (UINT) result);
        return;
    }

    _init = true;
}

FakeHdr_Dx11::~FakeHdr_Dx11()
{
    // The base releases the shader, buffer and views
}
