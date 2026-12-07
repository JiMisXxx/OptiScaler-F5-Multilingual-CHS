#include "pch.h"

#include "RCAS_Dx11.h"
#include "../Shader_Common.h"

#include <sharpen-bytecode/RCAS_Shader_Dx11.h>
#include <sharpen-bytecode/da_das_sharpen_Shader_Dx11.h>
#include <sharpen-bytecode/da_rcas_sharpen_Shader_Dx11.h>
#include <sharpen-bytecode/baba_neural_sharpen_Shader_Dx11.h>
#include <sharpen-bytecode/optisharpen_natural_Shader_Dx11.h>
#include <sharpen-bytecode/optisharpen_crisp_Shader_Dx11.h>
#include <sharpen-bytecode/optisharpen_v4s3_Shader_Dx11.h>

#include <Config.h>

bool RCAS_Dx11::CreateBufferResource(ID3D11Device* InDevice, ID3D11Resource* InResource)
{
    return CreateBufferResourceCommon(InDevice, InResource, _buffer, [](D3D11_TEXTURE2D_DESC& desc)
                                      { desc.BindFlags |= D3D11_BIND_UNORDERED_ACCESS; });
}

bool RCAS_Dx11::InitializeViews(ID3D11Texture2D* InResource, ID3D11Texture2D* InMotionVectors,
                                ID3D11Texture2D* OutResource)
{
    auto resultInput = InitializeSRV(InResource, _currentInResource, _srvInput);
    auto resultMvs = InitializeSRV(InMotionVectors, _currentMotionVectors, _srvMotionVectors);
    auto resultOutput = InitializeUAV(OutResource, _currentOutResource, _uavOutput);

    return resultInput && resultMvs && resultOutput;
}

bool RCAS_Dx11::InitializeViewsDA(ID3D11Texture2D* InResource, ID3D11Texture2D* InMotionVectors,
                                  ID3D11Texture2D* InDepth, ID3D11Texture2D* OutResource)
{
    auto resultBase = InitializeViews(InResource, InMotionVectors, OutResource);
    auto resultDepth = InitializeSRV(InDepth, _currentDepth, _srvDepth);

    return resultBase && resultDepth;
}

bool RCAS_Dx11::DispatchRCAS(ID3D11Device* InDevice, ID3D11DeviceContext* InContext, ID3D11Texture2D* InResource,
                             ID3D11Texture2D* InMotionVectors, RcasConstants InConstants, ID3D11Texture2D* OutResource)
{
    (void) InDevice;

    if (!InitializeViews(InResource, InMotionVectors, OutResource))
        return false;

    InternalConstants constants {};

    D3D11_TEXTURE2D_DESC outDesc {};
    OutResource->GetDesc(&outDesc);
    D3D11_TEXTURE2D_DESC mvsDesc {};
    InMotionVectors->GetDesc(&mvsDesc);

    constants.OutputWidth = (uint32_t) outDesc.Width;
    constants.OutputHeight = outDesc.Height;
    constants.MotionWidth = (uint32_t) mvsDesc.Width;
    constants.MotionHeight = mvsDesc.Height;

    FillMotionConstants(constants, InConstants);

    D3D11_MAPPED_SUBRESOURCE mappedResource;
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
    InContext->CSSetShaderResources(1, 1, &_srvMotionVectors);
    InContext->CSSetUnorderedAccessViews(0, 1, &_uavOutput, nullptr);

    UINT dispatchWidth = (constants.OutputWidth + InNumThreadsX - 1) / InNumThreadsX;
    UINT dispatchHeight = (constants.OutputHeight + InNumThreadsY - 1) / InNumThreadsY;

    InContext->Dispatch(dispatchWidth, dispatchHeight, 1);

    ID3D11UnorderedAccessView* nullUAV = nullptr;
    InContext->CSSetUnorderedAccessViews(0, 1, &nullUAV, nullptr);
    ID3D11ShaderResourceView* nullSRV[2] = { nullptr, nullptr };
    InContext->CSSetShaderResources(0, 2, nullSRV);

    return true;
}

bool RCAS_Dx11::DispatchDepthAdaptive(ID3D11Device* InDevice, ID3D11DeviceContext* InContext,
                                      ID3D11Texture2D* InResource, ID3D11Texture2D* InMotionVectors,
                                      ID3D11Texture2D* InDepth, RcasConstants InConstants, ID3D11Texture2D* OutResource)
{
    (void) InDevice;

    if (InDepth == nullptr || _computeShaderDA == nullptr)
        return false;

    if (!InitializeViewsDA(InResource, InMotionVectors, InDepth, OutResource))
        return false;

    InternalConstantsDA constants {};

    D3D11_TEXTURE2D_DESC outDesc {};
    OutResource->GetDesc(&outDesc);
    D3D11_TEXTURE2D_DESC mvsDesc {};
    InMotionVectors->GetDesc(&mvsDesc);
    D3D11_TEXTURE2D_DESC depthDesc {};
    InDepth->GetDesc(&depthDesc);

    constants.OutputWidth = (uint32_t) outDesc.Width;
    constants.OutputHeight = outDesc.Height;
    constants.MotionWidth = (uint32_t) mvsDesc.Width;
    constants.MotionHeight = mvsDesc.Height;
    constants.DepthWidth = (uint32_t) depthDesc.Width;
    constants.DepthHeight = depthDesc.Height;

    FillMotionConstants(constants, InConstants);

    D3D11_MAPPED_SUBRESOURCE mappedResource;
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

    InContext->CSSetShader(_computeShaderDA, nullptr, 0);
    InContext->CSSetConstantBuffers(0, 1, &_constantBuffer);

    ID3D11ShaderResourceView* srvs[3] = { _srvInput, _srvMotionVectors, _srvDepth };
    InContext->CSSetShaderResources(0, 3, srvs);
    InContext->CSSetUnorderedAccessViews(0, 1, &_uavOutput, nullptr);

    UINT dispatchWidth = (constants.OutputWidth + InNumThreadsX - 1) / InNumThreadsX;
    UINT dispatchHeight = (constants.OutputHeight + InNumThreadsY - 1) / InNumThreadsY;

    InContext->Dispatch(dispatchWidth, dispatchHeight, 1);

    ID3D11UnorderedAccessView* nullUAV = nullptr;
    InContext->CSSetUnorderedAccessViews(0, 1, &nullUAV, nullptr);
    ID3D11ShaderResourceView* nullSRV[3] = { nullptr, nullptr, nullptr };
    InContext->CSSetShaderResources(0, 3, nullSRV);

    return true;
}

bool RCAS_Dx11::DispatchDASDepthAdaptive(ID3D11Device* InDevice, ID3D11DeviceContext* InContext,
                                         ID3D11Texture2D* InResource, ID3D11Texture2D* InMotionVectors,
                                         ID3D11Texture2D* InDepth, RcasConstants InConstants,
                                         ID3D11Texture2D* OutResource)
{
    (void) InDevice;

    if (InDepth == nullptr || _computeShaderDASDA == nullptr)
        return false;

    if (!InitializeViewsDA(InResource, InMotionVectors, InDepth, OutResource))
        return false;

    InternalConstantsDA constants {};

    D3D11_TEXTURE2D_DESC outDesc {};
    OutResource->GetDesc(&outDesc);
    D3D11_TEXTURE2D_DESC mvsDesc {};
    InMotionVectors->GetDesc(&mvsDesc);
    D3D11_TEXTURE2D_DESC depthDesc {};
    InDepth->GetDesc(&depthDesc);

    constants.OutputWidth = (uint32_t) outDesc.Width;
    constants.OutputHeight = outDesc.Height;
    constants.MotionWidth = (uint32_t) mvsDesc.Width;
    constants.MotionHeight = mvsDesc.Height;
    constants.DepthWidth = (uint32_t) depthDesc.Width;
    constants.DepthHeight = depthDesc.Height;

    FillMotionConstants(constants, InConstants);

    D3D11_MAPPED_SUBRESOURCE mappedResource;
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

    InContext->CSSetShader(_computeShaderDASDA, nullptr, 0);
    InContext->CSSetConstantBuffers(0, 1, &_constantBuffer);

    ID3D11ShaderResourceView* srvs[3] = { _srvInput, _srvMotionVectors, _srvDepth };
    InContext->CSSetShaderResources(0, 3, srvs);
    InContext->CSSetUnorderedAccessViews(0, 1, &_uavOutput, nullptr);

    UINT dispatchWidth = (constants.OutputWidth + InNumThreadsX - 1) / InNumThreadsX;
    UINT dispatchHeight = (constants.OutputHeight + InNumThreadsY - 1) / InNumThreadsY;

    InContext->Dispatch(dispatchWidth, dispatchHeight, 1);

    ID3D11UnorderedAccessView* nullUAV = nullptr;
    InContext->CSSetUnorderedAccessViews(0, 1, &nullUAV, nullptr);
    ID3D11ShaderResourceView* nullSRV[3] = { nullptr, nullptr, nullptr };
    InContext->CSSetShaderResources(0, 3, nullSRV);

    return true;
}

bool RCAS_Dx11::DispatchBaba(ID3D11Device* InDevice, ID3D11DeviceContext* InContext, ID3D11Texture2D* InResource,
                             ID3D11Texture2D* InMotionVectors, RcasConstants InConstants, ID3D11Texture2D* OutResource)
{
    (void) InDevice;

    if (_computeShaderBaba == nullptr || !InitializeViews(InResource, InMotionVectors, OutResource))
        return false;

    InternalConstantsBaba constants {};

    D3D11_TEXTURE2D_DESC outDesc {};
    OutResource->GetDesc(&outDesc);
    D3D11_TEXTURE2D_DESC mvsDesc {};
    InMotionVectors->GetDesc(&mvsDesc);

    constants.OutputWidth = (uint32_t) outDesc.Width;
    constants.OutputHeight = outDesc.Height;
    constants.MotionWidth = (uint32_t) mvsDesc.Width;
    constants.MotionHeight = mvsDesc.Height;

    FillMotionConstants(constants, InConstants);

    D3D11_MAPPED_SUBRESOURCE mappedResource;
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

    InContext->CSSetShader(_computeShaderBaba, nullptr, 0);
    InContext->CSSetConstantBuffers(0, 1, &_constantBuffer);

    ID3D11ShaderResourceView* srvs[2] = { _srvInput, _srvMotionVectors };
    InContext->CSSetShaderResources(0, 2, srvs);
    InContext->CSSetUnorderedAccessViews(0, 1, &_uavOutput, nullptr);

    // 16x16 groups: the shader shares the neighbourhood's luma inside a group
    InContext->Dispatch((constants.OutputWidth + 15) / 16, (constants.OutputHeight + 15) / 16, 1);

    ID3D11UnorderedAccessView* nullUAV = nullptr;
    InContext->CSSetUnorderedAccessViews(0, 1, &nullUAV, nullptr);
    ID3D11ShaderResourceView* nullSRV[2] = { nullptr, nullptr };
    InContext->CSSetShaderResources(0, 2, nullSRV);

    return true;
}

ID3D11ComputeShader* RCAS_Dx11::EnsureOptiShader(ID3D11Device* InDevice, int InModel)
{
    int model = std::clamp(InModel, 0, kOptiDx11ModelCount - 1);
    if (_computeShaderOpti[model] != nullptr)
        return _computeShaderOpti[model];
    if (_optiShaderAttempted[model] || InDevice == nullptr)
        return nullptr;

    _optiShaderAttempted[model] = true;

    const unsigned char* bytecode = optisharpen_natural_dx11_cso;
    size_t bytecodeSize = sizeof(optisharpen_natural_dx11_cso);
    if (model == 1)
    {
        bytecode = optisharpen_crisp_dx11_cso;
        bytecodeSize = sizeof(optisharpen_crisp_dx11_cso);
    }
    else if (model == 2)
    {
        bytecode = optisharpen_v4s3_dx11_cso;
        bytecodeSize = sizeof(optisharpen_v4s3_dx11_cso);
    }

    HRESULT result =
        CreateComputeShader(InDevice, _computeShaderOpti[model], reinterpret_cast<const void*>(bytecode), bytecodeSize, nullptr);
    if (FAILED(result))
    {
        LOG_ERROR("[{0}] CreateComputeShader error for OptiSharpen ({1}): {2:X}", _name, OptiVariantName(model),
                  result);
        _computeShaderOpti[model] = nullptr;
    }

    return _computeShaderOpti[model];
}

bool RCAS_Dx11::DispatchOpti(ID3D11ComputeShader* InShader, ID3D11Device* InDevice, ID3D11DeviceContext* InContext,
                             ID3D11Texture2D* InResource, ID3D11Texture2D* InMotionVectors, RcasConstants InConstants,
                             ID3D11Texture2D* OutResource)
{
    (void) InDevice;

    if (InShader == nullptr || !InitializeViews(InResource, InMotionVectors, OutResource))
        return false;

    InternalConstantsBaba constants {};

    D3D11_TEXTURE2D_DESC outDesc {};
    OutResource->GetDesc(&outDesc);
    D3D11_TEXTURE2D_DESC mvsDesc {};
    InMotionVectors->GetDesc(&mvsDesc);

    constants.OutputWidth = (uint32_t) outDesc.Width;
    constants.OutputHeight = outDesc.Height;
    constants.MotionWidth = (uint32_t) mvsDesc.Width;
    constants.MotionHeight = mvsDesc.Height;

    FillMotionConstantsOpti(constants, InConstants);

    D3D11_MAPPED_SUBRESOURCE mappedResource;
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

    InContext->CSSetShader(InShader, nullptr, 0);
    InContext->CSSetConstantBuffers(0, 1, &_constantBuffer);

    ID3D11ShaderResourceView* srvs[2] = { _srvInput, _srvMotionVectors };
    InContext->CSSetShaderResources(0, 2, srvs);
    InContext->CSSetUnorderedAccessViews(0, 1, &_uavOutput, nullptr);

    InContext->Dispatch((constants.OutputWidth + 15) / 16, (constants.OutputHeight + 15) / 16, 1);

    ID3D11UnorderedAccessView* nullUAV = nullptr;
    InContext->CSSetUnorderedAccessViews(0, 1, &nullUAV, nullptr);
    ID3D11ShaderResourceView* nullSRV[2] = { nullptr, nullptr };
    InContext->CSSetShaderResources(0, 2, nullSRV);

    return true;
}

bool RCAS_Dx11::Dispatch(ID3D11Device* InDevice, ID3D11DeviceContext* InContext, ID3D11Texture2D* InResource,
                         ID3D11Texture2D* InMotionVectors, RcasConstants InConstants, ID3D11Texture2D* OutResource,
                         ID3D11Texture2D* InDepth)
{
    if (!_init || InDevice == nullptr || InContext == nullptr || InResource == nullptr || OutResource == nullptr ||
        InMotionVectors == nullptr)
    {
        return false;
    }

    LOG_DEBUG("[{0}] Start!", _name);

    ScopedGpuTime_Dx11 scopedGpuTime(GpuTime.get(), InContext);

    _device = InDevice;

    auto sharpnessShader = Config::Instance()->SharpnessShader.value_or_default();

    // Depth aware shaders fall back to plain RCAS without depth
    if (InDepth == nullptr &&
        (sharpnessShader == SharpenShader::LocalContrastDepthAware || sharpnessShader == SharpenShader::DepthAware))
        sharpnessShader = SharpenShader::RCAS;

    // Neural (BaBa) uses RCAS when its shader could not be made
    if (sharpnessShader == SharpenShader::BabaNeural && _computeShaderBaba == nullptr)
    {
        if (!_babaFallbackLogged)
        {
            LOG_WARN("[{0}] Neural (BaBa) sharpening is not available, using RCAS", _name);
            _babaFallbackLogged = true;
        }

        sharpnessShader = SharpenShader::RCAS;
    }

    if (ShouldSkipNoOpSharpen(sharpnessShader, InConstants, InResource == OutResource))
        return true;

    ID3D11ComputeShader* optiShader = nullptr;
    if (sharpnessShader == SharpenShader::OptiSharpen)
    {
        int slot = OptiDx11SlotForVariant(Config::Instance()->OptiSharpenModel.value_or_default());
        optiShader = EnsureOptiShader(InDevice, slot);
        if (optiShader == nullptr)
        {
            if (!_optiFallbackLogged)
            {
                LOG_WARN("[{0}] OptiSharpen is not available, using RCAS", _name);
                _optiFallbackLogged = true;
            }
            sharpnessShader = SharpenShader::RCAS;
        }
    }

    SetTimedShader(sharpnessShader);

    if (sharpnessShader == SharpenShader::OptiSharpen)
    {
        return DispatchOpti(optiShader, InDevice, InContext, InResource, InMotionVectors, InConstants, OutResource);
    }
    else if (sharpnessShader == SharpenShader::BabaNeural)
    {
        return DispatchBaba(InDevice, InContext, InResource, InMotionVectors, InConstants, OutResource);
    }
    else if (sharpnessShader == SharpenShader::LocalContrastDepthAware)
    {
        return DispatchDASDepthAdaptive(InDevice, InContext, InResource, InMotionVectors, InDepth, InConstants,
                                        OutResource);
    }
    else if (sharpnessShader == SharpenShader::DepthAware)
    {
        return DispatchDepthAdaptive(InDevice, InContext, InResource, InMotionVectors, InDepth, InConstants,
                                     OutResource);
    }
    else if (sharpnessShader == SharpenShader::RCAS)
    {
        return DispatchRCAS(InDevice, InContext, InResource, InMotionVectors, InConstants, OutResource);
    }
    else
    {
        return false;
    }
}

RCAS_Dx11::RCAS_Dx11(std::string InName, ID3D11Device* InDevice) : Shader_Dx11(InName, InDevice)
{
    if (InDevice == nullptr)
    {
        LOG_ERROR("InDevice is nullptr!");
        return;
    }

    LOG_DEBUG("{0} start!", _name);

    HRESULT result = CreateComputeShader(InDevice, _computeShader, reinterpret_cast<const void*>(rcas_cso),
                                         sizeof(rcas_cso), rcasCode.c_str());
    if (FAILED(result))
    {
        LOG_ERROR("[{0}] CreateComputeShader error for rcas shader: {1:X}", _name, result);
        return;
    }

    result = CreateComputeShader(InDevice, _computeShaderDA, reinterpret_cast<const void*>(da_rcas_sharpen_cso),
                                 sizeof(da_rcas_sharpen_cso), daRcasSharpenCode.c_str());
    if (FAILED(result))
    {
        LOG_ERROR("[{0}] CreateComputeShader error for depth aware shader: {1:X}", _name, result);
        return;
    }

    result = CreateComputeShader(InDevice, _computeShaderDASDA, reinterpret_cast<const void*>(da_das_sharpen_cso),
                                 sizeof(da_das_sharpen_cso), dasDASharpenCode.c_str());
    if (FAILED(result))
    {
        LOG_ERROR("[{0}] CreateComputeShader error for DAS depth aware shader: {1:X}", _name, result);
        return;
    }

    // Not fatal: Neural (BaBa) falls back to RCAS without it
    result = CreateComputeShader(InDevice, _computeShaderBaba, reinterpret_cast<const void*>(baba_neural_sharpen_cso),
                                 sizeof(baba_neural_sharpen_cso), nullptr);
    if (FAILED(result))
    {
        LOG_ERROR("[{0}] CreateComputeShader error for Neural (BaBa) shader: {1:X}, RCAS will be used instead", _name,
                  result);
        _computeShaderBaba = nullptr;
    }

    // CBV
    D3D11_BUFFER_DESC cbDesc = {};
    cbDesc.Usage = D3D11_USAGE_DYNAMIC;
    cbDesc.ByteWidth = sizeof(InternalConstantsDA);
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

RCAS_Dx11::~RCAS_Dx11()
{
    if (!_init || State::Instance().isShuttingDown)
        return;

    SAFE_RELEASE(_computeShaderDA);
    SAFE_RELEASE(_computeShaderDASDA);
    SAFE_RELEASE(_computeShaderBaba);
    for (int i = 0; i < kOptiDx11ModelCount; i++)
        SAFE_RELEASE(_computeShaderOpti[i]);
    SAFE_RELEASE(_srvMotionVectors);
    SAFE_RELEASE(_srvDepth);

    // _currentMotionVectors/_currentDepth are only cache keys, InitializeSRV holds no reference on them
}
