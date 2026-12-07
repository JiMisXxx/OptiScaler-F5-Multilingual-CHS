#include "pch.h"
#include "RCAS_Vk.h"
#include <sharpen-bytecode/RCAS_Shader_Vk.h>
#include <sharpen-bytecode/da_das_sharpen_Shader_Vk.h>
#include <sharpen-bytecode/da_rcas_sharpen_Shader_Vk.h>
#include <sharpen-bytecode/baba_neural_sharpen_Shader_Vk.h>
#include <sharpen-bytecode/optisharpen_natural_Shader_Vk.h>
#include <sharpen-bytecode/optisharpen_crisp_Shader_Vk.h>
#include <sharpen-bytecode/optisharpen_natural_fp16_Shader_Vk.h>
#include <sharpen-bytecode/optisharpen_crisp_fp16_Shader_Vk.h>
#include <sharpen-bytecode/optisharpen_v4s3_Shader_Vk.h>
#include <sharpen-bytecode/optisharpen_v4s3_fp16_Shader_Vk.h>
#include <Config.h>
#include <misc/DeferredRelease.h>

RCAS_Vk::RCAS_Vk(std::string InName, VkDevice InDevice, VkPhysicalDevice InPhysicalDevice)
    : Shader_Vk(InName, InDevice, InPhysicalDevice)
{
    if (InDevice == VK_NULL_HANDLE)
    {
        LOG_ERROR("InDevice is nullptr!");
        return;
    }

    LOG_FUNC();

    // 1. Setup Standard RCAS (Using Base Resources)
    CreateSampler(VK_FILTER_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
    CreateConstantBuffer(sizeof(InternalConstants));

    std::vector<VkDescriptorSetLayoutBinding> bindings = { CreateBinding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER),
                                                           CreateBinding(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
                                                           CreateBinding(2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
                                                           CreateBinding(3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) };
    CreateLayouts(bindings);

    std::vector<VkDescriptorPoolSize> poolSizes = { { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, _maxFramesInFlight },
                                                    { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                                      2 * _maxFramesInFlight },
                                                    { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, _maxFramesInFlight } };
    CreateDescriptorPool(poolSizes, _maxFramesInFlight);
    CreateDescriptorSets(_descriptorSetLayout, _descriptorPool, _descriptorSets);

    // 2. Setup DA & DASDA Shared Resources
    std::vector<VkDescriptorSetLayoutBinding> bindingsDA = {
        CreateBinding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER),
        CreateBinding(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
        CreateBinding(2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
        CreateBinding(3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER), CreateBinding(4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)
    };

    VkDescriptorSetLayoutCreateInfo layoutInfoDA {};
    layoutInfoDA.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layoutInfoDA.bindingCount = static_cast<uint32_t>(bindingsDA.size());
    layoutInfoDA.pBindings = bindingsDA.data();
    vkCreateDescriptorSetLayout(_device, &layoutInfoDA, nullptr, &_descriptorSetLayoutDA);

    VkPipelineLayoutCreateInfo pipelineLayoutInfoDA {};
    pipelineLayoutInfoDA.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipelineLayoutInfoDA.setLayoutCount = 1;
    pipelineLayoutInfoDA.pSetLayouts = &_descriptorSetLayoutDA;
    vkCreatePipelineLayout(_device, &pipelineLayoutInfoDA, nullptr, &_pipelineLayoutDA);

    std::vector<VkDescriptorPoolSize> poolSizesDA = { { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, _maxFramesInFlight },
                                                      { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                                        3 * _maxFramesInFlight },
                                                      { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, _maxFramesInFlight } };

    VkDescriptorPoolCreateInfo poolInfoDA {};
    poolInfoDA.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfoDA.poolSizeCount = static_cast<uint32_t>(poolSizesDA.size());
    poolInfoDA.pPoolSizes = poolSizesDA.data();
    poolInfoDA.maxSets = _maxFramesInFlight;
    vkCreateDescriptorPool(_device, &poolInfoDA, nullptr, &_descriptorPoolDA);

    // Reuse base class definition to safely allocate descriptor sets
    Shader_Vk::CreateDescriptorSets(_descriptorSetLayoutDA, _descriptorPoolDA, _descriptorSetsDA);

    _constantStrideDA = UniformStride(_physicalDevice, sizeof(InternalConstantsDA));
    const auto bufferSizeDA = _constantStrideDA * _maxFramesInFlight;

    if (Shader_Vk::CreateBufferResource(_device, _physicalDevice, &_constantBufferDA, &_constantBufferMemoryDA,
                                        bufferSizeDA, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
    {
        vkMapMemory(_device, _constantBufferMemoryDA, 0, bufferSizeDA, 0, &_mappedConstantBufferDA);
    }

    // 3. Compile Pipelines
    std::vector<char> shaderCode(rcas_spv, rcas_spv + sizeof(rcas_spv));
    if (!CreateComputePipeline(_device, _pipelineLayout, &_pipeline, shaderCode))
    {
        LOG_ERROR("Failed to create pipeline for RCAS");
        _init = false;
        return;
    }

    std::vector<char> shaderCodeDA(da_rcas_sharpen_spv, da_rcas_sharpen_spv + sizeof(da_rcas_sharpen_spv));
    if (!CreateComputePipeline(_device, _pipelineLayoutDA, &_pipelineDA, shaderCodeDA))
    {
        LOG_ERROR("Failed to create pipeline for DA RCAS");
        _init = false;
        return;
    }

    std::vector<char> shaderCodeDASDA(da_das_sharpen_spv, da_das_sharpen_spv + sizeof(da_das_sharpen_spv));
    if (!CreateComputePipeline(_device, _pipelineLayoutDA, &_pipelineDASDA, shaderCodeDASDA))
    {
        LOG_ERROR("Failed to create pipeline for DASDA RCAS");
        _init = false;
        return;
    }

    // Same bindings and constant buffer as RCAS. Not fatal: Neural (BaBa) falls back to RCAS without it
    std::vector<char> shaderCodeBaba(baba_neural_sharpen_spv,
                                     baba_neural_sharpen_spv + sizeof(baba_neural_sharpen_spv));
    if (!CreateComputePipeline(_device, _pipelineLayout, &_pipelineBaba, shaderCodeBaba))
    {
        LOG_ERROR("Failed to create pipeline for Neural (BaBa), RCAS will be used instead");
        _pipelineBaba = VK_NULL_HANDLE;
    }

    _init = true;
}

RCAS_Vk::~RCAS_Vk()
{
    // Command buffers in flight can still reference these, like the base ones
    DeferredRelease::Enqueue(
        [device = _device, pipelineDA = _pipelineDA, pipelineDASDA = _pipelineDASDA,
         descriptorPoolDA = _descriptorPoolDA, descriptorSetLayoutDA = _descriptorSetLayoutDA,
         pipelineLayoutDA = _pipelineLayoutDA, constantBufferDA = _constantBufferDA,
         constantBufferMemoryDA = _constantBufferMemoryDA, pipelineBaba = _pipelineBaba,
         pipelineOpti0 = _pipelineOpti[0], pipelineOpti1 = _pipelineOpti[1],
         pipelineOpti2 = _pipelineOpti[2], pipelineOpti3 = _pipelineOpti[3],
         pipelineOpti4 = _pipelineOpti[4], pipelineOpti5 = _pipelineOpti[5]]()
        {
            if (pipelineDA != VK_NULL_HANDLE)
                vkDestroyPipeline(device, pipelineDA, nullptr);
            if (pipelineDASDA != VK_NULL_HANDLE)
                vkDestroyPipeline(device, pipelineDASDA, nullptr);
            if (pipelineBaba != VK_NULL_HANDLE)
                vkDestroyPipeline(device, pipelineBaba, nullptr);
            if (pipelineOpti0 != VK_NULL_HANDLE)
                vkDestroyPipeline(device, pipelineOpti0, nullptr);
            if (pipelineOpti1 != VK_NULL_HANDLE)
                vkDestroyPipeline(device, pipelineOpti1, nullptr);
            if (pipelineOpti2 != VK_NULL_HANDLE)
                vkDestroyPipeline(device, pipelineOpti2, nullptr);
            if (pipelineOpti3 != VK_NULL_HANDLE)
                vkDestroyPipeline(device, pipelineOpti3, nullptr);
            if (pipelineOpti4 != VK_NULL_HANDLE)
                vkDestroyPipeline(device, pipelineOpti4, nullptr);
            if (pipelineOpti5 != VK_NULL_HANDLE)
                vkDestroyPipeline(device, pipelineOpti5, nullptr);
            if (descriptorPoolDA != VK_NULL_HANDLE)
                vkDestroyDescriptorPool(device, descriptorPoolDA, nullptr);
            if (descriptorSetLayoutDA != VK_NULL_HANDLE)
                vkDestroyDescriptorSetLayout(device, descriptorSetLayoutDA, nullptr);
            if (pipelineLayoutDA != VK_NULL_HANDLE)
                vkDestroyPipelineLayout(device, pipelineLayoutDA, nullptr);
            if (constantBufferDA != VK_NULL_HANDLE)
                vkDestroyBuffer(device, constantBufferDA, nullptr);
            if (constantBufferMemoryDA != VK_NULL_HANDLE)
                vkFreeMemory(device, constantBufferMemoryDA, nullptr);
        },
        (uint64_t) _device);
}

void RCAS_Vk::UpdateDescriptorSet(VkDescriptorBufferInfo bufferInfo, int setIndex, VkImageView inputView,
                                  VkImageView motionView, VkImageView outputView)
{
    if (motionView == VK_NULL_HANDLE)
        motionView = inputView;

    VkDescriptorSet descriptorSet = _descriptorSets[setIndex];
    VkDescriptorImageInfo sourceInfo { _textureSampler, inputView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorImageInfo motionInfo { _textureSampler, motionView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorImageInfo destInfo { VK_NULL_HANDLE, outputView, VK_IMAGE_LAYOUT_GENERAL };

    std::vector<VkWriteDescriptorSet> writes = {
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descriptorSet, 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
          nullptr, &bufferInfo, nullptr },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descriptorSet, 1, 0, 1,
          VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &sourceInfo, nullptr, nullptr },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descriptorSet, 2, 0, 1,
          VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &motionInfo, nullptr, nullptr },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descriptorSet, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
          &destInfo, nullptr, nullptr }
    };

    vkUpdateDescriptorSets(_device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
}

void RCAS_Vk::UpdateDescriptorSetDA(VkDescriptorSet descriptorSet, VkDescriptorBufferInfo bufferInfo,
                                    VkImageView inputView, VkImageView motionView, VkImageView depthView,
                                    VkImageView outputView)
{
    if (motionView == VK_NULL_HANDLE)
        motionView = inputView;

    VkDescriptorImageInfo sourceInfo { _textureSampler, inputView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorImageInfo motionInfo { _textureSampler, motionView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorImageInfo depthInfo { _textureSampler, depthView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorImageInfo destInfo { VK_NULL_HANDLE, outputView, VK_IMAGE_LAYOUT_GENERAL };

    std::vector<VkWriteDescriptorSet> writes = {
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descriptorSet, 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
          nullptr, &bufferInfo, nullptr },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descriptorSet, 1, 0, 1,
          VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &sourceInfo, nullptr, nullptr },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descriptorSet, 2, 0, 1,
          VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &motionInfo, nullptr, nullptr },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descriptorSet, 3, 0, 1,
          VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &depthInfo, nullptr, nullptr },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descriptorSet, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
          &destInfo, nullptr, nullptr }
    };
    vkUpdateDescriptorSets(_device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
}

bool RCAS_Vk::DispatchRCAS(VkCommandBuffer InCmdList, RcasConstants InConstants, const VkImageInfo& InResourceInfo,
                           const VkImageInfo& InMotionVectorsInfo, const VkImageInfo& OutResourceInfo)
{
    InternalConstants constants {};
    constants.OutputWidth = OutResourceInfo.Width;
    constants.OutputHeight = OutResourceInfo.Height;
    constants.MotionWidth = InMotionVectorsInfo.Width;
    constants.MotionHeight = InMotionVectorsInfo.Height;
    FillMotionConstants(constants, InConstants);

    _currentSetIndex = (_currentSetIndex + 1) % _maxFramesInFlight;
    UpdateDescriptorSet(WriteConstants(&constants, sizeof(InternalConstants)), _currentSetIndex,
                        InResourceInfo.ImageView, InMotionVectorsInfo.ImageView, OutResourceInfo.ImageView);

    vkCmdBindPipeline(InCmdList, VK_PIPELINE_BIND_POINT_COMPUTE, _pipeline);
    vkCmdBindDescriptorSets(InCmdList, VK_PIPELINE_BIND_POINT_COMPUTE, _pipelineLayout, 0, 1,
                            &_descriptorSets[_currentSetIndex], 0, nullptr);

    uint32_t groupX = (constants.OutputWidth + 15) / 16;
    uint32_t groupY = (constants.OutputHeight + 15) / 16;
    vkCmdDispatch(InCmdList, groupX, groupY, 1);
    return true;
}

bool RCAS_Vk::DispatchBaba(VkCommandBuffer InCmdList, RcasConstants InConstants, const VkImageInfo& InResourceInfo,
                           const VkImageInfo& InMotionVectorsInfo, const VkImageInfo& OutResourceInfo)
{
    if (_pipelineBaba == VK_NULL_HANDLE)
        return false;

    InternalConstantsBaba constants {};
    constants.OutputWidth = OutResourceInfo.Width;
    constants.OutputHeight = OutResourceInfo.Height;
    constants.MotionWidth = InMotionVectorsInfo.Width;
    constants.MotionHeight = InMotionVectorsInfo.Height;
    FillMotionConstants(constants, InConstants);

    // RCAS's constant buffer and descriptor sets (one strided slice per set)
    static_assert(sizeof(InternalConstantsBaba) <= sizeof(InternalConstants));

    _currentSetIndex = (_currentSetIndex + 1) % _maxFramesInFlight;
    UpdateDescriptorSet(WriteConstants(&constants, sizeof(InternalConstantsBaba)), _currentSetIndex,
                        InResourceInfo.ImageView, InMotionVectorsInfo.ImageView, OutResourceInfo.ImageView);

    vkCmdBindPipeline(InCmdList, VK_PIPELINE_BIND_POINT_COMPUTE, _pipelineBaba);
    vkCmdBindDescriptorSets(InCmdList, VK_PIPELINE_BIND_POINT_COMPUTE, _pipelineLayout, 0, 1,
                            &_descriptorSets[_currentSetIndex], 0, nullptr);

    // 16x16 groups: the shader shares the neighbourhood's luma inside a group
    vkCmdDispatch(InCmdList, (constants.OutputWidth + 15) / 16, (constants.OutputHeight + 15) / 16, 1);
    return true;
}

VkPipeline RCAS_Vk::EnsureOptiPipeline(int InVariant)
{
    int variant = std::clamp(InVariant, 0, kOptiVariantCount - 1);
    if (_pipelineOpti[variant] != VK_NULL_HANDLE)
        return _pipelineOpti[variant];
    if (_optiPipelineAttempted[variant] || _device == VK_NULL_HANDLE)
        return VK_NULL_HANDLE;

    _optiPipelineAttempted[variant] = true;

    const unsigned char* spvData = optisharpen_natural_spv;
    size_t spvSize = sizeof(optisharpen_natural_spv);
    switch (variant)
    {
    case 0:
        spvData = optisharpen_natural_spv;
        spvSize = sizeof(optisharpen_natural_spv);
        break;
    case 1:
        spvData = optisharpen_crisp_spv;
        spvSize = sizeof(optisharpen_crisp_spv);
        break;
    case 2:
        spvData = optisharpen_natural_fp16_spv;
        spvSize = sizeof(optisharpen_natural_fp16_spv);
        break;
    case 3:
        spvData = optisharpen_crisp_fp16_spv;
        spvSize = sizeof(optisharpen_crisp_fp16_spv);
        break;
    case 4:
        spvData = optisharpen_v4s3_spv;
        spvSize = sizeof(optisharpen_v4s3_spv);
        break;
    case 5:
        spvData = optisharpen_v4s3_fp16_spv;
        spvSize = sizeof(optisharpen_v4s3_fp16_spv);
        break;
    default:
        break;
    }

    LOG_INFO("[{0}] Creating OptiSharpen ({1}) pipeline", _name, OptiVariantName(variant));
    std::vector<char> shaderCode(spvData, spvData + spvSize);
    if (!CreateComputePipeline(_device, _pipelineLayout, &_pipelineOpti[variant], shaderCode))
    {
        LOG_ERROR("[{0}] Failed to create pipeline for OptiSharpen ({1}), RCAS will be used instead", _name,
                  OptiVariantName(variant));
        _pipelineOpti[variant] = VK_NULL_HANDLE;
    }

    return _pipelineOpti[variant];
}

bool RCAS_Vk::DispatchOpti(VkPipeline InPipeline, VkCommandBuffer InCmdList, RcasConstants InConstants,
                           const VkImageInfo& InResourceInfo, const VkImageInfo& InMotionVectorsInfo,
                           const VkImageInfo& OutResourceInfo)
{
    if (InPipeline == VK_NULL_HANDLE)
        return false;

    InternalConstantsBaba constants {};
    constants.OutputWidth = OutResourceInfo.Width;
    constants.OutputHeight = OutResourceInfo.Height;
    constants.MotionWidth = InMotionVectorsInfo.Width;
    constants.MotionHeight = InMotionVectorsInfo.Height;
    FillMotionConstantsOpti(constants, InConstants);

    static_assert(sizeof(InternalConstantsBaba) <= sizeof(InternalConstants));

    _currentSetIndex = (_currentSetIndex + 1) % _maxFramesInFlight;
    UpdateDescriptorSet(WriteConstants(&constants, sizeof(InternalConstantsBaba)), _currentSetIndex,
                        InResourceInfo.ImageView, InMotionVectorsInfo.ImageView, OutResourceInfo.ImageView);

    vkCmdBindPipeline(InCmdList, VK_PIPELINE_BIND_POINT_COMPUTE, InPipeline);
    vkCmdBindDescriptorSets(InCmdList, VK_PIPELINE_BIND_POINT_COMPUTE, _pipelineLayout, 0, 1,
                            &_descriptorSets[_currentSetIndex], 0, nullptr);

    vkCmdDispatch(InCmdList, (constants.OutputWidth + 15) / 16, (constants.OutputHeight + 15) / 16, 1);
    return true;
}

bool RCAS_Vk::DispatchDepthAdaptive(VkCommandBuffer InCmdList, RcasConstants InConstants,
                                    const VkImageInfo& InResourceInfo, const VkImageInfo& InMotionVectorsInfo,
                                    const VkImageInfo& OutResourceInfo, VkImageInfo* InDepthInfo, bool isDAS)
{
    VkPipeline targetPipeline = isDAS ? _pipelineDASDA : _pipelineDA;
    if (InDepthInfo == VK_NULL_HANDLE || targetPipeline == VK_NULL_HANDLE)
        return false;

    InternalConstantsDA constants {};
    constants.OutputWidth = OutResourceInfo.Width;
    constants.OutputHeight = OutResourceInfo.Height;
    constants.MotionWidth = InMotionVectorsInfo.Width;
    constants.MotionHeight = InMotionVectorsInfo.Height;
    constants.DepthWidth = InDepthInfo->Width;
    constants.DepthHeight = InDepthInfo->Height;
    FillMotionConstants(constants, InConstants);

    _currentSetIndex = (_currentSetIndex + 1) % _maxFramesInFlight;

    const VkDescriptorBufferInfo bufferInfo { _constantBufferDA, _constantStrideDA * _currentSetIndex,
                                              sizeof(InternalConstantsDA) };

    if (_mappedConstantBufferDA)
        memcpy((uint8_t*) _mappedConstantBufferDA + bufferInfo.offset, &constants, sizeof(InternalConstantsDA));

    UpdateDescriptorSetDA(_descriptorSetsDA[_currentSetIndex], bufferInfo, InResourceInfo.ImageView,
                          InMotionVectorsInfo.ImageView, InDepthInfo->ImageView, OutResourceInfo.ImageView);

    vkCmdBindPipeline(InCmdList, VK_PIPELINE_BIND_POINT_COMPUTE, targetPipeline);
    vkCmdBindDescriptorSets(InCmdList, VK_PIPELINE_BIND_POINT_COMPUTE, _pipelineLayoutDA, 0, 1,
                            &_descriptorSetsDA[_currentSetIndex], 0, nullptr);

    uint32_t groupX = (constants.OutputWidth + 15) / 16;
    uint32_t groupY = (constants.OutputHeight + 15) / 16;
    vkCmdDispatch(InCmdList, groupX, groupY, 1);
    return true;
}

bool RCAS_Vk::Dispatch(VkDevice InDevice, VkCommandBuffer InCmdList, RcasConstants InConstants,
                       const VkImageInfo& InResourceInfo, const VkImageInfo& InMotionVectorsInfo,
                       const VkImageInfo& OutResourceInfo, VkImageInfo* InDepthInfo)
{
    if (!_init || InDevice == VK_NULL_HANDLE || InCmdList == VK_NULL_HANDLE ||
        State::Instance().currentFeature == nullptr)
        return false;

    auto sharpnessShader = Config::Instance()->SharpnessShader.value_or_default();

    // Depth aware shaders fall back to plain RCAS without depth
    if (InDepthInfo == nullptr &&
        (sharpnessShader == SharpenShader::LocalContrastDepthAware || sharpnessShader == SharpenShader::DepthAware))
        sharpnessShader = SharpenShader::RCAS;

    // Neural (BaBa) uses RCAS when its pipeline could not be made
    if (sharpnessShader == SharpenShader::BabaNeural && _pipelineBaba == VK_NULL_HANDLE)
    {
        if (!_babaFallbackLogged)
        {
            LOG_WARN("[{0}] Neural (BaBa) sharpening is not available, using RCAS", _name);
            _babaFallbackLogged = true;
        }

        sharpnessShader = SharpenShader::RCAS;
    }

    if (ShouldSkipNoOpSharpen(sharpnessShader, InConstants, InResourceInfo.ImageView != VK_NULL_HANDLE &&
                                                InResourceInfo.ImageView == OutResourceInfo.ImageView))
        return true;

    VkPipeline optiPipeline = VK_NULL_HANDLE;
    if (sharpnessShader == SharpenShader::OptiSharpen)
    {
        int variant = std::clamp(Config::Instance()->OptiSharpenModel.value_or_default(), 0, kOptiVariantCount - 1);
        optiPipeline = EnsureOptiPipeline(variant);
        if (optiPipeline == VK_NULL_HANDLE)
        {
            int fb = OptiFp32FallbackVariant(variant);
            if (fb >= 0)
                optiPipeline = EnsureOptiPipeline(fb);
        }
        if (optiPipeline == VK_NULL_HANDLE)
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
        return DispatchOpti(optiPipeline, InCmdList, InConstants, InResourceInfo, InMotionVectorsInfo, OutResourceInfo);
    }
    else if (sharpnessShader == SharpenShader::BabaNeural)
    {
        return DispatchBaba(InCmdList, InConstants, InResourceInfo, InMotionVectorsInfo, OutResourceInfo);
    }
    else if (sharpnessShader == SharpenShader::LocalContrastDepthAware)
    {
        return DispatchDepthAdaptive(InCmdList, InConstants, InResourceInfo, InMotionVectorsInfo, OutResourceInfo,
                                     InDepthInfo, true);
    }
    else if (sharpnessShader == SharpenShader::DepthAware)
    {
        return DispatchDepthAdaptive(InCmdList, InConstants, InResourceInfo, InMotionVectorsInfo, OutResourceInfo,
                                     InDepthInfo, false);
    }
    else if (sharpnessShader == SharpenShader::RCAS)
    {
        return DispatchRCAS(InCmdList, InConstants, InResourceInfo, InMotionVectorsInfo, OutResourceInfo);
    }

    return false;
}
