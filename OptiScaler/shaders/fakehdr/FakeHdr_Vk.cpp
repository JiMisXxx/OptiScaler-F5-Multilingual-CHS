#include "pch.h"
#include "FakeHdr_Vk.h"

#include <dlssnr/DlssNr_VkExtensions.h>

#include "precompile/FakeHdr_Shader_Vk.h"
#include "precompile/FakeHdr_anyformat_Shader_Vk.h"

FakeHdr_Vk::FakeHdr_Vk(std::string InName, VkDevice InDevice, VkPhysicalDevice InPhysicalDevice)
    : Shader_Vk(InName, InDevice, InPhysicalDevice)
{
    if (InDevice == VK_NULL_HANDLE)
    {
        LOG_ERROR("InDevice is nullptr!");
        return;
    }

    LOG_DEBUG("{0} start!", _name);

    _anyFormat = DlssNr::VkExt::WritesWithoutFormat(InDevice);

    CreateSampler(VK_FILTER_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
    CreateConstantBuffer(sizeof(FakeHdrConstants));

    std::vector<VkDescriptorSetLayoutBinding> bindings = { CreateBinding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER),
                                                           CreateBinding(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
                                                           CreateBinding(2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) };
    CreateLayouts(bindings);

    std::vector<VkDescriptorPoolSize> poolSizes = { { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, _maxFramesInFlight },
                                                    { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, _maxFramesInFlight },
                                                    { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, _maxFramesInFlight } };
    CreateDescriptorPool(poolSizes, _maxFramesInFlight);
    CreateDescriptorSets(_descriptorSetLayout, _descriptorPool, _descriptorSets);

    const std::vector<char> shaderCode =
        _anyFormat ? std::vector<char>(fakehdr_anyformat_spv, fakehdr_anyformat_spv + sizeof(fakehdr_anyformat_spv))
                   : std::vector<char>(fakehdr_spv, fakehdr_spv + sizeof(fakehdr_spv));

    if (!CreateComputePipeline(_device, _pipelineLayout, &_pipeline, shaderCode))
    {
        LOG_ERROR("[{0}] Failed to create pipeline!", _name);
        _init = false;
        return;
    }

    _init = true;
}

bool FakeHdr_Vk::Dispatch(VkCommandBuffer InCmdList, const VkImageInfo& InResourceInfo,
                          const VkImageInfo& OutResourceInfo, FakeHdrSettings settings, const FakeHdrRegion& region)
{
    if (!_init || InCmdList == VK_NULL_HANDLE)
        return false;

    LOG_DEBUG("[{0}] Start!", _name);

    _currentSetIndex = (_currentSetIndex + 1) % _maxFramesInFlight;

    FakeHdrConstants constants {};
    // The dispatch covers the look's rectangle: the source image's (the intermediate holds the view
    // at its origin), or the view the caller named
    constants.OutputWidth = region.Width != 0 ? region.Width : InResourceInfo.Width;
    constants.OutputHeight = region.Height != 0 ? region.Height : InResourceInfo.Height;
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

    const auto bufferInfo = WriteConstants(&constants, sizeof(FakeHdrConstants));

    VkDescriptorImageInfo sourceInfo { _textureSampler, InResourceInfo.ImageView,
                                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkDescriptorImageInfo destInfo { VK_NULL_HANDLE, OutResourceInfo.ImageView, VK_IMAGE_LAYOUT_GENERAL };

    VkDescriptorSet descriptorSet = _descriptorSets[_currentSetIndex];

    std::vector<VkWriteDescriptorSet> descriptorWrites = {
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descriptorSet, 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
          nullptr, &bufferInfo, nullptr },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descriptorSet, 1, 0, 1,
          VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &sourceInfo, nullptr, nullptr },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descriptorSet, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
          &destInfo, nullptr, nullptr }
    };

    vkUpdateDescriptorSets(_device, static_cast<uint32_t>(descriptorWrites.size()), descriptorWrites.data(), 0,
                           nullptr);

    vkCmdBindPipeline(InCmdList, VK_PIPELINE_BIND_POINT_COMPUTE, _pipeline);
    vkCmdBindDescriptorSets(InCmdList, VK_PIPELINE_BIND_POINT_COMPUTE, _pipelineLayout, 0, 1,
                            &_descriptorSets[_currentSetIndex], 0, nullptr);

    uint32_t dispatchWidth = (constants.OutputWidth + InNumThreadsX - 1) / InNumThreadsX;
    uint32_t dispatchHeight = (constants.OutputHeight + InNumThreadsY - 1) / InNumThreadsY;
    vkCmdDispatch(InCmdList, dispatchWidth, dispatchHeight, 1);

    return true;
}
