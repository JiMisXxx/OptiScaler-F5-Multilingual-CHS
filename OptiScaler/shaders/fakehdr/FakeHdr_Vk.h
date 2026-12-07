#pragma once

#include "FakeHdr_Common.h"

#include <shaders/Shader_Vk.h>

class FakeHdr_Vk : public Shader_Vk
{
    uint32_t InNumThreadsX = 16;
    uint32_t InNumThreadsY = 16;

    bool _anyFormat = false;

  public:
    FakeHdr_Vk(std::string InName, VkDevice InDevice, VkPhysicalDevice InPhysicalDevice);
    ~FakeHdr_Vk() = default;

    // Storage writes need the game to enable shaderStorageImageWriteWithoutFormat, except for
    // 16-bit float targets, which the rgba16f variant of the shader can write.
    bool OutputSupported(VkFormat format) const { return _anyFormat || format == VK_FORMAT_R16G16B16A16_SFLOAT; }

    bool Dispatch(VkCommandBuffer InCmdList, const VkImageInfo& InResourceInfo, const VkImageInfo& OutResourceInfo,
                  FakeHdrSettings settings, const FakeHdrRegion& region = {});

    bool CreateImageResource(VkDevice device, VkPhysicalDevice physicalDevice, uint32_t width, uint32_t height,
                             VkFormat format, VkImageUsageFlags usage)
    {
        return Shader_Vk::CreateImageResource(width, height, format, usage);
    }

    void SetImageLayout(VkCommandBuffer cmdBuffer, VkImage image, VkImageLayout oldLayout, VkImageLayout newLayout,
                        VkImageSubresourceRange subresourceRange)
    {
        Shader_Vk::SetImageLayout(cmdBuffer, image, oldLayout, newLayout, subresourceRange);
    }
};
