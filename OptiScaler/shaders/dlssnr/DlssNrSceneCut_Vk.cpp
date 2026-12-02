#include "pch.h"

#include "DlssNrSceneCut_Vk.h"

#include <motion/precompile_vk/SceneCut_Shader_Vk.h>

#include <algorithm>
#include <cstring>

namespace
{
constexpr VkFormat kStateFormat = VK_FORMAT_R32_UINT;
constexpr VkFormat kLumaFormat = VK_FORMAT_R32_SFLOAT;
constexpr VkFormat kDistrustFormat = VK_FORMAT_R32_SFLOAT; // the shader's Distrust is R32f in SPIR-V
} // namespace

DlssNrSceneCut_Vk::DlssNrSceneCut_Vk(std::string InName, VkDevice InDevice, VkPhysicalDevice InPhysicalDevice)
    : Shader_Vk(InName, InDevice, InPhysicalDevice)
{
    _init = false;

    if (InDevice == VK_NULL_HANDLE || InPhysicalDevice == VK_NULL_HANDLE)
        return;

    VkPhysicalDeviceProperties props {};
    vkGetPhysicalDeviceProperties(_physicalDevice, &props);
    const VkDeviceSize alignment = (std::max) (props.limits.minUniformBufferOffsetAlignment, (VkDeviceSize) 1);
    _slotStride = ((sizeof(Constants) + alignment - 1) / alignment) * alignment;

    if (!CreateBufferResource(_device, _physicalDevice, &_constantBuffer, &_constantBufferMemory, _slotStride * kSlots,
                              VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) ||
        vkMapMemory(_device, _constantBufferMemory, 0, _slotStride * kSlots, 0, &_mappedConstantBuffer) != VK_SUCCESS)
    {
        LOG_ERROR("DLSS-NR Vulkan scene cuts: could not allocate the constant ring");
        return;
    }

    // The readback ring: two words a slot, read on the CPU kReadbackLag detects after the copy
    const VkDeviceSize readbackSize = sizeof(uint32_t) * 2 * kReadbackSlots;

    if (!CreateBufferResource(_device, _physicalDevice, &_readback, &_readbackMemory, readbackSize,
                              VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) ||
        vkMapMemory(_device, _readbackMemory, 0, readbackSize, 0, (void**) &_mapped) != VK_SUCCESS)
    {
        LOG_ERROR("DLSS-NR Vulkan scene cuts: could not allocate the readback ring");
        return;
    }

    for (uint32_t i = 0; i < kReadbackSlots * 2; ++i)
        _mapped[i] = kSentinel;

    // The bindings of tools/compile_scenecut_vk.ps1: b0 = 0, t0 = 1, u0..u2 = 2..4. The same layout for the three
    // pipelines; each dispatch writes all five.
    std::vector<VkDescriptorSetLayoutBinding> bindings = {
        CreateBinding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER), CreateBinding(1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE),
        CreateBinding(2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),  CreateBinding(3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
        CreateBinding(4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
    };
    CreateLayouts(bindings);

    std::vector<VkDescriptorPoolSize> poolSizes = {
        { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, kSlots },
        { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, kSlots },
        { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 3 * kSlots },
    };
    CreateDescriptorPool(poolSizes, kSlots);

    _maxFramesInFlight = kSlots;
    CreateDescriptorSets(_descriptorSetLayout, _descriptorPool, _descriptorSets);

    bool setsOk = _descriptorSets.size() >= kSlots;
    for (const VkDescriptorSet set : _descriptorSets)
        setsOk = setsOk && set != VK_NULL_HANDLE;

    if (!setsOk || _descriptorSetLayout == VK_NULL_HANDLE || _pipelineLayout == VK_NULL_HANDLE ||
        _descriptorPool == VK_NULL_HANDLE)
    {
        LOG_ERROR("DLSS-NR Vulkan scene cuts: its descriptor sets or layouts could not be created");
        return;
    }

    const auto make = [&](const unsigned char* code, size_t size, VkPipeline* pipeline)
    { return CreateComputePipeline(_device, _pipelineLayout, pipeline, std::vector<char>(code, code + size)); };

    if (!make(scenecut_sceneluma_spv, sizeof(scenecut_sceneluma_spv), &_luma) ||
        !make(scenecut_scenehist_spv, sizeof(scenecut_scenehist_spv), &_hist) ||
        !make(scenecut_scenediverge_spv, sizeof(scenecut_scenediverge_spv), &_diverge))
    {
        LOG_ERROR("DLSS-NR Vulkan scene cuts: could not create its compute pipelines");
        return;
    }

    // The base class releases _pipeline with its other objects
    _pipeline = _diverge;

    if (!MakeImage(_state, 256, kStateRows, kStateFormat) || !MakeImage(_flag, 2, 1, kStateFormat) ||
        !MakeImage(_distrust, 1, 1, kDistrustFormat))
    {
        LOG_ERROR("DLSS-NR Vulkan scene cuts: could not create its images");
        return;
    }

    _init = true;
}

DlssNrSceneCut_Vk::~DlssNrSceneCut_Vk()
{
    // The caller drained the device first (dlssnr/DlssNr_SceneCut_Vk.inl Release)
    if (_device == VK_NULL_HANDLE)
        return;

    for (Image* image : { &_state, &_flag, &_distrust, &_lumaImage, &_retiredLuma })
        DestroyImage(*image);

    if (_luma != VK_NULL_HANDLE)
        vkDestroyPipeline(_device, _luma, nullptr);
    if (_hist != VK_NULL_HANDLE)
        vkDestroyPipeline(_device, _hist, nullptr);

    if (_readback != VK_NULL_HANDLE)
        vkDestroyBuffer(_device, _readback, nullptr);
    if (_readbackMemory != VK_NULL_HANDLE)
        vkFreeMemory(_device, _readbackMemory, nullptr);
}

bool DlssNrSceneCut_Vk::MakeImage(Image& image, uint32_t width, uint32_t height, VkFormat format)
{
    VkImageCreateInfo info {};
    info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = format;
    info.extent = { width, height, 1 };
    info.mipLevels = 1;
    info.arrayLayers = 1;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                 VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    if (vkCreateImage(_device, &info, nullptr, &image.image) != VK_SUCCESS)
        return false;

    VkMemoryRequirements req {};
    vkGetImageMemoryRequirements(_device, image.image, &req);

    VkMemoryAllocateInfo alloc {};
    alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc.allocationSize = req.size;
    alloc.memoryTypeIndex = FindMemoryType(_physicalDevice, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    if (vkAllocateMemory(_device, &alloc, nullptr, &image.memory) != VK_SUCCESS ||
        vkBindImageMemory(_device, image.image, image.memory, 0) != VK_SUCCESS)
    {
        DestroyImage(image);
        return false;
    }

    VkImageViewCreateInfo view {};
    view.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    view.image = image.image;
    view.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view.format = format;
    view.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };

    if (vkCreateImageView(_device, &view, nullptr, &image.view) != VK_SUCCESS)
    {
        DestroyImage(image);
        return false;
    }

    image.width = width;
    image.height = height;
    return true;
}

void DlssNrSceneCut_Vk::DestroyImage(Image& image)
{
    if (image.view != VK_NULL_HANDLE)
        vkDestroyImageView(_device, image.view, nullptr);
    if (image.image != VK_NULL_HANDLE)
        vkDestroyImage(_device, image.image, nullptr);
    if (image.memory != VK_NULL_HANDLE)
        vkFreeMemory(_device, image.memory, nullptr);
    image = Image {};
}

bool DlssNrSceneCut_Vk::Dispatch(VkCommandBuffer cmd, VkPipeline pipeline, VkImageView read, VkImageLayout readLayout,
                                 VkImageView storage, const Constants& constants, uint32_t groupsX, uint32_t groupsY)
{
    const uint32_t slot = _slot;
    _slot = (_slot + 1) % kSlots;

    const VkDeviceSize offset = _slotStride * slot;
    std::memcpy((char*) _mappedConstantBuffer + offset, &constants, sizeof(Constants));

    const VkDescriptorSet set = _descriptorSets[slot];
    VkDescriptorBufferInfo buffer { _constantBuffer, offset, sizeof(Constants) };
    VkDescriptorImageInfo images[4] = {
        { VK_NULL_HANDLE, read, readLayout },
        { VK_NULL_HANDLE, storage, VK_IMAGE_LAYOUT_GENERAL },
        { VK_NULL_HANDLE, _flag.view, VK_IMAGE_LAYOUT_GENERAL },
        { VK_NULL_HANDLE, _distrust.view, VK_IMAGE_LAYOUT_GENERAL },
    };

    VkWriteDescriptorSet writes[5] {};
    for (uint32_t i = 0; i < 5; ++i)
    {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
    }
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    writes[0].pBufferInfo = &buffer;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    writes[1].pImageInfo = &images[0];
    for (uint32_t i = 2; i < 5; ++i)
    {
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        writes[i].pImageInfo = &images[i - 1];
    }
    vkUpdateDescriptorSets(_device, 5, writes, 0, nullptr);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, _pipelineLayout, 0, 1, &set, 0, nullptr);
    vkCmdDispatch(cmd, groupsX, groupsY, 1);

    // The next pass reads (and the histogram passes add into) what this one wrote
    VkMemoryBarrier barrier {};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                         &barrier, 0, nullptr, 0, nullptr);
    return true;
}

bool DlssNrSceneCut_Vk::TakeOldest(Answer& out)
{
    out = Answer {};

    if (!_init || _detects < kReadbackLag)
        return false;

    // The detect kReadbackLag ago used the slot after the one the next detect writes
    const uint64_t detect = _detects - kReadbackLag;
    const uint32_t slot = (uint32_t) (detect % kReadbackSlots);

    if (_slotDetect[slot] != detect)
        return false;

    _slotDetect[slot] = 0;
    const uint32_t flag = _mapped[slot * 2];
    const uint32_t bits = _mapped[slot * 2 + 1];

    // Never executed (the game dropped the command buffer, a device loss): not an answer
    if (flag == kSentinel)
        return false;

    // That detect ran, and its clear with it: the state is clean from it on
    _clearConfirmed = true;

    out.cut = flag != 0;
    std::memcpy(&out.divergence, &bits, sizeof(float));
    out.detect = detect;
    return true;
}

bool DlssNrSceneCut_Vk::DetectColor(VkCommandBuffer cmd, VkImageView color, VkImageLayout layout, uint32_t width,
                                    uint32_t height, float threshold)
{
    if (!_init || cmd == VK_NULL_HANDLE || color == VK_NULL_HANDLE)
        return false;

    const uint32_t step = (std::max) (1u, (width + kColorLumaWidth - 1) / kColorLumaWidth);
    const uint32_t lumaWidth = (width + step - 1) / step;
    const uint32_t lumaHeight = (height + step - 1) / step;

    if (lumaWidth < 3 || lumaHeight < 3)
        return false;

    // A luma replaced at a size change goes once the detects that may still read it are past
    if (_retiredLuma.image != VK_NULL_HANDLE && _retiredAfter > 0 && --_retiredAfter == 0)
        DestroyImage(_retiredLuma);

    if (_lumaImage.image == VK_NULL_HANDLE || _lumaImage.width != lumaWidth || _lumaImage.height != lumaHeight)
    {
        if (_lumaImage.image != VK_NULL_HANDLE)
        {
            DestroyImage(_retiredLuma); // a second change within kFramesInFlight: that one is old enough by now
            _retiredLuma = _lumaImage;
            _retiredAfter = kFramesInFlight * 2;
            _lumaImage = Image {};
        }

        _prevValid = false;

        if (!MakeImage(_lumaImage, lumaWidth, lumaHeight, kLumaFormat))
        {
            LOG_ERROR("DLSS-NR Vulkan scene cuts: could not create the luma image");
            return false;
        }

        VkImageSubresourceRange range { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        SetImageLayout(cmd, _lumaImage.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, range);
    }

    // Until a detect is known to have run: the state, flag and distrust into GENERAL and cleared (the counts start
    // from zero), and nothing compared with frames before
    if (!_clearConfirmed)
    {
        VkImageSubresourceRange range { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        for (Image* image : { &_state, &_flag, &_distrust })
            SetImageLayout(cmd, image->image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, range);

        VkClearColorValue zero {};
        for (Image* image : { &_state, &_flag, &_distrust })
            vkCmdClearColorImage(cmd, image->image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);

        VkMemoryBarrier cleared {};
        cleared.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        cleared.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        cleared.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &cleared,
                             0, nullptr, 0, nullptr);
        _prevValid = false;
    }

    // The colour was written by a compute shader just before (NR's encode)
    {
        VkMemoryBarrier written {};
        written.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        written.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        written.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                             &written, 0, nullptr, 0, nullptr);
    }

    Constants constants {};
    constants.sizeX = lumaWidth;
    constants.sizeY = lumaHeight;
    constants.hasPrevious = _prevValid ? 1 : 0;
    constants.threshold = threshold;
    constants.colorX = width;
    constants.colorY = height;
    constants.step = step;
    constants.whiteNits = 203.0f; // LUMA_MODE 1 does not read it; as the D3D12 caller

    // The luma; then eight groups for each of the nine tiles count, and one group per tile compares
    Dispatch(cmd, _luma, color, layout, _lumaImage.view, constants, (lumaWidth + 7) / 8, (lumaHeight + 7) / 8);
    Dispatch(cmd, _hist, _lumaImage.view, VK_IMAGE_LAYOUT_GENERAL, _state.view, constants, 8, 9);
    Dispatch(cmd, _diverge, _lumaImage.view, VK_IMAGE_LAYOUT_GENERAL, _state.view, constants, 9, 1);
    _prevValid = true;

    // The flag into this detect's readback slot, with its sentinel set first
    const uint64_t detect = ++_detects;
    const uint32_t slot = (uint32_t) (detect % kReadbackSlots);
    _mapped[slot * 2] = kSentinel;
    _mapped[slot * 2 + 1] = kSentinel;
    _slotDetect[slot] = detect;

    VkMemoryBarrier toCopy {};
    toCopy.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    toCopy.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    toCopy.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &toCopy, 0,
                         nullptr, 0, nullptr);

    VkBufferImageCopy copy {};
    copy.bufferOffset = sizeof(uint32_t) * 2 * slot;
    copy.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
    copy.imageExtent = { 2, 1, 1 };
    vkCmdCopyImageToBuffer(cmd, _flag.image, VK_IMAGE_LAYOUT_GENERAL, _readback, 1, &copy);

    VkMemoryBarrier toHost {};
    toHost.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    toHost.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    toHost.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &toHost, 0, nullptr, 0,
                         nullptr);

    // The flag and the state are written again by the next detect's passes: order them after this copy
    VkMemoryBarrier afterCopy {};
    afterCopy.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    afterCopy.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    afterCopy.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &afterCopy, 0,
                         nullptr, 0, nullptr);
    return true;
}
