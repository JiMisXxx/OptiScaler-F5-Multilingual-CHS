// Real Vulkan dispatch of the scene-cut detector's production SPIR-V (motion/precompile_vk/SceneCut_Shader_Vk.h, built
// by tools/compile_scenecut_vk.ps1 from the D3D12 detector's own HLSL), recorded the way shaders/dlssnr/
// DlssNrSceneCut_Vk.cpp records it: SceneLuma on a gamma-encoded RGBA8 picture, SceneHist (8 x 9 groups), SceneDiverge
// (9 groups, the last to finish decides), the state cleared once, every image in GENERAL. The same synthetic scenes as
// tests/nr_scene_cut_gpu.cpp (the D3D12 detector's test): a hard cut is found on its frame and no other; fades, an
// exposure step and fast pans are not cuts. No game and no NGX runtime needed; it needs a Vulkan GPU, so it runs
// locally, like the other *_vulkan tests.
//
//   vcvars64, then from the repo root:
//   cl /std:c++20 /EHsc /O2 /Iexternal/vulkan/include tests/nr_scene_cut_vulkan_smoke.cpp
//      /link OptiScaler/library/vulkan/vulkan-1.lib
#include <vulkan/vulkan.h>
#include "../OptiScaler/motion/precompile_vk/SceneCut_Shader_Vk.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

static void Check(VkResult r)
{
    if (r != VK_SUCCESS)
        throw std::runtime_error("Vulkan result " + std::to_string(r));
}

// The scenes of tests/nr_scene_cut_gpu.cpp
static float Hash(int x, int y, uint32_t seed)
{
    uint32_t h = (uint32_t) x * 374761393u + (uint32_t) y * 668265263u + seed * 2246822519u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return (float) ((h ^ (h >> 16)) & 0xffffff) / 16777215.0f;
}

static float Noise(float x, float y, uint32_t seed)
{
    float sum = 0.0f, weight = 0.0f, amplitude = 1.0f, scale = 1.0f / 64.0f;
    for (int octave = 0; octave < 4; ++octave, amplitude *= 0.5f, scale *= 2.0f)
    {
        const float fx = x * scale, fy = y * scale;
        const int ix = (int) std::floor(fx), iy = (int) std::floor(fy);
        const float tx = fx - ix, ty = fy - iy;
        const float sx = tx * tx * (3 - 2 * tx), sy = ty * ty * (3 - 2 * ty);
        const uint32_t s = seed + (uint32_t) octave * 101u;
        const float a = Hash(ix, iy, s), b = Hash(ix + 1, iy, s), c = Hash(ix, iy + 1, s), d = Hash(ix + 1, iy + 1, s);
        sum += amplitude * ((a + (b - a) * sx) + ((c + (d - c) * sx) - (a + (b - a) * sx)) * sy);
        weight += amplitude;
    }
    return sum / weight;
}

struct Frame
{
    int layout = 0;           // 0 sky above ground, 1 sky below, 2 a textured scene
    float panX = 0, panY = 0; // in pixels of a 1280-wide picture
    float gain = 1.0f;
};

static std::vector<uint8_t> Picture(uint32_t width, uint32_t height, const Frame& f)
{
    std::vector<uint8_t> out((size_t) width * height * 4);
    const float scale = 1280.0f / (float) width;
    for (uint32_t y = 0; y < height; ++y)
        for (uint32_t x = 0; x < width; ++x)
        {
            const float px = x * scale + f.panX, py = y * scale + f.panY;
            const float v = (float) y / (float) height;
            const float n = Noise(px, py, f.layout == 2 ? 7u : 3u);
            float r, g, b;
            if (f.layout == 2)
            {
                r = 0.05f + 0.8f * n;
                g = 0.05f + 0.7f * Noise(px + 500.0f, py, 11u);
                b = 0.05f + 0.6f * Noise(px, py + 500.0f, 13u);
            }
            else
            {
                const bool sky = f.layout == 0 ? v < 0.5f : v >= 0.5f;
                const float t = f.layout == 0 ? v : 1.0f - v;
                r = sky ? 0.55f + 0.2f * t + 0.05f * n : 0.08f + 0.3f * n;
                g = sky ? 0.65f + 0.2f * t + 0.05f * n : 0.1f + 0.25f * n;
                b = sky ? 0.85f + 0.1f * t + 0.05f * n : 0.06f + 0.15f * n;
            }
            uint8_t* p = &out[((size_t) y * width + x) * 4];
            p[0] = (uint8_t) std::lround(std::clamp(r * f.gain, 0.0f, 1.0f) * 255.0f);
            p[1] = (uint8_t) std::lround(std::clamp(g * f.gain, 0.0f, 1.0f) * 255.0f);
            p[2] = (uint8_t) std::lround(std::clamp(b * f.gain, 0.0f, 1.0f) * 255.0f);
            p[3] = 255;
        }
    return out;
}

struct Constants // the cbuffer S of motion/SceneCut_Hlsl.h, as DlssNrSceneCut_Vk fills it
{
    uint32_t sizeX, sizeY, hasPrevious;
    float threshold;
    uint32_t colorX, colorY, step;
    float whiteNits;
};

constexpr float kThreshold = 0.45f; // DlssNrSceneCut::kThreshold

int main()
try
{
    constexpr uint32_t W = 1280, H = 720;
    const uint32_t step = (std::max) (1u, (W + 640 - 1) / 640);
    const uint32_t LW = (W + step - 1) / step, LH = (H + step - 1) / step;

    VkApplicationInfo app { VK_STRUCTURE_TYPE_APPLICATION_INFO };
    app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ici { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
    ici.pApplicationInfo = &app;
    VkInstance instance {};
    Check(vkCreateInstance(&ici, nullptr, &instance));
    uint32_t count = 0;
    Check(vkEnumeratePhysicalDevices(instance, &count, nullptr));
    if (!count)
        throw std::runtime_error("No Vulkan device");
    std::vector<VkPhysicalDevice> physicals(count);
    Check(vkEnumeratePhysicalDevices(instance, &count, physicals.data()));
    VkPhysicalDevice physical = physicals.front();
    VkPhysicalDeviceProperties props {};
    vkGetPhysicalDeviceProperties(physical, &props);
    std::printf("%s\n", props.deviceName);

    vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, families.data());
    uint32_t family = 0;
    while (family < count && !(families[family].queueFlags & VK_QUEUE_COMPUTE_BIT))
        ++family;
    if (family == count)
        throw std::runtime_error("No compute queue");
    float priority = 1;
    VkDeviceQueueCreateInfo qci { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
    qci.queueFamilyIndex = family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &priority;
    VkDeviceCreateInfo dci { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci; // no optional features, as a game's device may have none
    VkDevice device {};
    Check(vkCreateDevice(physical, &dci, nullptr, &device));
    VkQueue queue {};
    vkGetDeviceQueue(device, family, 0, &queue);

    VkPhysicalDeviceMemoryProperties memory {};
    vkGetPhysicalDeviceMemoryProperties(physical, &memory);
    auto allocate = [&](VkMemoryRequirements req, VkMemoryPropertyFlags flags)
    {
        VkMemoryAllocateInfo ai { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
        ai.allocationSize = req.size;
        for (; ai.memoryTypeIndex < memory.memoryTypeCount; ++ai.memoryTypeIndex)
            if ((req.memoryTypeBits & (1u << ai.memoryTypeIndex)) &&
                (memory.memoryTypes[ai.memoryTypeIndex].propertyFlags & flags) == flags)
                break;
        if (ai.memoryTypeIndex == memory.memoryTypeCount)
            throw std::runtime_error("No compatible memory");
        VkDeviceMemory m {};
        Check(vkAllocateMemory(device, &ai, nullptr, &m));
        return m;
    };

    struct Image
    {
        VkImage image {};
        VkImageView view {};
    };
    auto makeImage = [&](uint32_t w, uint32_t h, VkFormat format)
    {
        Image img;
        VkImageCreateInfo ci { VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = format;
        ci.extent = { w, h, 1 };
        ci.mipLevels = ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                   (format == VK_FORMAT_R8G8B8A8_UNORM ? 0u : (uint32_t) VK_IMAGE_USAGE_STORAGE_BIT);
        Check(vkCreateImage(device, &ci, nullptr, &img.image));
        VkMemoryRequirements req {};
        vkGetImageMemoryRequirements(device, img.image, &req);
        Check(vkBindImageMemory(device, img.image, allocate(req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT), 0));
        VkImageViewCreateInfo vi { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
        vi.image = img.image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = format;
        vi.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        Check(vkCreateImageView(device, &vi, nullptr, &img.view));
        return img;
    };
    struct Buffer
    {
        VkBuffer buffer {};
        void* mapped {};
    };
    auto makeBuffer = [&](VkDeviceSize size, VkBufferUsageFlags usage)
    {
        Buffer b;
        VkBufferCreateInfo ci { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
        ci.size = size;
        ci.usage = usage;
        Check(vkCreateBuffer(device, &ci, nullptr, &b.buffer));
        VkMemoryRequirements req {};
        vkGetBufferMemoryRequirements(device, b.buffer, &req);
        VkDeviceMemory m = allocate(req, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        Check(vkBindBufferMemory(device, b.buffer, m, 0));
        Check(vkMapMemory(device, m, 0, size, 0, &b.mapped));
        return b;
    };

    const Image color = makeImage(W, H, VK_FORMAT_R8G8B8A8_UNORM);
    const Image luma = makeImage(LW, LH, VK_FORMAT_R32_SFLOAT);
    const Image state = makeImage(256, 19, VK_FORMAT_R32_UINT);
    const Image flag = makeImage(2, 1, VK_FORMAT_R32_UINT);
    const Image distrust = makeImage(1, 1, VK_FORMAT_R32_SFLOAT);
    const Buffer upload = makeBuffer((VkDeviceSize) W * H * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    const Buffer readback = makeBuffer(8, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    const VkDeviceSize stride =
        (std::max) ((VkDeviceSize) 256, (VkDeviceSize) props.limits.minUniformBufferOffsetAlignment);
    const Buffer constants = makeBuffer(stride * 3, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);

    // The layout of DlssNrSceneCut_Vk: b0 = 0, t0 = 1, u0..u2 = 2..4
    VkDescriptorSetLayoutBinding bindings[5] {};
    for (uint32_t i = 0; i < 5; ++i)
    {
        bindings[i].binding = i;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        bindings[i].descriptorType = i == 0   ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                                     : i == 1 ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
                                              : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    }
    VkDescriptorSetLayoutCreateInfo lci { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    lci.bindingCount = 5;
    lci.pBindings = bindings;
    VkDescriptorSetLayout setLayout {};
    Check(vkCreateDescriptorSetLayout(device, &lci, nullptr, &setLayout));
    VkPipelineLayoutCreateInfo plci { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &setLayout;
    VkPipelineLayout pipelineLayout {};
    Check(vkCreatePipelineLayout(device, &plci, nullptr, &pipelineLayout));

    auto pipeline = [&](const unsigned char* code, size_t size)
    {
        VkShaderModuleCreateInfo smci { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
        smci.codeSize = size;
        smci.pCode = (const uint32_t*) code;
        VkShaderModule module {};
        Check(vkCreateShaderModule(device, &smci, nullptr, &module));
        VkComputePipelineCreateInfo cpci { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
        cpci.stage = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO };
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = module;
        cpci.stage.pName = "CSMain";
        cpci.layout = pipelineLayout;
        VkPipeline p {};
        Check(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpci, nullptr, &p));
        return p;
    };
    const VkPipeline lumaPso = pipeline(scenecut_sceneluma_spv, sizeof(scenecut_sceneluma_spv));
    const VkPipeline histPso = pipeline(scenecut_scenehist_spv, sizeof(scenecut_scenehist_spv));
    const VkPipeline divergePso = pipeline(scenecut_scenediverge_spv, sizeof(scenecut_scenediverge_spv));

    VkDescriptorPoolSize sizes[3] = { { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 3 },
                                      { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 3 },
                                      { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 9 } };
    VkDescriptorPoolCreateInfo pci { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    pci.maxSets = 3;
    pci.poolSizeCount = 3;
    pci.pPoolSizes = sizes;
    VkDescriptorPool pool {};
    Check(vkCreateDescriptorPool(device, &pci, nullptr, &pool));
    VkDescriptorSetLayout layouts[3] = { setLayout, setLayout, setLayout };
    VkDescriptorSetAllocateInfo dai { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    dai.descriptorPool = pool;
    dai.descriptorSetCount = 3;
    dai.pSetLayouts = layouts;
    VkDescriptorSet sets[3] {};
    Check(vkAllocateDescriptorSets(device, &dai, sets));

    // Set 0 the luma pass (colour -> luma), 1 and 2 the histogram passes (luma, state); u1 the flag, u2 the distrust
    for (uint32_t s = 0; s < 3; ++s)
    {
        VkDescriptorBufferInfo cb { constants.buffer, stride * s, sizeof(Constants) };
        VkDescriptorImageInfo images[4] = { { VK_NULL_HANDLE, s == 0 ? color.view : luma.view,
                                              s == 0 ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                                                     : VK_IMAGE_LAYOUT_GENERAL },
                                            { VK_NULL_HANDLE, s == 0 ? luma.view : state.view, VK_IMAGE_LAYOUT_GENERAL },
                                            { VK_NULL_HANDLE, flag.view, VK_IMAGE_LAYOUT_GENERAL },
                                            { VK_NULL_HANDLE, distrust.view, VK_IMAGE_LAYOUT_GENERAL } };
        VkWriteDescriptorSet w[5] {};
        for (uint32_t i = 0; i < 5; ++i)
        {
            w[i] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
            w[i].dstSet = sets[s];
            w[i].dstBinding = i;
            w[i].descriptorCount = 1;
            w[i].descriptorType = bindings[i].descriptorType;
            if (i == 0)
                w[i].pBufferInfo = &cb;
            else
                w[i].pImageInfo = &images[i - 1];
        }
        vkUpdateDescriptorSets(device, 5, w, 0, nullptr);
    }

    VkCommandPoolCreateInfo cpi { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
    cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpi.queueFamilyIndex = family;
    VkCommandPool cmdPool {};
    Check(vkCreateCommandPool(device, &cpi, nullptr, &cmdPool));
    VkCommandBufferAllocateInfo cbai { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
    cbai.commandPool = cmdPool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd {};
    Check(vkAllocateCommandBuffers(device, &cbai, &cmd));

    auto barrier = [&](VkPipelineStageFlags src, VkAccessFlags srcAccess, VkPipelineStageFlags dst,
                       VkAccessFlags dstAccess)
    {
        VkMemoryBarrier b { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
        b.srcAccessMask = srcAccess;
        b.dstAccessMask = dstAccess;
        vkCmdPipelineBarrier(cmd, src, dst, 0, 1, &b, 0, nullptr, 0, nullptr);
    };
    auto layout = [&](VkImage image, VkImageLayout from, VkImageLayout to)
    {
        VkImageMemoryBarrier b { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
        b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        b.oldLayout = from;
        b.newLayout = to;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = image;
        b.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0,
                             nullptr, 0, nullptr, 1, &b);
    };
    auto submit = [&]()
    {
        Check(vkEndCommandBuffer(cmd));
        VkSubmitInfo si { VK_STRUCTURE_TYPE_SUBMIT_INFO };
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        Check(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
        Check(vkQueueWaitIdle(queue));
    };
    VkCommandBufferBeginInfo begin { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };

    // Once: every image into GENERAL (the colour into SHADER_READ_ONLY after each upload), the state cleared
    Check(vkBeginCommandBuffer(cmd, &begin));
    for (VkImage image : { luma.image, state.image, flag.image, distrust.image })
        layout(image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
    layout(color.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkClearColorValue zero {};
    VkImageSubresourceRange range { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    for (VkImage image : { state.image, flag.image, distrust.image })
        vkCmdClearColorImage(cmd, image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
    submit();

    bool hasPrevious = false;
    bool colorReadable = false;
    auto feed = [&](const Frame& f, bool& cut, float& divergence, float& distrustValue)
    {
        const auto pixels = Picture(W, H, f);
        std::memcpy(upload.mapped, pixels.data(), pixels.size());

        Constants c { LW, LH, hasPrevious ? 1u : 0u, kThreshold, W, H, step, 203.0f };
        for (uint32_t s = 0; s < 3; ++s)
            std::memcpy((char*) constants.mapped + stride * s, &c, sizeof(c));

        Check(vkResetCommandBuffer(cmd, 0));
        Check(vkBeginCommandBuffer(cmd, &begin));
        if (colorReadable)
            layout(color.image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkBufferImageCopy up {};
        up.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
        up.imageExtent = { W, H, 1 };
        vkCmdCopyBufferToImage(cmd, upload.buffer, color.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &up);
        layout(color.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        colorReadable = true;

        const VkPipeline psos[3] = { lumaPso, histPso, divergePso };
        const uint32_t groups[3][2] = { { (LW + 7) / 8, (LH + 7) / 8 }, { 8, 9 }, { 9, 1 } };
        for (uint32_t s = 0; s < 3; ++s)
        {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, psos[s]);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0, 1, &sets[s], 0, nullptr);
            vkCmdDispatch(cmd, groups[s][0], groups[s][1], 1);
            barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT);
        }

        VkBufferImageCopy back {};
        back.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
        back.imageExtent = { 2, 1, 1 };
        vkCmdCopyImageToBuffer(cmd, flag.image, VK_IMAGE_LAYOUT_GENERAL, readback.buffer, 1, &back);
        submit();
        hasPrevious = true;

        uint32_t words[2];
        std::memcpy(words, readback.mapped, sizeof(words));
        cut = words[0] != 0;
        std::memcpy(&divergence, &words[1], sizeof(float));
        distrustValue = cut ? 1.0f : 0.0f; // read on D3D12 only; the shader writes it either way
    };

    struct Sequence
    {
        const char* what;
        int frames;
        std::function<Frame(int)> frame;
        int cutAt;
    };
    const Sequence sequences[] = {
        { "hard cut, sky above -> sky below", 6,
          [](int k) { return k < 4 ? Frame { 0, 3.0f * k } : Frame { 1, 3.0f * k }; }, 4 },
        { "hard cut, dark textured interior -> sky and ground", 6,
          [](int k) { return k < 4 ? Frame { 2, 3.0f * k, -2.0f * k, 0.3f } : Frame { 0, 3.0f * k }; }, 4 },
        { "fade, 5% a frame", 9, [](int k) { return Frame { 0, 3.0f * k, 0, std::pow(0.95f, (float) k) }; }, -1 },
        { "fade, 10% a frame (textured)", 9,
          [](int k) { return Frame { 2, 3.0f * k, 0, std::pow(0.9f, (float) k) }; }, -1 },
        { "exposure step to twice the brightness", 8,
          [](int k) { return Frame { 0, 3.0f * k, 0, k < 4 ? 0.4f : 0.8f }; }, -1 },
        { "fast pan, 160 px a frame (textured)", 6, [](int k) { return Frame { 2, 160.0f * k, -40.0f * k }; }, -1 },
        { "fast pan, 160 px a frame (sky and ground)", 6, [](int k) { return Frame { 0, 160.0f * k }; }, -1 },
    };

    bool all = true;
    std::printf("scene-cut detector on Vulkan (production SPIR-V), %ux%u RGBA8, threshold %.2f\n", W, H, kThreshold);
    for (const Sequence& seq : sequences)
    {
        hasPrevious = false; // Reset(): the first frame only stores
        bool ok = true, flaggedOnCut = false;
        float onCut = 0.0f, quiet = 0.0f;
        for (int k = 0; k < seq.frames; ++k)
        {
            bool cut = false;
            float divergence = 0.0f, d = 0.0f;
            feed(seq.frame(k), cut, divergence, d);
            if (k == seq.cutAt)
            {
                onCut = divergence;
                flaggedOnCut = cut;
            }
            else
            {
                quiet = (std::max) (quiet, divergence);
                ok = ok && !cut;
            }
        }
        ok = ok && (seq.cutAt < 0 || flaggedOnCut);
        all = all && ok;
        if (seq.cutAt >= 0)
            std::printf("  %-50s cut %.3f, elsewhere at most %.3f  %s\n", seq.what, onCut, quiet, ok ? "ok" : "FAIL");
        else
            std::printf("  %-50s at most %.3f  %s\n", seq.what, quiet, ok ? "ok" : "FAIL");
    }

    vkDeviceWaitIdle(device);
    std::printf(all ? "PASS\n" : "FAIL\n");
    return all ? 0 : 1;
}
catch (const std::exception& e)
{
    std::printf("FAIL: %s\n", e.what());
    return 1;
}
