#include "nnsdk/nvn/lsfg/motion.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

#include "nnsdk/nvn/frame_probe.h"
#include "nnsdk/nvn/game_motion.h"
#include "nnsdk/nvn/nvn.h"
#include "nnsdk/nvn/shaders/spirv.h"

namespace nvn::lsfg {

namespace {

#if defined(HAVE_fg_luma_SPV) && defined(HAVE_fg_down_SPV) && defined(HAVE_fg_patch_SPV) && defined(HAVE_fg_densify_SPV) && \
    defined(HAVE_fg_median_SPV) && defined(HAVE_fg_warp_SPV)
#define FG_SHADERS 1
#else
#define FG_SHADERS 0
#endif

// The push constants every pass has (shaders/fg_*.comp): its output's size, its source's size, 1 / the picture's size,
// a flag and one more value (patch: the coarser flow's size, packed)
struct Push {
    int32_t size[2], src_size[2];
    float inv[2];
    int32_t flags, extra;
    float t;  // fg_warp: where the picture goes between A (0) and B (1)
};

constexpr VkFormat kLumaFormat = VK_FORMAT_R32_SFLOAT, kFieldFormat = VK_FORMAT_R32G32B32A32_SFLOAT;
// The dense flows: half floats (a storage format every driver has, and filterable), so the warp reads each with one
// bilinear tap instead of four loads
constexpr VkFormat kFlowFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
// The finest flow level by quality (the Quality row, the same switches as LSFG's flow): a quarter of the picture
// (Light), a third (Balanced), half (Sharp). Each step finer is about twice the work and follows smaller things.
uint32_t finest_for(float flow) { return flow >= 0.99f ? 2 : flow >= 0.49f ? 3 : 4; }
constexpr VkFormat kOut = VK_FORMAT_R8G8B8A8_UNORM;
constexpr VkImageUsageFlags kWork = VK_IMAGE_USAGE_STORAGE_BIT;
constexpr VkFormat kNpuFlowFormat = VK_FORMAT_R16G16_SFLOAT;  // (as the NPU writes it: only the warp reads it, filtered)
constexpr uint64_t kPictureWaitNs = 1'000'000'000;            // for the GPU to get to the luma
constexpr int kFlowWaitMs = 100;                              // for the NPU, when the picture is due

VkFormat unorm(VkFormat f) {  // (an sRGB picture is read and written as its stored values, as LSFG's chain does)
    switch (f) {
        case VK_FORMAT_R8G8B8A8_SRGB: return VK_FORMAT_R8G8B8A8_UNORM;
        case VK_FORMAT_B8G8R8A8_SRGB: return VK_FORMAT_B8G8R8A8_UNORM;
        case VK_FORMAT_A8B8G8R8_SRGB_PACK32: return VK_FORMAT_A8B8G8R8_UNORM_PACK32;
        default: return f;
    }
}

uint32_t memory_type(uint32_t bits) {
    const VkPhysicalDeviceMemoryProperties& m = vk()->memory;
    for (uint32_t k = 0; k < m.memoryTypeCount; k++)
        if ((bits & (1u << k)) && (m.memoryTypes[k].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) return k;
    return UINT32_MAX;
}

VkExtent2D div(VkExtent2D e, uint32_t d) { return {std::max(1u, (e.width + d - 1) / d), std::max(1u, (e.height + d - 1) / d)}; }

void compute_barrier(VkCommandBuffer cmd) {
    VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &b, 0,
                         nullptr, 0, nullptr);
}

}  // namespace

bool Motion::available() { return FG_SHADERS != 0; }

void Motion::add(Image& image, VkExtent2D extent, VkFormat format, VkFormat view_format, VkImageUsageFlags usage,
                 VkImageCreateFlags flags) {
    image = Image{};
    image.extent = {std::max(1u, extent.width), std::max(1u, extent.height)};
    image.format = format;
    image.view_format = view_format;
    image.usage = usage;
    image.flags = flags;
    all_.push_back(&image);
}

bool Motion::create(VkExtent2D extent, VkFormat format, float flow, std::string* why, const std::string* npu_folder, bool game) {
    destroy();
    game_ = game && !npu_folder;
    if (!available()) {
        *why = "this build has no shaders for it (tools/shaders.sh)";
        return false;
    }
    extent_ = extent;
    format_ = format;
    flow_ = flow;
    finest_ = finest_for(flow);
    if (npu_folder) {  // (first: whether there is one decides what else is needed)
        const VkExtent2D e = div(extent, finest_);
        npu_ = NpuFlow::create(*npu_folder, e.width, e.height, finest_ >= 4 ? 4 : 6, true, why);
        if (!npu_) return false;
    }
    if (!build_pipelines(why) || !build_images(why) || !build_sets(why) || (npu_ && !build_buffers(why))) {
        destroy();
        return false;
    }
    return true;
}

void Motion::destroy() {
    VkContext* c = vk();
    if (!c) return;
    VkDevice d = c->device;
    npu_.reset();  // (from here on its thread touches nothing of ours)
    begun_ = ~0ull;
    for (Buffer* set : {luma_out_, flow_in_})
        for (int k = 0; k < kBuffers; k++) {
            if (set[k].buffer) vkDestroyBuffer(d, set[k].buffer, nullptr);
            if (set[k].memory) vkFreeMemory(d, set[k].memory, nullptr);
            set[k] = Buffer{};
        }
    for (Image* i : all_) {
        if (i->view) vkDestroyImageView(d, i->view, nullptr);
        if (i->image) vkDestroyImage(d, i->image, nullptr);
        *i = Image{};
    }
    all_.clear();
    if (memory_) vkFreeMemory(d, memory_, nullptr);
    memory_ = VK_NULL_HANDLE;
    bytes_ = 0;
    if (pool_) vkDestroyDescriptorPool(d, pool_, nullptr);
    pool_ = VK_NULL_HANDLE;
    if (sampler_) vkDestroySampler(d, sampler_, nullptr);
    sampler_ = VK_NULL_HANDLE;
    for (Pipeline& p : passes_) {
        if (p.pipeline) vkDestroyPipeline(d, p.pipeline, nullptr);
        if (p.layout) vkDestroyPipelineLayout(d, p.layout, nullptr);
        if (p.set_layout) vkDestroyDescriptorSetLayout(d, p.set_layout, nullptr);
        p = Pipeline{};
    }
    initialized_ = false;
}

bool Motion::build_pipelines(std::string* why) {
#if FG_SHADERS
    VkContext* c = vk();
    constexpr VkDescriptorType S = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, T = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    struct Def {
        const uint32_t* code;
        size_t bytes;
        std::vector<VkDescriptorType> types;
    };
    const Def defs[kPasses] = {
        {k_fg_luma_spv, sizeof k_fg_luma_spv, {T, S}},
        {k_fg_down_spv, sizeof k_fg_down_spv, {S, S}},
        {k_fg_patch_spv, sizeof k_fg_patch_spv, {S, S, S, S}},
        {k_fg_densify_spv, sizeof k_fg_densify_spv, {S, S, S, S}},
        {k_fg_median_spv, sizeof k_fg_median_spv, {S, S}},
        {k_fg_warp_spv, sizeof k_fg_warp_spv, {T, T, T, T, S}},
    };
    for (int k = 0; k < kPasses; k++) {
        Pipeline& p = passes_[k];
        std::vector<VkDescriptorSetLayoutBinding> b(defs[k].types.size());
        for (uint32_t i = 0; i < b.size(); i++) b[i] = {i, defs[k].types[i], 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        li.bindingCount = static_cast<uint32_t>(b.size());
        li.pBindings = b.data();
        if (vkCreateDescriptorSetLayout(c->device, &li, nullptr, &p.set_layout) != VK_SUCCESS)
            return *why = "vkCreateDescriptorSetLayout", false;
        VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push)};
        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount = 1;
        pl.pSetLayouts = &p.set_layout;
        pl.pushConstantRangeCount = 1;
        pl.pPushConstantRanges = &range;
        if (vkCreatePipelineLayout(c->device, &pl, nullptr, &p.layout) != VK_SUCCESS)
            return *why = "vkCreatePipelineLayout", false;
        VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        mi.codeSize = defs[k].bytes;
        mi.pCode = defs[k].code;
        VkShaderModule module = VK_NULL_HANDLE;
        if (VkResult r = vkCreateShaderModule(c->device, &mi, nullptr, &module); r != VK_SUCCESS)
            return *why = std::string("vkCreateShaderModule: ") + vk_result_name(r), false;
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = module;
        ci.stage.pName = "main";
        ci.layout = p.layout;
        const VkResult r = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &ci, nullptr, &p.pipeline);
        vkDestroyShaderModule(c->device, module, nullptr);
        if (r != VK_SUCCESS) return *why = std::string("vkCreateComputePipelines: ") + vk_result_name(r), false;
    }
    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.magFilter = si.minFilter = VK_FILTER_LINEAR;
    si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    si.maxLod = 0.0f;
    if (vkCreateSampler(c->device, &si, nullptr, &sampler_) != VK_SUCCESS) return *why = "vkCreateSampler", false;
    return true;
#else
    *why = "no shaders";
    return false;
#endif
}

bool Motion::build_images(std::string* why) {
    VkContext* c = vk();
    const VkFormat view = unorm(format_);
    const bool srgb = view != format_;
    // The pictures: as the window's (copied or blitted in), read through a UNORM view; the output too, written through one
    for (Image& f : frames_)
        add(f, extent_, format_, view, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            srgb ? VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT : 0);
    // The levels: a quarter of the picture, then halves, while both sides keep at least 16 texels (two patches)
    levels_ = 0;
    for (VkExtent2D e = div(extent_, finest_); levels_ < kLevels && e.width >= 16 && e.height >= 16; e = div(e, 2)) {
        for (int i = 0; i < 2; i++)
            add(lum_[i][levels_], e, kLumaFormat, kLumaFormat, npu_ ? kWork | VK_IMAGE_USAGE_TRANSFER_SRC_BIT : kWork);
        if (npu_) {  // (the rest is the NPU's)
            levels_ = 1;
            break;
        }
        for (int w = 0; w < 2; w++) {
            add(patches_[w][levels_], grid(e), kFieldFormat, kFieldFormat, kWork);
            add(flows_[w][levels_], e, kFlowFormat, kFlowFormat, kWork | VK_IMAGE_USAGE_SAMPLED_BIT);
        }
        levels_++;
    }
    if (!levels_) return *why = "the picture is too small", false;
    for (int w = 0; w < 2; w++) {
        if (npu_) add(smooth_[w], lum_[0][0].extent, kNpuFlowFormat, kNpuFlowFormat, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        else add(smooth_[w], flows_[w][0].extent, kFlowFormat, kFlowFormat, kWork | VK_IMAGE_USAGE_SAMPLED_BIT);
    }
    // (the window's own format with a UNORM view for the shader when it's an sRGB one: the blit to the swapchain then
    // converts the made picture as it does the real one)
    add(output_, extent_, srgb ? VK_FORMAT_R8G8B8A8_SRGB : kOut, kOut,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        srgb ? VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT : 0);

    auto has = [&](VkFormat f, VkFormatFeatureFlags need) {
        VkFormatProperties fp;
        vkGetPhysicalDeviceFormatProperties(c->gpu, f, &fp);
        return (fp.optimalTilingFeatures & need) == need;
    };
    char buf[160];
    for (Image* i : all_) {
        VkFormatFeatureFlags need = 0;
        if (i->usage & VK_IMAGE_USAGE_SAMPLED_BIT) need |= VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
        if (i->usage & VK_IMAGE_USAGE_STORAGE_BIT) need |= VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
        if (!has(i->view_format, need)) {
            snprintf(buf, sizeof buf, "format %d can't be used for it", i->view_format);
            return *why = buf, false;
        }
    }
    uint32_t bits = ~0u;
    for (Image* i : all_) {
        VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ii.flags = i->flags;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = i->format;
        ii.extent = {i->extent.width, i->extent.height, 1};
        ii.mipLevels = ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_OPTIMAL;
        ii.usage = i->usage;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (VkResult r = vkCreateImage(c->device, &ii, nullptr, &i->image); r != VK_SUCCESS) {
            snprintf(buf, sizeof buf, "vkCreateImage %ux%u format %d: %s", i->extent.width, i->extent.height, i->format,
                     vk_result_name(r));
            return *why = buf, false;
        }
        VkMemoryRequirements req;
        vkGetImageMemoryRequirements(c->device, i->image, &req);
        bits &= req.memoryTypeBits;
        i->offset = (bytes_ + req.alignment - 1) / req.alignment * req.alignment;
        bytes_ = i->offset + req.size;
    }
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};  // (one allocation for all, as LSFG's chain)
    ai.allocationSize = bytes_;
    ai.memoryTypeIndex = memory_type(bits);
    if (ai.memoryTypeIndex == UINT32_MAX) return *why = "no memory type for all the images", false;
    if (VkResult r = vkAllocateMemory(c->device, &ai, nullptr, &memory_); r != VK_SUCCESS)
        return *why = std::string("vkAllocateMemory: ") + vk_result_name(r), false;
    for (Image* i : all_) {
        if (VkResult r = vkBindImageMemory(c->device, i->image, memory_, i->offset); r != VK_SUCCESS)
            return *why = std::string("vkBindImageMemory: ") + vk_result_name(r), false;
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        VkImageViewUsageCreateInfo usage{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
        usage.usage = i->usage & (VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
        if (i->flags & VK_IMAGE_CREATE_EXTENDED_USAGE_BIT) vi.pNext = &usage;  // (storage only through the UNORM view)
        vi.image = i->image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = i->view_format;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (VkResult r = vkCreateImageView(c->device, &vi, nullptr, &i->view); r != VK_SUCCESS)
            return *why = std::string("vkCreateImageView: ") + vk_result_name(r), false;
    }
    return true;
}

bool Motion::build_sets(std::string* why) {
    VkContext* c = vk();
    VkDescriptorPoolSize sizes[2] = {{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kSets * 4},  // (at most 4 in a set)
                                     {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kSets * 4}};
    VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pi.maxSets = kSets;
    pi.poolSizeCount = 2;
    pi.pPoolSizes = sizes;
    if (vkCreateDescriptorPool(c->device, &pi, nullptr, &pool_) != VK_SUCCESS) return *why = "vkCreateDescriptorPool", false;
    auto make = [&](Pass pass, VkDescriptorSet* out) {
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = pool_;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &passes_[pass].set_layout;
        return vkAllocateDescriptorSets(c->device, &ai, out) == VK_SUCCESS;
    };
    // Writes a set: each image in binding order, sampled (with the linear sampler) or storage
    std::vector<VkDescriptorImageInfo> infos;
    std::vector<VkWriteDescriptorSet> writes;
    auto write = [&](VkDescriptorSet set, std::initializer_list<std::pair<const Image*, bool>> images) {
        uint32_t binding = 0;
        for (const auto& [image, sampled] : images) {
            infos.push_back({sampled ? sampler_ : VK_NULL_HANDLE, image->view, VK_IMAGE_LAYOUT_GENERAL});
            VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w.dstSet = set;
            w.dstBinding = binding++;
            w.descriptorCount = 1;
            w.descriptorType = sampled ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            writes.push_back(w);
        }
    };
    infos.reserve(kSets * 5);
    for (int p = 0; p < 2; p++) {  // p: B's parity; A is the other
        const int a = 1 - p;
        if (!make(kLuma, &luma_set_[p]) || !make(kWarp, &warp_set_[p])) return *why = "vkAllocateDescriptorSets", false;
        write(luma_set_[p], {{&frames_[p], true}, {&lum_[p][0], false}});
        write(warp_set_[p], {{&frames_[a], true}, {&frames_[p], true}, {&smooth_[0], true}, {&smooth_[1], true},
                             {&output_, false}});
        for (int l = 0; l < levels_ && !npu_; l++) {
            if (l > 0) {
                if (!make(kDown, &down_set_[p][l])) return *why = "vkAllocateDescriptorSets", false;
                write(down_set_[p][l], {{&lum_[p][l - 1], false}, {&lum_[p][l], false}});
            }
            for (int w = 0; w < 2; w++) {  // w 0: A to B (I0 = A, I1 = B); 1: B to A
                const Image& i0 = lum_[w == 0 ? a : p][l];
                const Image& i1 = lum_[w == 0 ? p : a][l];
                // (the coarsest has no coarser flow: its own is bound for the layout and the flag says not to read it)
                const Image& coarse = flows_[w][l + 1 < levels_ ? l + 1 : l];
                if (!make(kPatch, &patch_set_[p][w][l]) || !make(kDensify, &dense_set_[p][w][l]))
                    return *why = "vkAllocateDescriptorSets", false;
                write(patch_set_[p][w][l], {{&i0, false}, {&i1, false}, {&coarse, false}, {&patches_[w][l], false}});
                write(dense_set_[p][w][l], {{&patches_[w][l], false}, {&i0, false}, {&i1, false}, {&flows_[w][l], false}});
            }
        }
    }
    for (int w = 0; w < 2 && !npu_; w++) {  // (the finest flows are by way only: one set each, for both parities)
        if (!make(kMedian, &median_set_[w])) return *why = "vkAllocateDescriptorSets", false;
        write(median_set_[w], {{&flows_[w][0], false}, {&smooth_[w], false}});
    }
    for (size_t k = 0; k < writes.size(); k++) writes[k].pImageInfo = &infos[k];  // (infos no longer grows)
    vkUpdateDescriptorSets(c->device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    return true;
}

bool Motion::build_buffers(std::string* why) {
    VkContext* c = vk();
    const VkExtent2D e = lum_[0][0].extent;
    flow_bytes_ = VkDeviceSize{e.width} * e.height * 4;
    for (int k = 0; k < 2 * kBuffers; k++) {
        const bool out = k < kBuffers;  // (the GPU writes, the CPU reads: cached if there is such memory)
        Buffer& b = out ? luma_out_[k] : flow_in_[k - kBuffers];
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = out ? flow_bytes_ : 2 * flow_bytes_;
        bi.usage = out ? VK_BUFFER_USAGE_TRANSFER_DST_BIT : VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        if (vkCreateBuffer(c->device, &bi, nullptr, &b.buffer) != VK_SUCCESS) return *why = "vkCreateBuffer", false;
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(c->device, b.buffer, &req);
        const VkMemoryPropertyFlags visible = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, coherent = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                    cached = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        uint32_t type = UINT32_MAX;
        for (VkMemoryPropertyFlags want : {out ? visible | cached | coherent : visible | coherent, out ? visible | cached : visible, visible}) {
            for (uint32_t i = 0; i < c->memory.memoryTypeCount && type == UINT32_MAX; i++)
                if ((req.memoryTypeBits & (1u << i)) && (c->memory.memoryTypes[i].propertyFlags & want) == want) type = i;
            if (type != UINT32_MAX) break;
        }
        if (type == UINT32_MAX) return *why = "no memory the CPU sees", false;
        b.coherent = c->memory.memoryTypes[type].propertyFlags & coherent;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = type;
        void* data = nullptr;
        if (vkAllocateMemory(c->device, &ai, nullptr, &b.memory) != VK_SUCCESS || vkBindBufferMemory(c->device, b.buffer, b.memory, 0) != VK_SUCCESS ||
            vkMapMemory(c->device, b.memory, 0, VK_WHOLE_SIZE, 0, &data) != VK_SUCCESS)
            return *why = "no memory for the NPU's pictures", false;
        b.data = static_cast<uint8_t*>(data);
        bytes_ += req.size;
    }
    return true;
}

bool Motion::begin(uint64_t n, VkFence done, bool flows) {
    if (!npu_) return true;
    const bool follows = begun_ != ~0ull && n == begun_ + 1;  // (the frame before is there: else nothing to compare with)
    Buffer* from = &luma_out_[n % kBuffers];
    Buffer* to = &flow_in_[n % kBuffers];
    const VkDeviceSize bytes = flow_bytes_;
    VkDevice d = vk()->device;
    const auto range = [d](const Buffer* b, bool read) {
        if (b->coherent) return;
        VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
        r.memory = b->memory;
        r.size = VK_WHOLE_SIZE;
        if (read) vkInvalidateMappedMemoryRanges(d, 1, &r);
        else vkFlushMappedMemoryRanges(d, 1, &r);
    };
    const bool begun = npu_->begin(
        !follows, flows && follows, [d, done] { return vkWaitForFences(d, 1, &done, VK_TRUE, kPictureWaitNs) == VK_SUCCESS; },
        [from, bytes, range](float* in) {
            range(from, true);
            memcpy(in, from->data, bytes);
        },
        [to, bytes, range](const uint8_t* ab, const uint8_t* ba) {
            memcpy(to->data, ab, bytes);
            memcpy(to->data + bytes, ba, bytes);
            range(to, false);
        },
        kFlowWaitMs);
    begun_ = begun ? n : ~0ull;
    flows_begun_ = flows && follows;
    return begun;
}

Generator::Outside Motion::finish(uint64_t n) {
    if (!npu_) return Outside::Done;
    if (begun_ != n || !flows_begun_) return Outside::Late;
    NpuFlow::Times t;
    const NpuFlow::Done r = npu_->wait(kFlowWaitMs, &t);
    if (r != NpuFlow::Done::Yes) return r == NpuFlow::Done::Late ? Outside::Late : Outside::Failed;
    probe::add(probe::kNpuArrive, static_cast<uint64_t>(t.arrive * 1e6f));
    probe::add(probe::kNpuCall, static_cast<uint64_t>(t.call * 1e6f));
    probe::add(probe::kNpuDsp, static_cast<uint64_t>(t.dsp * 1e6f));
    return Outside::Done;
}

void Motion::record_init(VkCommandBuffer cmd) {
    std::vector<VkImageMemoryBarrier> b(all_.size());
    for (size_t k = 0; k < all_.size(); k++) {
        b[k] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b[k].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT |
                             VK_ACCESS_TRANSFER_WRITE_BIT;
        b[k].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b[k].newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b[k].srcQueueFamilyIndex = b[k].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b[k].image = all_[k]->image;
        b[k].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    }
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr,
                         static_cast<uint32_t>(b.size()), b.data());
    initialized_ = true;
}

VkExtent2D Motion::grid(VkExtent2D level) {
    // Patches of 8 every 4 texels; the last one of a row or column ends at the edge (fg_patch clamps its origin)
    return {(std::max(level.width, 8u) - 8 + 3) / 4 + 1, (std::max(level.height, 8u) - 8 + 3) / 4 + 1};
}

void Motion::dispatch(VkCommandBuffer cmd, Pass pass, VkDescriptorSet set, VkExtent2D size, VkExtent2D src, int flags,
                      int extra, bool groups) const {
    const Pipeline& p = passes_[pass];
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &set, 0, nullptr);
    Push push{{static_cast<int32_t>(size.width), static_cast<int32_t>(size.height)},
              {static_cast<int32_t>(src.width), static_cast<int32_t>(src.height)},
              {1.0f / static_cast<float>(extent_.width), 1.0f / static_cast<float>(extent_.height)},
              flags,
              extra,
              time_};
    vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof push, &push);
    if (groups) vkCmdDispatch(cmd, size.width, size.height, 1);
    else vkCmdDispatch(cmd, (size.width + 7) / 8, (size.height + 7) / 8, 1);
}

// The picture from what the game drew, at the time set. false: it isn't there for this pair
bool Motion::from_game(VkCommandBuffer cmd, uint64_t n) const {
    return game_ && game_motion::generate(cmd, game_frame_[(n + 1) % 2], game_frame_[n % 2], frames_[n % 2].view, output_.view, extent_,
                                          time_);
}

void Motion::record_shared(VkCommandBuffer cmd, uint64_t n) const {
    const int p = static_cast<int>(n % 2);
    luma_[p] = false;
    if (!game_ || !game_motion::has(game_frame_[(n + 1) % 2], game_frame_[p], extent_)) record_luma(cmd, n);
}

void Motion::record_luma(VkCommandBuffer cmd, uint64_t n) const {
    const int p = static_cast<int>(n % 2);
    luma_[p] = true;
    dispatch(cmd, kLuma, luma_set_[p], lum_[p][0].extent, extent_, 0, static_cast<int>(finest_));
    if (npu_) {  // out to the CPU
        VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &b, 0, nullptr, 0, nullptr);
        VkBufferImageCopy r{};
        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.imageExtent = {lum_[p][0].extent.width, lum_[p][0].extent.height, 1};
        vkCmdCopyImageToBuffer(cmd, lum_[p][0].image, VK_IMAGE_LAYOUT_GENERAL, luma_out_[n % kBuffers].buffer, 1, &r);
        b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &b, 0, nullptr, 0, nullptr);
        return;
    }
    for (int l = 1; l < levels_; l++) {
        compute_barrier(cmd);
        dispatch(cmd, kDown, down_set_[p][l], lum_[p][l].extent, lum_[p][l - 1].extent, 0, 0);
    }
}

void Motion::record_generate(VkCommandBuffer cmd, uint64_t n) const {
    const int p = static_cast<int>(n % 2);
    if (npu_) {  // in from the CPU (finish(n) has been waited for), and the warp
        for (int w = 0; w < 2; w++) {
            VkBufferImageCopy r{};
            r.bufferOffset = w * flow_bytes_;
            r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            r.imageExtent = {smooth_[w].extent.width, smooth_[w].extent.height, 1};
            vkCmdCopyBufferToImage(cmd, flow_in_[n % kBuffers].buffer, smooth_[w].image, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
        }
        VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &b, 0, nullptr, 0, nullptr);
        return record_again(cmd, n);
    }
    again_from_game_ = from_game(cmd, n);
    if (again_from_game_) {
        probe::add(probe::kGenGame, 0);
        return;
    }
    for (uint64_t k : {n + 1, n})  // (the game's motion was there for the pair before, or until just now)
        if (!luma_[k % 2]) record_luma(cmd, k);
    auto packed = [](VkExtent2D e) { return static_cast<int>(e.width | (e.height << 16)); };
    compute_barrier(cmd);  // (this frame's levels, from record_shared)
    // Light (the lowest quality, for weak GPUs): fewer search steps and bilinear samples in the warp, roughly a third
    // less work again
    const bool light = finest_ >= 4;
    for (int l = levels_ - 1; l >= 0; l--) {
        const bool coarsest = l == levels_ - 1;
        const VkExtent2D e = lum_[p][l].extent;
        // flags 1: start from the coarser level's flow; 2: search whole texels first (the coarsest)
        for (int w = 0; w < 2; w++)
            dispatch(cmd, kPatch, patch_set_[p][w][l], grid(e), e, (coarsest ? 2 : 1) | (light ? 4 : 0),
                     coarsest ? 0 : packed(flows_[w][l + 1].extent), true);
        compute_barrier(cmd);
        for (int w = 0; w < 2; w++) dispatch(cmd, kDensify, dense_set_[p][w][l], e, grid(e), 0, 0);
        compute_barrier(cmd);
    }
    for (int w = 0; w < 2; w++) dispatch(cmd, kMedian, median_set_[w], smooth_[w].extent, smooth_[w].extent, 0, 0);
    compute_barrier(cmd);
    record_again(cmd, n);
}

// Another picture between the same pair (adaptive frame generation): the flows are there already, only the warp
void Motion::record_again(VkCommandBuffer cmd, uint64_t n) const {
    if (!npu_ && again_from_game_ && from_game(cmd, n)) return;
    dispatch(cmd, kWarp, warp_set_[n % 2], extent_, smooth_[0].extent, finest_ >= 4 ? 0 : 1, static_cast<int>(finest_));
}

}  // namespace nvn::lsfg
