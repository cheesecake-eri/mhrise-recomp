#include "nnsdk/nvn/lsfg/mako.h"

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "nnsdk/nvn/lsfg/mako_sha256.h"
#include "nnsdk/nvn/nvn.h"
#include "nnsdk/nvn/shaders/spirv.h"

namespace nvn::lsfg {

namespace {

#if defined(HAVE_mako_luma_SPV) && defined(HAVE_mako_flow_SPV) && defined(HAVE_mako_smooth_SPV) && \
    defined(HAVE_mako_guide_SPV) && defined(HAVE_mako_mask_SPV)
#define MAKO_SHADERS 1
#else
#define MAKO_SHADERS 0
#endif

// The released transport shader's push constants, and Bloodframe's own passes' (shaders/mako_common.glsl)
struct BlendParams {
    int32_t width, height, stride, mode, grid_width, grid_height, full_width, full_height;
    float time;
};
static_assert(sizeof(BlendParams) == 36);
struct OwnParams {
    int32_t full[2], grid[2], dst[2], src[2];
    int32_t mode, radius;
    float time, pad;
};
static_assert(sizeof(OwnParams) == 48);

// 0: the image written, 1-3: images read, 4: the guidance buffer, 5: the HUD map
constexpr VkDescriptorType kOwnTypes[] = {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                          VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                          VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER};
// The released blend: the picture written, the guidance, the two frames, the weights, the HUD map, two counters
constexpr VkDescriptorType kBlendTypes[] = {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER};

constexpr const char* kWeightsSha = "08ed3acfefa71a6d29a208e9a64c73d6593bfc2e83eb0230fe4f8d62ff7ea781";
constexpr const char* kTransportSha = "d2285a08b046fcb40ef63254589df3e1defa43e11e8f1026dd9a10c922db992d";

VkFormat unorm(VkFormat f) {  // (an sRGB picture is read and written as its stored values, as the other generators)
    switch (f) {
        case VK_FORMAT_R8G8B8A8_SRGB: return VK_FORMAT_R8G8B8A8_UNORM;
        case VK_FORMAT_B8G8R8A8_SRGB: return VK_FORMAT_B8G8R8A8_UNORM;
        case VK_FORMAT_A8B8G8R8_SRGB_PACK32: return VK_FORMAT_A8B8G8R8_UNORM_PACK32;
        default: return f;
    }
}

uint32_t memory_type(uint32_t bits, VkMemoryPropertyFlags need) {
    const VkPhysicalDeviceMemoryProperties& m = vk()->memory;
    for (uint32_t k = 0; k < m.memoryTypeCount; k++)
        if ((bits & (1u << k)) && (m.memoryTypes[k].propertyFlags & need) == need) return k;
    return UINT32_MAX;
}

bool read_file(const std::string& path, size_t limit, std::vector<uint8_t>* out) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    bool ok = fseek(f, 0, SEEK_END) == 0;
    const long size = ok ? ftell(f) : -1;
    ok = size > 0 && static_cast<size_t>(size) <= limit && fseek(f, 0, SEEK_SET) == 0;
    if (ok) {
        out->resize(static_cast<size_t>(size));
        ok = fread(out->data(), 1, out->size(), f) == out->size();
    }
    fclose(f);
    return ok;
}

void sync(VkCommandBuffer cmd) {  // (later passes read what the earlier ones wrote)
    VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    b.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &b, 0,
                         nullptr, 0, nullptr);
}

// The released shader is SPIR-V for a newer Vulkan than the port's device (1.1, which takes up to SPIR-V 1.3). Above 1.3,
// the entry point lists every global it uses, where 1.3 lists only Input and Output variables; with those left out and
// the version set to 1.3 the module is the same program, unless it uses an instruction 1.3 doesn't have (then it's refused)
bool to_spirv_13(std::vector<uint32_t>& w, std::string* why) {
    if (w.size() < 5 || w[0] != 0x07230203) return *why = "not SPIR-V", false;
    if (w[1] <= 0x00010300) return true;
    std::vector<uint32_t> input_output;  // ids of Input (1) and Output (3) variables
    for (size_t o = 5; o < w.size();) {
        const uint32_t len = w[o] >> 16, op = w[o] & 0xffff;
        if (!len || o + len > w.size()) return *why = "malformed SPIR-V", false;
        if (op == 59 && len >= 4 && (w[o + 3] == 1 || w[o + 3] == 3)) input_output.push_back(w[o + 2]);  // OpVariable
        if ((op >= 400 && op <= 403) || op == 4416) {  // OpCopyLogical, OpPtrEqual/NotEqual/Diff, OpTerminateInvocation
            char b[64];
            snprintf(b, sizeof b, "its SPIR-V uses instruction %u, which Vulkan 1.1 doesn't have", op);
            return *why = b, false;
        }
        o += len;
    }
    std::vector<uint32_t> out(w.begin(), w.begin() + 5);
    out[1] = 0x00010300;
    for (size_t o = 5; o < w.size();) {
        const uint32_t len = w[o] >> 16, op = w[o] & 0xffff;
        if (op != 15) {  // (not OpEntryPoint: as it is)
            out.insert(out.end(), w.begin() + o, w.begin() + o + len);
            o += len;
            continue;
        }
        // OpEntryPoint: model, id, the name (a nul-terminated string in words), then the interface ids
        size_t at = o + 3;
        while (at < o + len) {
            const uint32_t word = w[at++];
            if ((word >> 24) == 0 || ((word >> 16) & 0xff) == 0 || ((word >> 8) & 0xff) == 0 || (word & 0xff) == 0) break;
        }
        std::vector<uint32_t> kept(w.begin() + o + 1, w.begin() + at);
        for (size_t k = at; k < o + len; k++)
            if (std::find(input_output.begin(), input_output.end(), w[k]) != input_output.end()) kept.push_back(w[k]);
        out.push_back(static_cast<uint32_t>((kept.size() + 1) << 16) | 15u);
        out.insert(out.end(), kept.begin(), kept.end());
        o += len;
    }
    w.swap(out);
    return true;
}

}  // namespace

std::string Mako::model_dir() {
    const char* data = getenv("NIER_DATA");
    const std::string base = std::string(data ? data : ".") + "/mako";
    for (const std::string& dir : {base, base + "/model"})
        if (access((dir + "/weights.bin").c_str(), R_OK) == 0 && access((dir + "/transport.spv").c_str(), R_OK) == 0)
            return dir;
    return {};
}

// (asked every frame by the presenter: the folder is looked at again every 5 s at most)
bool Mako::available() {
    if (!MAKO_SHADERS) return false;
    static std::atomic<int64_t> checked{0};
    static std::atomic<bool> there{false};
    const int64_t now = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now().time_since_epoch()).count();
    if (now - checked.load(std::memory_order_relaxed) >= 5000) {
        there.store(!model_dir().empty(), std::memory_order_relaxed);
        checked.store(now, std::memory_order_relaxed);
    }
    return there.load(std::memory_order_relaxed);
}

void Mako::add(Image& image, VkExtent2D extent, VkFormat format, VkFormat view_format, VkImageUsageFlags usage,
               VkImageCreateFlags flags) {
    image = Image{};
    image.extent = {std::max(1u, extent.width), std::max(1u, extent.height)};
    image.format = format;
    image.view_format = view_format;
    image.usage = usage;
    image.flags = flags;
    all_.push_back(&image);
}

// Bloodframe's model reader (mako/model.hpp): the exact released two-layer mixture head, nothing else
bool Mako::load_model(std::string* why) {
    const std::string dir = model_dir();
    if (dir.empty()) return *why = "no weights.bin and transport.spv in <datos>/mako", false;
    std::vector<uint8_t> bytes;
    if (!read_file(dir + "/weights.bin", 914, &bytes)) return *why = "weights.bin: missing or not the V1.24 size", false;
    if (mako::sha256(bytes) != kWeightsSha) return *why = "weights.bin isn't MAKO-FG V1.24's", false;
    size_t at = 0;
    auto take = [&](size_t n) -> const uint8_t* {
        if (n > bytes.size() - at) return nullptr;
        const uint8_t* p = bytes.data() + at;
        at += n;
        return p;
    };
    auto u32 = [&](uint32_t* v) {
        const uint8_t* p = take(4);
        if (p) *v = uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
        return p != nullptr;
    };
    const uint8_t* magic = take(8);
    uint32_t version = 0;
    if (!magic || memcmp(magic, "MFGTVD\0\0", 8) != 0 || !u32(&version) || version != 2)
        return *why = "weights.bin: not the V1.24 format", false;
    weights_.clear();
    for (int layer = 0; layer < 2; layer++) {
        const uint32_t inputs = layer == 0 ? 22 : 8, outputs = layer == 0 ? 8 : 3;
        uint32_t name_len = 0, in = 0, out = 0, one = 0, first = 0;
        const uint8_t* name = u32(&name_len) && name_len == 9 ? take(9) : nullptr;
        if (!name || memcmp(name, layer == 0 ? "mixture.0" : "mixture.2", 9) != 0 || !u32(&in) || !u32(&out) || !u32(&one) ||
            !u32(&first) || in != inputs || out != outputs || one != 1 || first != uint32_t(layer == 0))
            return *why = "weights.bin: unexpected layer", false;
        for (uint32_t k = 0; k < inputs * outputs + outputs; k++) {
            uint32_t bits = 0;
            if (!u32(&bits)) return *why = "weights.bin: truncated", false;
            const float v = std::bit_cast<float>(bits);
            if (!std::isfinite(v)) return *why = "weights.bin: a weight isn't finite", false;
            weights_.push_back(v);
        }
    }
    if (at != bytes.size() || weights_.size() != 211) return *why = "weights.bin: unexpected size", false;
    if (!read_file(dir + "/transport.spv", 1u << 20, &bytes) || bytes.size() < 20 || bytes.size() % 4)
        return *why = "transport.spv: missing or not SPIR-V", false;
    if (mako::sha256(bytes) != kTransportSha) return *why = "transport.spv isn't MAKO-FG V1.24's", false;
    transport_.resize(bytes.size() / 4);
    memcpy(transport_.data(), bytes.data(), bytes.size());
    return to_spirv_13(transport_, why);
}

bool Mako::create(VkExtent2D extent, VkFormat format, float flow, std::string* why) {
    destroy();
#if !MAKO_SHADERS
    *why = "this build has no shaders for it (tools/shaders.sh)";
    return false;
#else
    if (extent.width < 16 || extent.height < 16 || uint64_t{extent.width} * extent.height > 8294400)
        return *why = "unsupported picture size", false;
    extent_ = extent;
    format_ = format;
    flow_ = flow;
    // Light: Bloodframe's performance mode; the grid from the quality (cells of 8 pixels at the flow scale)
    performance_ = flow < 0.3f;
    const float scale = std::clamp(flow, 0.25f, 1.0f);
    gw_ = std::max(2u, static_cast<uint32_t>(std::ceil(extent.width * scale / 8.0)));
    gh_ = std::max(2u, static_cast<uint32_t>(std::ceil(extent.height * scale / 8.0)));
    coarse_radius_ = performance_ ? 2 : 3;
    first_ = performance_ ? 1 : 0;
    flow_size_[0] = flow_size_[1] = {gw_, gh_};
    for (int l = 2; l < kLevels; l++)
        flow_size_[l] = {std::max(1u, (flow_size_[l - 1].width + 1) / 2), std::max(1u, (flow_size_[l - 1].height + 1) / 2)};
    luma_size_[0] = {4 * gw_, 4 * gh_};
    for (int l = 1; l < kLevels; l++) luma_size_[l] = {2 * flow_size_[l].width, 2 * flow_size_[l].height};
    const double footprint = std::max(double(extent.width) / luma_size_[first_].width,
                                      double(extent.height) / luma_size_[first_].height);
    luma_taps_ = std::clamp(static_cast<int>(std::ceil(footprint / 2)), 1, 4);
    if (!load_model(why) || !build_pipelines(why) || !build_images(why) || !build_buffers(why) || !build_sets(why)) {
        destroy();
        return false;
    }
    NVN_LOG("lsfg: MAKO-FG V1.24 (Bloodframe's motion, %s): grid %ux%u, %s\n", performance_ ? "performance" : "full search",
            gw_, gh_, "CC BY-NC 4.0, MAKO FG by Eugenio Segala");
    return true;
#endif
}

void Mako::destroy() {
    VkContext* c = vk();
    if (!c) return;
    VkDevice d = c->device;
    for (Image* i : all_) {
        if (i->view) vkDestroyImageView(d, i->view, nullptr);
        if (i->image) vkDestroyImage(d, i->image, nullptr);
        *i = Image{};
    }
    all_.clear();
    if (memory_) vkFreeMemory(d, memory_, nullptr);
    memory_ = VK_NULL_HANDLE;
    bytes_ = 0;
    for (Buffer* b : {&weights_buffer_, &guide_, &masks_, &stats_}) {
        if (b->buffer) vkDestroyBuffer(d, b->buffer, nullptr);
        if (b->memory) vkFreeMemory(d, b->memory, nullptr);
        *b = Buffer{};
    }
    if (pool_) vkDestroyDescriptorPool(d, pool_, nullptr);
    pool_ = VK_NULL_HANDLE;
    if (sampler_) vkDestroySampler(d, sampler_, nullptr);
    sampler_ = VK_NULL_HANDLE;
    for (VkPipeline& p : pipelines_) {
        if (p) vkDestroyPipeline(d, p, nullptr);
        p = VK_NULL_HANDLE;
    }
    for (VkPipelineLayout* l : {&own_layout_, &blend_layout_}) {
        if (*l) vkDestroyPipelineLayout(d, *l, nullptr);
        *l = VK_NULL_HANDLE;
    }
    for (VkDescriptorSetLayout* l : {&own_set_layout_, &blend_set_layout_}) {
        if (*l) vkDestroyDescriptorSetLayout(d, *l, nullptr);
        *l = VK_NULL_HANDLE;
    }
    initialized_ = false;
}

bool Mako::build_pipelines(std::string* why) {
#if MAKO_SHADERS
    VkContext* c = vk();
    auto set_layout = [&](const VkDescriptorType* types, uint32_t n, VkDescriptorSetLayout* out) {
        std::vector<VkDescriptorSetLayoutBinding> b(n);
        for (uint32_t i = 0; i < n; i++) b[i] = {i, types[i], 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        li.bindingCount = n;
        li.pBindings = b.data();
        return vkCreateDescriptorSetLayout(c->device, &li, nullptr, out) == VK_SUCCESS;
    };
    auto layout = [&](VkDescriptorSetLayout set, uint32_t push, VkPipelineLayout* out) {
        VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, push};
        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount = 1;
        pl.pSetLayouts = &set;
        pl.pushConstantRangeCount = 1;
        pl.pPushConstantRanges = &range;
        return vkCreatePipelineLayout(c->device, &pl, nullptr, out) == VK_SUCCESS;
    };
    if (!set_layout(kOwnTypes, 6, &own_set_layout_) || !set_layout(kBlendTypes, 7, &blend_set_layout_) ||
        !layout(own_set_layout_, sizeof(OwnParams), &own_layout_) || !layout(blend_set_layout_, sizeof(BlendParams), &blend_layout_))
        return *why = "descriptor or pipeline layout", false;
    struct Def {
        const uint32_t* code;
        size_t bytes;
        VkPipelineLayout layout;
    };
    const Def defs[kPasses] = {
        {k_mako_luma_spv, sizeof k_mako_luma_spv, own_layout_},
        {k_mako_flow_spv, sizeof k_mako_flow_spv, own_layout_},
        {k_mako_smooth_spv, sizeof k_mako_smooth_spv, own_layout_},
        {k_mako_guide_spv, sizeof k_mako_guide_spv, own_layout_},
        {k_mako_mask_spv, sizeof k_mako_mask_spv, own_layout_},
        {transport_.data(), transport_.size() * 4, blend_layout_},
    };
    for (int k = 0; k < kPasses; k++) {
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
        ci.layout = defs[k].layout;
        const VkResult r = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &ci, nullptr, &pipelines_[k]);
        vkDestroyShaderModule(c->device, module, nullptr);
        if (r != VK_SUCCESS)
            return *why = std::string(k == kBlend ? "the MAKO blend: " : "") + "vkCreateComputePipelines: " + vk_result_name(r),
                   false;
    }
    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.magFilter = si.minFilter = VK_FILTER_LINEAR;
    si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (vkCreateSampler(c->device, &si, nullptr, &sampler_) != VK_SUCCESS) return *why = "vkCreateSampler", false;
    return true;
#else
    *why = "no shaders";
    return false;
#endif
}

bool Mako::build_images(std::string* why) {
    VkContext* c = vk();
    const VkFormat view = unorm(format_);
    const bool srgb = view != format_;
    constexpr VkImageUsageFlags kWork = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    for (Image& f : frames_)
        add(f, extent_, format_, view, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            srgb ? VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT : 0);
    for (uint32_t l = first_; l < kLevels; l++) {
        for (Image& i : luma_[l]) add(i, luma_size_[l], VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM, kWork);
        add(flows_[l], flow_size_[l], VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT, kWork);
    }
    add(smooth_, {gw_, gh_}, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT, kWork);
    add(output_, extent_, srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        srgb ? VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT : 0);
    char buf[160];
    for (Image* i : all_) {
        VkFormatFeatureFlags need = 0;
        if (i->usage & VK_IMAGE_USAGE_SAMPLED_BIT) need |= VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
        if (i->usage & VK_IMAGE_USAGE_STORAGE_BIT) need |= VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
        VkFormatProperties fp;
        vkGetPhysicalDeviceFormatProperties(c->gpu, i->view_format, &fp);
        if ((fp.optimalTilingFeatures & need) != need) {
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
        if (VkResult r = vkCreateImage(c->device, &ii, nullptr, &i->image); r != VK_SUCCESS)
            return *why = std::string("vkCreateImage: ") + vk_result_name(r), false;
        VkMemoryRequirements req;
        vkGetImageMemoryRequirements(c->device, i->image, &req);
        bits &= req.memoryTypeBits;
        i->offset = (bytes_ + req.alignment - 1) / req.alignment * req.alignment;
        bytes_ = i->offset + req.size;
    }
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = bytes_;
    ai.memoryTypeIndex = memory_type(bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (ai.memoryTypeIndex == UINT32_MAX) return *why = "no memory type for all the images", false;
    if (VkResult r = vkAllocateMemory(c->device, &ai, nullptr, &memory_); r != VK_SUCCESS)
        return *why = std::string("vkAllocateMemory: ") + vk_result_name(r), false;
    for (Image* i : all_) {
        if (vkBindImageMemory(c->device, i->image, memory_, i->offset) != VK_SUCCESS) return *why = "vkBindImageMemory", false;
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        VkImageViewUsageCreateInfo usage{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
        usage.usage = i->usage & (VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
        if (i->flags & VK_IMAGE_CREATE_EXTENDED_USAGE_BIT) vi.pNext = &usage;
        vi.image = i->image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = i->view_format;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (VkResult r = vkCreateImageView(c->device, &vi, nullptr, &i->view); r != VK_SUCCESS)
            return *why = std::string("vkCreateImageView: ") + vk_result_name(r), false;
    }
    return true;
}

bool Mako::make_buffer(Buffer& b, VkDeviceSize size, const void* initial, std::string* why) {
    VkContext* c = vk();
    b.size = size;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    if (vkCreateBuffer(c->device, &bi, nullptr, &b.buffer) != VK_SUCCESS) return *why = "vkCreateBuffer", false;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(c->device, b.buffer, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    void* mapped = nullptr;
    if (ai.memoryTypeIndex == UINT32_MAX || vkAllocateMemory(c->device, &ai, nullptr, &b.memory) != VK_SUCCESS ||
        vkBindBufferMemory(c->device, b.buffer, b.memory, 0) != VK_SUCCESS ||
        vkMapMemory(c->device, b.memory, 0, size, 0, &mapped) != VK_SUCCESS)
        return *why = "no memory for a buffer", false;
    if (initial) memcpy(mapped, initial, size);
    else memset(mapped, 0, size);
    vkUnmapMemory(c->device, b.memory);
    return true;
}

bool Mako::build_buffers(std::string* why) {
    const VkPhysicalDeviceLimits& limits = vk()->props.limits;
    const uint32_t w = extent_.width, h = extent_.height;
    // The blend reads a byte per pixel of HUD map, two bit planes (Bloodframe fills the first) and two counters (zero)
    const VkDeviceSize mask_bytes = 4ull * ((w + 3) / 4 + 2 * ((w + 31) / 32)) * h;
    const VkDeviceSize guide_bytes = 5ull * gw_ * gh_ * sizeof(float);
    if (std::max(mask_bytes, guide_bytes) > limits.maxStorageBufferRange || limits.maxPushConstantsSize < sizeof(OwnParams))
        return *why = "the device's storage or push constant limits", false;
    return make_buffer(weights_buffer_, weights_.size() * sizeof(float), weights_.data(), why) &&
           make_buffer(guide_, guide_bytes, nullptr, why) && make_buffer(masks_, mask_bytes, nullptr, why) &&
           make_buffer(stats_, 8, nullptr, why);
}

bool Mako::build_sets(std::string* why) {
    VkContext* c = vk();
    set_count_ = 4 * kLevels + 4 + 2;
    const uint32_t own = 4 * kLevels + 4, blend = 2;
    VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, own + blend},
                                    {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2 * own + 4 * blend},
                                    {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 3 * own + 2 * blend}};
    VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pi.maxSets = set_count_;
    pi.poolSizeCount = 3;
    pi.pPoolSizes = sizes;
    if (vkCreateDescriptorPool(c->device, &pi, nullptr, &pool_) != VK_SUCCESS) return *why = "vkCreateDescriptorPool", false;
    bool ok = true;
    auto allocate = [&](VkDescriptorSetLayout layout) {
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = pool_;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &layout;
        VkDescriptorSet set = VK_NULL_HANDLE;
        ok &= vkAllocateDescriptorSets(c->device, &ai, &set) == VK_SUCCESS;
        return set;
    };
    auto image = [&](VkDescriptorSet set, uint32_t binding, VkDescriptorType type, VkImageView view) {
        if (!set) return;
        const VkDescriptorImageInfo info{type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ? VK_NULL_HANDLE : sampler_, view,
                                         VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet = set;
        w.dstBinding = binding;
        w.descriptorCount = 1;
        w.descriptorType = type;
        w.pImageInfo = &info;
        vkUpdateDescriptorSets(c->device, 1, &w, 0, nullptr);
    };
    auto buffer = [&](VkDescriptorSet set, uint32_t binding, const Buffer& b) {
        if (!set) return;
        const VkDescriptorBufferInfo info{b.buffer, 0, b.size};
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet = set;
        w.dstBinding = binding;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w.pBufferInfo = &info;
        vkUpdateDescriptorSets(c->device, 1, &w, 0, nullptr);
    };
    constexpr VkDescriptorType S = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, T = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    // Bloodframe's sets: the image written (may be none), up to three read, the guidance and HUD map buffers
    auto own_set = [&](const Image* dst, std::initializer_list<const Image*> read, const Buffer* guide, const Buffer* masks) {
        const VkDescriptorSet set = allocate(own_set_layout_);
        if (dst) image(set, 0, S, dst->view);
        uint32_t binding = 1;
        for (const Image* r : read) image(set, binding++, T, r->view);
        if (guide) buffer(set, 4, *guide);
        if (masks) buffer(set, 5, *masks);
        return set;
    };
    for (int cur = 0; cur < 2; cur++) {  // cur: the new real frame's parity; the one before it is the other
        const int prev = 1 - cur;
        for (uint32_t l = first_; l < kLevels; l++) {
            luma_sets_[l][cur] = own_set(&luma_[l][cur], {l == first_ ? &frames_[cur] : &luma_[l - 1][cur]}, nullptr, nullptr);
            // (the coarsest has no coarser prediction: an image is bound for the layout and never read)
            const Image* coarser = &flows_[l + 1 < kLevels ? l + 1 : first_];
            flow_sets_[l][cur] = own_set(&flows_[l], {&luma_[l][prev], &luma_[l][cur], coarser}, nullptr, nullptr);
        }
        mask_sets_[cur] = own_set(nullptr, {&frames_[prev], &frames_[cur], &smooth_}, nullptr, &masks_);
        const VkDescriptorSet set = blend_sets_[cur] = allocate(blend_set_layout_);
        image(set, 0, S, output_.view);
        buffer(set, 1, guide_);
        image(set, 2, T, frames_[prev].view);
        image(set, 3, T, frames_[cur].view);
        buffer(set, 4, weights_buffer_);
        buffer(set, 5, masks_);
        buffer(set, 6, stats_);
    }
    smooth_set_ = own_set(&smooth_, {&flows_[first_]}, nullptr, nullptr);
    guide_set_ = own_set(nullptr, {&smooth_}, &guide_, nullptr);
    if (!ok) return *why = "vkAllocateDescriptorSets", false;
    return true;
}

void Mako::record_init(VkCommandBuffer cmd) {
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

void Mako::own(VkCommandBuffer cmd, Pass pass, VkDescriptorSet set, VkExtent2D dst, VkExtent2D src, int mode, int radius,
               uint32_t columns, uint32_t rows) const {
    OwnParams p{};
    p.full[0] = static_cast<int32_t>(extent_.width);
    p.full[1] = static_cast<int32_t>(extent_.height);
    p.grid[0] = static_cast<int32_t>(gw_);
    p.grid[1] = static_cast<int32_t>(gh_);
    p.dst[0] = static_cast<int32_t>(dst.width);
    p.dst[1] = static_cast<int32_t>(dst.height);
    p.src[0] = static_cast<int32_t>(src.width);
    p.src[1] = static_cast<int32_t>(src.height);
    p.mode = mode;
    p.radius = radius;
    p.time = time_;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines_[pass]);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, own_layout_, 0, 1, &set, 0, nullptr);
    vkCmdPushConstants(cmd, own_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof p, &p);
    vkCmdDispatch(cmd, (columns + 7) / 8, (rows + 7) / 8, 1);
    sync(cmd);
}

// The new frame's pyramid (the one before keeps its own from its frame)
void Mako::record_shared(VkCommandBuffer cmd, uint64_t n) const {
    const int cur = static_cast<int>(n % 2);
    sync(cmd);  // (after the copy into the frame, and whatever read these images last)
    for (uint32_t l = first_; l < kLevels; l++) {
        const VkExtent2D src = l > first_ ? luma_size_[l - 1] : VkExtent2D{0, 0};
        own(cmd, kLuma, luma_sets_[l][cur], luma_size_[l], src, l == first_ ? 0 : 1, luma_taps_, luma_size_[l].width,
            luma_size_[l].height);
    }
}

// The motion between n - 1 and n, once for the pair, the HUD map, then the first picture
void Mako::record_generate(VkCommandBuffer cmd, uint64_t n) const {
    const int cur = static_cast<int>(n % 2);
    sync(cmd);
    for (uint32_t l = kLevels; l-- > first_;) {
        const int mode = l == kLevels - 1 ? 1 : l == 0 ? 2 : 0;  // 1: the coarsest's wide search; 2: refine at the same grid
        own(cmd, kFlow, flow_sets_[l][cur], flow_size_[l], luma_size_[l], mode, coarse_radius_, flow_size_[l].width,
            flow_size_[l].height);
    }
    own(cmd, kSmooth, smooth_set_, {gw_, gh_}, {0, 0}, 0, 0, gw_, gh_);
    own(cmd, kMask, mask_sets_[cur], {0, 0}, {0, 0}, 0, 0, (extent_.width + 31) / 32, extent_.height);
    record_again(cmd, n);
}

// A picture at the time set: its guidance, then the released blend (mode 2: its learned mixture)
void Mako::record_again(VkCommandBuffer cmd, uint64_t n) const {
    own(cmd, kGuide, guide_set_, {gw_, gh_}, {0, 0}, 0, 0, gw_, gh_);
    const BlendParams p{static_cast<int32_t>(extent_.width), static_cast<int32_t>(extent_.height),
                        static_cast<int32_t>(gw_ * gh_), 2, static_cast<int32_t>(gw_), static_cast<int32_t>(gh_),
                        static_cast<int32_t>(extent_.width), static_cast<int32_t>(extent_.height), time_};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines_[kBlend]);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, blend_layout_, 0, 1, &blend_sets_[n % 2], 0, nullptr);
    vkCmdPushConstants(cmd, blend_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof p, &p);
    vkCmdDispatch(cmd, (extent_.width + 7) / 8, (extent_.height + 7) / 8, 1);
    sync(cmd);  // (the next picture's guidance overwrites what this one read)
}

}  // namespace nvn::lsfg
