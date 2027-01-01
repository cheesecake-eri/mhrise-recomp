// Frame generation from the game's own motion (see game_motion.h). keep() is the executor's thread's, the rest the
// presenter's: one lock for both. What they record goes to the same queue, a frame's keep() before what reads it.

#include "nnsdk/nvn/game_motion.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <iterator>
#include <mutex>
#include <vector>

#include "nnsdk/nvn/motion_blur.h"
#include "nnsdk/nvn/nvn.h"
#include "nnsdk/nvn/shaders/spirv.h"

namespace nvn::game_motion {
namespace {

constexpr uint64_t kNone = ~0ull;
// A picture is made from the last two frames at the latest two after they were drawn (the Presenter's own queue)
constexpr int kKept = 4;
constexpr uint64_t kRetireFrames = 120;  // until what a replaced size used goes: the GPU is long done with it
// The scene is copied in as sRGB (the copy converts it, for free) and read as it's stored
constexpr VkFormat kPicture = VK_FORMAT_R8G8B8A8_SRGB, kMotion = VK_FORMAT_R16G16B16A16_SFLOAT;

struct Params {  // shaders/game_motion.glsl
    float reproject[16];
    int32_t size[2], picture[2];
    float t;
    int32_t phase;
    uint32_t turn;
    int32_t pad;
};
static_assert(sizeof(Params) == 96);

enum Pass { kMotionPass, kPlace, kFill, kWarp, kPasses };

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
};
struct Kept {
    Image picture, motion;
    uint64_t frame = kNone;
};
struct Set {  // everything that depends on the sizes
    Kept kept[kKept];
    VkBuffer placed = VK_NULL_HANDLE;
    VkDeviceMemory placed_memory = VK_NULL_HANDLE;
    VkExtent2D size{}, picture{};
    uint32_t turn = 0;  // whose texels the next ones in `placed` are (shaders/game_motion.glsl)
    bool fresh = true;  // (its images still to leave UNDEFINED)
};

class GameMotion {
public:
    void keep(VkCommandBuffer cmd, uint64_t frame, const Scene& s) {
        std::lock_guard lock(m_);
        std::erase_if(retired_, [&](const Retired& r) {
            if (frame - r.frame < kRetireFrames) return false;
            destroy(r.set);
            return true;
        });
        if (failed_ || !s.velocity || !s.depth || !s.picture || !s.size.width || !s.size.height || !s.picture_size.width ||
            !s.picture_size.height)
            return;
        Params p{};
        if (!motion_blur::reprojection(s.camera, p.reproject)) return;  // (a cut: nothing to go between)
        if (!setup() || !resize(s, frame)) return;
        Set& set = *set_;
        if (set.fresh) leave_undefined(cmd);
        Kept& k = set.kept[frame % kKept];
        k.frame = frame;
        p.size[0] = static_cast<int32_t>(s.size.width), p.size[1] = static_cast<int32_t>(s.size.height);

        VkImageBlit r{};
        r.srcSubresource = r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.srcOffsets[1] = r.dstOffsets[1] = {int32_t(s.picture_size.width), int32_t(s.picture_size.height), 1};
        vkCmdBlitImage(cmd, s.picture, VK_IMAGE_LAYOUT_GENERAL, k.picture.image, VK_IMAGE_LAYOUT_GENERAL, 1, &r, VK_FILTER_NEAREST);
        bind(cmd, kMotionPass, p, {s.velocity, s.depth}, k.motion.view);
        vkCmdDispatch(cmd, (s.size.width + 7) / 8, (s.size.height + 7) / 8, 1);
        barrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
    }

    bool has(uint64_t a, uint64_t b, VkExtent2D size) {
        std::lock_guard lock(m_);
        return there(a, b, size);
    }

    bool generate(VkCommandBuffer cmd, uint64_t a, uint64_t b, VkImageView finished, VkImageView output, VkExtent2D size, float t) {
        std::lock_guard lock(m_);
        if (!there(a, b, size)) return false;
        Set& set = *set_;
        const Kept &ka = set.kept[a % kKept], &kb = set.kept[b % kKept];
        Params p{};
        p.size[0] = static_cast<int32_t>(set.size.width), p.size[1] = static_cast<int32_t>(set.size.height);
        p.picture[0] = static_cast<int32_t>(size.width), p.picture[1] = static_cast<int32_t>(size.height);
        p.t = std::clamp(t, 0.0f, 1.0f);
        const uint32_t x = (set.size.width + 7) / 8, y = (set.size.height + 7) / 8;
        const auto next = [&] {
            barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        };
        // (what made the last picture is done with the buffer)
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 0, nullptr);
        const VkDeviceSize texels = VkDeviceSize{set.size.width} * set.size.height;
        const uint32_t header[4] = {0, 1, 1, 0};
        vkCmdUpdateBuffer(cmd, set.placed, 0, sizeof header, header);
        p.turn = set.turn++ & 3;
        if (p.turn == 0) vkCmdFillBuffer(cmd, set.placed, sizeof header, texels * 4, 0);
        next();
        for (p.phase = 0; p.phase < 2; p.phase++) {
            bind(cmd, kPlace, p, {kb.motion.view}, VK_NULL_HANDLE);
            vkCmdDispatch(cmd, x, y, 1);
            barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT);
        }
        bind(cmd, kFill, p, {}, VK_NULL_HANDLE);
        vkCmdDispatchIndirect(cmd, set.placed, 0);
        next();
        bind(cmd, kWarp, p, {ka.picture.view, kb.picture.view, finished, ka.motion.view, kb.motion.view}, output);
        vkCmdDispatch(cmd, (size.width + 7) / 8, (size.height + 7) / 8, 1);
        return true;
    }

private:
    struct Retired {
        Set set;
        uint64_t frame;
    };

    bool fail(const char* why) {
        NVN_LOG("lsfg: the game's motion can't be used (%s): the motion search instead\n", why);
        failed_ = true;
        return false;
    }

    bool there(uint64_t a, uint64_t b, VkExtent2D size) const {
        return set_ && a != kNone && b == a + 1 && set_->kept[a % kKept].frame == a && set_->kept[b % kKept].frame == b &&
               set_->picture.width == size.width && set_->picture.height == size.height;
    }

    static void barrier(VkCommandBuffer cmd, VkPipelineStageFlags to, VkAccessFlags access) {
        VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        b.dstAccessMask = access;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, to, 0, 1, &b, 0, nullptr, 0,
                             nullptr);
    }

    // One layout for the four: 0-4 read, 5 the image written, 6 where the pixels are put and the list of the empty ones
    void bind(VkCommandBuffer cmd, Pass pass, const Params& p, std::initializer_list<VkImageView> read, VkImageView written) {
        VkDescriptorImageInfo info[6];
        const VkDescriptorBufferInfo placed{set_->placed, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet w[7];
        uint32_t n = 0;
        auto add = [&](uint32_t binding, VkDescriptorType type) -> VkWriteDescriptorSet& {
            w[n] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w[n].dstBinding = binding;
            w[n].descriptorCount = 1;
            w[n].descriptorType = type;
            return w[n++];
        };
        for (VkImageView v : read) {
            info[n] = {pass == kWarp && n < 2 ? picture_sampler_ : sampler_, v, VK_IMAGE_LAYOUT_GENERAL};
            const VkDescriptorImageInfo* at = &info[n];
            add(n, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER).pImageInfo = at;
        }
        if (written) {
            info[5] = {VK_NULL_HANDLE, written, VK_IMAGE_LAYOUT_GENERAL};
            add(5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE).pImageInfo = &info[5];
        }
        if (pass != kMotionPass) add(6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER).pBufferInfo = &placed;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_[pass]);
        vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, n, w);
        vkCmdPushConstants(cmd, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof p, &p);
    }

    bool setup() {
        if (pipeline_[kWarp]) return true;
        VkContext* c = vk();
        if (!c->push_descriptor) return fail("no VK_KHR_push_descriptor");
        VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        si.magFilter = si.minFilter = VK_FILTER_LINEAR;
        si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (vkCreateSampler(c->device, &si, nullptr, &sampler_) != VK_SUCCESS) return fail("vkCreateSampler");
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(c->gpu, VK_FORMAT_R8G8B8A8_UNORM, &fp);
        const VkBool32 cubic = c->filter_cubic && (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_CUBIC_BIT_EXT) != 0;
        if (cubic) si.magFilter = si.minFilter = VK_FILTER_CUBIC_EXT;  // (else the shader does it from five reads)
        if (vkCreateSampler(c->device, &si, nullptr, &picture_sampler_) != VK_SUCCESS) return fail("vkCreateSampler");
        VkDescriptorSetLayoutBinding b[7];
        for (uint32_t i = 0; i < 7; i++)
            b[i] = {i, i < 5 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : i < 6 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dl.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
        dl.bindingCount = 7;
        dl.pBindings = b;
        if (vkCreateDescriptorSetLayout(c->device, &dl, nullptr, &set_layout_) != VK_SUCCESS) return fail("vkCreateDescriptorSetLayout");
        const VkPushConstantRange pc{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Params)};
        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount = 1;
        pl.pSetLayouts = &set_layout_;
        pl.pushConstantRangeCount = 1;
        pl.pPushConstantRanges = &pc;
        if (vkCreatePipelineLayout(c->device, &pl, nullptr, &layout_) != VK_SUCCESS) return fail("vkCreatePipelineLayout");
        const struct { const uint32_t* code; size_t size; } code[kPasses] = {{k_gm_motion_spv, sizeof k_gm_motion_spv},
                                                                             {k_gm_place_spv, sizeof k_gm_place_spv},
                                                                             {k_gm_fill_spv, sizeof k_gm_fill_spv},
                                                                             {k_gm_warp_spv, sizeof k_gm_warp_spv}};
        for (int i = 0; i < kPasses; i++) {
            VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            mi.codeSize = code[i].size;
            mi.pCode = code[i].code;
            VkShaderModule module;
            if (vkCreateShaderModule(c->device, &mi, nullptr, &module) != VK_SUCCESS) return fail("vkCreateShaderModule");
            VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
            ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            ci.stage.module = module;
            ci.stage.pName = "main";
            const VkSpecializationMapEntry entry{0, 0, sizeof cubic};
            const VkSpecializationInfo spec{1, &entry, sizeof cubic, &cubic};
            if (i == kWarp) ci.stage.pSpecializationInfo = &spec;
            ci.layout = layout_;
            const VkResult r = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &ci, nullptr, &pipeline_[i]);
            vkDestroyShaderModule(c->device, module, nullptr);
            if (r != VK_SUCCESS) return fail("vkCreateComputePipelines");
        }
        return true;
    }

    static bool allocate(const VkMemoryRequirements& req, VkDeviceMemory& memory) {
        const VkPhysicalDeviceMemoryProperties& m = vk()->memory;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        for (uint32_t k = 0; k < m.memoryTypeCount; k++)
            if ((req.memoryTypeBits & (1u << k)) && (m.memoryTypes[k].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
                ai.memoryTypeIndex = k;
                return vkAllocateMemory(vk()->device, &ai, nullptr, &memory) == VK_SUCCESS;
            }
        return false;
    }

    static bool make(Image& i, VkExtent2D e, VkFormat format, VkImageUsageFlags usage) {
        VkDevice d = vk()->device;
        VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = format;
        ii.extent = {e.width, e.height, 1};
        ii.mipLevels = ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_OPTIMAL;
        ii.usage = usage | VK_IMAGE_USAGE_SAMPLED_BIT;
        const VkFormat both[2] = {VK_FORMAT_R8G8B8A8_SRGB, VK_FORMAT_R8G8B8A8_UNORM};
        VkImageFormatListCreateInfo fl{VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO};
        fl.viewFormatCount = 2, fl.pViewFormats = both;
        if (format == kPicture && vk()->image_format_list) ii.pNext = &fl;  // (or the driver can't keep it compressed)
        if (format == kPicture) ii.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
        if (vkCreateImage(d, &ii, nullptr, &i.image) != VK_SUCCESS) return false;
        VkMemoryRequirements req;
        vkGetImageMemoryRequirements(d, i.image, &req);
        if (!allocate(req, i.memory) || vkBindImageMemory(d, i.image, i.memory, 0) != VK_SUCCESS) return false;
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = i.image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = format == kPicture ? VK_FORMAT_R8G8B8A8_UNORM : format;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        return vkCreateImageView(d, &vi, nullptr, &i.view) == VK_SUCCESS;
    }

    static void destroy(const Image& i) {
        VkDevice d = vk()->device;
        vkDestroyImageView(d, i.view, nullptr);
        vkDestroyImage(d, i.image, nullptr);
        vkFreeMemory(d, i.memory, nullptr);
    }
    static void destroy(const Set& s) {
        for (const Kept& k : s.kept) destroy(k.picture), destroy(k.motion);
        vkDestroyBuffer(vk()->device, s.placed, nullptr);
        vkFreeMemory(vk()->device, s.placed_memory, nullptr);
    }

    // For exactly these sizes. Others (another resolution in the menu): a new set, and the old one kept until the GPU is done
    bool resize(const Scene& s, uint64_t frame) {
        if (set_ && set_->size.width == s.size.width && set_->size.height == s.size.height &&
            set_->picture.width == s.picture_size.width && set_->picture.height == s.picture_size.height)
            return true;
        if (set_) retired_.push_back({*set_, frame}), set_ = nullptr;
        if (retired_.size() > 2) return false;  // (the size changing all the time: dynamic resolution. The search then)
        Set n;
        n.size = s.size, n.picture = s.picture_size;
        bool ok = true;
        for (Kept& k : n.kept)
            ok = ok && make(k.picture, n.picture, kPicture, VK_IMAGE_USAGE_TRANSFER_DST_BIT) && make(k.motion, n.size, kMotion, VK_IMAGE_USAGE_STORAGE_BIT);
        if (ok) {
            VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            bi.size = 16 + VkDeviceSize{n.size.width} * n.size.height * 8;  // (its header, the texels, the list)
            bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            ok = vkCreateBuffer(vk()->device, &bi, nullptr, &n.placed) == VK_SUCCESS;
        }
        if (ok) {
            VkMemoryRequirements req;
            vkGetBufferMemoryRequirements(vk()->device, n.placed, &req);
            ok = allocate(req, n.placed_memory) && vkBindBufferMemory(vk()->device, n.placed, n.placed_memory, 0) == VK_SUCCESS;
        }
        if (!ok) return destroy(n), fail("no memory for its images");
        now_ = n;
        set_ = &now_;
        NVN_LOG("lsfg: the game's motion: scene %ux%u, picture %ux%u\n", n.size.width, n.size.height, n.picture.width, n.picture.height);
        return true;
    }

    void leave_undefined(VkCommandBuffer cmd) {
        VkImageMemoryBarrier b[2 * kKept];
        uint32_t n = 0;
        auto add = [&](const Image& i) {
            b[n] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            b[n].dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
            b[n].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            b[n].newLayout = VK_IMAGE_LAYOUT_GENERAL;
            b[n].srcQueueFamilyIndex = b[n].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b[n].image = i.image;
            b[n++].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        };
        for (const Kept& k : set_->kept) add(k.picture), add(k.motion);
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, n, b);
        set_->fresh = false;
    }

    std::mutex m_;
    bool failed_ = false;
    VkSampler sampler_ = VK_NULL_HANDLE, picture_sampler_ = VK_NULL_HANDLE;  // (the second: gm_warp's, for the two scenes)
    VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkPipeline pipeline_[kPasses] = {};
    Set now_;
    Set* set_ = nullptr;  // now_, once there is one
    std::vector<Retired> retired_;
};

GameMotion g_game_motion;
std::atomic<bool> g_wanted{false};

}  // namespace

void want(bool on) { g_wanted.store(on, std::memory_order_relaxed); }
bool wanted() { return g_wanted.load(std::memory_order_relaxed); }
void keep(VkCommandBuffer cmd, uint64_t frame, const Scene& scene) { g_game_motion.keep(cmd, frame, scene); }
bool has(uint64_t a, uint64_t b, VkExtent2D size) { return g_game_motion.has(a, b, size); }
bool generate(VkCommandBuffer cmd, uint64_t a, uint64_t b, VkImageView finished, VkImageView output, VkExtent2D size, float t) {
    return g_game_motion.generate(cmd, a, b, finished, output, size, t);
}

}  // namespace nvn::game_motion
