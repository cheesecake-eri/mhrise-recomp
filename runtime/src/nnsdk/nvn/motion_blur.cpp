// Motion blur (see motion_blur.h). On the executor's thread.

#include "nnsdk/nvn/motion_blur.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "nnsdk/nvn/commands.h"
#include "nnsdk/nvn/flags.h"
#include "nnsdk/nvn/nvn.h"
#include "nnsdk/nvn/shaders/spirv.h"

namespace nvn::motion_blur {
namespace {

constexpr uint32_t kTile = 16;  // (shaders/motion_blur.glsl)
constexpr VkFormat kFormat = VK_FORMAT_R16G16B16A16_SFLOAT;

struct Params {
    float reproject[16];
    float size[2];
    float scale, longest;
    int32_t radius, camera, debug, pad;
};
static_assert(sizeof(Params) == 96);

uint32_t find_memory(uint32_t bits, VkMemoryPropertyFlags props) {
    const VkPhysicalDeviceMemoryProperties& m = vk()->memory;
    for (uint32_t k = 0; k < m.memoryTypeCount; k++)
        if ((bits & (1u << k)) && (m.memoryTypes[k].propertyFlags & props) == props) return k;
    return UINT32_MAX;
}

bool invert(const double (&m)[16], double (&out)[16]) {  // Gauss-Jordan (row or column major: the same)
    double a[4][8];
    for (int r = 0; r < 4; r++)
        for (int c = 0; c < 4; c++) a[r][c] = m[r * 4 + c], a[r][c + 4] = r == c;
    for (int c = 0; c < 4; c++) {
        int best = c;
        for (int r = c + 1; r < 4; r++)
            if (std::fabs(a[r][c]) > std::fabs(a[best][c])) best = r;
        if (!(std::fabs(a[best][c]) > 1e-12)) return false;
        std::swap(a[best], a[c]);
        const double k = 1.0 / a[c][c];
        for (double& v : a[c]) v *= k;
        for (int r = 0; r < 4; r++)
            if (r != c)
                for (int j = 7; j >= 0; j--) a[r][j] -= a[r][c] * a[c][j];
    }
    for (int r = 0; r < 4; r++)
        for (int c = 0; c < 4; c++) out[r * 4 + c] = a[r][c + 4];
    return true;
}

class MotionBlur {
public:
    bool run(VkCommandBuffer cmd, const Scene& s) {
        static LiveNumber strength("motion_blur_strength");
        const float percent = strength.get() > 0 ? std::clamp(strength.get(), 1.0f, 100.0f) : 50.0f;
        if (failed_ || !s.velocity || !s.depth || !s.source || !s.target || !s.size.width || !s.size.height) return false;
        Params p{};
        if (!reprojection(s.camera, p.reproject)) return false;
        if (!setup() || !images(s.size)) return false;
        p.size[0] = static_cast<float>(s.size.width), p.size[1] = static_cast<float>(s.size.height);
        p.scale = percent / 100.0f * 0.5f;
        // To each side at most a sixteenth of the picture's height, in whole tiles (512 lines: 32 pixels)
        p.radius = static_cast<int32_t>(std::clamp((s.size.height + 128) / 256, 1u, 4u));
        p.longest = static_cast<float>(p.radius * kTile);
        p.camera = NVN_FLAG("motion_blur_camera");
        p.debug = NVN_FLAG("motion_blur_debug");

        if (pending_layout_) {  // the first time: from UNDEFINED to GENERAL
            pending_layout_ = false;
            VkImageMemoryBarrier b[3];
            for (int i = 0; i < 3; i++) {
                b[i] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
                b[i].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                b[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                b[i].newLayout = VK_IMAGE_LAYOUT_GENERAL;
                b[i].srcQueueFamilyIndex = b[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b[i].image = image_[i].image;
                b[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            }
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0,
                                 nullptr, 3, b);
        }
        const uint32_t tx = (s.size.width + kTile - 1) / kTile, ty = (s.size.height + kTile - 1) / kTile;
        const VkImageView motion = image_[0].view, tiles = image_[1].view, reach = image_[2].view;
        vkCmdPushConstants(cmd, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof p, &p);

        vkCmdFillBuffer(cmd, list_, 0, 4, 0);  // no tiles yet: groups {0, 1, 1}
        vkCmdFillBuffer(cmd, list_, 4, 8, 1);
        bind(cmd, 0, {s.velocity, s.depth}, {motion, tiles});
        vkCmdDispatch(cmd, tx, ty, 1);
        between(cmd);
        bind(cmd, 1, {tiles}, {reach});
        vkCmdDispatch(cmd, (tx + 7) / 8, (ty + 7) / 8, 1);
        between(cmd);
        bind(cmd, 2, {s.source, motion, reach}, {s.target});
        vkCmdDispatchIndirect(cmd, list_, 0);

        VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &b, 0, nullptr,
                             0, nullptr);
        return true;
    }

private:
    struct Image {
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
    };

    bool fail(const char* why) {
        NVN_LOG("motion blur: %s; the picture goes out without it\n", why);
        failed_ = true;
        return false;
    }

    static void between(VkCommandBuffer cmd) {
        VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, 0, 1, &b, 0, nullptr, 0,
                             nullptr);
    }

    // One layout for the three: 0-2 read, 3-4 written, 5 the list of tiles
    void bind(VkCommandBuffer cmd, int pass, std::initializer_list<VkImageView> read, std::initializer_list<VkImageView> written) {
        VkDescriptorImageInfo info[5];
        const VkDescriptorBufferInfo list{list_, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet w[6];
        uint32_t n = 0;
        auto add = [&](uint32_t binding, VkDescriptorType type) -> VkWriteDescriptorSet& {
            w[n] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w[n].dstBinding = binding;
            w[n].descriptorCount = 1;
            w[n].descriptorType = type;
            return w[n++];
        };
        uint32_t at = 0;
        for (VkImageView v : read) {
            info[at] = {sampler_, v, VK_IMAGE_LAYOUT_GENERAL};
            add(at, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER).pImageInfo = &info[at];
            at++;
        }
        at = 3;
        for (VkImageView v : written) {
            info[at] = {VK_NULL_HANDLE, v, VK_IMAGE_LAYOUT_GENERAL};
            add(at, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE).pImageInfo = &info[at];
            at++;
        }
        if (pass > 0) add(5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER).pBufferInfo = &list;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_[pass]);
        vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, n, w);
    }

    bool setup() {
        if (pipeline_[2]) return true;
        VkContext* c = vk();
        if (!c->push_descriptor) return fail("no VK_KHR_push_descriptor");
        VkFormatProperties fp;
        vkGetPhysicalDeviceFormatProperties(c->gpu, VK_FORMAT_B10G11R11_UFLOAT_PACK32, &fp);
        if (!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT)) return fail("the GPU can't write R11G11B10F from a shader");
        VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        si.magFilter = si.minFilter = VK_FILTER_LINEAR;
        si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (vkCreateSampler(c->device, &si, nullptr, &sampler_) != VK_SUCCESS) return fail("vkCreateSampler");
        VkDescriptorSetLayoutBinding b[6];
        for (uint32_t i = 0; i < 6; i++)
            b[i] = {i, i < 3 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : i < 5 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dl.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
        dl.bindingCount = 6;
        dl.pBindings = b;
        if (vkCreateDescriptorSetLayout(c->device, &dl, nullptr, &set_layout_) != VK_SUCCESS) return fail("vkCreateDescriptorSetLayout");
        const VkPushConstantRange pc{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Params)};
        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount = 1;
        pl.pSetLayouts = &set_layout_;
        pl.pushConstantRangeCount = 1;
        pl.pPushConstantRanges = &pc;
        if (vkCreatePipelineLayout(c->device, &pl, nullptr, &layout_) != VK_SUCCESS) return fail("vkCreatePipelineLayout");
        const struct { const uint32_t* code; size_t size; } code[3] = {{k_motion_velocity_spv, sizeof k_motion_velocity_spv},
                                                                       {k_motion_tiles_spv, sizeof k_motion_tiles_spv},
                                                                       {k_motion_blur_spv, sizeof k_motion_blur_spv}};
        for (int i = 0; i < 3; i++) {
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
            ci.layout = layout_;
            const VkResult r = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &ci, nullptr, &pipeline_[i]);
            vkDestroyShaderModule(c->device, module, nullptr);
            if (r != VK_SUCCESS) return fail("vkCreateComputePipelines");
        }
        return true;
    }

    bool allocate(const VkMemoryRequirements& req, VkDeviceMemory& memory) {
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = find_memory(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        return ai.memoryTypeIndex != UINT32_MAX && vkAllocateMemory(vk()->device, &ai, nullptr, &memory) == VK_SUCCESS;
    }

    // Each pixel's movement, and two of a texel per tile, for scenes up to this size (dynamic resolution draws smaller ones
    // into a part of them); made again when a bigger one comes.
    bool images(VkExtent2D size) {
        if (image_[0].image && size.width <= extent_.width && size.height <= extent_.height) return true;
        VkContext* c = vk();
        if (image_[0].image) {  // (rare: a new resolution. The GPU may still be using the old ones)
            vk_submit_drain();
            vkDeviceWaitIdle(c->device);
            for (Image& i : image_) {
                vkDestroyImageView(c->device, i.view, nullptr);
                vkDestroyImage(c->device, i.image, nullptr);
                vkFreeMemory(c->device, i.memory, nullptr);
                i = {};
            }
            vkDestroyBuffer(c->device, list_, nullptr);
            vkFreeMemory(c->device, list_memory_, nullptr);
            list_ = VK_NULL_HANDLE, list_memory_ = VK_NULL_HANDLE;
        }
        const VkExtent2D tiles{(size.width + kTile - 1) / kTile, (size.height + kTile - 1) / kTile};
        for (int i = 0; i < 3; i++) {
            const VkExtent2D e = i ? tiles : size;
            VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
            ii.imageType = VK_IMAGE_TYPE_2D;
            ii.format = kFormat;
            ii.extent = {e.width, e.height, 1};
            ii.mipLevels = ii.arrayLayers = 1;
            ii.samples = VK_SAMPLE_COUNT_1_BIT;
            ii.tiling = VK_IMAGE_TILING_OPTIMAL;
            ii.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
            if (vkCreateImage(c->device, &ii, nullptr, &image_[i].image) != VK_SUCCESS) return fail("vkCreateImage");
            VkMemoryRequirements req;
            vkGetImageMemoryRequirements(c->device, image_[i].image, &req);
            if (!allocate(req, image_[i].memory) || vkBindImageMemory(c->device, image_[i].image, image_[i].memory, 0) != VK_SUCCESS)
                return fail("no memory for its images");
            VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            vi.image = image_[i].image;
            vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vi.format = kFormat;
            vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            if (vkCreateImageView(c->device, &vi, nullptr, &image_[i].view) != VK_SUCCESS) return fail("vkCreateImageView");
        }
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = 16 + VkDeviceSize{tiles.width} * tiles.height * 4;
        bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if (vkCreateBuffer(c->device, &bi, nullptr, &list_) != VK_SUCCESS) return fail("vkCreateBuffer");
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(c->device, list_, &req);
        if (!allocate(req, list_memory_) || vkBindBufferMemory(c->device, list_, list_memory_, 0) != VK_SUCCESS)
            return fail("no memory for its list of tiles");
        extent_ = size;
        pending_layout_ = true;
        NVN_LOG("motion blur: ready at %ux%u\n", size.width, size.height);
        return true;
    }

    bool failed_ = false, pending_layout_ = false;
    VkSampler sampler_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkPipeline pipeline_[3] = {};
    Image image_[3];
    VkBuffer list_ = VK_NULL_HANDLE;
    VkDeviceMemory list_memory_ = VK_NULL_HANDLE;
    VkExtent2D extent_{};
};

MotionBlur g_motion_blur;

}  // namespace

bool wanted() { return NVN_FLAG("motion_blur"); }

// last * inverse(now), column major as GLSL's. In double: the world's coordinates are in the hundreds of metres and what
// is left is the movement of one frame. false: no camera there, or a cut (the middle of the picture, 10 m away, went
// most of a screen in a frame).
bool reprojection(const float* camera, float (&out)[16]) {
    double now[16], last[16], inverse[16], m[16];
    for (int i = 0; i < 16; i++) now[i] = camera[i], last[i] = camera[0x120 / 4 + i];
    for (int i = 0; i < 16; i++)
        if (!std::isfinite(now[i]) || !std::isfinite(last[i])) return false;
    if (!invert(now, inverse)) return false;
    for (int c = 0; c < 4; c++)
        for (int r = 0; r < 4; r++) {
            m[c * 4 + r] = 0;
            for (int k = 0; k < 4; k++) m[c * 4 + r] += last[k * 4 + r] * inverse[c * 4 + k];
        }
    const double d = 0.01;  // (reversed depth, near plane at 0.1 m)
    const double w = m[11] * d + m[15];
    if (!(w > 0) || std::fabs(m[8] * d + m[12]) > 0.8 * w || std::fabs(m[9] * d + m[13]) > 0.8 * w) return false;
    for (int i = 0; i < 16; i++) out[i] = static_cast<float>(m[i]);
    return true;
}

bool run(VkCommandBuffer cmd, const Scene& scene) { return g_motion_blur.run(cmd, scene); }

}  // namespace nvn::motion_blur
