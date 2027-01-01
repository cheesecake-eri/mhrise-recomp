// FSR 1 al presentar (ver fsr.h). Todo en el hilo que presenta, con executor_mutex() tomado por quien llama.
//
// EASU (compute) reconstructs the picture into mid_; RCAS then goes straight into the swapchain image as a fragment
// pass (shaders/fsr_present.frag): the target stays compressed and on the tile, the render pass's clear is the black
// around the picture, and there's no out_ image, no full-screen clear and no copy. Where that can't run (a swapchain
// format other than RGBA8/BGRA8 UNORM, the shaders not built in, a driver that refuses the pipeline), the compute RCAS
// into out_ and the copy, as before.

#include "nnsdk/nvn/fsr.h"
#include "nnsdk/nvn/commands.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <unordered_map>

#include "nnsdk/nvn/flags.h"
#include "nnsdk/nvn/nvn.h"
#include "nnsdk/nvn/shaders/spirv.h"

namespace nvn::fsr {
namespace {

uint32_t as_uint(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

uint32_t find_memory(uint32_t bits, VkMemoryPropertyFlags props) {
    const VkPhysicalDeviceMemoryProperties& m = vk()->memory;
    for (uint32_t k = 0; k < m.memoryTypeCount; k++)
        if ((bits & (1u << k)) && (m.memoryTypes[k].propertyFlags & props) == props) return k;
    return UINT32_MAX;
}

constexpr uint32_t kSgsrConstants = 52;  // (bytes of shaders/sgsr_present.frag's push constants)

class Fsr {
public:
    bool record(VkCommandBuffer cmd, VkImageView src, VkExtent2D in, VkExtent2D viewport, VkImage dst, VkFormat format,
                VkExtent2D out, VkOffset2D at, VkExtent2D screen) {
        std::lock_guard lock(m_);
        if (failed_ || !src || NVN_FLAG("no_fsr")) return false;
        const bool unorm = format == VK_FORMAT_R8G8B8A8_UNORM || format == VK_FORMAT_B8G8R8A8_UNORM;
        if (!unorm || !setup()) return false;
        VkFramebuffer fb = present_ready(format) ? framebuffer(dst, format, screen) : VK_NULL_HANDLE;
        // SGSR 1 (<datos>/sgsr, live): one fragment pass from the game's picture straight into the swapchain image, no
        // EASU and no image between. Without the present pass (or its pipeline), FSR 1 as before
        if (fb && sgsr_ && NVN_FLAG("sgsr")) {
            draw_sgsr(cmd, fb, src, in, viewport, out, at, screen);
            return true;
        }
        if (!fb && format != VK_FORMAT_R8G8B8A8_UNORM) return false;  // (the copy needs the same format)
        if (!images(out, fb == VK_NULL_HANDLE)) return false;

        // Lo de antes en la cola (el frame del juego, el FSR del frame anterior que leía estas imágenes) antes que esto.
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0,
                             nullptr, 0, nullptr);

        // EASU: de src (in) a mid_ (out). Las constantes, como FsrEasuCon de ffx_fsr1.h.
        // con0 va con la zona que se escala (viewport) y el resto con el tamaño de la textura, como en FsrEasuCon.
        const float iw = static_cast<float>(in.width), ih = static_cast<float>(in.height);
        const float vw = static_cast<float>(viewport.width), vh = static_cast<float>(viewport.height);
        const float ow = static_cast<float>(out.width), oh = static_cast<float>(out.height);
        const uint32_t easu[16] = {as_uint(vw / ow), as_uint(vh / oh), as_uint(0.5f * vw / ow - 0.5f), as_uint(0.5f * vh / oh - 0.5f),
                                   as_uint(1.0f / iw), as_uint(1.0f / ih), as_uint(1.0f / iw), as_uint(-1.0f / ih),
                                   as_uint(-1.0f / iw), as_uint(2.0f / ih), as_uint(1.0f / iw), as_uint(2.0f / ih),
                                   as_uint(0.0f), as_uint(4.0f / ih), 0, 0};
        dispatch(cmd, easu_, src, mid_.view, easu, sizeof easu, out);
        // RCAS, con la nitidez en "stops" (0 = la máxima; 0,25 un poco menos, sin halos).
        const float sharpness = std::exp2(-0.25f);

        if (fb) {
            // Into the swapchain image: EASU's writes visible to the fragment shader (the render pass's own dependency
            // covers the image and what the caller recorded before)
            VkMemoryBarrier rw{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            rw.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            rw.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 1, &rw,
                                 0, nullptr, 0, nullptr);
            VkClearValue black{};
            VkRenderPassBeginInfo rb{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
            rb.renderPass = pass_for_.second;
            rb.framebuffer = fb;
            rb.renderArea = {{0, 0}, screen};
            rb.clearValueCount = 1;
            rb.pClearValues = &black;
            vkCmdBeginRenderPass(cmd, &rb, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, present_);
            const VkViewport vp{static_cast<float>(at.x), static_cast<float>(at.y), ow, oh, 0.0f, 1.0f};
            const VkRect2D sc{at, out};
            vkCmdSetViewport(cmd, 0, 1, &vp);
            vkCmdSetScissor(cmd, 0, 1, &sc);
            VkDescriptorImageInfo info{sampler_, mid_.view, VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w.dstBinding = 0;
            w.descriptorCount = 1;
            w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            w.pImageInfo = &info;
            push_(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, present_layout_, 0, 1, &w);
            struct {
                int32_t x, y, w, h;
                float sharpness;
            } pc{at.x, at.y, static_cast<int32_t>(out.width), static_cast<int32_t>(out.height), sharpness};
            vkCmdPushConstants(cmd, present_layout_, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof pc, &pc);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            vkCmdEndRenderPass(cmd);  // (leaves the image in TRANSFER_DST_OPTIMAL, as the caller had it)
            return true;
        }

        VkMemoryBarrier rw{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        rw.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        rw.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &rw, 0,
                             nullptr, 0, nullptr);
        const uint32_t rcas[4] = {as_uint(sharpness), 0, 0, 0};
        dispatch(cmd, rcas_, mid_.view, out_.view, rcas, sizeof rcas, out);
        rw.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &rw, 0, nullptr,
                             0, nullptr);
        if (out.width != screen.width || out.height != screen.height) {  // the black around the picture
            const VkClearColorValue clear{};
            const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCmdClearColorImage(cmd, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clear, 1, &range);
            VkMemoryBarrier ww{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            ww.srcAccessMask = ww.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &ww, 0, nullptr,
                                 0, nullptr);
        }
        VkImageCopy region{};
        region.srcSubresource = region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.extent = {out.width, out.height, 1};
        region.dstOffset = {at.x, at.y, 0};
        vkCmdCopyImage(cmd, out_.image, VK_IMAGE_LAYOUT_GENERAL, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
        return true;
    }

    // For the present that doesn't take the executor's lock: SGSR 1 set up for this format, and no target of another size
    // (what would have to wait for the GPU, or make a pipeline, is left to record() with the lock)
    bool direct_ready(VkFormat format, VkExtent2D screen) {
        std::lock_guard lock(m_);
        return direct_ready_locked(format, screen);
    }
    bool record_direct(VkCommandBuffer cmd, VkImageView src, VkExtent2D in, VkExtent2D viewport, VkImage dst, VkFormat format,
                       VkExtent2D out, VkOffset2D at, VkExtent2D screen) {
        std::lock_guard lock(m_);
        if (!src || !direct_ready_locked(format, screen)) return false;
        const VkFramebuffer fb = framebuffer(dst, format, screen);
        if (!fb) return false;
        draw_sgsr(cmd, fb, src, in, viewport, out, at, screen);
        return true;
    }

    // The swapchain's images are going away (window.cpp, with the queue idle): their views and framebuffers with them
    void forget_swapchain() {
        std::lock_guard lock(m_);
        VkContext* c = vk();
        for (auto& [image, t] : targets_) {
            vkDestroyFramebuffer(c->device, t.framebuffer, nullptr);
            vkDestroyImageView(c->device, t.view, nullptr);
        }
        targets_.clear();
    }

private:
    struct Image {
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
    };
    struct Pass {
        VkPipeline pipeline = VK_NULL_HANDLE;
    };

    bool direct_ready_locked(VkFormat format, VkExtent2D screen) const {
        if (failed_ || present_failed_ || !layout_ || !present_ || !sgsr_ || pass_for_.first != format || !NVN_FLAG("sgsr") ||
            NVN_FLAG("no_fsr") || NVN_FLAG("fsr_copy"))
            return false;
        for (const auto& [image, t] : targets_)
            if (t.extent.width != screen.width || t.extent.height != screen.height) return false;
        return true;
    }

    void draw_sgsr(VkCommandBuffer cmd, VkFramebuffer fb, VkImageView src, VkExtent2D in, VkExtent2D viewport, VkExtent2D out,
                   VkOffset2D at, VkExtent2D screen) {
        if (!sgsr_logged_) NVN_LOG("fsr: SGSR 1 (Snapdragon Game Super Resolution) straight into the swapchain\n");
        sgsr_logged_ = true;
        // (the render pass's first dependency covers the game's picture and what the caller recorded before)
        VkClearValue black{};
        VkRenderPassBeginInfo rb{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        rb.renderPass = pass_for_.second;
        rb.framebuffer = fb;
        rb.renderArea = {{0, 0}, screen};
        rb.clearValueCount = 1;
        rb.pClearValues = &black;
        vkCmdBeginRenderPass(cmd, &rb, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, sgsr_);
        const VkViewport vp{static_cast<float>(at.x), static_cast<float>(at.y), static_cast<float>(out.width),
                            static_cast<float>(out.height), 0.0f, 1.0f};
        const VkRect2D sc{at, out};
        vkCmdSetViewport(cmd, 0, 1, &vp);
        vkCmdSetScissor(cmd, 0, 1, &sc);
        VkDescriptorImageInfo info{sampler_, src, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstBinding = 0;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w.pImageInfo = &info;
        push_(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, sgsr_layout_, 0, 1, &w);
        const float iw = static_cast<float>(in.width), ih = static_cast<float>(in.height);
        // Settings → Display, with SGSR 1 chosen (live): sgsr_edge_threshold and sgsr_edge_cap, of 255, and
        // sgsr_edge_sharpness. Not there (0): Qualcomm's own values. The generated pictures come through here too, so they
        // match the real ones. (The shader adds up three differences of brightness for the threshold: past 510 nothing is
        // an edge. At 0 or less, flat areas would be, and it divides by their contrast.)
        static LiveNumber threshold("sgsr_edge_threshold"), sharpness("sgsr_edge_sharpness"), cap("sgsr_edge_cap");
        const float et = threshold.get(), es = sharpness.get(), ec = cap.get();
        struct {
            int32_t x, y, w, h;
            float tex[4];
            float scale[2];
            float edge[2];
            float cap;
        } pc{at.x, at.y, static_cast<int32_t>(out.width), static_cast<int32_t>(out.height), {1.0f / iw, 1.0f / ih, iw, ih},
             {static_cast<float>(viewport.width) / iw, static_cast<float>(viewport.height) / ih},
             {(et > 0.0f ? std::clamp(et, 0.1f, 510.0f) : 8.0f) / 255.0f, es > 0.0f ? std::clamp(es, 0.1f, 50.0f) : 2.0f},
             (ec > 0.0f ? std::clamp(ec, 1.0f, 255.0f) : 23.0f) / 255.0f};
        static_assert(sizeof pc == kSgsrConstants);
        vkCmdPushConstants(cmd, sgsr_layout_, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof pc, &pc);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRenderPass(cmd);  // (leaves the image in TRANSFER_DST_OPTIMAL, as the caller had it)
    }

    bool fail(const char* why) {
        NVN_LOG("fsr: %s; se escala con el blit de siempre\n", why);
        failed_ = true;
        return false;
    }

    bool setup() {
        if (layout_) return true;
        VkContext* c = vk();
        if (!c->push_descriptor) return fail("sin VK_KHR_push_descriptor");
        push_ = reinterpret_cast<PFN_vkCmdPushDescriptorSetKHR>(vkGetDeviceProcAddr(c->device, "vkCmdPushDescriptorSetKHR"));
        if (!push_) return fail("sin vkCmdPushDescriptorSetKHR");
        VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        si.magFilter = si.minFilter = VK_FILTER_LINEAR;
        si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (vkCreateSampler(c->device, &si, nullptr, &sampler_) != VK_SUCCESS) return fail("vkCreateSampler");
        const VkDescriptorSetLayoutBinding b[2] = {
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
        VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dl.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
        dl.bindingCount = 2;
        dl.pBindings = b;
        if (vkCreateDescriptorSetLayout(c->device, &dl, nullptr, &set_layout_) != VK_SUCCESS)
            return fail("vkCreateDescriptorSetLayout");
        const VkPushConstantRange pc{VK_SHADER_STAGE_COMPUTE_BIT, 0, 64};
        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount = 1;
        pl.pSetLayouts = &set_layout_;
        pl.pushConstantRangeCount = 1;
        pl.pPushConstantRanges = &pc;
        if (vkCreatePipelineLayout(c->device, &pl, nullptr, &layout_) != VK_SUCCESS) return fail("vkCreatePipelineLayout");
        // En FP16 si el dispositivo lo tiene (shaderFloat16 y shaderInt16, que vk.cpp enciende si están): el Adreno 650 hace
        // el doble de FP16 por ciclo y el EASU es casi todo aritmética. <datos>/fsr_fp32 (al arrancar): los de FP32.
        bool half = vk()->shader_float16 && !NVN_FLAG("fsr_fp32");
        if (half && !(pipeline(easu_, k_fsr_easu_h_spv, sizeof k_fsr_easu_h_spv) &&
                      pipeline(rcas_, k_fsr_rcas_h_spv, sizeof k_fsr_rcas_h_spv)))
            half = false;
        if (!half &&
            (!pipeline(easu_, k_fsr_easu_spv, sizeof k_fsr_easu_spv) || !pipeline(rcas_, k_fsr_rcas_spv, sizeof k_fsr_rcas_spv)))
            return fail("no se crearon sus pipelines");
        NVN_LOG("fsr: listo (EASU + RCAS, %s)\n", half ? "FP16" : "FP32");
        return true;
    }

    bool pipeline(Pass& pass, const uint32_t* code, size_t size) {
        VkContext* c = vk();
        VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        mi.codeSize = size;
        mi.pCode = code;
        VkShaderModule module;
        if (vkCreateShaderModule(c->device, &mi, nullptr, &module) != VK_SUCCESS) return false;
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = module;
        ci.stage.pName = "main";
        ci.layout = layout_;
        const VkResult r = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &ci, nullptr, &pass.pipeline);
        vkDestroyShaderModule(c->device, module, nullptr);
        return r == VK_SUCCESS;
    }

    bool image(Image& img, VkExtent2D extent, VkImageUsageFlags usage) {
        VkContext* c = vk();
        VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = VK_FORMAT_R8G8B8A8_UNORM;
        ii.extent = {extent.width, extent.height, 1};
        ii.mipLevels = ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_OPTIMAL;
        ii.usage = usage;
        ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (vkCreateImage(c->device, &ii, nullptr, &img.image) != VK_SUCCESS) return false;
        VkMemoryRequirements req;
        vkGetImageMemoryRequirements(c->device, img.image, &req);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = find_memory(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (ai.memoryTypeIndex == UINT32_MAX || vkAllocateMemory(c->device, &ai, nullptr, &img.memory) != VK_SUCCESS ||
            vkBindImageMemory(c->device, img.image, img.memory, 0) != VK_SUCCESS)
            return false;
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = img.image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = VK_FORMAT_R8G8B8A8_UNORM;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        return vkCreateImageView(c->device, &vi, nullptr, &img.view) == VK_SUCCESS;
    }

    // The intermediate images, the picture's size: mid_ always, out_ only for the copy path. Made again when the
    // picture's size changes (the aspect ratio setting, a new window); before, a change turned FSR off for good.
    bool images(VkExtent2D out, bool need_out) {
        const bool same = mid_.image && extent_.width == out.width && extent_.height == out.height;
        if (same && (!need_out || out_.image)) return true;
        VkContext* c = vk();
        if (!same && mid_.image) {
            vk_submit_drain();
            vkDeviceWaitIdle(c->device);  // (rare. The GPU may still read the old ones)
            destroy(mid_);
            destroy(out_);
        }
        if (!mid_.image && !image(mid_, out, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT))
            return fail("no se crearon sus imágenes");
        if (need_out && !out_.image && !image(out_, out, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT))
            return fail("no se crearon sus imágenes");
        extent_ = out;
        pending_layout_ = true;
        return true;
    }

    void destroy(Image& img) {
        VkContext* c = vk();
        if (img.view) vkDestroyImageView(c->device, img.view, nullptr);
        if (img.image) vkDestroyImage(c->device, img.image, nullptr);
        if (img.memory) vkFreeMemory(c->device, img.memory, nullptr);
        img = {};
    }

    // The present pass for this swapchain format: its render pass, layout and pipeline, made the first time
    bool present_ready(VkFormat format) {
#ifndef HAVE_fsr_present_frag_SPV
        (void)format;
        return false;
#else
        if (present_failed_ || NVN_FLAG("fsr_copy")) return false;
        if (present_ && pass_for_.first == format) return true;
        VkContext* c = vk();
        if (present_) {  // (another format: rare)
            vk_submit_drain();
            vkDeviceWaitIdle(c->device);
            vkDestroyPipeline(c->device, present_, nullptr);
            if (sgsr_) vkDestroyPipeline(c->device, sgsr_, nullptr);
            vkDestroyRenderPass(c->device, pass_for_.second, nullptr);
            present_ = sgsr_ = VK_NULL_HANDLE;
            pass_for_ = {};
            for (auto& [image, t] : targets_) {
                vkDestroyFramebuffer(c->device, t.framebuffer, nullptr);
                vkDestroyImageView(c->device, t.view, nullptr);
            }
            targets_.clear();
        }
        auto no = [&](const char* why) {
            NVN_LOG("fsr: present pass not available (%s): RCAS and a copy\n", why);
            present_failed_ = true;
            return false;
        };
        if (!present_layout_) {
            const VkDescriptorSetLayoutBinding b{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT,
                                                 nullptr};
            VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            dl.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
            dl.bindingCount = 1;
            dl.pBindings = &b;
            if (vkCreateDescriptorSetLayout(c->device, &dl, nullptr, &present_set_layout_) != VK_SUCCESS)
                return no("vkCreateDescriptorSetLayout");
            const VkPushConstantRange pc{VK_SHADER_STAGE_FRAGMENT_BIT, 0, 20};
            VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            pl.setLayoutCount = 1;
            pl.pSetLayouts = &present_set_layout_;
            pl.pushConstantRangeCount = 1;
            pl.pPushConstantRanges = &pc;
            if (vkCreatePipelineLayout(c->device, &pl, nullptr, &present_layout_) != VK_SUCCESS)
                return no("vkCreatePipelineLayout");
        }
        // Cleared to black (the bars), kept, and left for the caller's HUD copy and present barrier
        VkAttachmentDescription a{};
        a.format = format;
        a.samples = VK_SAMPLE_COUNT_1_BIT;
        a.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        a.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        a.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        a.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        a.finalLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        VkAttachmentReference ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkSubpassDescription sub{};
        sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.colorAttachmentCount = 1;
        sub.pColorAttachments = &ref;
        VkSubpassDependency deps[2]{};
        deps[0].srcSubpass = VK_SUBPASS_EXTERNAL;
        deps[0].dstSubpass = 0;
        deps[0].srcStageMask = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;  // (the acquire's wait, and the caller's barrier)
        deps[0].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        deps[0].srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        deps[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
        deps[1].srcSubpass = 0;
        deps[1].dstSubpass = VK_SUBPASS_EXTERNAL;
        deps[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        deps[1].dstStageMask = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;  // (the HUD's copy or blend, the next EASU over mid_)
        deps[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
        deps[1].dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        VkRenderPassCreateInfo rp{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
        rp.attachmentCount = 1;
        rp.pAttachments = &a;
        rp.subpassCount = 1;
        rp.pSubpasses = &sub;
        rp.dependencyCount = 2;
        rp.pDependencies = deps;
        VkRenderPass pass;
        if (vkCreateRenderPass(c->device, &rp, nullptr, &pass) != VK_SUCCESS) return no("vkCreateRenderPass");

        VkShaderModule modules[2]{};
        const uint32_t* code[2] = {k_fsr_present_vert_spv, k_fsr_present_frag_spv};
        const size_t size[2] = {sizeof k_fsr_present_vert_spv, sizeof k_fsr_present_frag_spv};
        for (int k = 0; k < 2; k++) {
            VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            mi.codeSize = size[k];
            mi.pCode = code[k];
            if (vkCreateShaderModule(c->device, &mi, nullptr, &modules[k]) != VK_SUCCESS) {
                if (modules[0]) vkDestroyShaderModule(c->device, modules[0], nullptr);
                vkDestroyRenderPass(c->device, pass, nullptr);
                return no("vkCreateShaderModule");
            }
        }
        VkPipelineShaderStageCreateInfo stages[2] = {{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO},
                                                     {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}};
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = modules[0];
        stages[0].pName = "main";
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = modules[1];
        stages[1].pName = "main";
        VkPipelineVertexInputStateCreateInfo vin{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineViewportStateCreateInfo vs{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        vs.viewportCount = vs.scissorCount = 1;
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineColorBlendAttachmentState blend{};
        blend.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT |
                               VK_COLOR_COMPONENT_A_BIT;
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        cb.attachmentCount = 1;
        cb.pAttachments = &blend;
        const VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        ds.dynamicStateCount = 2;
        ds.pDynamicStates = dyn;
        VkGraphicsPipelineCreateInfo gi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        gi.stageCount = 2;
        gi.pStages = stages;
        gi.pVertexInputState = &vin;
        gi.pInputAssemblyState = &ia;
        gi.pViewportState = &vs;
        gi.pRasterizationState = &rs;
        gi.pMultisampleState = &ms;
        gi.pColorBlendState = &cb;
        gi.pDynamicState = &ds;
        gi.layout = present_layout_;
        gi.renderPass = pass;
        const VkResult r = vkCreateGraphicsPipelines(c->device, VK_NULL_HANDLE, 1, &gi, nullptr, &present_);
        if (r != VK_SUCCESS) {
            for (VkShaderModule m : modules) vkDestroyShaderModule(c->device, m, nullptr);
            present_ = VK_NULL_HANDLE;
            vkDestroyRenderPass(c->device, pass, nullptr);
            return no("vkCreateGraphicsPipelines");
        }
#ifdef HAVE_sgsr_present_frag_SPV
        // SGSR 1's pass: the same triangle and render pass, its own fragment shader and constants. One that
        // doesn't build leaves SGSR off (FSR 1 instead), the rest as it is
        if (!sgsr_layout_) {
            const VkPushConstantRange pc{VK_SHADER_STAGE_FRAGMENT_BIT, 0, kSgsrConstants};
            VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            pl.setLayoutCount = 1;
            pl.pSetLayouts = &present_set_layout_;
            pl.pushConstantRangeCount = 1;
            pl.pPushConstantRanges = &pc;
            if (vkCreatePipelineLayout(c->device, &pl, nullptr, &sgsr_layout_) != VK_SUCCESS) sgsr_layout_ = VK_NULL_HANDLE;
        }
        VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smi.codeSize = sizeof k_sgsr_present_frag_spv;
        smi.pCode = k_sgsr_present_frag_spv;
        VkShaderModule sgsr_module = VK_NULL_HANDLE;
        if (sgsr_layout_ && vkCreateShaderModule(c->device, &smi, nullptr, &sgsr_module) == VK_SUCCESS) {
            stages[1].module = sgsr_module;
            gi.layout = sgsr_layout_;
            if (vkCreateGraphicsPipelines(c->device, VK_NULL_HANDLE, 1, &gi, nullptr, &sgsr_) != VK_SUCCESS) {
                sgsr_ = VK_NULL_HANDLE;
                NVN_LOG("fsr: SGSR 1's pipeline didn't build: FSR 1 instead\n");
            }
            vkDestroyShaderModule(c->device, sgsr_module, nullptr);
        }
#endif
        for (VkShaderModule m : modules) vkDestroyShaderModule(c->device, m, nullptr);
        pass_for_ = {format, pass};
        NVN_LOG("fsr: RCAS straight into the swapchain (format %d)\n", format);
        return true;
#endif
    }

    // The swapchain image as a target: a view and a framebuffer the first time it's seen
    VkFramebuffer framebuffer(VkImage image, VkFormat format, VkExtent2D screen) {
        auto it = targets_.find(image);
        if (it != targets_.end() && it->second.extent.width == screen.width && it->second.extent.height == screen.height)
            return it->second.framebuffer;
        VkContext* c = vk();
        if (it != targets_.end()) {  // (a size the forget didn't see: shouldn't happen)
            vk_submit_drain();
            vkDeviceWaitIdle(c->device);
            vkDestroyFramebuffer(c->device, it->second.framebuffer, nullptr);
            vkDestroyImageView(c->device, it->second.view, nullptr);
            targets_.erase(it);
        }
        Target t;
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = format;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (vkCreateImageView(c->device, &vi, nullptr, &t.view) != VK_SUCCESS) return VK_NULL_HANDLE;
        VkFramebufferCreateInfo fi{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fi.renderPass = pass_for_.second;
        fi.attachmentCount = 1;
        fi.pAttachments = &t.view;
        fi.width = screen.width;
        fi.height = screen.height;
        fi.layers = 1;
        if (vkCreateFramebuffer(c->device, &fi, nullptr, &t.framebuffer) != VK_SUCCESS) {
            vkDestroyImageView(c->device, t.view, nullptr);
            return VK_NULL_HANDLE;
        }
        t.extent = screen;
        targets_[image] = t;
        return t.framebuffer;
    }

    void dispatch(VkCommandBuffer cmd, const Pass& pass, VkImageView src, VkImageView dst, const void* constants,
                  uint32_t size, VkExtent2D out) {
        if (pending_layout_) {  // la primera vez: de UNDEFINED a GENERAL
            pending_layout_ = false;
            VkImageMemoryBarrier b[2] = {{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER}, {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER}};
            const uint32_t count = out_.image ? 2 : 1;  // (out_ only for the copy path)
            for (uint32_t k = 0; k < count; k++) {
                b[k].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
                b[k].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                b[k].newLayout = VK_IMAGE_LAYOUT_GENERAL;
                b[k].srcQueueFamilyIndex = b[k].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b[k].image = k ? out_.image : mid_.image;
                b[k].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            }
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0,
                                 nullptr, count, b);
        }
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pass.pipeline);
        VkDescriptorImageInfo in{sampler_, src, VK_IMAGE_LAYOUT_GENERAL}, store{VK_NULL_HANDLE, dst, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet w[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
        w[0].dstBinding = 0;
        w[0].descriptorCount = 1;
        w[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w[0].pImageInfo = &in;
        w[1].dstBinding = 1;
        w[1].descriptorCount = 1;
        w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        w[1].pImageInfo = &store;
        push_(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 2, w);
        vkCmdPushConstants(cmd, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, size, constants);
        vkCmdDispatch(cmd, (out.width + 15) / 16, (out.height + 15) / 16, 1);  // 64 hilos, 16x16 píxeles cada grupo
    }

    struct Target {
        VkImageView view = VK_NULL_HANDLE;
        VkFramebuffer framebuffer = VK_NULL_HANDLE;
        VkExtent2D extent{};
    };

    std::mutex m_;
    bool failed_ = false, pending_layout_ = false, present_failed_ = false;
    VkPipeline present_ = VK_NULL_HANDLE, sgsr_ = VK_NULL_HANDLE;
    VkPipelineLayout sgsr_layout_ = VK_NULL_HANDLE;
    bool sgsr_logged_ = false;
    VkDescriptorSetLayout present_set_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout present_layout_ = VK_NULL_HANDLE;
    std::pair<VkFormat, VkRenderPass> pass_for_{VK_FORMAT_UNDEFINED, VK_NULL_HANDLE};
    std::unordered_map<VkImage, Target> targets_;
    PFN_vkCmdPushDescriptorSetKHR push_ = nullptr;
    VkSampler sampler_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    Pass easu_, rcas_;
    Image mid_, out_;
    VkExtent2D extent_{};
};

Fsr g_fsr;

}  // namespace

bool record(VkCommandBuffer cmd, VkImageView src, VkExtent2D src_extent, VkExtent2D viewport, VkImage dst,
            VkFormat dst_format, VkExtent2D dst_extent, VkOffset2D dst_offset, VkExtent2D screen) {
    return g_fsr.record(cmd, src, src_extent, viewport, dst, dst_format, dst_extent, dst_offset, screen);
}

bool direct_ready(VkFormat dst_format, VkExtent2D screen) { return g_fsr.direct_ready(dst_format, screen); }
bool record_direct(VkCommandBuffer cmd, VkImageView src, VkExtent2D src_extent, VkExtent2D viewport, VkImage dst,
                   VkFormat dst_format, VkExtent2D dst_extent, VkOffset2D dst_offset, VkExtent2D screen) {
    return g_fsr.record_direct(cmd, src, src_extent, viewport, dst, dst_format, dst_extent, dst_offset, screen);
}
void forget_swapchain() { g_fsr.forget_swapchain(); }

}  // namespace nvn::fsr
