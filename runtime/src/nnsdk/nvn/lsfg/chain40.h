// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2025-2026 Eugenio Segala and contributors (MAKO)
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once
// Lossless Scaling's LSFG 4.0 (with the player's Lossless.dll, from Lossless Scaling 4.0 on its default Steam branch):
// a port of MAKO's unofficial LSFG 4.0 graph (eugeniosegala/MAKO, render-v5.9.0,
// engine/mako-backend/src/shaderchains/lsfg40.{hpp,cpp}, GPL-3.0-or-later) to raw Vulkan on our VkContext, as a
// Generator for the presenter. The DLL's shaders 401..432 are Direct3D bytecode, translated here (lsfg/dxbc.h: FP32).
//
// Per real frame n (record_shared): 401 copies the picture and builds a pyramid at the flow scale (402 past level 6);
// 416..421 extract features per level; 427..431 find the HUD (still pixels) at 1/2 and 1/4 of the flow; then
// coarse to fine, both ways (n - 1 to n and n to n - 1), motion (405..410, 432), its refinement on the finest three
// levels (411..415) and the blend weights (422..426); 403 the occlusion. Per picture (record_generate, record_again):
// 404 alone, at the time set, so 3x and 4x add one pass each. Same passes, image sizes and formats, bindings and
// dispatch sizes as MAKO; independent passes (a batch) go without a barrier between them, as there.

#include <deque>
#include <string>
#include <vector>

#include "nnsdk/nvn/lsfg/chain.h"
#include "nnsdk/nvn/lsfg/dll.h"
#include "nnsdk/nvn/lsfg/generator.h"
#include "nnsdk/nvn/vk.h"

namespace nvn::lsfg {

// The 32 pipelines, one per shader 401..432. Only vkCreate*: made on the background thread, like Pipelines.
class Pipelines40 {
public:
    Pipelines40() = default;
    Pipelines40(const Pipelines40&) = delete;
    Pipelines40& operator=(const Pipelines40&) = delete;  // (no destructor: it lives in a global, like Pipelines)
    // false (and nothing made) if a shader fails the audit, its bindings aren't LSFG 4.0's or the driver can't make it
    bool create(const Modules& modules, std::string* why);
    void destroy();
    bool ready() const { return !passes_.empty(); }
    const Pass& get(uint32_t id) const { return passes_.at(id - shader40::kFirst); }

private:
    std::vector<Pass> passes_;
};

class Chain40 final : public Generator {
public:
    Chain40() = default;
    Chain40(const Chain40&) = delete;
    Chain40& operator=(const Chain40&) = delete;
    ~Chain40() override { destroy(); }

    // For a window of that size and format and a flow scale (0.25, 0.5 or 1). One memory allocation. false with the
    // reason (and nothing made) if it fails, a GPU without format-less storage writes included.
    bool create(const Pipelines40& pipelines, VkExtent2D extent, VkFormat format, float flow, std::string* why);
    void destroy();

    const char* name() const override { return "LSFG 4.0"; }
    char kind() const override { return '4'; }
    bool initialized() const override { return initialized_; }
    void record_init(VkCommandBuffer cmd) override;
    const Image& input(uint64_t n) const override { return *inputs_[n % 2]; }
    const Image& output() const override { return *output_; }
    void record_shared(VkCommandBuffer cmd, uint64_t n) const override;
    void record_generate(VkCommandBuffer cmd, uint64_t n) const override;
    bool set_time(float t) override;
    void record_again(VkCommandBuffer cmd, uint64_t n) const override { record_generate(cmd, n); }

    VkExtent2D extent() const override { return extent_; }
    VkFormat format() const override { return format_; }
    float flow() const override { return flow_; }
    size_t images() const override { return all_.size(); }
    VkDeviceSize bytes() const override { return bytes_; }
    uint32_t sets() const override { return set_count_; }
    uint32_t levels() const { return levels_; }

private:
    // A pass as MAKO's graph lists it: its images in binding order, constants (prepass or output), groups, and how
    // many passes from this one on are independent (dispatched without a barrier between them)
    struct Spec {
        uint32_t id;
        std::vector<const Image*> sampled, storage;
        int ubo;  // -1 none, else the constants block (kPrepassBlock, kOutputBlock)
        VkExtent2D groups;
        uint32_t batch = 1;
    };
    struct Dispatch {
        const Pass* pass;
        VkDescriptorSet set;
        VkExtent2D groups;
        uint32_t batch;
    };
    static constexpr int kPrepassBlock = 0, kOutputBlock = 1;

    Image* make(VkExtent2D extent, VkFormat format, VkFormat view_format, VkImageUsageFlags usage,
                VkImageCreateFlags flags = 0);
    Image* internal(VkExtent2D extent, VkFormat format);
    bool build_images(std::string* why);
    bool build_constants(std::string* why);
    bool build_sets(const std::vector<Spec>* specs, std::string* why);  // specs[0..3]: prepass 0/1, output 0/1
    void run(VkCommandBuffer cmd, const std::vector<Dispatch>& list) const;
    void write_time(VkCommandBuffer cmd) const;

    const Pipelines40* pipelines_ = nullptr;
    VkExtent2D extent_{}, flow_extent_{};
    VkFormat format_ = VK_FORMAT_UNDEFINED;
    float flow_ = 0.25f, time_ = 0.5f;
    uint32_t levels_ = 0;
    bool initialized_ = false;

    std::deque<Image> store_;  // (stable addresses)
    std::vector<Image*> all_;
    VkDeviceMemory memory_ = VK_NULL_HANDLE;
    VkDeviceSize bytes_ = 0;
    VkBuffer ubo_ = VK_NULL_HANDLE;
    VkDeviceMemory ubo_memory_ = VK_NULL_HANDLE;
    VkDeviceSize ubo_stride_ = 0;
    VkSampler border_ = VK_NULL_HANDLE, edge_ = VK_NULL_HANDLE;  // MAKO's bnb (s0) and eab (s1)
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    uint32_t set_count_ = 0;

    Image* inputs_[2]{};  // the window's picture by parity, as the presenter copies it
    Image* output_ = nullptr;
    std::vector<Dispatch> prepass_[2], outputs_[2];  // by parity of the real frame
};

}  // namespace nvn::lsfg
