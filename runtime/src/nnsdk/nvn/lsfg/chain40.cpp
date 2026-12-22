// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2025-2026 Eugenio Segala and contributors (MAKO)
// SPDX-License-Identifier: GPL-3.0-or-later

// Port of MAKO's Lsfg40Graph (render-v5.9.0, engine/mako-backend/src/shaderchains/lsfg40.cpp) and of the LSFG 4.0
// part of its shader registry (the per-stage resource counts of model_resource_validation.cpp and the format-less write
// check of shader_registry.cpp). Changes from MAKO: raw Vulkan; the shaders from our DXBC translator (DXVK's, bindings
// in the order UBO, samplers, sampled images, storage images, which the audit reads back), not vkd3d-shader; one
// output (the presenter's image) whose time is written in the command buffer before each picture, not an output and a
// constants buffer per picture; a global memory barrier before each batch of independent passes rather than one per
// image; no split of the four-output stages into two pipelines (a measured gain on RADV, not tried on phones); SDR only.

#include "nnsdk/nvn/lsfg/chain40.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>

#include "nnsdk/nvn/nvn.h"

namespace nvn::lsfg {

namespace {

constexpr VkImageUsageFlags kInternalUsage =
    VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
constexpr VkFormat kColor = VK_FORMAT_R8G8B8A8_UNORM;
constexpr uint32_t kMaxLevels = 10, kRefinedLevels = 3;

// LSFG 4.0's 32-byte constant buffer (401 and 404)
struct Constants {
    int32_t input_offset[2];
    uint32_t advanced_color_kind, hdr_support;
    float resolution_inv_scale, timestamp;
    uint32_t padding[2];
};
static_assert(sizeof(Constants) == 32);

// What each shader binds once translated (MAKO's lsfg40Specs): sampled images, storage images, constant buffers and
// samplers; s1_only: it declares s1 alone (the clamping sampler), not s0 (the border one)
struct Contract {
    uint32_t id;
    uint8_t sampled, storage, ubo, samplers;
    bool s1_only;
};
constexpr Contract kContracts[] = {
    {401, 1, 8, 1, 1, true},  {402, 1, 3, 0, 1, true},  {403, 4, 2, 0, 2, false}, {404, 13, 1, 1, 2, false},
    {405, 9, 3, 0, 2, false}, {406, 3, 4, 0, 1, false}, {407, 4, 4, 0, 1, false}, {408, 4, 4, 0, 1, false},
    {409, 4, 4, 0, 1, false}, {410, 5, 1, 0, 2, false}, {411, 9, 4, 0, 2, false}, {412, 4, 4, 0, 1, false},
    {413, 4, 4, 0, 1, false}, {414, 4, 4, 0, 1, false}, {415, 5, 1, 0, 2, false}, {416, 1, 2, 0, 1, false},
    {417, 2, 2, 0, 1, false}, {418, 4, 2, 0, 1, false}, {419, 2, 4, 0, 1, false}, {420, 6, 4, 0, 1, false},
    {421, 4, 4, 0, 1, false}, {422, 10, 2, 0, 2, false}, {423, 2, 2, 0, 1, false}, {424, 2, 2, 0, 1, false},
    {425, 2, 2, 0, 1, false}, {426, 4, 2, 0, 2, false}, {427, 4, 2, 0, 1, false}, {428, 3, 2, 0, 1, false},
    {429, 2, 2, 0, 1, false}, {430, 2, 2, 0, 1, false}, {431, 2, 2, 0, 1, false}, {432, 4, 4, 0, 1, true},
};
static_assert(std::size(kContracts) == shader40::kLast - shader40::kFirst + 1);

const Contract& contract_of(uint32_t id) { return kContracts[id - shader40::kFirst]; }

uint32_t ceil_div(uint32_t value, uint32_t divisor) { return std::max(1u, (value + divisor - 1) / divisor); }

// The flow-scaled size at pyramid level l (ceil(flow / 2^l))
VkExtent2D level_extent(VkExtent2D flow, uint32_t level) {
    return {ceil_div(flow.width, 1u << level), ceil_div(flow.height, 1u << level)};
}

VkExtent2D scaled_extent(VkExtent2D flow, float scale) {
    return {std::max(1u, static_cast<uint32_t>(std::ceil(static_cast<float>(flow.width) * scale))),
            std::max(1u, static_cast<uint32_t>(std::ceil(static_cast<float>(flow.height) * scale)))};
}

VkExtent2D groups(VkExtent2D extent, uint32_t x, uint32_t y) { return {ceil_div(extent.width, x), ceil_div(extent.height, y)}; }

// The deepest level whose shorter side still spans two texels at the next level down, as Lossless Scaling sizes it
uint32_t pyramid_levels(VkExtent2D flow) {
    const uint32_t shorter = std::min(flow.width, flow.height);
    uint32_t levels = kMaxLevels;
    while (levels > 1 && ceil_div(shorter, 1u << (levels + 1)) < 2) levels--;
    return levels;
}

// 8-bit sRGB: the passes read the encoded values (as Lossless on Windows) through a UNORM view
VkFormat unorm_of(VkFormat f) {
    switch (f) {
        case VK_FORMAT_R8G8B8A8_SRGB: return VK_FORMAT_R8G8B8A8_UNORM;
        case VK_FORMAT_B8G8R8A8_SRGB: return VK_FORMAT_B8G8R8A8_UNORM;
        case VK_FORMAT_A8B8G8R8_SRGB_PACK32: return VK_FORMAT_A8B8G8R8_UNORM_PACK32;
        default: return f;
    }
}

uint32_t find_memory(uint32_t bits, VkMemoryPropertyFlags props) {
    const VkPhysicalDeviceMemoryProperties& m = vk()->memory;
    for (uint32_t k = 0; k < m.memoryTypeCount; k++)
        if ((bits & (1u << k)) && (m.memoryTypes[k].propertyFlags & props) == props) return k;
    return UINT32_MAX;
}

VkSampler make_sampler(VkSamplerAddressMode mode, VkCompareOp compare) {
    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.magFilter = si.minFilter = VK_FILTER_LINEAR;
    si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    si.addressModeU = si.addressModeV = si.addressModeW = mode;
    si.compareOp = compare;  // (no compareEnable: unused, as in MAKO)
    si.maxLod = VK_LOD_CLAMP_NONE;
    si.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    VkSampler s = VK_NULL_HANDLE;
    vkCreateSampler(vk()->device, &si, nullptr, &s);
    return s;
}

void barrier(VkCommandBuffer cmd) {
    VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &b, 0,
                         nullptr, 0, nullptr);
}

using Images = std::vector<const Image*>;

Images join(Images a, const Images& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

}  // namespace

// --- Pipelines ---

bool Pipelines40::create(const Modules& modules, std::string* why) {
    destroy();
    VkDevice device = vk()->device;
    auto fail = [&](std::string reason) {
        *why = std::move(reason);
        destroy();
        return false;
    };
    passes_.resize(shader40::kLast - shader40::kFirst + 1);
    for (uint32_t id = shader40::kFirst; id <= shader40::kLast; id++) {
        const Contract& k = contract_of(id);
        auto it = modules.find(id);
        if (it == modules.end()) return fail("no LSFG 4.0 shader " + std::to_string(id));
        std::string entry, reason;
        std::vector<int> bindings;
        if (!audit_module(it->second, false, &entry, &bindings, &reason))
            return fail("LSFG 4.0 shader " + std::to_string(id) + ": " + reason);
        Pass& pass = passes_[id - shader40::kFirst];
        pass.id = id;
        int count[4] = {};  // UBO, samplers, sampled, storage
        for (int b : bindings) {
            const auto type = static_cast<VkDescriptorType>(b);
            pass.types.push_back(type);
            count[type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ? 0
                  : type == VK_DESCRIPTOR_TYPE_SAMPLER      ? 1
                  : type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ? 2
                                                             : 3]++;
        }
        if (count[0] != k.ubo || count[1] != k.samplers || count[2] != k.sampled || count[3] != k.storage) {
            char buf[160];
            snprintf(buf, sizeof buf, "LSFG 4.0 shader %u binds %d/%d/%d/%d (UBO/samplers/sampled/storage), not %d/%d/%d/%d "
                     "(another Lossless Scaling version?)", id, count[0], count[1], count[2], count[3], k.ubo, k.samplers,
                     k.sampled, k.storage);
            return fail(buf);
        }

        VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        mi.codeSize = it->second.size() * 4;
        mi.pCode = it->second.data();
        VkShaderModule module = VK_NULL_HANDLE;
        if (VkResult r = vkCreateShaderModule(device, &mi, nullptr, &module); r != VK_SUCCESS)
            return fail("vkCreateShaderModule " + std::to_string(id) + ": " + vk_result_name(r));
        std::vector<VkDescriptorSetLayoutBinding> b(pass.types.size());
        for (size_t i = 0; i < b.size(); i++)
            b[i] = {static_cast<uint32_t>(i), pass.types[i], 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        li.bindingCount = static_cast<uint32_t>(b.size());
        li.pBindings = b.data();
        VkResult r = vkCreateDescriptorSetLayout(device, &li, nullptr, &pass.set_layout);
        if (r == VK_SUCCESS) {
            VkPipelineLayoutCreateInfo pi{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            pi.setLayoutCount = 1;
            pi.pSetLayouts = &pass.set_layout;
            r = vkCreatePipelineLayout(device, &pi, nullptr, &pass.layout);
        }
        if (r == VK_SUCCESS) {
            VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
            ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            ci.stage.module = module;
            ci.stage.pName = entry.c_str();
            ci.layout = pass.layout;
            r = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &ci, nullptr, &pass.pipeline);
        }
        vkDestroyShaderModule(device, module, nullptr);
        if (r != VK_SUCCESS || !pass.pipeline)
            return fail("LSFG 4.0 pipeline " + std::to_string(id) + ": " + vk_result_name(r));
    }
    return true;
}

void Pipelines40::destroy() {
    VkContext* c = vk();
    if (!c) return;
    for (Pass& p : passes_) {
        if (p.pipeline) vkDestroyPipeline(c->device, p.pipeline, nullptr);
        if (p.layout) vkDestroyPipelineLayout(c->device, p.layout, nullptr);
        if (p.set_layout) vkDestroyDescriptorSetLayout(c->device, p.set_layout, nullptr);
    }
    passes_.clear();
}

// --- Chain ---

Image* Chain40::make(VkExtent2D extent, VkFormat format, VkFormat view_format, VkImageUsageFlags usage,
                     VkImageCreateFlags flags) {
    Image& image = store_.emplace_back();
    image.extent = {std::max(1u, extent.width), std::max(1u, extent.height)};
    image.format = format;
    image.view_format = view_format;
    image.usage = usage;
    image.flags = flags;
    all_.push_back(&image);
    return &image;
}

Image* Chain40::internal(VkExtent2D extent, VkFormat format) { return make(extent, format, format, kInternalUsage); }

bool Chain40::create(const Pipelines40& pipelines, VkExtent2D extent, VkFormat format, float flow, std::string* why) {
    destroy();
    VkContext* c = vk();
    // Every LSFG 4.0 stage writes its storage images without a declared format
    VkPhysicalDeviceFeatures features{};
    vkGetPhysicalDeviceFeatures(c->gpu, &features);
    if (!features.shaderStorageImageWriteWithoutFormat) {
        *why = "the GPU can't write storage images without a format (shaderStorageImageWriteWithoutFormat)";
        return false;
    }
    if (!pipelines.ready()) {
        *why = "no LSFG 4.0 pipelines";
        return false;
    }
    pipelines_ = &pipelines;
    extent_ = extent;
    format_ = format;
    flow_ = flow;
    flow_extent_ = {std::max(1u, static_cast<uint32_t>(static_cast<float>(extent.width) * flow)),
                    std::max(1u, static_cast<uint32_t>(static_cast<float>(extent.height) * flow))};
    const VkExtent2D fl = flow_extent_;
    const uint32_t L = levels_ = pyramid_levels(fl);
    const uint32_t R = std::min(kRefinedLevels, L), M = L;

    // The window's picture, as the presenter copies it (sRGB read through a UNORM view), and the output: as the 3.x
    // chain's, sRGB too when the window is, with a UNORM view to write it, so the blit converts it as the real frame
    const VkFormat input_view = unorm_of(format);
    const bool srgb = input_view != format;
    for (Image*& in : inputs_)
        in = make(extent, format, input_view,
                  VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                  srgb ? VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT : 0);
    output_ = srgb ? make(extent, VK_FORMAT_R8G8B8A8_SRGB, kColor,
                          VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                          VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT)
                   : make(extent, kColor, kColor,
                          VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);

    // The graph's own images (MAKO's sizes and formats)
    Image* frame_copies[2] = {internal(extent, kColor), internal(extent, kColor)};
    std::vector<Image*> pyramid, features_all, global, motion_a, motion_b, refined_a, refined_b, blend_a0, blend_a1,
        blend_b0, blend_b1;
    for (uint32_t l = 0; l < L; l++) pyramid.push_back(internal(level_extent(fl, l), kColor));
    for (size_t p = 0; p < 2; p++)
        for (uint32_t l = 0; l < L; l++)
            for (size_t k = 0; k < 4; k++) features_all.push_back(internal(level_extent(fl, l + 2), kColor));
    for (size_t i = 0; i < 4; i++) global.push_back(internal(scaled_extent(fl, 0.5f), kColor));
    std::vector<std::vector<Image*>> scratch(L + 2), scratch_b(L + 2), feature_scratch(L);
    for (uint32_t u = 0; u < L + 2; u++)
        for (size_t k = 0; k < (u == 0 ? 6u : 8u); k++) scratch[u].push_back(internal(level_extent(fl, u + 1), kColor));
    for (uint32_t l = 0; l < L; l++)  // (feature level l writes eight images at level l + 2 of its own)
        for (size_t k = 0; k < 8; k++) feature_scratch[l].push_back(internal(level_extent(fl, l + 2), kColor));
    for (uint32_t u = 1; u < L + 2; u++)  // (motion uses scratch levels 1 to L + 1; the other way has its own)
        for (size_t k = 0; k < 8; k++) scratch_b[u].push_back(internal(level_extent(fl, u + 1), kColor));
    auto fill = [&](std::vector<Image*>& images, uint32_t levels, VkFormat f) {
        for (uint32_t l = 0; l < levels; l++) images.push_back(internal(level_extent(fl, l + 2), f));
    };
    fill(motion_a, L, VK_FORMAT_R16G16_SFLOAT);
    fill(motion_b, L, VK_FORMAT_R16G16_SFLOAT);
    fill(refined_a, R, VK_FORMAT_R16G16_SFLOAT);
    fill(refined_b, R, VK_FORMAT_R16G16_SFLOAT);
    fill(blend_a0, M, VK_FORMAT_R16_SFLOAT);
    fill(blend_a1, M, VK_FORMAT_R16_SFLOAT);
    fill(blend_b0, M, VK_FORMAT_R16_SFLOAT);
    fill(blend_b1, M, VK_FORMAT_R16_SFLOAT);
    Image* tail0 = internal(scaled_extent(fl, 0.25f), VK_FORMAT_R16_SFLOAT);
    Image* tail1 = internal(scaled_extent(fl, 0.25f), VK_FORMAT_R16_SFLOAT);
    // The HUD detection at half the flow: 431 writes both, 404 samples the mask by coordinate
    Image* ui_mask = internal(scaled_extent(fl, 0.5f), VK_FORMAT_R8_UNORM);
    Image* ui_history = internal(scaled_extent(fl, 0.5f), VK_FORMAT_R16_SFLOAT);
    // Unbound inputs (zero: never written) and outputs (sink: never read), at most a quarter of the flow
    const VkExtent2D helper = level_extent(fl, std::min(2u, L));
    Image* zero = internal(helper, kColor);
    Image* sink = internal(helper, kColor);
    Image* sink_b = internal(helper, kColor);

    if (!build_images(why) || !build_constants(why)) return destroy(), false;

    // The passes, as MAKO lists them
    auto feature = [&](size_t p, uint32_t l, size_t k) -> const Image* { return features_all.at((p * L + l) * 4 + k); };
    auto features4 = [&](size_t p, uint32_t l) {
        return Images{feature(p, l, 0), feature(p, l, 1), feature(p, l, 2), feature(p, l, 3)};
    };
    auto range = [](const std::vector<std::vector<Image*>>& set, uint32_t level, size_t first, size_t n) {
        Images out;
        for (size_t k = 0; k < n; k++) out.push_back(set.at(level).at(first + k));
        return out;
    };
    auto at = [&](const std::vector<Image*>& images, uint32_t level) -> const Image* {
        return level < images.size() ? images[level] : zero;
    };
    auto motion_groups = [&](uint32_t level) { return groups(level_extent(fl, level), 8, 4); };

    std::vector<Spec> specs[4];  // prepass 0, 1; output 0, 1
    for (size_t p = 0; p < 2; p++) {
        const size_t q = 1 - p;  // the real frame before
        std::vector<Spec>& passes = specs[p];
        // 401: the picture copied and the pyramid's levels 0-6; 402 past level 6
        Images outs{frame_copies[p]};
        for (uint32_t l = 0; l < 7; l++) outs.push_back(l < L ? pyramid[l] : sink);
        passes.push_back({401, {inputs_[p]}, outs, kPrepassBlock, groups(extent, 64, 64)});
        if (L > 7) {
            Images deeper;
            for (uint32_t l = 7; l < 10; l++) deeper.push_back(l < L ? pyramid[l] : sink);
            passes.push_back({402, {pyramid[6]}, deeper, -1, groups(fl, 512, 512)});
        }
        // Features per level: each level has its own scratch, so each of the six steps runs on every level at once
        {
            std::vector<Spec> steps[6];
            for (uint32_t i = 0; i < L; i++) {
                const uint32_t l = L - 1 - i;
                const VkExtent2D here = groups(level_extent(fl, l + 1), 8, 8), below = groups(level_extent(fl, l + 2), 8, 8);
                auto lower = [&](size_t first, size_t n) { return range(feature_scratch, l, first, n); };
                const Images edges = l == 0 ? Images{global[p * 2], global[p * 2 + 1]} : range(scratch, l, 4, 2);
                steps[0].push_back({416, {pyramid[l]}, range(scratch, l, 0, 2), -1, here});
                steps[1].push_back({417, range(scratch, l, 0, 2), range(scratch, l, 2, 2), -1, here});
                steps[2].push_back({418, range(scratch, l, 0, 4), edges, -1, here});
                steps[3].push_back({419, edges, lower(0, 4), -1, below});
                steps[4].push_back({420, join(edges, lower(0, 4)), lower(4, 4), -1, below});
                steps[5].push_back({421, lower(4, 4), features4(p, l), -1, below});
            }
            for (std::vector<Spec>& step : steps) {
                step.front().batch = static_cast<uint32_t>(step.size());
                passes.insert(passes.end(), step.begin(), step.end());
            }
        }
        // The HUD detection at 1/2 and 1/4 of the flow: it shares no image with the coarsest motion level, so with two
        // levels or more its five steps run beside that level's first five
        std::vector<Spec> ui;
        {
            const VkExtent2D half = groups(scaled_extent(fl, 0.5f), 8, 8), quarter = groups(scaled_extent(fl, 0.25f), 8, 8);
            ui.push_back({427, {global[q * 2], global[q * 2 + 1], global[p * 2], global[p * 2 + 1]}, range(scratch, 0, 0, 2),
                          -1, half});
            ui.push_back({428, join(range(scratch, 0, 0, 2), {ui_history}), range(scratch, 1, 2, 2), -1, quarter});
            ui.push_back({429, range(scratch, 1, 2, 2), range(scratch, 1, 0, 2), -1, quarter});
            ui.push_back({430, range(scratch, 1, 0, 2), range(scratch, 1, 2, 2), -1, quarter});
            ui.push_back({431, range(scratch, 1, 2, 2), {ui_mask, ui_history}, -1, half});
        }
        // Motion both ways, coarse to fine: A from the frame before to this one, B back. The two ways write no image in
        // common (B has its own scratch and sink), so each step of A runs beside the same step of B.
        for (uint32_t i = 0; i < L; i++) {
            const uint32_t l = L - 1 - i;
            auto direction = [&](bool forward) {
                const auto& set = forward ? scratch : scratch_b;
                auto r = [&](uint32_t level, size_t first, size_t n) { return range(set, level, first, n); };
                const Image* sink_here = forward ? sink : sink_b;
                const Images ordered = forward ? join(features4(q, l), features4(p, l)) : join(features4(p, l), features4(q, l));
                const auto& motion = forward ? motion_a : motion_b;
                const auto& refined = forward ? refined_a : refined_b;
                const auto& blend0 = forward ? blend_a0 : blend_b0;
                const auto& blend1 = forward ? blend_a1 : blend_b1;
                std::vector<Spec> out;
                out.push_back({405, join(ordered, {at(motion, l + 1)}), r(l + 1, 0, 3), -1, motion_groups(l + 2)});
                out.push_back({406, r(l + 1, 0, 3), r(l + 2, 0, 4), -1, motion_groups(l + 3)});
                out.push_back({407, r(l + 2, 0, 4), r(l + 2, 4, 4), -1, motion_groups(l + 3)});
                out.push_back({408, r(l + 2, 4, 4), r(l + 2, 0, 4), -1, motion_groups(l + 3)});
                out.push_back({409, r(l + 2, 0, 4), r(l + 2, 4, 4), -1, motion_groups(l + 3)});
                out.push_back({432, r(l + 2, 4, 4), r(l + 1, 0, 4), -1, motion_groups(l + 2)});
                out.push_back({410, join(r(l + 1, 0, 4), {at(motion, l + 1)}), {motion[l]}, -1, motion_groups(l + 2)});
                if (l < R) {
                    out.push_back({411, join(ordered, {at(refined, l + 1)}), r(l + 1, 0, 4), -1, motion_groups(l + 2)});
                    out.push_back({412, r(l + 1, 0, 4), r(l + 2, 0, 4), -1, motion_groups(l + 3)});
                    out.push_back({413, r(l + 2, 0, 4), r(l + 2, 4, 4), -1, motion_groups(l + 3)});
                    out.push_back({414, r(l + 2, 4, 4), r(l + 2, 0, 4), -1, motion_groups(l + 3)});
                    out.push_back({432, r(l + 2, 0, 4), r(l + 1, 0, 4), -1, motion_groups(l + 2)});
                    out.push_back({415, join(r(l + 1, 0, 4), {at(refined, l + 1)}), {refined[l]}, -1, motion_groups(l + 2)});
                }
                if (l < M) {
                    out.push_back({422, join(ordered, {motion[l], at(refined, l)}), r(l + 1, 0, 2), -1, motion_groups(l + 2)});
                    out.push_back({423, r(l + 1, 0, 2), r(l + 2, 0, 2), -1, motion_groups(l + 3)});
                    out.push_back({424, r(l + 2, 0, 2), r(l + 2, 2, 2), -1, motion_groups(l + 3)});
                    out.push_back({425, r(l + 2, 2, 2), r(l + 2, 0, 2), -1, motion_groups(l + 3)});
                    // (Lossless Scaling leaves this pass's second pair unbound)
                    out.push_back({432, join(r(l + 2, 0, 2), {zero, zero}), join(r(l + 1, 0, 2), {sink_here, sink_here}), -1,
                                   motion_groups(l + 2)});
                    out.push_back({426, join(r(l + 1, 0, 2), {at(blend0, l + 1), at(blend1, l + 1)}), {blend0[l], blend1[l]},
                                   -1, motion_groups(l + 2)});
                }
                return out;
            };
            const std::vector<Spec> forward = direction(true), backward = direction(false);
            const bool overlap_ui = i == 0 && L >= 2;
            for (size_t k = 0; k < forward.size(); k++) {
                const bool with_ui = overlap_ui && k < ui.size();
                passes.push_back(forward[k]);
                passes.back().batch = with_ui ? 3 : 2;
                passes.push_back(backward[k]);
                if (with_ui) passes.push_back(ui[k]);
            }
            if (i == 0 && !overlap_ui)
                passes.insert(passes.end() - static_cast<std::ptrdiff_t>(2 * forward.size()), ui.begin(), ui.end());
        }
        // The occlusion, at a quarter of the flow
        passes.push_back({403, {refined_a[0], refined_b[0], blend_a1[0], blend_b1[0]}, {tail0, tail1}, -1,
                          groups(extent, 64, 64)});
        // 404: the picture between the two frame copies
        specs[2 + p].push_back({404,
                                {frame_copies[q], frame_copies[p], motion_a[0], motion_b[0], refined_a[0], refined_b[0],
                                 blend_a0[0], blend_b0[0], blend_a1[0], blend_b1[0], tail0, tail1, ui_mask},
                                {output_}, kOutputBlock, groups(extent, 16, 16)});
    }
    if (!build_sets(specs, why)) return destroy(), false;
    return true;
}

bool Chain40::build_images(std::string* why) {
    VkContext* c = vk();
    char buf[192];
    auto has = [&](VkFormat f, VkFormatFeatureFlags need) {
        VkFormatProperties fp;
        vkGetPhysicalDeviceFormatProperties(c->gpu, f, &fp);
        return (fp.optimalTilingFeatures & need) == need;
    };
    for (Image* i : all_) {
        VkFormatFeatureFlags view_need = 0, image_need = 0;
        if (i->usage & VK_IMAGE_USAGE_SAMPLED_BIT)
            view_need |= VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
        if (i->usage & VK_IMAGE_USAGE_STORAGE_BIT) view_need |= VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
        if (i == output_) image_need |= VK_FORMAT_FEATURE_BLIT_SRC_BIT;
        if (i->usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT) image_need |= VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
        if (!has(i->view_format, view_need) || !has(i->format, image_need)) {
            snprintf(buf, sizeof buf, "format %d (view %d) can't be used for LSFG 4.0 here", i->format, i->view_format);
            *why = buf;
            return false;
        }
    }
    uint32_t bits = ~0u;
    bytes_ = 0;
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
            *why = buf;
            return false;
        }
        VkMemoryRequirements req;
        vkGetImageMemoryRequirements(c->device, i->image, &req);
        bits &= req.memoryTypeBits;
        i->offset = (bytes_ + req.alignment - 1) / req.alignment * req.alignment;
        bytes_ = i->offset + req.size;
    }
    // All in one allocation: Adreno's driver handles many small ones badly (gpu_memory.h)
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = bytes_;
    ai.memoryTypeIndex = find_memory(bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (ai.memoryTypeIndex == UINT32_MAX) return *why = "no memory type for every image", false;
    if (VkResult r = vkAllocateMemory(c->device, &ai, nullptr, &memory_); r != VK_SUCCESS) {
        snprintf(buf, sizeof buf, "vkAllocateMemory of %llu KB: %s", (unsigned long long)(bytes_ >> 10), vk_result_name(r));
        *why = buf;
        return false;
    }
    for (Image* i : all_) {
        if (VkResult r = vkBindImageMemory(c->device, i->image, memory_, i->offset); r != VK_SUCCESS)
            return *why = std::string("vkBindImageMemory: ") + vk_result_name(r), false;
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        VkImageViewUsageCreateInfo usage{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
        usage.usage = i->usage & (VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
        if (i->flags & VK_IMAGE_CREATE_EXTENDED_USAGE_BIT) vi.pNext = &usage;  // (the UNORM view of the sRGB output)
        vi.image = i->image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = i->view_format;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (VkResult r = vkCreateImageView(c->device, &vi, nullptr, &i->view); r != VK_SUCCESS)
            return *why = std::string("vkCreateImageView: ") + vk_result_name(r), false;
    }
    return true;
}

// Two blocks: the prepass's (401) and the output's (404, whose time write_time sets in the command buffer)
bool Chain40::build_constants(std::string* why) {
    VkContext* c = vk();
    const VkDeviceSize align = std::max<VkDeviceSize>(c->props.limits.minUniformBufferOffsetAlignment, 16);
    ubo_stride_ = (sizeof(Constants) + align - 1) / align * align;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = ubo_stride_ * 2;
    bi.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (VkResult r = vkCreateBuffer(c->device, &bi, nullptr, &ubo_); r != VK_SUCCESS)
        return *why = std::string("vkCreateBuffer: ") + vk_result_name(r), false;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(c->device, ubo_, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex =
        find_memory(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    void* mapped = nullptr;
    if (ai.memoryTypeIndex == UINT32_MAX || vkAllocateMemory(c->device, &ai, nullptr, &ubo_memory_) != VK_SUCCESS ||
        vkBindBufferMemory(c->device, ubo_, ubo_memory_, 0) != VK_SUCCESS ||
        vkMapMemory(c->device, ubo_memory_, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS)
        return *why = "no memory for the constants", false;
    Constants k{};  // SDR: advanced_color_kind and hdr_support 0
    k.resolution_inv_scale = 1.0f / flow_;
    k.timestamp = 0.5f;
    for (int block = 0; block < 2; block++) memcpy(static_cast<uint8_t*>(mapped) + block * ubo_stride_, &k, sizeof k);
    vkUnmapMemory(c->device, ubo_memory_);

    // s0: clamp to a transparent black border; s1: clamp to the edge (MAKO's bnb and eab)
    border_ = make_sampler(VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER, VK_COMPARE_OP_NEVER);
    edge_ = make_sampler(VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_COMPARE_OP_ALWAYS);
    if (!border_ || !edge_) return *why = "vkCreateSampler", false;
    return true;
}

bool Chain40::build_sets(const std::vector<Spec>* specs, std::string* why) {
    VkContext* c = vk();
    const Pipelines40& p = *pipelines_;
    // All the sets at once: the pool sized to them, then one allocation
    VkDescriptorPoolSize sizes[4] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 0}, {VK_DESCRIPTOR_TYPE_SAMPLER, 0},
                                     {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 0}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 0}};
    std::vector<VkDescriptorSetLayout> layouts;
    for (int list = 0; list < 4; list++)
        for (const Spec& s : specs[list]) {
            const Pass& pass = p.get(s.id);
            layouts.push_back(pass.set_layout);
            for (VkDescriptorType t : pass.types)
                for (VkDescriptorPoolSize& size : sizes)
                    if (size.type == t) size.descriptorCount++;
        }
    for (VkDescriptorPoolSize& size : sizes) size.descriptorCount = std::max(1u, size.descriptorCount);
    VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pi.maxSets = static_cast<uint32_t>(layouts.size());
    pi.poolSizeCount = 4;
    pi.pPoolSizes = sizes;
    if (VkResult r = vkCreateDescriptorPool(c->device, &pi, nullptr, &pool_); r != VK_SUCCESS)
        return *why = std::string("vkCreateDescriptorPool: ") + vk_result_name(r), false;
    std::vector<VkDescriptorSet> sets(layouts.size());
    VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dai.descriptorPool = pool_;
    dai.descriptorSetCount = static_cast<uint32_t>(sets.size());
    dai.pSetLayouts = layouts.data();
    if (VkResult r = vkAllocateDescriptorSets(c->device, &dai, sets.data()); r != VK_SUCCESS)
        return *why = std::string("vkAllocateDescriptorSets: ") + vk_result_name(r), false;
    set_count_ = static_cast<uint32_t>(sets.size());

    // Each binding by its type, in the order the shader declares them: constants, samplers (s0 the border one, s1 the
    // edge one; a shader with s1 alone gets the edge one), sampled images, storage images
    size_t next = 0;
    for (int list = 0; list < 4; list++) {
        std::vector<Dispatch>& out = list < 2 ? prepass_[list] : outputs_[list - 2];
        for (const Spec& s : specs[list]) {
            const Pass& pass = p.get(s.id);
            const VkDescriptorSet set = sets[next++];
            const size_t n = pass.types.size();
            std::vector<VkWriteDescriptorSet> writes(n, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET});
            std::vector<VkDescriptorImageInfo> images(n);
            VkDescriptorBufferInfo buffer{};
            size_t sampled = 0, storage = 0, samplers = 0, ubos = 0;
            bool ok = true;
            for (size_t b = 0; b < n && ok; b++) {
                VkWriteDescriptorSet& w = writes[b];
                w.dstSet = set;
                w.dstBinding = static_cast<uint32_t>(b);
                w.descriptorCount = 1;
                w.descriptorType = pass.types[b];
                w.pImageInfo = &images[b];
                switch (pass.types[b]) {
                    case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
                        ok = s.ubo >= 0 && ubos++ == 0;
                        buffer = {ubo_, static_cast<VkDeviceSize>(s.ubo < 0 ? 0 : s.ubo) * ubo_stride_, sizeof(Constants)};
                        w.pImageInfo = nullptr;
                        w.pBufferInfo = &buffer;
                        break;
                    case VK_DESCRIPTOR_TYPE_SAMPLER:
                        images[b].sampler = samplers == 0 && !contract_of(s.id).s1_only ? border_ : edge_;
                        samplers++;
                        break;
                    case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
                        ok = sampled < s.sampled.size();
                        if (ok) images[b] = {VK_NULL_HANDLE, s.sampled[sampled++]->view, VK_IMAGE_LAYOUT_GENERAL};
                        break;
                    case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
                        ok = storage < s.storage.size();
                        if (ok) images[b] = {VK_NULL_HANDLE, s.storage[storage++]->view, VK_IMAGE_LAYOUT_GENERAL};
                        break;
                    default: ok = false;
                }
            }
            if (!ok || sampled != s.sampled.size() || storage != s.storage.size() || (s.ubo >= 0) != (ubos == 1)) {
                char buf[160];
                snprintf(buf, sizeof buf, "LSFG 4.0 pass %u: %zu bindings for %zu sampled and %zu storage images", s.id, n,
                         s.sampled.size(), s.storage.size());
                *why = buf;
                return false;
            }
            vkUpdateDescriptorSets(c->device, static_cast<uint32_t>(n), writes.data(), 0, nullptr);
            out.push_back({&pass, set, s.groups, s.batch});
        }
    }
    return true;
}

void Chain40::destroy() {
    VkContext* c = vk();
    if (c) {
        if (pool_) vkDestroyDescriptorPool(c->device, pool_, nullptr);
        for (Image* i : all_) {
            if (i->view) vkDestroyImageView(c->device, i->view, nullptr);
            if (i->image) vkDestroyImage(c->device, i->image, nullptr);
        }
        if (memory_) vkFreeMemory(c->device, memory_, nullptr);
        if (ubo_) vkDestroyBuffer(c->device, ubo_, nullptr);
        if (ubo_memory_) vkFreeMemory(c->device, ubo_memory_, nullptr);
        if (border_) vkDestroySampler(c->device, border_, nullptr);
        if (edge_) vkDestroySampler(c->device, edge_, nullptr);
    }
    pool_ = VK_NULL_HANDLE;
    memory_ = ubo_memory_ = VK_NULL_HANDLE;
    ubo_ = VK_NULL_HANDLE;
    border_ = edge_ = VK_NULL_HANDLE;
    all_.clear();
    store_.clear();
    for (int p = 0; p < 2; p++) {
        prepass_[p].clear();
        outputs_[p].clear();
        inputs_[p] = nullptr;
    }
    output_ = nullptr;
    bytes_ = 0;
    set_count_ = 0;
    levels_ = 0;
    initialized_ = false;
    pipelines_ = nullptr;
}

// Once per chain: every image to GENERAL and cleared (temporal inputs read on the first frames must be zero, not
// whatever was in that memory; MAKO's initialize)
void Chain40::record_init(VkCommandBuffer cmd) {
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
                         VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr,
                         static_cast<uint32_t>(b.size()), b.data());
    const VkClearColorValue zero{};
    const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    for (Image* i : all_)
        if (i->usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT)
            vkCmdClearColorImage(cmd, i->image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0,
                         nullptr);
    initialized_ = true;
}

// A batch (a pass and the next batch - 1, which touch no image another of them writes) after one barrier
void Chain40::run(VkCommandBuffer cmd, const std::vector<Dispatch>& list) const {
    const Pass* bound = nullptr;
    for (size_t i = 0; i < list.size();) {
        barrier(cmd);
        const size_t n = std::min<size_t>(std::max(1u, list[i].batch), list.size() - i);
        for (size_t k = 0; k < n; k++) {
            const Dispatch& d = list[i + k];
            if (d.pass != bound) vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d.pass->pipeline);
            bound = d.pass;
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d.pass->layout, 0, 1, &d.set, 0, nullptr);
            vkCmdDispatch(cmd, d.groups.width, d.groups.height, 1);
        }
        i += n;
    }
}

// The output's time in the command buffer (vkCmdUpdateBuffer), in GPU order with the 404 that reads it, as the 3.x
// chain does: the presenter never waits for the last picture before setting the next one's
void Chain40::write_time(VkCommandBuffer cmd) const {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_UNIFORM_READ_BIT;
    mb.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr,
                         0, nullptr);
    vkCmdUpdateBuffer(cmd, ubo_, kOutputBlock * ubo_stride_ + offsetof(Constants, timestamp), sizeof(float), &time_);
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_UNIFORM_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr,
                         0, nullptr);
}

bool Chain40::set_time(float t) {
    if (!ubo_) return false;
    time_ = t;
    return true;
}

void Chain40::record_shared(VkCommandBuffer cmd, uint64_t n) const { run(cmd, prepass_[n % 2]); }

void Chain40::record_generate(VkCommandBuffer cmd, uint64_t n) const {
    write_time(cmd);
    run(cmd, outputs_[n % 2]);
}

}  // namespace nvn::lsfg
