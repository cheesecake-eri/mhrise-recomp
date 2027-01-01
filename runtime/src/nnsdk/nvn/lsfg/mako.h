#pragma once
// MAKO-FG backend (experimental): the released MAKO-FG V1.24 learned blend (transport.spv and its 211 weights, which the
// player puts in <datos>/mako/: CC BY-NC 4.0, "MAKO FG by Eugenio Segala", non-commercial use only; not in the APK or the
// repo), fed by Bloodframe's own motion estimation and overlay detection (ducvd89/bloodframe, mako/, MIT). This is
// Bloodframe's runtime (mako/runtime.cpp) made a Generator for the presenter: same passes, sizes, descriptor layouts and
// push constants, recorded into the presenter's command buffers instead of its own submits. Not MAKO-FG's official
// runtime (only published for x86 Linux); its motion search, thin objects and scene cuts aren't in it.
//
// Per real frame n (record_shared): a luma pyramid of n, kept for the next pair. Per pair (record_generate): a
// coarse-to-fine block search with subpixel fit on the pyramids (mako_flow), a 3x3 median (mako_smooth) and the HUD map
// (mako_mask: the same in both frames although the motion says it should have changed); per picture (record_again):
// the guidance for its time (mako_guide: two warp vectors and a visibility logit per grid cell) and the released blend.
// Quality: Light runs Bloodframe's performance mode (narrower coarse search, no last level), Balanced and Sharp the
// full search with the motion grid at 1/16 and 1/8 of the picture.
//
// The files: <datos>/mako/weights.bin and transport.spv (or the release's model/ folder under <datos>/mako/), checked
// by SHA-256 against V1.24: any other version is refused rather than guessed at.

#include <string>
#include <vector>

#include "nnsdk/nvn/lsfg/generator.h"

namespace nvn::lsfg {

class Mako final : public Generator {
public:
    // This build has the shaders, and the model files are where they're looked for (their check is in create)
    static bool available();
    static std::string model_dir();  // "" if no folder with both files

    Mako() = default;
    Mako(const Mako&) = delete;
    Mako& operator=(const Mako&) = delete;
    ~Mako() override { destroy(); }

    bool create(VkExtent2D extent, VkFormat format, float flow, std::string* why);
    void destroy();

    const char* name() const override { return "MAKO-FG"; }
    bool initialized() const override { return initialized_; }
    void record_init(VkCommandBuffer cmd) override;
    const Image& input(uint64_t n) const override { return frames_[n % 2]; }
    const Image& output() const override { return output_; }
    void record_shared(VkCommandBuffer cmd, uint64_t n) const override;
    void record_generate(VkCommandBuffer cmd, uint64_t n) const override;
    bool set_time(float t) override {
        time_ = t;
        return true;
    }
    void record_again(VkCommandBuffer cmd, uint64_t n) const override;
    VkExtent2D extent() const override { return extent_; }
    VkFormat format() const override { return format_; }
    float flow() const override { return flow_; }
    size_t images() const override { return all_.size(); }
    VkDeviceSize bytes() const override { return bytes_; }
    uint32_t sets() const override { return set_count_; }

private:
    static constexpr int kLevels = 5;  // motion levels, fine to coarse (0 refines 1 at the same grid on finer luma)
    struct Buffer {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkDeviceSize size = 0;
    };
    enum Pass { kLuma, kFlow, kSmooth, kGuide, kMask, kBlend, kPasses };

    bool load_model(std::string* why);
    bool build_pipelines(std::string* why);
    bool build_images(std::string* why);
    bool build_buffers(std::string* why);
    bool build_sets(std::string* why);
    bool make_buffer(Buffer& b, VkDeviceSize size, const void* initial, std::string* why);
    void add(Image& image, VkExtent2D extent, VkFormat format, VkFormat view_format, VkImageUsageFlags usage,
             VkImageCreateFlags flags = 0);
    // One of Bloodframe's passes: its push constants (the picture, the grid, what it writes and reads, a mode, a radius
    // and the picture's time), then a barrier for the next
    void own(VkCommandBuffer cmd, Pass pass, VkDescriptorSet set, VkExtent2D dst, VkExtent2D src, int mode, int radius,
             uint32_t columns, uint32_t rows) const;

    VkExtent2D extent_{};
    VkFormat format_ = VK_FORMAT_UNDEFINED;
    float flow_ = 0.25f, time_ = 0.5f;
    bool performance_ = false, initialized_ = false;
    uint32_t first_ = 0, gw_ = 0, gh_ = 0, set_count_ = 0;
    int coarse_radius_ = 3, luma_taps_ = 1;
    VkExtent2D flow_size_[kLevels]{}, luma_size_[kLevels]{};

    std::vector<float> weights_;
    std::vector<uint32_t> transport_;
    VkDescriptorSetLayout own_set_layout_ = VK_NULL_HANDLE, blend_set_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout own_layout_ = VK_NULL_HANDLE, blend_layout_ = VK_NULL_HANDLE;
    VkPipeline pipelines_[kPasses]{};
    VkSampler sampler_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    VkDescriptorSet luma_sets_[kLevels][2]{}, flow_sets_[kLevels][2]{}, mask_sets_[2]{}, blend_sets_[2]{};
    VkDescriptorSet smooth_set_ = VK_NULL_HANDLE, guide_set_ = VK_NULL_HANDLE;

    std::vector<Image*> all_;
    VkDeviceMemory memory_ = VK_NULL_HANDLE;
    VkDeviceSize bytes_ = 0;
    Image frames_[2], luma_[kLevels][2], flows_[kLevels], smooth_, output_;
    Buffer weights_buffer_, guide_, masks_, stats_;
};

}  // namespace nvn::lsfg
