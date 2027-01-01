#pragma once
// The port's own frame generator: no Lossless.dll, nothing past Vulkan 1.1 (compute shaders, storage images of the
// formats every driver has: R32F, RGBA32F, RGBA8). What framegen.cpp uses when there's no DLL, or when Lossless's
// chain can't be built on this GPU (an old driver), and the menu's choice for it.
//
// Dense optical flow by inverse search (DIS: Kroeger, Timofte, Dai and Van Gool, "Fast Optical Flow using Dense Inverse
// Search", ECCV 2016), both ways, and a warp that knows what's covered and uncovered:
//   per real frame n (record_shared): its luma at four levels from 1/4 of the picture (Light; 1/3 Balanced, 1/2 Sharp)
//   down, kept for the next pair;
//   for the picture between n - 1 (A) and n (B) (record_generate), from the coarsest level to the finest, A to B and
//   B to A:
//     1. patches of 8x8 texels every 4 (fg_patch): each starts from the best of the coarser level's motion around it
//        and none (on the coarsest, the best whole-texel offset within +-4), then a few steps of Lucas-Kanade against
//        the template's own gradients (the inverse search) put it below a texel;
//     2. a vector per texel (fg_densify): the patches that cover it, each weighted by how well it fits right there;
//     3. (the finest level) the 3x3 median of each field (fg_median, Bloodframe's smoothing): no stray vectors;
//   then each pixel of the picture between (fg_warp) follows both fields back to where it was in A and in B; a vector
//   that the other field doesn't send back (forward-backward check) marks something covered or uncovered, and the
//   colour comes from the frame that sees it. Where both agree, A and B averaged (bicubic samples, as sharp as the real
//   frames); a pixel the same in both (the HUD, still scenery) keeps B's.
// With the NPU (npu.h) steps 1 to 3 and the smaller levels are its work, the same but in fixed point: the GPU makes the finest
// luma and copies it out, and the flows are copied in for the warp. On an Adreno 810 that leaves it about 4 of its 15 ms.
// With the game's own motion (game_motion.h) none of it: only where that isn't there for a pair (a menu, a video, a loading
// screen, a frame that never got to the presenter) this search, with the luma made then.
// Shaders: shaders/fg_*.comp (tools/shaders.sh). A build whose spirv.h doesn't have them yet can't make one
// (available() false): the presenter goes on with LSFG alone.

#include <memory>
#include <string>
#include <vector>

#include "nnsdk/nvn/lsfg/generator.h"
#include "nnsdk/nvn/lsfg/npu.h"

namespace nvn::lsfg {

class Motion final : public Generator {
public:
    static bool available();

    Motion() = default;
    Motion(const Motion&) = delete;
    Motion& operator=(const Motion&) = delete;
    ~Motion() override { destroy(); }

    // For a picture of that size and format (the window's). false with the reason (and nothing made) if it fails.
    // flow: the quality, as LSFG's flow scale (0.25 Light, 0.5 Balanced, 1 Sharp)
    // npu_folder: with the motion search on the NPU, whose library is in that folder (false if it can't be); null: on the GPU
    // game: from the game's own motion where it's there (then without the NPU)
    bool create(VkExtent2D extent, VkFormat format, float flow, std::string* why, const std::string* npu_folder = nullptr, bool game = false);
    void destroy();

    const char* name() const override { return npu_ ? "built-in (NPU)" : game_ ? "built-in (the game's motion)" : "built-in"; }
    char kind() const override { return npu_ ? 'N' : game_ ? 'G' : 'b'; }
    bool initialized() const override { return initialized_; }
    void record_init(VkCommandBuffer cmd) override;
    const Image& input(uint64_t n) const override { return frames_[n % 2]; }
    const Image& output() const override { return output_; }
    void set_frame(uint64_t n, uint64_t frame) override { game_frame_[n % 2] = frame; }
    void record_shared(VkCommandBuffer cmd, uint64_t n) const override;
    void record_generate(VkCommandBuffer cmd, uint64_t n) const override;
    bool outside() const override { return npu_ != nullptr; }
    bool begin(uint64_t n, VkFence done, bool flows) override;
    Outside finish(uint64_t n) override;
    std::string about() const override { return npu_ ? npu_->about() : std::string(); }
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
    uint32_t sets() const override { return kSets; }

private:
    enum Pass { kLuma, kDown, kPatch, kDensify, kMedian, kWarp, kPasses };
    static constexpr int kLevels = 4;  // from the finest (1/2, 1/3 or 1/4 of the picture) down, halving (fewer if small)
    struct Pipeline {
        VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VkPipeline pipeline = VK_NULL_HANDLE;
    };
    // Per parity of B's frame (n % 2): luma, the downs (level 1 up), and per way (0: A to B, 1: B to A) and level the
    // patch and densify passes; and the warp
    static constexpr uint32_t kSets = 2 * (1 + kLevels + 2 * kLevels * 2 + 1) + 2;  // (+ the medians, one per way)

    void add(Image& image, VkExtent2D extent, VkFormat format, VkFormat view_format, VkImageUsageFlags usage,
             VkImageCreateFlags flags = 0);
    bool build_pipelines(std::string* why);
    bool build_images(std::string* why);
    bool build_sets(std::string* why);
    bool build_buffers(std::string* why);
    // size: the output's (a thread each), or with groups the number of 8x8 groups (fg_patch: one per patch)
    void dispatch(VkCommandBuffer cmd, Pass pass, VkDescriptorSet set, VkExtent2D size, VkExtent2D src, int flags,
                  int extra, bool groups = false) const;
    static VkExtent2D grid(VkExtent2D level);  // patches of a level

    VkExtent2D extent_{};
    VkFormat format_ = VK_FORMAT_UNDEFINED;
    int levels_ = kLevels;
    float flow_ = 0.25f;
    float time_ = 0.5f;  // the next warp's place between A and B (set_time)
    uint32_t finest_ = 4;  // picture pixels per texel of the finest flow level
    bool initialized_ = false;
    Pipeline passes_[kPasses];
    VkSampler sampler_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    VkDescriptorSet luma_set_[2]{}, down_set_[2][kLevels]{}, patch_set_[2][2][kLevels]{}, dense_set_[2][2][kLevels]{},
        warp_set_[2]{}, median_set_[2]{};
    bool game_ = false;
    uint64_t game_frame_[2] = {~0ull, ~0ull};  // by parity: the game's frame of that picture,
    mutable bool luma_[2] = {};                // and whether its luma was made
    mutable bool again_from_game_ = false;     // (the pair's first picture was: record_again's too)
    bool from_game(VkCommandBuffer cmd, uint64_t n) const;
    void record_luma(VkCommandBuffer cmd, uint64_t n) const;
    std::vector<Image*> all_;
    VkDeviceMemory memory_ = VK_NULL_HANDLE;
    VkDeviceSize bytes_ = 0;

    Image frames_[2], lum_[2][kLevels];             // the pictures and their luma levels, by parity
    Image patches_[2][kLevels], flows_[2][kLevels];  // by way (A to B, B to A) and level
    Image smooth_[2];                                // the finest flows after the median, by way (what the warp reads)
    Image output_;

    // With the NPU: what the CPU carries between the two, by frame (n % 3: the GPU may still be at the last ones)
    static constexpr int kBuffers = 3;
    struct Buffer {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        uint8_t* data = nullptr;
        bool coherent = false;
    };
    Buffer luma_out_[kBuffers], flow_in_[kBuffers];
    VkDeviceSize flow_bytes_ = 0;  // one way's
    std::unique_ptr<NpuFlow> npu_;
    uint64_t begun_ = ~0ull;  // the last frame given to it, and whether its flows were asked for
    bool flows_begun_ = false;
};

}  // namespace nvn::lsfg
