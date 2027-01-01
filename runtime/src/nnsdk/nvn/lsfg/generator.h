#pragma once
// What the presenter (framegen.cpp) needs from a frame generator: Lossless Scaling's chain (chain.h, with the player's
// Lossless.dll) or the port's own (motion.h, no DLL, plain Vulkan 1.1 compute). For real frame n the presenter copies
// the window's picture into input(n), records the shared work of n, and with n - 1 there too, the picture between
// them into output().

#include <cstdint>
#include <string>

#include "nnsdk/nvn/vk.h"

namespace nvn::lsfg {

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkExtent2D extent{};
    VkFormat format = VK_FORMAT_UNDEFINED, view_format = VK_FORMAT_UNDEFINED;
    VkImageUsageFlags usage = 0;
    VkImageCreateFlags flags = 0;
    VkDeviceSize offset = 0;
};

class Generator {
public:
    virtual ~Generator() = default;
    virtual const char* name() const = 0;
    // One letter per generator, for the presenter to tell which one is running: the first of the name, unless two
    // names share it (LSFG 3.x and 4.0)
    virtual char kind() const { return name()[0]; }
    virtual bool initialized() const = 0;
    virtual void record_init(VkCommandBuffer cmd) = 0;
    virtual const Image& input(uint64_t n) const = 0;
    virtual const Image& output() const = 0;
    // Which of the game's frames n is (executor.h's frame_number): for one that uses what the game drew (motion.h). Before
    // record_shared of n.
    virtual void set_frame(uint64_t, uint64_t) {}
    virtual void record_shared(VkCommandBuffer cmd, uint64_t n) const = 0;
    virtual void record_generate(VkCommandBuffer cmd, uint64_t n) const = 0;
    // Adaptive frame generation (more than one picture between a pair): where the next picture goes, from 0 (A) to 1
    // (B); 0.5 until it's set. Takes effect in what's recorded after it, and with LSFG it rewrites the chain's
    // constants, so the GPU has to be done with the last generation first. false: this generator can't.
    virtual bool set_time(float t) = 0;
    // A generator that does part of its work outside the GPU (motion.h on the NPU), between record_shared and record_generate:
    // once record_shared of frame n is on the queue with a fence, begin(n, fence, flows) has it wait for that and go on by
    // itself (flows: record_generate of n will follow); then finish(n) before record_generate is recorded. Late: not in time,
    // this frame goes without a generated picture. Failed: this generator can't go on.
    enum class Outside { Done, Late, Failed };
    virtual bool outside() const { return false; }
    virtual bool begin(uint64_t, VkFence, bool) { return true; }
    virtual Outside finish(uint64_t) { return Outside::Done; }
    virtual std::string about() const { return {}; }
    // One more picture for the pair record_generate did (its shared work and flows are kept), at the time set
    virtual void record_again(VkCommandBuffer cmd, uint64_t n) const = 0;
    virtual VkExtent2D extent() const = 0;
    virtual VkFormat format() const = 0;
    virtual float flow() const = 0;
    virtual size_t images() const = 0;
    virtual VkDeviceSize bytes() const = 0;
    virtual uint32_t sets() const = 0;
};

}  // namespace nvn::lsfg
