#pragma once
// Frame generation from the game's own motion (mhr.ini fg_vectors = 1): the built-in generator (lsfg/motion.h) without its
// motion search. The game draws how far every solid pixel moved since the last frame for its temporal antialiasing; here
// that's kept for the last few frames with the scene as it was before the interface, and the picture between two of them is
// made from it: every pixel of the newer one put where it was at that time, the nearest on top (gm_place), the cracks and
// what the newer one doesn't see filled in (gm_fill), and each pixel taken from the frames that show it (gm_warp). Nothing
// is guessed from the pictures, so what turns or moves fast stays whole, and the interface isn't touched.
// Smoke, sparks and the like have no motion of their own: they go with what's behind them.

#include <cstdint>

#include "nnsdk/nvn/vk.h"

namespace nvn::game_motion {

// Whether the generator wants it (framegen.cpp says so at each present). Off: nothing runs; what's allocated stays.
void want(bool on);
bool wanted();

struct Scene {
    VkImageView velocity, depth;  // the game's (sampled views, in GENERAL as all of these)
    VkExtent2D size;              // the part of them that's drawn
    const float* camera;          // as motion_blur.h's
    VkImage picture;              // B10G11R11: the scene at the interface's size, before the interface
    VkExtent2D picture_size;
};
// The executor's: keeps that frame's. Outside a render pass, with everything before it finished and visible; leaves its
// writes visible to everything after. It binds for compute.
void keep(VkCommandBuffer cmd, uint64_t frame, const Scene& scene);

// The presenter's: the picture at time t between frames a and b (one after the other) into output (rgba8, storage view,
// size), finished being b as it's shown. false, with nothing recorded, if they aren't both there.
bool has(uint64_t a, uint64_t b, VkExtent2D size);
bool generate(VkCommandBuffer cmd, uint64_t a, uint64_t b, VkImageView finished, VkImageView output, VkExtent2D size, float t);

}  // namespace nvn::game_motion
