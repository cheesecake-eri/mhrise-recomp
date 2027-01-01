#pragma once
// Motion blur (mhr.ini motion_blur = 1, motion_blur_strength = 1..100, motion_blur_camera = 1): compute passes over the
// game's finished scene, before its bloom, its tonemap and its interface. The game draws how far every solid pixel moved
// since the last frame for its temporal antialiasing, with last frame's bones: that same target says what to blur, and how
// far. By default without the camera's own movement: looking around stays sharp, a swung weapon or a passing monster
// doesn't. Off: nothing runs and nothing is allocated.

#include "nnsdk/nvn/vk.h"

namespace nvn::motion_blur {

struct Scene {
    VkImageView velocity, depth;  // the game's (sampled views, in GENERAL, as all of these)
    VkImageView source;           // the scene after antialiasing: the copy the game keeps for the next frame
    VkImageView target;           // the scene itself (storage view, B10G11R11): blurred in place
    VkExtent2D size;
    const float* camera;          // the scene's constants: view-projection at 0x00, last frame's at 0x120 (column major)
};
constexpr uint32_t kCameraBytes = 0x160;

bool wanted();  // (mhr.ini, live)
// This frame's clip space to the last one's, for what didn't move in the world (column major; camera as in Scene). false: no
// camera there, or a cut.
bool reprojection(const float* camera, float (&out)[16]);

// Outside a render pass, with everything before it finished and visible. Leaves its writes visible to everything after.
// It binds for compute. false if there was nothing to do or it can't run.
bool run(VkCommandBuffer cmd, const Scene& scene);

}  // namespace nvn::motion_blur
