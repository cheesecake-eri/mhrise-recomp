// What the game_motion shaders share (game_motion.cpp)
layout(push_constant) uniform Params {
    mat4 reproject;  // B's clip space -> A's, for a point that didn't move in the world
    ivec2 size;      // the scene and its motion
    ivec2 picture;   // the finished picture
    float t;         // where the picture to make goes, between A (0) and B (1)
    int pad0, pad1;
} p;
// A placed texel: its depth (10 bits of its logarithm, nearer is bigger, never 0), two marks (gm_fill's) and how far it went
// (10 + 10 bits)
const int kReach = 511;
const uint kFilled = 1u << 21, kUnseen = 1u << 20;  // not placed there but filled in; something B doesn't see
uint depth_key(float d) { return uint(clamp((log2(max(d, 1e-6)) + 20.0) * (1022.0 / 20.0), 0.0, 1022.0)) + 1u; }
ivec2 key_offset(uint key) { return ivec2(key >> 10 & 1023u, key & 1023u) - 512; }
