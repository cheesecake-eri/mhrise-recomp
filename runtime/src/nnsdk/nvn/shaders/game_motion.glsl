// What the game_motion shaders share (game_motion.cpp)
layout(push_constant) uniform Params {
    mat4 reproject;  // B's clip space -> A's, for a point that didn't move in the world
    ivec2 size;      // the scene and its motion
    ivec2 picture;   // the finished picture
    float t;         // where the picture to make goes, between A (0) and B (1)
    int phase;       // gm_place: 0 puts, 1 corrects
    uint turn;       // whose texels these are (below)
} p;
#ifdef PLACED
// The texels at time t, and after them the list of the empty ones, with how many there are and the groups of 64 to fill them.
// A texel: whose it is (2 bits: another turn's is as good as empty, so they're cleared one time in four), its depth (10 bits
// of its logarithm, nearer is bigger; kSeen and kUnseen: filled in by gm_fill) and how far it went (10 + 10 bits)
layout(binding = 6, std430) buffer Placed {
    uint groups_x, groups_y, groups_z, holes;
    uint texel[];
};
const int kReach = 511;
const uint kSeen = 0u, kUnseen = 1023u;
uint depth_key(float d) { return uint(clamp((log2(max(d, 1e-6)) + 20.0) * (1022.0 / 20.0), 0.0, 1021.0)) + 1u; }
uint make_key(uint depth, ivec2 offset) { return p.turn << 30 | depth << 20 | uint(offset.x + 512) << 10 | uint(offset.y + 512); }
uint key_depth(uint key) { return key >> 20 & 1023u; }
ivec2 key_offset(uint key) { return ivec2(key >> 10 & 1023u, key & 1023u) - 512; }
int cell(ivec2 q) { return q.y * p.size.x + q.x; }
uint key_of(int c) {  // (0: empty)
    const uint key = texel[c];
    return key >> 30 == p.turn ? key : 0u;
}
#endif
