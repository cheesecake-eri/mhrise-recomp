// MAKO-FG backend (lsfg/mako.cpp): what Bloodframe's analysis passes share (ducvd89/bloodframe, mako/precision.glsl,
// MIT, Copyright (c) 2026 Cid), full precision only here.
#define real float
#define real2 vec2
#define real3 vec3
layout(push_constant) uniform Params {
    ivec2 full; // frame size in pixels
    ivec2 grid; // guidance grid the released transport shader reads
    ivec2 dst;  // size of the image this pass writes
    ivec2 src;  // size of the image this pass reads
    int mode; int radius; float time; float pad;
} p;
