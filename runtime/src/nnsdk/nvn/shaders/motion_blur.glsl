// What the three motion blur shaders share (motion_blur.cpp)
layout(push_constant) uniform Params {
    mat4 reproject;    // the picture's clip space -> the last frame's, for a point that didn't move in the world
    vec2 size;         // the scene, in pixels
    float scale;       // half the shutter: how much of the movement goes to each side of a pixel
    float longest;     // the longest half blur, in pixels
    int radius;        // how many tiles away that reaches
    int camera;        // 1: the camera's movement blurs too
    int debug;         // 1: paint what would blur instead of blurring it
    int pad;
} p;
const int kTile = 16;
