#version 450
// Snapdragon Game Super Resolution 1 (SGSR 1) scaling the game's picture straight into the swapchain image (fsr.cpp,
// Display → Upscaler → SGSR 1): one pass, one output pixel per fragment, no intermediate image (FSR 1 needs two passes
// and an image between them). Qualcomm's sgsr/v1/include/glsl/sgsr1_shader_mobile.frag
// (https://github.com/SnapdragonStudios/snapdragon-gsr), its main as it is, with its texture
// coordinate taken from the fragment's place in the picture instead of a vertex output, and the result clamped by the
// UNORM target as Qualcomm's own clamp does. Its EdgeThreshold and EdgeSharpness, and how far it may change a pixel,
// are settings here (pc.edge and pc.cap; Qualcomm's values, 8 / 255, 2 and 23 / 255, unless mhr.ini says otherwise). tools/shaders.sh compiles it without -O. Under its licence:
//
//                  Copyright (c) 2025, Qualcomm Innovation Center, Inc. All rights reserved.
//                              SPDX-License-Identifier: BSD-3-Clause
//
// Redistribution and use in source and binary forms, with or without modification, are permitted provided that the
// following conditions are met:
// 1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following
//    disclaimer.
// 2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following
//    disclaimer in the documentation and/or other materials provided with the distribution.
// 3. Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote
//    products derived from this software without specific prior written permission.
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES,
// INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
// DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
// SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
// SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
// WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

precision mediump float;
precision highp int;

#define OperationMode 1  // RGBA: the green channel stands in for luma

layout(set = 0, binding = 0) uniform mediump sampler2D ps0;  // the game's picture, in its texture
layout(push_constant) uniform Constants {
    ivec2 offset;  // where the picture starts in the target
    ivec2 size;    // the picture's size on the screen
    highp vec4 tex;    // the texture: 1 / width, 1 / height, width, height (Qualcomm's ViewportInfo[0])
    highp vec2 scale;  // the part of the texture that's shown: its size over the texture's (0..1)
    vec2 edge;         // EdgeThreshold, EdgeSharpness
    float cap;         // the most a pixel may change
} pc;
layout(location = 0) out vec4 out_Target0;

float fastLanczos2(float x) {
    float wA = x - 4.0;
    float wB = x * wA - wA;
    wA *= wA;
    return wB * wA;
}
vec2 weightY(float dx, float dy, float c, float std) {
    float x = ((dx * dx) + (dy * dy)) * 0.55 + clamp(abs(c) * std, 0.0, 1.0);
    float w = fastLanczos2(x);
    return vec2(w, w * c);
}

void main() {
    highp vec4 ViewportInfo[1];
    ViewportInfo[0] = pc.tex;
    // The output pixel's centre in the texture's 0..1 coordinates
    highp vec2 in_TEXCOORD0 = (gl_FragCoord.xy - vec2(pc.offset)) / vec2(pc.size) * pc.scale;

    int mode = OperationMode;
    float edgeThreshold = pc.edge.x;
    float edgeSharpness = pc.edge.y;

    vec4 color;
    color.xyz = textureLod(ps0, in_TEXCOORD0.xy, 0.0).xyz;
    color.w = 0.0;

    highp vec2 imgCoord = ((in_TEXCOORD0.xy * ViewportInfo[0].zw) + vec2(-0.5, 0.5));
    highp vec2 imgCoordPixel = floor(imgCoord);
    highp vec2 coord = (imgCoordPixel * ViewportInfo[0].xy);
    vec2 pl = (imgCoord + (-imgCoordPixel));
    vec4 left = textureGather(ps0, coord, OperationMode);

    float edgeVote = abs(left.z - left.y) + abs(color[mode] - left.y) + abs(color[mode] - left.z);
    if (edgeVote > edgeThreshold) {
        coord.x += ViewportInfo[0].x;

        vec4 right = textureGather(ps0, coord + vec2(ViewportInfo[0].x, 0.0), OperationMode);
        vec4 upDown;
        upDown.xy = textureGather(ps0, coord + vec2(0.0, -ViewportInfo[0].y), OperationMode).wz;
        upDown.zw = textureGather(ps0, coord + vec2(0.0, ViewportInfo[0].y), OperationMode).yx;

        float mean = (left.y + left.z + right.x + right.w) * 0.25;
        left = left - vec4(mean);
        right = right - vec4(mean);
        upDown = upDown - vec4(mean);
        color.w = color[mode] - mean;

        float sum = (((((abs(left.x) + abs(left.y)) + abs(left.z)) + abs(left.w)) +
                      (((abs(right.x) + abs(right.y)) + abs(right.z)) + abs(right.w))) +
                     (((abs(upDown.x) + abs(upDown.y)) + abs(upDown.z)) + abs(upDown.w)));
        float std = 2.181818 / sum;

        vec2 aWY = weightY(pl.x, pl.y + 1.0, upDown.x, std);
        aWY += weightY(pl.x - 1.0, pl.y + 1.0, upDown.y, std);
        aWY += weightY(pl.x - 1.0, pl.y - 2.0, upDown.z, std);
        aWY += weightY(pl.x, pl.y - 2.0, upDown.w, std);
        aWY += weightY(pl.x + 1.0, pl.y - 1.0, left.x, std);
        aWY += weightY(pl.x, pl.y - 1.0, left.y, std);
        aWY += weightY(pl.x, pl.y, left.z, std);
        aWY += weightY(pl.x + 1.0, pl.y, left.w, std);
        aWY += weightY(pl.x - 1.0, pl.y - 1.0, right.x, std);
        aWY += weightY(pl.x - 2.0, pl.y - 1.0, right.y, std);
        aWY += weightY(pl.x - 2.0, pl.y, right.z, std);
        aWY += weightY(pl.x - 1.0, pl.y, right.w, std);

        float finalY = aWY.y / aWY.x;

        float maxY = max(max(left.y, left.z), max(right.x, right.w));
        float minY = min(min(left.y, left.z), min(right.x, right.w));
        finalY = clamp(edgeSharpness * finalY, minY, maxY);

        float deltaY = finalY - color.w;

        // smooth high contrast input
        deltaY = clamp(deltaY, -pc.cap, pc.cap);

        color.x = clamp((color.x + deltaY), 0.0, 1.0);
        color.y = clamp((color.y + deltaY), 0.0, 1.0);
        color.z = clamp((color.z + deltaY), 0.0, 1.0);
    }

    out_Target0 = vec4(color.xyz, 1.0);  // (alpha isn't used)
}
