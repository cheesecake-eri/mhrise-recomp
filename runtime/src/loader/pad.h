#pragma once
// Lo que comparten las entradas de Android y de Linux para pasar un mando a NnsdkInput.

#include <time.h>

#include <cmath>
#include <cstdint>

#include "nnsdk/host.h"

// Bits de nn::hid::NpadButton.
enum : uint64_t {
    kA = 1 << 0, kB = 1 << 1, kX = 1 << 2, kY = 1 << 3, kStickL = 1 << 4, kStickR = 1 << 5, kL = 1 << 6, kR = 1 << 7,
    kZL = 1 << 8, kZR = 1 << 9, kPlus = 1 << 10, kMinus = 1 << 11, kLeft = 1 << 12, kUp = 1 << 13, kRight = 1 << 14,
    kDown = 1 << 15, kStickLLeft = 1 << 16, kStickLUp = 1 << 17, kStickLRight = 1 << 18, kStickLDown = 1 << 19,
    kStickRLeft = 1 << 20, kStickRUp = 1 << 21, kStickRRight = 1 << 22, kStickRDown = 1 << 23,
};

inline int32_t to_stick(float v) {
    return static_cast<int32_t>(std::lround(std::fmax(-1.0f, std::fmin(1.0f, v)) * 32767.0f));
}

// La zona muerta radial: dentro, quieto; fuera, de 0 a 1 otra vez, para no perder la finura cerca del centro
inline void dead_zone(float* x, float* y, float zone) {
    const float m = std::hypot(*x, *y);
    if (m <= zone || m <= 0.0f) {
        *x = *y = 0.0f;
        return;
    }
    const float k = std::fmin(1.0f, (m - zone) / (1.0f - zone)) / m;
    *x *= k, *y *= k;
}

// Las direcciones de los sticks como botones (x hacia la derecha, y hacia abajo)
inline uint64_t stick_directions(float lx, float ly, float rx, float ry) {
    uint64_t b = 0;
    if (lx < -0.5f) b |= kStickLLeft;
    if (lx > 0.5f) b |= kStickLRight;
    if (ly < -0.5f) b |= kStickLUp;
    if (ly > 0.5f) b |= kStickLDown;
    if (rx < -0.5f) b |= kStickRLeft;
    if (rx > 0.5f) b |= kStickRRight;
    if (ry < -0.5f) b |= kStickRUp;
    if (ry > 0.5f) b |= kStickRDown;
    return b;
}

// Un botón tocado que se suelta antes de que el juego lo lea: que cuente unos frames (como las teclas)
inline void latch(NnsdkInput& input, uint64_t bits) {
    if (!bits) return;
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    input.latched |= bits;
    input.latched_until_ns = int64_t{ts.tv_sec} * 1'000'000'000 + ts.tv_nsec + 60'000'000;  // ~4 frames
}

// Un punto de la ventana como lo lleva NnsdkInput: x en los 32 bits bajos, y en los altos
inline uint64_t touch_position(float x, float y) {
    return static_cast<uint64_t>(static_cast<uint32_t>(std::lround(y))) << 32 | static_cast<uint32_t>(std::lround(x));
}
