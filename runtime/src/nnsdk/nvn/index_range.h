#pragma once
// The lowest and highest index of an index buffer (without the primitive restart one, except in 8-bit indices); with
// none, lo > hi. A draw whose indices change too often for the cache is scanned at every draw (3 % of the executor's
// thread in a hunt), so on ARM it goes 32 indices at a time; index_range_plain is the reference, one by one
// (<data>/no_fast_index_scan, live).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#ifdef __aarch64__
#include <arm_neon.h>
#endif

namespace nvn {

inline void index_range_plain(const uint8_t* p, size_t size, int type, uint32_t* lo, uint32_t* hi) {
    uint32_t a = ~0u, b = 0;
    if (type == 0) {
        for (size_t k = 0; k < size; k++) a = std::min<uint32_t>(a, p[k]), b = std::max<uint32_t>(b, p[k]);
    } else if (type == 1) {
        const auto* q = reinterpret_cast<const uint16_t*>(p);
        for (size_t k = 0; k < size / 2; k++)
            if (q[k] != 0xFFFF) a = std::min<uint32_t>(a, q[k]), b = std::max<uint32_t>(b, q[k]);
    } else {
        const auto* q = reinterpret_cast<const uint32_t*>(p);
        for (size_t k = 0; k < size / 4; k++)
            if (q[k] != 0xFFFFFFFF) a = std::min(a, q[k]), b = std::max(b, q[k]);
    }
    *lo = a;
    *hi = b;
}

inline void index_range_fast(const uint8_t* p, size_t size, int type, uint32_t* lo, uint32_t* hi) {
#ifdef __aarch64__
    if (type == 1 && size >= 64) {
        const uint16x8_t none = vdupq_n_u16(0xFFFF);
        uint16x8_t a0 = none, a1 = none, b0 = vdupq_n_u16(0), b1 = b0;
        // The restart index never lowers the minimum; for the maximum it's turned into 0
        const auto step = [&](const uint8_t* at) {
            const uint16x8x4_t v = {{vreinterpretq_u16_u8(vld1q_u8(at)), vreinterpretq_u16_u8(vld1q_u8(at + 16)),
                                     vreinterpretq_u16_u8(vld1q_u8(at + 32)), vreinterpretq_u16_u8(vld1q_u8(at + 48))}};
            a0 = vminq_u16(a0, vminq_u16(v.val[0], v.val[1]));
            a1 = vminq_u16(a1, vminq_u16(v.val[2], v.val[3]));
            b0 = vmaxq_u16(b0, vmaxq_u16(vbicq_u16(v.val[0], vceqq_u16(v.val[0], none)), vbicq_u16(v.val[1], vceqq_u16(v.val[1], none))));
            b1 = vmaxq_u16(b1, vmaxq_u16(vbicq_u16(v.val[2], vceqq_u16(v.val[2], none)), vbicq_u16(v.val[3], vceqq_u16(v.val[3], none))));
        };
        const size_t bytes = size & ~size_t{1};
        size_t at = 0;
        for (; at + 64 <= bytes; at += 64) step(p + at);
        if (at < bytes) step(p + bytes - 64);  // (the tail, over some already seen)
        const uint32_t low = vminvq_u16(vminq_u16(a0, a1));
        *lo = low == 0xFFFF ? ~0u : low;
        *hi = vmaxvq_u16(vmaxq_u16(b0, b1));
        return;
    }
    if (type == 2 && size >= 32) {
        const uint32x4_t none = vdupq_n_u32(~0u);
        uint32x4_t a = none, b = vdupq_n_u32(0);
        const auto step = [&](const uint8_t* at) {
            const uint32x4_t v = vreinterpretq_u32_u8(vld1q_u8(at)), w = vreinterpretq_u32_u8(vld1q_u8(at + 16));
            a = vminq_u32(a, vminq_u32(v, w));
            b = vmaxq_u32(b, vmaxq_u32(vbicq_u32(v, vceqq_u32(v, none)), vbicq_u32(w, vceqq_u32(w, none))));
        };
        const size_t bytes = size & ~size_t{3};
        size_t at = 0;
        for (; at + 32 <= bytes; at += 32) step(p + at);
        if (at < bytes) step(p + bytes - 32);
        *lo = vminvq_u32(a);
        *hi = vmaxvq_u32(b);
        return;
    }
#endif
    index_range_plain(p, size, type, lo, hi);
}

}  // namespace nvn
