// SPDX-License-Identifier: GPL-3.0-or-later
// The built-in frame generator's motion search (lsfg/motion.cpp; shaders/fg_down, fg_patch, fg_densify, fg_median) on a
// Hexagon DSP with HVX (V73 on, 128-byte vectors), in fixed point. The GPU gives the frame's luma at the finest flow level
// and gets back the two flows the warp reads; everything between is done here, each way (A to B, B to A) on a thread.
//
// What makes it fast: an 8x8 patch of 16-bit values is one vector. Each luma level is kept as strips 16 texels wide, one
// every 8 texels, a row in 16 bytes: any 8 rows of a strip are one (unaligned) load, and one vdelta turns them into the 64
// pairs of neighbours that a bilinear sample needs, wherever in the strip the patch is. Patches go in batches of 32: what
// is one number per patch is one vector per batch.
//
// Differences from the shaders: luma in 8 bits; positions in 1/64 texel when sampling, 1/128 when kept; the steps don't
// stop early; the last patch of a row or column isn't moved back inside (it sees the repeated border).
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "AEEStdErr.h"
#include "HAP_compute_res.h"
#include "HAP_power.h"
#include "qurt.h"

namespace {

typedef HVX_Vector V;
typedef HVX_VectorPair VP;
typedef HVX_VectorPred Q;
#define INL inline __attribute__((always_inline))

enum { kLevels = 4, kPad = 16, kBatch = 32, kFlowQ = 7 };

struct Level {
  int w, h, gw, gh, n;       // size, grid of patches, how many
  int strips, rows;          // of 16 bytes
  uint32_t strip_bytes;
  uint8_t* luma[2];          // by parity: the strips
  int32_t* flow[2];          // by way, levels 1 up: x | y << 16 (1/128 texel), stride words a row
  int stride;
};

struct Way;
struct Session {
  uint32_t magic;
  int w, h, levels, steps;
  Level l[kLevels];
  uint8_t* plane[2];         // (making a level: this one and the one before, bytes, with borders)
  uint32_t plane_stride;
  uint32_t vtcm_ctx;
  uint8_t *vtcm, *ddr;
  uint32_t vtcm_size;
  Way* way[2];
  int parity, have;          // the last frame's place, and how many there are
  uint16_t* out[2];
  uint32_t out_stride;       // halfwords
  int power;
  uint64_t ticks[6];
  // the threads: one makes the pyramid and goes A to B, the other B to A (the caller's own stack is too small for this)
  struct Worker { Session* s; int w; qurt_thread_t tid; qurt_sem_t go; void* stack; int on, hvx_ok; } worker[2];
  qurt_sem_t done;
  const float* in;
  int quit, flows;
};

// VTCM is only good while frames keep coming: after ~0.3 s without one the DSP turns its power off and what was there is
// gone. Nothing that's made once may live there alone (the patches' controls did: one loading screen, and every flow was
// wrong until the next start). The last frame's luma is there too; lsfg/framegen.cpp starts anew after a gap of 0.1 s.
struct Vectors {             // in VTCM: only ever whole vectors (a single number from there takes ~50 cycles)
  V T[kBatch], GX[kBatch], GY[kBatch], S1[kBatch], S2[kBatch];
  V ctl_table[8];
};
struct Way {
  V addr, ctl, wx, wy0, wy1;
  V cand[6];
  V controls[8];             // v->ctl_table's own copy, put there for each frame
  Vectors* v;
  V* ring;                   // (VTCM too) how well each texel of the last patches fits: weights, q14; a power of two
  int ring_mask;
  int16_t *px, *py;          // the patches' motion
  int16_t *fx, *fy;          // the finest flow, planar, before the median; stride words
  uint32_t fstride;
};

constexpr uint32_t kMagic = 0x46474631;
const uint8_t kRev[32] = {0, 16, 8, 24, 4, 20, 12, 28, 2, 18, 10, 26, 6, 22, 14, 30, 1, 17, 9, 25, 5, 21, 13, 29, 3, 19, 11, 27, 7, 23, 15, 31};

INL V splat(int x) { return Q6_V_vsplat_R(x); }
INL V splath(int x) { return Q6_Vh_vsplat_R(x); }
INL V splatf(float x) { int i; memcpy(&i, &x, 4); return Q6_V_vsplat_R(i); }
INL V w2f(V x) { V r; __asm__("%0.sf=%1.w" : "=v"(r) : "v"(x)); return r; }
INL V f2w(V x) { V r; __asm__("%0.w=%1.sf" : "=v"(r) : "v"(x)); return r; }
INL V h2hf(V x) { V r; __asm__("%0.hf=%1.h" : "=v"(r) : "v"(x)); return r; }   // (the older vcvt gives 0 here)
INL V hf2h(V x) { V r; __asm__("%0.h=%1.hf" : "=v"(r) : "v"(x)); return r; }
INL V fmul(V a, V b) { return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b)); }
INL V fadd(V a, V b) { return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, b)); }
INL V fsub(V a, V b) { return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(a, b)); }
INL V fround(V x) {   // to the nearest (the conversion cuts)
  const V half = Q6_V_vor_VV(Q6_V_vand_VV(x, splat((int)0x80000000)), splatf(0.5f));
  return f2w(fadd(x, half));
}
INL V frecip(V x) {   // 1 / x, x > 0
  V y = Q6_Vw_vsub_VwVw(splat(0x7EF311C7), x);
  for (int i = 0; i < 3; i++) y = fmul(y, fsub(splatf(2.0f), fmul(x, y)));
  return y;
}
INL V clampw(V x, int lo, int hi) { return Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(x, splat(lo)), splat(hi)); }

// The sums of 32 vectors of words, in order (each went to kRev of its place)
INL V reduce32(const V* s) {
  V a[16];
  for (int i = 0; i < 16; i++) { const VP p = Q6_W_vshuff_VVR(s[2 * i + 1], s[2 * i], -4); a[i] = Q6_Vw_vadd_VwVw(Q6_V_lo_W(p), Q6_V_hi_W(p)); }
  for (int n = 8; n; n >>= 1)
    for (int i = 0; i < n; i++) { const VP p = Q6_W_vshuff_VVR(a[2 * i + 1], a[2 * i], -4); a[i] = Q6_Vw_vadd_VwVw(Q6_V_lo_W(p), Q6_V_hi_W(p)); }
  return a[0];
}

// Where to sample, for 32 patches: x, y in 1/128 texel
INL void place(Way* t, const Level& l, V x, V y) {
  x = clampw(x, -9 * 128, (l.w - 1) * 128);
  y = clampw(y, -9 * 128, (l.h - 1) * 128);
  const V half = splat(1), m = splat(127), k64 = splat(64);
  const V ix = Q6_Vw_vadd_VwVw(Q6_Vw_vasr_VwR(x, 7), splat(kPad)), iy = Q6_Vw_vadd_VwVw(Q6_Vw_vasr_VwR(y, 7), splat(kPad));
  const V fx = Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(Q6_V_vand_VV(x, m), half), 1), fy = Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(Q6_V_vand_VV(y, m), half), 1);
  // (strips and their bytes both fit 16 bits over 16)
  const V strip = Q6_Vw_vasr_VwR(ix, 3);
  t->addr = Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(Q6_Vw_vmpyi_VwRh(strip, Q6_R_combine_RlRl(l.strip_bytes >> 4, l.strip_bytes >> 4)), 4), Q6_Vw_vasl_VwR(iy, 4));
  t->ctl = Q6_Vw_vasl_VwR(Q6_V_vand_VV(ix, splat(7)), 7);
  V wx = Q6_V_vor_VV(Q6_Vw_vsub_VwVw(k64, fx), Q6_Vw_vasl_VwR(fx, 8));
  t->wx = Q6_V_vor_VV(wx, Q6_Vw_vasl_VwR(wx, 16));
  const V top = splat(32767);
  V b = Q6_Vw_vmin_VwVw(Q6_Vw_vasl_VwR(fy, 9), top), a = Q6_Vw_vmin_VwVw(Q6_Vw_vasl_VwR(Q6_Vw_vsub_VwVw(k64, fy), 9), top);
  t->wy0 = Q6_V_vor_VV(a, Q6_Vw_vasl_VwR(a, 16));
  t->wy1 = Q6_V_vor_VV(b, Q6_Vw_vasl_VwR(b, 16));
}

// I1's patches where place() says, less their templates, in 1/64 of a step of 8 bits: what(k, difference) for each of the
// batch. Four at a time, a stage after the other: each instruction's result takes a while, and there is always another patch
enum { N = 4 };
#define EACH for (int j = 0; j < N; j++)
template <class F> INL void sample(const Way* t, const uint8_t* base, F what) {
  const uint32_t* addr = (const uint32_t*)&t->addr; const uint32_t* ctl = (const uint32_t*)&t->ctl;
  const int32_t *wx = (const int32_t*)&t->wx, *wy0 = (const int32_t*)&t->wy0, *wy1 = (const int32_t*)&t->wy1;
  const uint8_t* table = (const uint8_t*)t->v->ctl_table; const V* T = t->v->T;
  for (int k = 0; k < kBatch; k += N) {
    V a[N], b[N];
    EACH { const uint8_t* p = base + addr[k + j]; a[j] = *(const HVX_UVector*)p; b[j] = *(const HVX_UVector*)(p + 16); }
    EACH { const V c = *(const V*)(table + ctl[k + j]); a[j] = Q6_V_vdelta_VV(a[j], c); b[j] = Q6_V_vdelta_VV(b[j], c); }
    EACH { a[j] = Q6_Vh_vdmpy_VubRb(a[j], wx[k + j]); b[j] = Q6_Vh_vdmpy_VubRb(b[j], wx[k + j]); }
    EACH { a[j] = Q6_Vh_vmpy_VhRh_s1_rnd_sat(a[j], wy0[k + j]); b[j] = Q6_Vh_vmpy_VhRh_s1_rnd_sat(b[j], wy1[k + j]); }
    EACH a[j] = Q6_Vh_vsub_VhVh(Q6_Vh_vadd_VhVh(a[j], b[j]), T[k + j]);
    what(k, a);
  }
}

// How badly each patch of the batch fits there: the sum of squares around the mean
V cost(Way* __restrict t, const uint8_t* base) {
  const V ones = splath(1);
  V *s1 = t->v->S1, *s2 = t->v->S2;
  sample(t, base, [&](int k, V* d) __attribute__((always_inline)) {
    EACH d[j] = Q6_Vh_vasr_VhR(d[j], 2);
    V p[N], q[N];
    EACH { p[j] = Q6_Vw_vdmpy_VhVh_sat(d[j], ones); q[j] = Q6_Vw_vdmpy_VhVh_sat(d[j], d[j]); }
    EACH { const int r = kRev[k + j]; s1[r] = p[j]; s2[r] = q[j]; }
  });
  const V a = w2f(reduce32(s1)), b = w2f(reduce32(s2));
  return fsub(b, fmul(fmul(a, a), splatf(1.0f / 64.0f)));
}
// The least squares' right side
void step(Way* __restrict t, const uint8_t* base, V* bx, V* by) {
  const V *gx = t->v->GX, *gy = t->v->GY;
  V *s1 = t->v->S1, *s2 = t->v->S2;
  sample(t, base, [&](int k, V* d) __attribute__((always_inline)) {
    EACH d[j] = Q6_Vh_vasr_VhR(d[j], 2);
    V p[N], q[N];
    EACH { p[j] = Q6_Vw_vdmpy_VhVh_sat(d[j], gx[k + j]); q[j] = Q6_Vw_vdmpy_VhVh_sat(d[j], gy[k + j]); }
    EACH { const int r = kRev[k + j]; s1[r] = p[j]; s2[r] = q[j]; }
  });
  *bx = w2f(reduce32(s1));
  *by = w2f(reduce32(s2));
}
// Each texel's weight in the dense flow, 1 / max(1, |difference| in steps of 8 bits), q15
void weights(Way* __restrict t, const uint8_t* base, int first) {
  const V k64 = splath(64), magic = splath(0x77a8), two = splath(0x4000), big = splath(0x6400);
  V* ring = t->ring + (first & t->ring_mask);   // (a batch is never cut: 32 divides the ring)
  sample(t, base, [&](int k, V* d) __attribute__((always_inline)) {
    // 2^20 / m: a start from the float's own bits, then a step of Newton's (the 2^20 as 2^10 twice)
    V f[N], y[N], e[N];
    EACH f[j] = h2hf(Q6_Vh_vmax_VhVh(Q6_Vh_vabs_Vh(d[j]), k64));
    EACH y[j] = Q6_Vh_vsub_VhVh(magic, f[j]);
    EACH e[j] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(f[j], y[j]));
    EACH e[j] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(two, e[j]));
    EACH y[j] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(y[j], e[j]));
    EACH y[j] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(y[j], big));
    EACH y[j] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(y[j], big));
    EACH ring[k + j] = hf2h(y[j]);
  });
}

// The templates of a batch and their matrices: T (1/64), the gradients around their mean (times 16), and the inverse
void templates(Way* __restrict t, const uint8_t* base, const Level& l, const int* ox, const int* oy, V* i11, V* i12, V* i22) {
  const V ones = splath(1);
  V *S1 = t->v->S1, *S2 = t->v->S2;
  const int sb = l.strip_bytes;
  for (int k = 0; k < kBatch; k++) {
    const int x = ox[k] + kPad, o = x & 7;
    const uint8_t* p = base + (x >> 3) * sb + (oy[k] + kPad) * 16;
    const uint8_t* q = o ? p : p - sb;
    const V c = t->v->ctl_table[o], cm = t->v->ctl_table[(o - 1) & 7], cp = t->v->ctl_table[o + 1];
    const V row = *(const HVX_UVector*)p;
    t->v->T[k] = Q6_Vh_vdmpy_VubRb(Q6_V_vdelta_VV(row, c), 0x00400040);
    const V gx = Q6_Vh_vsub_VhVh(Q6_Vh_vdmpy_VubRb(Q6_V_vdelta_VV(row, cp), 0x00010001), Q6_Vh_vdmpy_VubRb(Q6_V_vdelta_VV(*(const HVX_UVector*)q, cm), 0x00010001));
    const V gy = Q6_Vh_vsub_VhVh(Q6_Vh_vdmpy_VubRb(Q6_V_vdelta_VV(*(const HVX_UVector*)(p + 16), c), 0x00010001),
                                 Q6_Vh_vdmpy_VubRb(Q6_V_vdelta_VV(*(const HVX_UVector*)(p - 16), c), 0x00010001));
    t->v->GX[k] = gx; t->v->GY[k] = gy;
    S1[kRev[k]] = Q6_Vw_vdmpy_VhVh_sat(gx, ones);
    S2[kRev[k]] = Q6_Vw_vdmpy_VhVh_sat(gy, ones);
  }
  V mx = Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(reduce32(S1), splat(4)), 3), my = Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(reduce32(S2), splat(4)), 3);
  const int32_t *m1 = (const int32_t*)&mx, *m2 = (const int32_t*)&my;
  V S3[kBatch];
  for (int k = 0; k < kBatch; k++) {
    const V gx = Q6_Vh_vsub_VhVh(Q6_Vh_vasl_VhR(t->v->GX[k], 3), splath(m1[k])), gy = Q6_Vh_vsub_VhVh(Q6_Vh_vasl_VhR(t->v->GY[k], 3), splath(m2[k]));
    t->v->GX[k] = gx; t->v->GY[k] = gy;
    S1[kRev[k]] = Q6_Vw_vdmpy_VhVh_sat(gx, gx);
    S2[kRev[k]] = Q6_Vw_vdmpy_VhVh_sat(gx, gy);
    S3[kRev[k]] = Q6_Vw_vdmpy_VhVh_sat(gy, gy);
  }
  // (the shader's 1e-5 and 1e-9, in these units: 4080^2 and 4080^4)
  const V a = fadd(w2f(reduce32(S1)), splatf(166.5f)), b = w2f(reduce32(S2)), d = fadd(w2f(reduce32(S3)), splatf(166.5f));
  const V det = fsub(fmul(a, d), fmul(b, b));
  const Q good = Q6_Q_vcmp_gt_VsfVsf(det, splatf(277100.0f));
  const V inv = fmul(frecip(Q6_V_vmux_QVV(good, det, splatf(1.0f))), splatf(128.0f));   // (the steps in 1/128 texel)
  const V zero = Q6_V_vzero();
  *i11 = Q6_V_vmux_QVV(good, fmul(d, inv), zero);
  *i22 = Q6_V_vmux_QVV(good, fmul(a, inv), zero);
  *i12 = Q6_V_vmux_QVV(good, fmul(b, inv), zero);
}

INL V lows(V w) { return Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(w, 16), 16); }

// The dense flow of 4 rows of texels, from the patch rows cy - 1 and cy (either may not be there)
void densify(Way* t, const Level& l, int cy, int16_t* ox, int16_t* oy, uint32_t stride) {
  const int gw = l.gw;
  const V zero = Q6_V_vzero();
  const bool up = cy > 0, here = cy < l.gh;
  V last_w[2][4], last_x[2], last_y[2];   // the vector of 16 patches before, for its last one's right half
  for (int j = 0; j < 2; j++) { last_x[j] = last_y[j] = zero; for (int r = 0; r < 4; r++) last_w[j][r] = zero; }
  for (int g = 0; g * 4 < l.w; g += 16) {
    V wl[2][4], wr[2][4], ux[2][2], uy[2][2];   // j 0: the patches above (their lower half), 1: these; left and right halves
    for (int j = 0; j < 2; j++) {
      const bool on = j ? here : up;
      const int first = (cy - 1 + j) * gw + g;
      V z[2][4];
      for (int q = 0; q < 2; q++) {   // 8 patches: their rows of 16 bytes, transposed
        V a[8];
        for (int k = 0; k < 8; k++) a[k] = on && g + q * 8 + k < gw ? t->ring[(first + q * 8 + k) & t->ring_mask] : zero;
        VP b[4], c[4];
        for (int k = 0; k < 4; k++) b[k] = Q6_W_vshuff_VVR(a[k + 4], a[k], -16);          // 0 4 rows..
        c[0] = Q6_W_vshuff_VVR(Q6_V_lo_W(b[2]), Q6_V_lo_W(b[0]), -16);
        c[1] = Q6_W_vshuff_VVR(Q6_V_hi_W(b[2]), Q6_V_hi_W(b[0]), -16);
        c[2] = Q6_W_vshuff_VVR(Q6_V_lo_W(b[3]), Q6_V_lo_W(b[1]), -16);
        c[3] = Q6_W_vshuff_VVR(Q6_V_hi_W(b[3]), Q6_V_hi_W(b[1]), -16);
        // rows 0 1 | 2 3 | 4 5 | 6 7
        const int h = j ? 0 : 1;   // the upper half of these, the lower half of those above
        const VP r0 = Q6_W_vshuff_VVR(h ? Q6_V_lo_W(c[3]) : Q6_V_lo_W(c[2]), h ? Q6_V_lo_W(c[1]) : Q6_V_lo_W(c[0]), -16);
        const VP r1 = Q6_W_vshuff_VVR(h ? Q6_V_hi_W(c[3]) : Q6_V_hi_W(c[2]), h ? Q6_V_hi_W(c[1]) : Q6_V_hi_W(c[0]), -16);
        z[q][0] = Q6_V_lo_W(r0); z[q][1] = Q6_V_hi_W(r0); z[q][2] = Q6_V_lo_W(r1); z[q][3] = Q6_V_hi_W(r1);
      }
      for (int r = 0; r < 4; r++) {
        const VP d = Q6_W_vdeal_VVR(z[1][r], z[0][r], -8);
        wl[j][r] = Q6_V_lo_W(d);
        const V right = Q6_V_hi_W(d);
        wr[j][r] = Q6_V_valign_VVR(right, last_w[j][r], 120);
        last_w[j][r] = right;
      }
      // each patch's motion, 4 times over
      V x = zero, y = zero;
      if (on) {
        int16_t bx[64] __attribute__((aligned(128))), by[64] __attribute__((aligned(128)));
        for (int k = 0; k < 16; k++) { const int c = g + k < gw ? first + k : first + gw - 1 - g; bx[k] = t->px[c]; by[k] = t->py[c]; }
        x = *(V*)bx; y = *(V*)by;
        VP p = Q6_W_vshuff_VVR(x, x, -2); p = Q6_W_vshuff_VVR(Q6_V_lo_W(p), Q6_V_lo_W(p), -4); x = Q6_V_lo_W(p);
        p = Q6_W_vshuff_VVR(y, y, -2); p = Q6_W_vshuff_VVR(Q6_V_lo_W(p), Q6_V_lo_W(p), -4); y = Q6_V_lo_W(p);
      }
      ux[j][0] = x; uy[j][0] = y;
      ux[j][1] = Q6_V_valign_VVR(x, last_x[j], 120); uy[j][1] = Q6_V_valign_VVR(y, last_y[j], 120);
      last_x[j] = x; last_y[j] = y;
    }
    // Around one of the vectors that count (the last patch that's there, left of or at this one)
    const int a = here ? 1 : 0;
    const V inside = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(splath(gw - g < 0 ? 0 : gw - g > 16 ? 64 : (gw - g) * 4), *(const V*)([]() -> const int16_t* {
      static int16_t n[64] __attribute__((aligned(128))); if (!n[1]) for (int i = 0; i < 64; i++) n[i] = i; return n; }())), splath(-1), zero);
    const Q in = Q6_Q_vand_VR(inside, -1);
    const V cx = Q6_V_vmux_QVV(in, ux[a][0], ux[a][1]), cyv = Q6_V_vmux_QVV(in, uy[a][0], uy[a][1]);
    V dx[2][2], dy[2][2];
    for (int j = 0; j < 2; j++) for (int s = 0; s < 2; s++) { dx[j][s] = Q6_Vh_vsub_VhVh_sat(ux[j][s], cx); dy[j][s] = Q6_Vh_vsub_VhVh_sat(uy[j][s], cyv); }
    for (int r = 0; r < 4; r++) {
      const V w0 = wl[0][r], w1 = wr[0][r], w2 = wl[1][r], w3 = wr[1][r];   // q14 each
      const V sum = Q6_Vh_vadd_VhVh(Q6_Vh_vavg_VhVh(w0, w1), Q6_Vh_vavg_VhVh(w2, w3));   // half the sum: to 2
      // 1 / sum, then each share in q15
      const V f = h2hf(Q6_Vh_vmax_VhVh(sum, splath(32)));
      V y = Q6_Vh_vsub_VhVh(splath(0x77a8), f);
      for (int i = 0; i < 2; i++) y = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(y, Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(splath(0x4000), Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(f, y))))));
      const V scale = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(y, splath(0x7400)));      // 2^14 / sum
      auto share = [&](V w) { return hf2h(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(h2hf(w), scale))); };   // q15 (one patch alone: 32768, saturated)
      const V s0 = share(w0), s1 = share(w1), s2 = share(w2), s3 = share(w3);
      auto mix = [&](V (*d)[2], V c) {
        V o = Q6_Vh_vadd_VhVh_sat(Q6_Vh_vmpy_VhVh_s1_rnd_sat(d[0][0], s0), Q6_Vh_vmpy_VhVh_s1_rnd_sat(d[0][1], s1));
        o = Q6_Vh_vadd_VhVh_sat(o, Q6_Vh_vadd_VhVh_sat(Q6_Vh_vmpy_VhVh_s1_rnd_sat(d[1][0], s2), Q6_Vh_vmpy_VhVh_s1_rnd_sat(d[1][1], s3)));
        return Q6_Vh_vadd_VhVh_sat(o, c);
      };
      *(V*)(ox + r * stride + g * 4) = mix(dx, cx);
      *(V*)(oy + r * stride + g * 4) = mix(dy, cyv);
    }
  }
}

// A way at one level
void search(Session* s, int w, int li) {
  Way* t = s->way[w];
  const Level& l = s->l[li];
  const int b = s->parity, a = 1 - b;
  const uint8_t *i0 = l.luma[w == 0 ? a : b], *i1 = l.luma[w == 0 ? b : a];
  const bool coarsest = li == s->levels - 1;
  const Level* up = coarsest ? nullptr : &s->l[li + 1];
  int ox[kBatch] __attribute__((aligned(128))), oy[kBatch] __attribute__((aligned(128)));
  int gx = 0, gy = 0, dense = 0;
  int16_t *fx = t->fx, *fy = t->fy;
  for (int i = 0; i < l.n; i += kBatch) {
    const int32_t *f0 = nullptr, *f1 = nullptr, *f2 = nullptr;
    int32_t* cand[5]; for (int c = 0; c < 5; c++) cand[c] = (int32_t*)&t->cand[c];
    auto rows = [&] {
      if (!up) return;
      const int y = gy * 4, last = up->h - 1;
      auto at = [&](int q) { q = q > last ? last : q; return up->flow[w] + q * up->stride; };
      f0 = at(y / 2); f1 = at((y + 4) / 2); f2 = at((y + 7) / 2);
    };
    rows();
    for (int k = 0; k < kBatch; k++) {
      ox[k] = gx * 4; oy[k] = gy * 4;
      if (up) {
        const int last = up->w - 1; int x0 = gx * 2, x1 = x0 + 2, x2 = x0 + 3;
        if (x2 > last) { x2 = last; if (x1 > last) x1 = last; if (x0 > last) x0 = last; }
        cand[0][k] = f1[x1]; cand[1][k] = f0[x0]; cand[2][k] = f0[x2]; cand[3][k] = f2[x0]; cand[4][k] = f2[x2];
      }
      if (i + k + 1 < l.n && ++gx == l.gw) { gx = 0; gy++; rows(); }
    }
    V i11, i12, i22;
    templates(t, i0, l, ox, oy, &i11, &i12, &i22);
    const V X = Q6_Vw_vasl_VwR(*(V*)ox, 7), Y = Q6_Vw_vasl_VwR(*(V*)oy, 7);
    V u = Q6_V_vzero(), v = Q6_V_vzero();
    place(t, l, X, Y);
    V best = cost(t, i1);
    const V tie = splatf(16.6f);   // (1e-6)
    if (coarsest) {
      for (int c = 0; c < 81; c++) {
        if (c == 40) continue;
        const V cu = splat((c % 9 - 4) * 128), cv = splat((c / 9 - 4) * 128);
        place(t, l, Q6_Vw_vadd_VwVw(X, cu), Q6_Vw_vadd_VwVw(Y, cv));
        const V e = cost(t, i1);
        const Q better = Q6_Q_vcmp_gt_VsfVsf(fsub(best, tie), e);
        best = Q6_V_vmux_QVV(better, e, best); u = Q6_V_vmux_QVV(better, cu, u); v = Q6_V_vmux_QVV(better, cv, v);
      }
    } else {
      for (int c = 0; c < 5; c++) {
        const V f = t->cand[c], cu = Q6_Vw_vasl_VwR(lows(f), 1), cv = Q6_Vw_vasl_VwR(Q6_Vw_vasr_VwR(f, 16), 1);
        place(t, l, Q6_Vw_vadd_VwVw(X, cu), Q6_Vw_vadd_VwVw(Y, cv));
        const V e = cost(t, i1);
        const Q better = Q6_Q_vcmp_gt_VsfVsf(fsub(best, tie), e);
        best = Q6_V_vmux_QVV(better, e, best); u = Q6_V_vmux_QVV(better, cu, u); v = Q6_V_vmux_QVV(better, cv, v);
      }
    }
    const V u0 = u, v0 = v;
    for (int k = 0; k < s->steps; k++) {
      place(t, l, Q6_Vw_vadd_VwVw(X, u), Q6_Vw_vadd_VwVw(Y, v));
      V bx, by;
      step(t, i1, &bx, &by);
      const V du = fsub(fmul(i11, bx), fmul(i12, by)), dv = fsub(fmul(i22, by), fmul(i12, bx));
      u = Q6_Vw_vsub_VwVw(u, clampw(fround(du), -4096, 4096));
      v = Q6_Vw_vsub_VwVw(v, clampw(fround(dv), -4096, 4096));
    }
    {   // (ran off: back to the start)
      const V dx = clampw(Q6_Vw_vsub_VwVw(u, u0), -4096, 4096), dy = clampw(Q6_Vw_vsub_VwVw(v, v0), -4096, 4096);
      const V d = Q6_Vw_vadd_VwVw(Q6_Vw_vdmpy_VhVh_sat(dx, dx), Q6_Vw_vdmpy_VhVh_sat(dy, dy));   // (they fit 16 bits; the sign's own half adds 1 at most)
      const Q far = Q6_Q_vcmp_gt_VwVw(d, splat(1024 * 1024));
      u = clampw(Q6_V_vmux_QVV(far, u0, u), -32767, 32767); v = clampw(Q6_V_vmux_QVV(far, v0, v), -32767, 32767);
    }
    place(t, l, Q6_Vw_vadd_VwVw(X, u), Q6_Vw_vadd_VwVw(Y, v));
    weights(t, i1, i);
    {
      int16_t h[64] __attribute__((aligned(128)));
      *(V*)h = Q6_Vh_vpacke_VwVw(v, u);
      memcpy(t->px + i, h, 64); memcpy(t->py + i, h + 32, 64);
    }
    // The rows of texels whose patches are all there
    const int have = i + kBatch >= l.n ? l.gh + 1 : (i + kBatch) / l.gw;
    for (; dense < have && dense * 4 < l.h; dense++) densify(t, l, dense, fx + dense * 4 * t->fstride, fy + dense * 4 * t->fstride, t->fstride);
  }
  if (li) {   // for the next level: x and y together
    for (int y = 0; y < l.h; y++) {
      const V *p = (const V*)(fx + y * t->fstride), *q = (const V*)(fy + y * t->fstride);
      V* o = (V*)(l.flow[w] + y * l.stride);
      for (int x = 0; x < l.w; x += 64) { const VP z = Q6_W_vshuff_VVR(*q++, *p++, -2); *o++ = Q6_V_lo_W(z); if (x + 32 < l.stride) *o++ = Q6_V_hi_W(z); }
    }
  }
}

INL V median3(V a, V b, V c) { return Q6_Vh_vmax_VhVh(Q6_Vh_vmin_VhVh(a, b), Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(a, b), c)); }
// 1/128 as half floats
INL V half(V h) {
  const V f = h2hf(h);
  const Q zero = Q6_Q_vcmp_eq_VhVh(h, Q6_V_vzero());
  return Q6_V_vmux_QVV(zero, f, Q6_Vh_vsub_VhVh(f, splath(kFlowQ << 10)));
}

// The finest flow's 3x3 median, out as pairs of half floats in texels
void median(Session* s, int w) {
  Way* t = s->way[w];
  const Level& l = s->l[0];
  const uint32_t fs = t->fstride;
  for (int pass = 0; pass < 2; pass++) {   // the borders, repeated
    int16_t* f = pass ? t->fy : t->fx;
    for (int y = 0; y < l.h; y++) { int16_t* r = f + y * fs; r[-1] = r[0]; r[l.w] = r[l.w - 1]; }
  }
  for (int y = 0; y < l.h; y++) {
    const int ya = y ? y - 1 : 0, yb = y + 1 < l.h ? y + 1 : y;
    HVX_UVector* o = (HVX_UVector*)(s->out[w] + y * s->out_stride);
    // Each column of 3 in order (lo, mid, hi), which its neighbours use too: the median of 9 is that of the largest lo,
    // the median mid and the smallest hi of three columns
    struct Col { V lo, mid, hi; } c[2][3];   // x, y: the vectors before, at and after
    auto col = [&](int pass, int x, Col* k) __attribute__((always_inline)) {
      const int16_t* f = (pass ? t->fy : t->fx) + x;
      const V p = *(const V*)(f + ya * (int)fs), q = *(const V*)(f + y * (int)fs), r = *(const V*)(f + yb * (int)fs);
      const V a = Q6_Vh_vmin_VhVh(p, q), b = Q6_Vh_vmax_VhVh(p, q), m = Q6_Vh_vmin_VhVh(b, r);
      k->hi = Q6_Vh_vmax_VhVh(b, r); k->lo = Q6_Vh_vmin_VhVh(a, m); k->mid = Q6_Vh_vmax_VhVh(a, m);
    };
    for (int j = 0; j < 2; j++) { col(j, -64, &c[j][0]); col(j, 0, &c[j][1]); }
    for (int x = 0; x < l.w; x += 64) {
      V m[2];
      for (int j = 0; j < 2; j++) {
        Col* k = c[j];
        col(j, x + 64, &k[2]);
#define LEFT(f) Q6_V_valign_VVR(k[1].f, k[0].f, 126)
#define RIGHT(f) Q6_V_valign_VVR(k[2].f, k[1].f, 2)
        const V lo = Q6_Vh_vmax_VhVh(Q6_Vh_vmax_VhVh(LEFT(lo), k[1].lo), RIGHT(lo)), hi = Q6_Vh_vmin_VhVh(Q6_Vh_vmin_VhVh(LEFT(hi), k[1].hi), RIGHT(hi));
        m[j] = half(median3(lo, median3(LEFT(mid), k[1].mid, RIGHT(mid)), hi));
#undef LEFT
#undef RIGHT
        k[0] = k[1]; k[1] = k[2];
      }
      const VP z = Q6_W_vshuff_VVR(m[1], m[0], -2);
      *o++ = Q6_V_lo_W(z); *o++ = Q6_V_hi_W(z);
    }
  }
}

void run_way(Session* s, int w) {
  const uint64_t t0 = qurt_sysclock_get_hw_ticks();
  Way* t = s->way[w];
  for (int o = 0; o < 8; o++) t->v->ctl_table[o] = t->controls[o];
  for (int l = s->levels - 1; l >= 0; l--) search(s, w, l);
  const uint64_t t1 = qurt_sysclock_get_hw_ticks();
  median(s, w);
  s->ticks[1 + w] = t1 - t0;
  s->ticks[3 + w] = qurt_sysclock_get_hw_ticks() - t1;
}

// A level's bytes with their borders, as strips
void strips(const Session* s, const uint8_t* plane, Level& l, int parity) {
  const uint32_t ps = s->plane_stride;
  for (int k = 0; k < l.strips; k++) {
    uint64_t* o = (uint64_t*)(l.luma[parity] + k * l.strip_bytes);
    const uint8_t* p = plane + k * 8;
    for (int y = 0; y < l.rows; y++, p += ps, o += 2) { o[0] = ((const uint64_t*)p)[0]; o[1] = ((const uint64_t*)p)[1]; }
  }
}
void borders(const Session* s, uint8_t* plane, const Level& l) {
  const uint32_t ps = s->plane_stride;
  for (int y = 0; y < l.h; y++) {
    uint8_t* r = plane + (y + kPad) * ps;
    memset(r, r[kPad], kPad);
    memset(r + kPad + l.w, r[kPad + l.w - 1], ps - kPad - l.w);
  }
  for (int y = 0; y < kPad; y++) memcpy(plane + y * ps, plane + kPad * ps, ps);
  for (int y = kPad + l.h; y < l.rows; y++) memcpy(plane + y * ps, plane + (kPad + l.h - 1) * ps, ps);
}
// The pyramid of a frame: from floats (0 to 1, rows one after another)
void pyramid(Session* s, const float* in, int parity) {
  const uint32_t ps = s->plane_stride;
  const V k255 = splatf(255.0f), h = splatf(0.5f);
  Level& l = s->l[0];
  for (int y = 0; y < l.h; y++) {
    const HVX_UVector* p = (const HVX_UVector*)(in + y * l.w);
    HVX_UVector* o = (HVX_UVector*)(s->plane[0] + (y + kPad) * ps + kPad);
    for (int x = 0; x < l.w; x += 128) {
      V q[4];
      for (int k = 0; k < 4; k++) q[k] = x + k * 32 < l.w ? f2w(fadd(fmul(*p++, k255), h)) : Q6_V_vzero();
      *o++ = Q6_Vub_vpack_VhVh_sat(Q6_Vh_vpack_VwVw_sat(q[3], q[2]), Q6_Vh_vpack_VwVw_sat(q[1], q[0]));
    }
  }
  borders(s, s->plane[0], l);
  strips(s, s->plane[0], l, parity);
  for (int k = 1; k < s->levels; k++) {
    Level& d = s->l[k];
    const uint8_t* src = s->plane[(k - 1) & 1]; uint8_t* dst = s->plane[k & 1];
    for (int y = 0; y < d.h; y++) {
      const HVX_UVector *a = (const HVX_UVector*)(src + (2 * y + kPad) * ps + kPad), *b = (const HVX_UVector*)((const uint8_t*)a + ps);
      HVX_UVector* o = (HVX_UVector*)(dst + (y + kPad) * ps + kPad);
      for (int x = 0; x < d.w; x += 128) {
        V q[2];
        for (int j = 0; j < 2; j++, a++, b++)
          q[j] = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh(Q6_Vh_vadd_VhVh(Q6_Vh_vdmpy_VubRb(*a, 0x01010101), Q6_Vh_vdmpy_VubRb(*b, 0x01010101)), splath(2)), 2);
        *o++ = Q6_Vb_vpacke_VhVh(q[1], q[0]);
      }
    }
    borders(s, dst, d);
    strips(s, dst, d, parity);
  }
}

void worker_main(void* p) {
  Session::Worker* t = (Session::Worker*)p;
  Session* s = t->s;
  for (;;) {
    qurt_sem_down(&t->go);
    if (s->quit) break;
    t->hvx_ok = qurt_hvx_lock(QURT_HVX_MODE_128B) == QURT_EOK;
    if (t->w == 0) {
      const uint64_t t0 = qurt_sysclock_get_hw_ticks();
      if (t->hvx_ok) pyramid(s, s->in, s->parity);
      s->ticks[0] = qurt_sysclock_get_hw_ticks() - t0;
      if (s->flows) qurt_sem_up(&s->worker[1].go);
    }
    if (t->hvx_ok && s->flows) run_way(s, t->w);
    if (t->hvx_ok) qurt_hvx_unlock();
    qurt_sem_up(&s->done);
  }
  qurt_thread_exit(0);
}

int power(Session* s, int corner) {   // 0: none
  HAP_power_request_t r;
  memset(&r, 0, sizeof r);
  r.type = HAP_power_set_HVX;
  r.hvx.power_up = corner ? TRUE : FALSE;
  int rc = HAP_power_set(s, &r);
  memset(&r, 0, sizeof r);
  r.type = HAP_power_set_DCVS_v3;
  const HAP_dcvs_voltage_corner_t c = corner == 0 ? HAP_DCVS_VCORNER_DISABLE : corner == 1 ? HAP_DCVS_VCORNER_SVS : corner == 2 ? HAP_DCVS_VCORNER_NOM
                                     : corner == 3 ? HAP_DCVS_VCORNER_TURBO : HAP_DCVS_VCORNER_MAX;
  r.dcvs_v3.set_dcvs_enable = TRUE;
  r.dcvs_v3.dcvs_enable = corner ? FALSE : TRUE;
  r.dcvs_v3.dcvs_option = corner ? HAP_DCVS_V2_PERFORMANCE_MODE : HAP_DCVS_V2_POWER_SAVER_MODE;
  r.dcvs_v3.set_core_params = r.dcvs_v3.set_bus_params = TRUE;
  r.dcvs_v3.core_params.min_corner = r.dcvs_v3.core_params.max_corner = r.dcvs_v3.core_params.target_corner = c;
  r.dcvs_v3.bus_params.min_corner = r.dcvs_v3.bus_params.max_corner = r.dcvs_v3.bus_params.target_corner = c;
  r.dcvs_v3.set_sleep_disable = TRUE;
  r.dcvs_v3.sleep_disable = FALSE;
  if (corner) { r.dcvs_v3.set_latency = TRUE; r.dcvs_v3.latency = 100; }
  const int rc2 = HAP_power_set(s, &r);
  s->power = corner;
  return rc ? rc : rc2;
}

void stop(Session* s) {
  s->quit = 1;
  for (int i = 0; i < 2; i++) {
    Session::Worker& t = s->worker[i];
    if (t.on) { int st; qurt_sem_up(&t.go); qurt_thread_join(t.tid, &st); qurt_sem_destroy(&t.go); }
    free(t.stack); t.stack = nullptr; t.on = 0;
  }
  s->quit = 0;
  if (s->vtcm_ctx) HAP_compute_res_release(s->vtcm_ctx);
  s->vtcm_ctx = 0; s->vtcm = nullptr;
  free(s->ddr); s->ddr = nullptr;
  if (s->power) power(s, 0);
  s->levels = s->have = 0;
}

// The same walk gives the sizes (base null) and then the places
struct Arena { uint8_t* p; uint32_t n; void* take(uint32_t b) { void* r = p ? p + n : nullptr; n += (b + 127) & ~127u; return r; } };

void levels(Session* s, Arena& a, int from, int to) {
  for (int k = from; k < to; k++) {
    Level& l = s->l[k];
    for (int i = 0; i < 2; i++) l.luma[i] = (uint8_t*)a.take(l.strip_bytes * l.strips + 128);
  }
}

int start(Session* s, int w, int h, int steps, int corner, int* info) {
  stop(s);
  if (w < 16 || h < 16 || w > 2000 || h > 2000 || steps < 1 || steps > 16) return AEE_EBADPARM;
  s->w = w; s->h = h; s->steps = steps;
  int n = 0;
  for (int x = w, y = h; n < kLevels && x >= 16 && y >= 16; x = (x + 1) / 2, y = (y + 1) / 2, n++) {
    Level& l = s->l[n];
    l.w = x; l.h = y; l.gw = (x - 8 + 3) / 4 + 1; l.gh = (y - 8 + 3) / 4 + 1; l.n = l.gw * l.gh;
    l.strips = (x - 1 + kPad) / 8 + 1; l.rows = y + 2 * kPad; l.strip_bytes = l.rows * 16;
    l.stride = (x + 31) & ~31;
  }
  s->levels = n;
  int ring = 256;   // two rows of patches and a batch
  while (ring < s->l[0].gw * 2 + 2 * kBatch) ring *= 2;
  s->plane_stride = (w + 48 + 255) & ~127u;
  // VTCM: the two ways' work and as many levels as fit, the small ones first
  const uint32_t work = 2 * (((sizeof(Vectors) + 127) & ~127u) + ring * 128);
  unsigned total = 0, avail = 0;
  HAP_compute_res_query_VTCM(0, &total, nullptr, &avail, nullptr);
  uint32_t need = work; int from = n;
  for (int k = n - 1; k >= 0; k--) { Arena a{nullptr, 0}; levels(s, a, k, k + 1); if (need + a.n > avail) break; need += a.n; from = k; }
  need = (need + 0xffff) & ~0xffffu;
  compute_res_attr_t at;
  if (avail >= need && HAP_compute_res_attr_init(&at) == 0 && HAP_compute_res_attr_set_vtcm_param(&at, need, 0) == 0) {
    s->vtcm_ctx = HAP_compute_res_acquire(&at, 20000);
    if (s->vtcm_ctx) s->vtcm = (uint8_t*)HAP_compute_res_attr_get_vtcm_ptr(&at);
  }
  if (!s->vtcm) from = n;
  const uint32_t fstride = ((w + 63) & ~63) + 192;
  for (int pass = 0; pass < 2; pass++) {
    Arena d{pass ? s->ddr : nullptr, 0}, v{pass ? s->vtcm : nullptr, 0};
    for (int i = 0; i < 2; i++) {
      s->way[i] = (Way*)d.take(sizeof(Way));
      Vectors* w = (Vectors*)(s->vtcm ? v : d).take(sizeof(Vectors));
      V* k = (V*)(s->vtcm ? v : d).take(ring * 128);
      if (pass) { s->way[i]->v = w; s->way[i]->ring = k; s->way[i]->ring_mask = ring - 1; }
    }
    levels(s, v, from, n);
    levels(s, d, 0, from);
    for (int k = 1; k < n; k++) for (int i = 0; i < 2; i++) s->l[k].flow[i] = (int32_t*)d.take(s->l[k].stride * 4 * s->l[k].h);
    for (int i = 0; i < 2; i++) s->plane[i] = (uint8_t*)d.take(s->plane_stride * (h + 2 * kPad) + 256);
    for (int i = 0; i < 2; i++) {
      int16_t *px = (int16_t*)d.take(s->l[0].n * 2 + 256), *py = (int16_t*)d.take(s->l[0].n * 2 + 256);
      int16_t *fx = (int16_t*)d.take(fstride * 2 * (h + 4)), *fy = (int16_t*)d.take(fstride * 2 * (h + 4));
      if (pass) { Way* t = s->way[i]; t->px = px; t->py = py; t->fx = fx + 64; t->fy = fy + 64; t->fstride = fstride; }
    }
    if (!pass && !(s->ddr = (uint8_t*)memalign(128, d.n))) { stop(s); return AEE_ENOMEMORY; }
  }
  // vdelta's controls: pairs of neighbours from rows of 16 bytes, starting at each of the 8 places
  for (int o = 0; o < 8; o++) {
    uint8_t c[128] __attribute__((aligned(128)));
    memset(c, 0, 128);
    for (int q = 0; q < 128; q++) {
      int p = (q & ~15) + o + ((q & 15) >> 1) + (q & 1);
      for (int b = 64; b; b >>= 1) if ((p ^ q) & b) { p ^= b; c[p] |= b; }
    }
    for (int i = 0; i < 2; i++) s->way[i]->controls[o] = *(const V*)c;
  }
  const int rc = power(s, corner);
  const int stack = 64 * 1024;
  qurt_sem_init_val(&s->done, 0);
  for (int i = 0; i < 2; i++) {
    Session::Worker& t = s->worker[i];
    t.s = s; t.w = i;
    if (!(t.stack = memalign(128, stack))) { stop(s); return AEE_ENOMEMORY; }
    qurt_sem_init_val(&t.go, 0);
    qurt_thread_attr_t ta; qurt_thread_attr_init(&ta);
    qurt_thread_attr_set_name(&ta, i ? "fgflow1" : "fgflow0"); qurt_thread_attr_set_stack_addr(&ta, t.stack); qurt_thread_attr_set_stack_size(&ta, stack);
    qurt_thread_attr_set_priority(&ta, qurt_thread_get_priority(qurt_thread_get_id()));
    if (qurt_thread_create(&t.tid, &ta, worker_main, &t) != QURT_EOK) { qurt_sem_destroy(&t.go); stop(s); return AEE_ENOMEMORY; }
    t.on = 1;
  }
  info[0] = n; info[1] = s->vtcm ? from : -1; info[2] = need >> 10; info[3] = avail >> 10; info[4] = rc;
  info[5] = (qurt_hvx_get_units() >> 8) & 255; info[6] = s->out_stride = w * 2; info[7] = total >> 10;
  return 0;
}

// The next frame's luma in; with one before it, both flows out
int frame(Session* s, const float* in, uint32_t in_bytes, uint8_t* out, uint32_t out_bytes, int flags, int64_t* stats) {
  if (!s->levels) return AEE_EBADPARM;
  const uint32_t one = s->w * 4 * s->h;
  if (in_bytes < one + 128 || out_bytes < 2 * one + 512) return AEE_EBADPARM;
  const uint64_t t0 = qurt_sysclock_get_hw_ticks(), c0 = qurt_get_core_pcycles();
  if (flags & 1) s->have = 0;   // (a new start)
  s->parity ^= 1;
  if (s->have < 2) s->have++;
  s->in = in; s->flows = s->have >= 2 && !(flags & 2);
  s->out[0] = (uint16_t*)out; s->out[1] = (uint16_t*)(out + ((one + 383) & ~127u));
  for (int i = 0; i < 6; i++) s->ticks[i] = 0;
  qurt_sem_up(&s->worker[0].go);
  qurt_sem_down(&s->done);
  if (s->flows) qurt_sem_down(&s->done);
  const int rc = s->worker[0].hvx_ok && (!s->flows || s->worker[1].hvx_ok) ? 0 : AEE_EUNSUPPORTED;
  stats[0] = qurt_sysclock_get_hw_ticks() - t0;
  for (int i = 0; i < 5; i++) stats[1 + i] = s->ticks[i];
  stats[6] = qurt_get_core_pcycles() - c0;
  return rc;
}

}  // namespace

// ---- FastRPC: the DSP's process calls this for each call of the app's (method, buffers in, buffers out, handles; the
// argument array is that of https://github.com/qualcomm/fastrpc, BSD-3-Clause). The app's end: lsfg/npu.cpp.
typedef union { struct { void* pv; size_t nLen; } buf; uint64_t h64; } remote_arg;
#define CALL(method, in, out, hin, hout) ((uint32_t)(method) << 24 | (in) << 16 | (out) << 8 | (hin) << 4 | (hout))

extern "C" __attribute__((visibility("default"))) int fgflow_skel_handle_invoke(uint64_t h, uint32_t scalars, remote_arg* a) {
  const uint32_t call = scalars & 0x1fffffffu;
  Session* s = (Session*)(uintptr_t)h;
  if (!a) return AEE_EBADPARM;
  if (call == CALL(0, 2, 0, 0, 1)) {
    s = (Session*)memalign(128, sizeof(Session));
    if (!s) return AEE_ENOMEMORY;
    memset(s, 0, sizeof *s);
    s->magic = kMagic;
    a[2].h64 = (uint64_t)(uintptr_t)s;
    return 0;
  }
  if (call == CALL(1, 0, 0, 1, 0)) s = (Session*)(uintptr_t)a[0].h64;
  if (!s || s->magic != kMagic) return AEE_EBADPARM;
  switch (call) {
    case CALL(1, 0, 0, 1, 0): stop(s); s->magic = 0; free(s); return 0;
    case CALL(2, 1, 1, 0, 0): {   // start: width, height, steps, power -> what there is (8 numbers)
      int v[4], info[8] = {0};
      if (a[0].buf.nLen < sizeof v || a[1].buf.nLen < sizeof info) return AEE_EBADPARM;
      memcpy(v, a[0].buf.pv, sizeof v);
      const int rc = start(s, v[0], v[1], v[2], v[3], info);
      memcpy(a[1].buf.pv, info, sizeof info);
      return rc;
    }
    case CALL(3, 2, 2, 0, 0): {   // frame: flags | luma -> flows, times
      int flags; int64_t st[8] = {0};
      if (a[0].buf.nLen < 4 || a[3].buf.nLen < sizeof st) return AEE_EBADPARM;
      memcpy(&flags, a[0].buf.pv, 4);
      const int rc = frame(s, (const float*)a[1].buf.pv, a[1].buf.nLen, (uint8_t*)a[2].buf.pv, a[2].buf.nLen, flags, st);
      memcpy(a[3].buf.pv, st, sizeof st);
      return rc;
    }
    case CALL(4, 0, 0, 0, 0): stop(s); return 0;
  }
  return AEE_EUNSUPPORTED;
}
