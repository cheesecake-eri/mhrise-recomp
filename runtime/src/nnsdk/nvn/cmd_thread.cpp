// The command recording thread: the executor's vkCmd* calls into its submission's command buffer are copied into a ring and
// made by a second thread, so the executor's own work (walking the game's commands, descriptors, pipeline lookups,
// copies of game memory) and the driver's recording of the calls run side by side. After Cherry Native's command
// encoder (github.com/skoghostz/cherry-native, dm/gfx/vk_android/vka_enc.c, GPL-3.0; there the driver's recording was
// about a quarter of its replay thread's time on an Adreno 840).
//
// - Only the calls into the command buffer cmd_thread_start named are deferred, until its vkEndCommandBuffer or
//   vkResetCommandBuffer (or cmd_thread_stop), which wait until every call is made. Calls into any other command buffer
//   go to the driver directly: the vkCmd* entries volk keeps go through here (cmd_thread_install, after the instance's
//   functions are loaded). The executor uses that command buffer only under its mutex: one producer at a time.
// - Arguments are copied when the call is made (arrays, and what their structures point to), so the caller may reuse its
//   memory at once. A call with a pNext chain, or one not copied here, first waits until the ring is empty and then
//   goes to the driver directly, in its place in the order.
// - One producer (the executor's submit thread), one consumer; the consumer spins a little when the ring runs empty and
//   then sleeps on a futex, as the producer does when it must wait for the consumer.
// - The contents of the descriptor sets made for that command buffer are written there too (cmd_thread_update_sets and
//   _template), in their place before the bind: a set is new when it's written, and what it points to (views, samplers,
//   buffers) is only destroyed once the GPU is done with the submission. <data>/no_set_thread: on the submit thread.
// <data>/no_cmd_thread (read at each submission): every call made on the submit thread, as before.

#include "nnsdk/nvn/cmd_thread.h"

#include <linux/futex.h>
#include <pthread.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <thread>

#include "nnsdk/nvn/commands.h"
#include "nnsdk/nvn/flags.h"
#include "nnsdk/nvn/vk.h"

namespace nvn {
namespace {

// The functions deferred, and those only ordered (made directly after the ring empties)
#define CMD_DEFERRED(X)                                                                                                    \
    X(vkCmdBindPipeline) X(vkCmdBindDescriptorSets) X(vkCmdPushConstants) X(vkCmdBindVertexBuffers)                      \
    X(vkCmdBindIndexBuffer) X(vkCmdDraw) X(vkCmdDrawIndexed) X(vkCmdDrawIndirect) X(vkCmdDrawIndexedIndirect)              \
    X(vkCmdDrawIndirectCountKHR) X(vkCmdDrawIndexedIndirectCountKHR) X(vkCmdDispatch) X(vkCmdDispatchIndirect)             \
    X(vkCmdSetViewport) X(vkCmdSetScissor) X(vkCmdSetDepthBias) X(vkCmdSetBlendConstants) X(vkCmdSetStencilCompareMask)    \
    X(vkCmdSetStencilWriteMask) X(vkCmdSetStencilReference) X(vkCmdSetCullModeEXT) X(vkCmdSetFrontFaceEXT)                 \
    X(vkCmdSetDepthTestEnableEXT) X(vkCmdSetDepthWriteEnableEXT) X(vkCmdSetDepthCompareOpEXT)                              \
    X(vkCmdSetStencilTestEnableEXT) X(vkCmdSetStencilOpEXT) X(vkCmdPipelineBarrier) X(vkCmdBeginRenderPass)                \
    X(vkCmdEndRenderPass) X(vkCmdCopyBuffer) X(vkCmdFillBuffer) X(vkCmdClearAttachments) X(vkCmdCopyBufferToImage)         \
    X(vkCmdClearColorImage) X(vkCmdSetVertexInputEXT) X(vkCmdPushDescriptorSetKHR)
#define CMD_ORDERED(X)                                                                                                     \
    X(vkCmdCopyImageToBuffer) X(vkCmdBlitImage) X(vkCmdCopyImage) X(vkCmdResetQueryPool) X(vkCmdWriteTimestamp)            \
    X(vkCmdUpdateBuffer) X(vkCmdClearDepthStencilImage)

#define CMD_ID(f) E_##f,
enum : uint32_t { E_WRAP = 0, CMD_DEFERRED(CMD_ID) E_updateSets, E_updateTemplate, E_COUNT };
#define CMD_REAL(f) PFN_##f f = nullptr;
struct Real {
    CMD_DEFERRED(CMD_REAL)
    CMD_ORDERED(CMD_REAL)
    PFN_vkEndCommandBuffer vkEndCommandBuffer = nullptr;
    PFN_vkResetCommandBuffer vkResetCommandBuffer = nullptr;
} R;

constexpr uint64_t kRing = 8u << 20;  // bytes: a heavy frame's ~2,500 draws make well under a megabyte of calls
uint8_t* g_ring = nullptr;
std::atomic<uint64_t> g_head{0}, g_tail{0};  // bytes published / taken (positions mod kRing)
uint64_t g_ph = 0;                           // the producer's head, published at each call's end
std::atomic<uint32_t> g_cseq{0}, g_pseq{0};  // futex words: the consumer sleeps on one, the producer on the other
std::atomic<int> g_csleep{0}, g_pwait{0};
std::atomic<VkCommandBuffer> g_cb{VK_NULL_HANDLE};
std::atomic<bool> g_up{false};
std::atomic<uint64_t> g_calls{0}, g_direct{0}, g_waits{0}, g_wait_ns{0}, g_sets{0};
bool g_defer_sets = true;  // (the producer's; read at each submission: no_set_thread)

struct Hdr {
    uint32_t id, size;  // size: the whole record, a multiple of 8
};
constexpr uint32_t a8(size_t n) { return static_cast<uint32_t>((n + 7) & ~size_t{7}); }

long futex_wait(std::atomic<uint32_t>* a, uint32_t v) {
    timespec t{0, 50'000'000};  // (bounded: the loops check again)
    return syscall(SYS_futex, reinterpret_cast<uint32_t*>(a), FUTEX_WAIT_PRIVATE, v, &t, nullptr, 0);
}
void futex_wake(std::atomic<uint32_t>* a) {
    syscall(SYS_futex, reinterpret_cast<uint32_t*>(a), FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
}
uint64_t now_ns() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}

void publish() {
    g_head.store(g_ph);  // (sequentially consistent with the sleep flags: a sleeper is always seen)
    if (g_csleep.load()) {
        g_cseq.fetch_add(1, std::memory_order_release);
        futex_wake(&g_cseq);
    }
}

// The producer waits until the consumer has taken everything up to want
void wait_tail(uint64_t want) {
    publish();
    if (g_tail.load(std::memory_order_acquire) >= want) return;
    const uint64_t t0 = now_ns();
    g_waits.fetch_add(1, std::memory_order_relaxed);
    for (;;) {
        for (int spin = 0; spin < 2000; spin++) {
            if (g_tail.load(std::memory_order_acquire) >= want) {
                g_wait_ns.fetch_add(now_ns() - t0, std::memory_order_relaxed);
                return;
            }
            if (spin > 64) std::this_thread::yield();
        }
        const uint32_t seq = g_pseq.load(std::memory_order_acquire);
        g_pwait.store(1);
        if (g_tail.load() < want) futex_wait(&g_pseq, seq);
        g_pwait.store(0);
    }
}

// Room for a record of n bytes at the head, wrapping (a WRAP record fills the rest of the ring) and waiting for the
// consumer when the ring is full. Returns where to write it.
uint8_t* reserve(uint32_t n) {
    uint64_t pos = g_ph % kRing;
    if (pos + n > kRing) {  // to the start: the end of the ring is skipped
        const uint32_t rest = static_cast<uint32_t>(kRing - pos);
        if (g_ph + rest - g_tail.load(std::memory_order_acquire) > kRing) wait_tail(g_ph + rest - kRing);
        Hdr h{E_WRAP, rest};
        memcpy(g_ring + pos, &h, sizeof h);
        g_ph += rest;
        pos = 0;
    }
    if (g_ph + n - g_tail.load(std::memory_order_acquire) > kRing) wait_tail(g_ph + n - kRing);
    return g_ring + pos;
}
// A sleeping consumer is woken once this much is waiting for it (or at any wait: wait_tail publishes and wakes), not
// at every 4 KB: a wake is a syscall on the submit thread, the one the frame waits for. 16 KB is some tens of calls:
// with 64 KB the submit thread spent 6.5 % of its time (the hunt profile) waiting at the end of a command buffer for
// the consumer to record what it had been left.
constexpr uint64_t kWakeBatch = 16u << 10;

void commit(uint32_t n) {
    g_ph += n;
    g_calls.fetch_add(1, std::memory_order_relaxed);
    // (published every 4 KB and at every wait; a draw is published with what precedes it)
    if ((g_ph & 0xfff) < n) {
        g_head.store(g_ph);
        if (g_csleep.load() && g_ph - g_tail.load(std::memory_order_relaxed) >= kWakeBatch) {
            g_cseq.fetch_add(1, std::memory_order_release);
            futex_wake(&g_cseq);
        }
    }
}

// Whether this call is deferred: into the command buffer the thread records. Whichever thread makes it: the executor
// touches its command buffer only under its own mutex (run, and finish from dump_frame), so the producer side is never
// two threads at once, and the mutex hands g_ph from one to the next
bool mine(VkCommandBuffer cb) { return cb && cb == g_cb.load(std::memory_order_relaxed); }
// For a call made directly in order: everything before it made first
void order(VkCommandBuffer cb) {
    if (!mine(cb)) return;
    g_direct.fetch_add(1, std::memory_order_relaxed);
    wait_tail(g_ph);
}

// A record writer: the fixed arguments, then arrays appended after them
struct Writer {
    uint8_t* base;
    uint32_t at;
    template <class T>
    T* put(const T& v) {
        T* p = reinterpret_cast<T*>(base + at);
        memcpy(static_cast<void*>(p), &v, sizeof v);
        at += a8(sizeof v);
        return p;
    }
    template <class T>
    uint32_t array(const T* src, uint32_t n) {  // offset of the copy within the record (0: none)
        if (!n || !src) return 0;
        const uint32_t off = at;
        memcpy(base + at, src, sizeof(T) * n);
        at += a8(sizeof(T) * n);
        return off;
    }
};
template <class T>
uint32_t bytes(uint32_t n) {
    return a8(sizeof(T) * n);
}
template <class T>
const T* at(const uint8_t* rec, uint32_t off) {
    return off ? reinterpret_cast<const T*>(rec + off) : nullptr;
}

// ---- the records -------------------------------------------------------------------------------------------------------
// Each wrapper: deferred when mine(cb), else straight to the driver. A record is Hdr + the argument struct + arrays.

// (Written out one by one: clearer than more macros)
struct ABindPipeline { VkCommandBuffer cb; VkPipelineBindPoint bp; VkPipeline p; };
VKAPI_ATTR void VKAPI_CALL W_vkCmdBindPipeline(VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipeline p) {
    if (!mine(cb)) return R.vkCmdBindPipeline(cb, bp, p);
    const uint32_t n = a8(sizeof(Hdr)) + a8(sizeof(ABindPipeline));
    Writer w{reserve(n), 0};
    w.put(Hdr{E_vkCmdBindPipeline, n});
    w.put(ABindPipeline{cb, bp, p});
    commit(n);
}

struct ABindSets { VkCommandBuffer cb; VkPipelineBindPoint bp; VkPipelineLayout layout; uint32_t first, count, sets, ndyn, dyn; };
VKAPI_ATTR void VKAPI_CALL W_vkCmdBindDescriptorSets(VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipelineLayout layout,
                                                     uint32_t first, uint32_t count, const VkDescriptorSet* sets,
                                                     uint32_t ndyn, const uint32_t* dyn) {
    if (!mine(cb)) return R.vkCmdBindDescriptorSets(cb, bp, layout, first, count, sets, ndyn, dyn);
    const uint32_t n = a8(sizeof(Hdr)) + a8(sizeof(ABindSets)) + bytes<VkDescriptorSet>(count) + bytes<uint32_t>(ndyn);
    Writer w{reserve(n), 0};
    w.put(Hdr{E_vkCmdBindDescriptorSets, n});
    ABindSets* a = w.put(ABindSets{cb, bp, layout, first, count, 0, ndyn, 0});
    a->sets = w.array(sets, count);
    a->dyn = w.array(dyn, ndyn);
    commit(n);
}

struct APushConstants { VkCommandBuffer cb; VkPipelineLayout layout; VkShaderStageFlags stages; uint32_t offset, size, data; };
VKAPI_ATTR void VKAPI_CALL W_vkCmdPushConstants(VkCommandBuffer cb, VkPipelineLayout layout, VkShaderStageFlags stages,
                                                uint32_t offset, uint32_t size, const void* values) {
    if (!mine(cb)) return R.vkCmdPushConstants(cb, layout, stages, offset, size, values);
    const uint32_t n = a8(sizeof(Hdr)) + a8(sizeof(APushConstants)) + a8(size);
    Writer w{reserve(n), 0};
    w.put(Hdr{E_vkCmdPushConstants, n});
    APushConstants* a = w.put(APushConstants{cb, layout, stages, offset, size, 0});
    a->data = w.array(static_cast<const uint8_t*>(values), size);
    commit(n);
}

struct ABindVB { VkCommandBuffer cb; uint32_t first, count, buffers, offsets; };
VKAPI_ATTR void VKAPI_CALL W_vkCmdBindVertexBuffers(VkCommandBuffer cb, uint32_t first, uint32_t count,
                                                    const VkBuffer* buffers, const VkDeviceSize* offsets) {
    if (!mine(cb)) return R.vkCmdBindVertexBuffers(cb, first, count, buffers, offsets);
    const uint32_t n = a8(sizeof(Hdr)) + a8(sizeof(ABindVB)) + bytes<VkBuffer>(count) + bytes<VkDeviceSize>(count);
    Writer w{reserve(n), 0};
    w.put(Hdr{E_vkCmdBindVertexBuffers, n});
    ABindVB* a = w.put(ABindVB{cb, first, count, 0, 0});
    a->buffers = w.array(buffers, count);
    a->offsets = w.array(offsets, count);
    commit(n);
}

struct ABindIB { VkCommandBuffer cb; VkBuffer b; VkDeviceSize off; VkIndexType type; };
VKAPI_ATTR void VKAPI_CALL W_vkCmdBindIndexBuffer(VkCommandBuffer cb, VkBuffer b, VkDeviceSize off, VkIndexType type) {
    if (!mine(cb)) return R.vkCmdBindIndexBuffer(cb, b, off, type);
    const uint32_t n = a8(sizeof(Hdr)) + a8(sizeof(ABindIB));
    Writer w{reserve(n), 0};
    w.put(Hdr{E_vkCmdBindIndexBuffer, n});
    w.put(ABindIB{cb, b, off, type});
    commit(n);
}

// The rest of the plain ones: only scalars (and handles)
#define UNPAREN(...) __VA_ARGS__
#define PLAIN(fn, STRUCT, PARAMS, ARGS)                                                                                    \
    struct A_##fn {                                                                                                        \
        UNPAREN STRUCT                                                                                                     \
    };                                                                                                                     \
    VKAPI_ATTR void VKAPI_CALL W_##fn PARAMS {                                                                             \
        if (!mine(cb)) return R.fn ARGS;                                                                                   \
        const uint32_t len_ = a8(sizeof(Hdr)) + a8(sizeof(A_##fn));                                                           \
        Writer w{reserve(len_), 0};                                                                                           \
        w.put(Hdr{E_##fn, len_});                                                                                             \
        w.put(A_##fn{UNPAREN ARGS});                                                                                       \
        commit(len_);                                                                                                         \
    }

PLAIN(vkCmdDraw, (VkCommandBuffer cb; uint32_t a, b, c, d;), (VkCommandBuffer cb, uint32_t a, uint32_t b, uint32_t c, uint32_t d),
      (cb, a, b, c, d))
PLAIN(vkCmdDrawIndexed, (VkCommandBuffer cb; uint32_t a, b, c; int32_t d; uint32_t e;),
      (VkCommandBuffer cb, uint32_t a, uint32_t b, uint32_t c, int32_t d, uint32_t e), (cb, a, b, c, d, e))
PLAIN(vkCmdDrawIndirect, (VkCommandBuffer cb; VkBuffer b; VkDeviceSize o; uint32_t n, s;),
      (VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, uint32_t n, uint32_t s), (cb, b, o, n, s))
PLAIN(vkCmdDrawIndexedIndirect, (VkCommandBuffer cb; VkBuffer b; VkDeviceSize o; uint32_t n, s;),
      (VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, uint32_t n, uint32_t s), (cb, b, o, n, s))
PLAIN(vkCmdDrawIndirectCountKHR, (VkCommandBuffer cb; VkBuffer b; VkDeviceSize o; VkBuffer cbuf; VkDeviceSize co; uint32_t m, s;),
      (VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkBuffer cbuf, VkDeviceSize co, uint32_t m, uint32_t s),
      (cb, b, o, cbuf, co, m, s))
PLAIN(vkCmdDrawIndexedIndirectCountKHR, (VkCommandBuffer cb; VkBuffer b; VkDeviceSize o; VkBuffer cbuf; VkDeviceSize co; uint32_t m, s;),
      (VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkBuffer cbuf, VkDeviceSize co, uint32_t m, uint32_t s),
      (cb, b, o, cbuf, co, m, s))
PLAIN(vkCmdDispatch, (VkCommandBuffer cb; uint32_t x, y, z;), (VkCommandBuffer cb, uint32_t x, uint32_t y, uint32_t z),
      (cb, x, y, z))
PLAIN(vkCmdDispatchIndirect, (VkCommandBuffer cb; VkBuffer b; VkDeviceSize o;), (VkCommandBuffer cb, VkBuffer b, VkDeviceSize o),
      (cb, b, o))
PLAIN(vkCmdSetDepthBias, (VkCommandBuffer cb; float a, b, c;), (VkCommandBuffer cb, float a, float b, float c), (cb, a, b, c))
PLAIN(vkCmdSetStencilCompareMask, (VkCommandBuffer cb; VkStencilFaceFlags f; uint32_t v;),
      (VkCommandBuffer cb, VkStencilFaceFlags f, uint32_t v), (cb, f, v))
PLAIN(vkCmdSetStencilWriteMask, (VkCommandBuffer cb; VkStencilFaceFlags f; uint32_t v;),
      (VkCommandBuffer cb, VkStencilFaceFlags f, uint32_t v), (cb, f, v))
PLAIN(vkCmdSetStencilReference, (VkCommandBuffer cb; VkStencilFaceFlags f; uint32_t v;),
      (VkCommandBuffer cb, VkStencilFaceFlags f, uint32_t v), (cb, f, v))
PLAIN(vkCmdSetCullModeEXT, (VkCommandBuffer cb; VkCullModeFlags v;), (VkCommandBuffer cb, VkCullModeFlags v), (cb, v))
PLAIN(vkCmdSetFrontFaceEXT, (VkCommandBuffer cb; VkFrontFace v;), (VkCommandBuffer cb, VkFrontFace v), (cb, v))
PLAIN(vkCmdSetDepthTestEnableEXT, (VkCommandBuffer cb; VkBool32 v;), (VkCommandBuffer cb, VkBool32 v), (cb, v))
PLAIN(vkCmdSetDepthWriteEnableEXT, (VkCommandBuffer cb; VkBool32 v;), (VkCommandBuffer cb, VkBool32 v), (cb, v))
PLAIN(vkCmdSetDepthCompareOpEXT, (VkCommandBuffer cb; VkCompareOp v;), (VkCommandBuffer cb, VkCompareOp v), (cb, v))
PLAIN(vkCmdSetStencilTestEnableEXT, (VkCommandBuffer cb; VkBool32 v;), (VkCommandBuffer cb, VkBool32 v), (cb, v))
PLAIN(vkCmdSetStencilOpEXT, (VkCommandBuffer cb; VkStencilFaceFlags f; VkStencilOp a, b, c; VkCompareOp d;),
      (VkCommandBuffer cb, VkStencilFaceFlags f, VkStencilOp a, VkStencilOp b, VkStencilOp c, VkCompareOp d),
      (cb, f, a, b, c, d))
PLAIN(vkCmdEndRenderPass, (VkCommandBuffer cb;), (VkCommandBuffer cb), (cb))
PLAIN(vkCmdFillBuffer, (VkCommandBuffer cb; VkBuffer b; VkDeviceSize o, s; uint32_t d;),
      (VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkDeviceSize s, uint32_t d), (cb, b, o, s, d))

struct ABlend { VkCommandBuffer cb; float c[4]; };
VKAPI_ATTR void VKAPI_CALL W_vkCmdSetBlendConstants(VkCommandBuffer cb, const float c[4]) {
    if (!mine(cb)) return R.vkCmdSetBlendConstants(cb, c);
    const uint32_t n = a8(sizeof(Hdr)) + a8(sizeof(ABlend));
    Writer w{reserve(n), 0};
    w.put(Hdr{E_vkCmdSetBlendConstants, n});
    ABlend a{cb, {c[0], c[1], c[2], c[3]}};
    w.put(a);
    commit(n);
}

struct AViewports { VkCommandBuffer cb; uint32_t first, count, items; };
VKAPI_ATTR void VKAPI_CALL W_vkCmdSetViewport(VkCommandBuffer cb, uint32_t first, uint32_t count, const VkViewport* v) {
    if (!mine(cb)) return R.vkCmdSetViewport(cb, first, count, v);
    const uint32_t n = a8(sizeof(Hdr)) + a8(sizeof(AViewports)) + bytes<VkViewport>(count);
    Writer w{reserve(n), 0};
    w.put(Hdr{E_vkCmdSetViewport, n});
    AViewports* a = w.put(AViewports{cb, first, count, 0});
    a->items = w.array(v, count);
    commit(n);
}
VKAPI_ATTR void VKAPI_CALL W_vkCmdSetScissor(VkCommandBuffer cb, uint32_t first, uint32_t count, const VkRect2D* r) {
    if (!mine(cb)) return R.vkCmdSetScissor(cb, first, count, r);
    const uint32_t n = a8(sizeof(Hdr)) + a8(sizeof(AViewports)) + bytes<VkRect2D>(count);
    Writer w{reserve(n), 0};
    w.put(Hdr{E_vkCmdSetScissor, n});
    AViewports* a = w.put(AViewports{cb, first, count, 0});
    a->items = w.array(r, count);
    commit(n);
}

struct ABarrier {
    VkCommandBuffer cb;
    VkPipelineStageFlags src, dst;
    VkDependencyFlags dep;
    uint32_t nm, m, nb, b, ni, i;
};
template <class T>
bool chained(const T* items, uint32_t n) {
    for (uint32_t k = 0; k < n; k++)
        if (items[k].pNext) return true;
    return false;
}
VKAPI_ATTR void VKAPI_CALL W_vkCmdPipelineBarrier(VkCommandBuffer cb, VkPipelineStageFlags src, VkPipelineStageFlags dst,
                                                  VkDependencyFlags dep, uint32_t nm, const VkMemoryBarrier* m, uint32_t nb,
                                                  const VkBufferMemoryBarrier* b, uint32_t ni, const VkImageMemoryBarrier* i) {
    if (!mine(cb)) return R.vkCmdPipelineBarrier(cb, src, dst, dep, nm, m, nb, b, ni, i);
    if (chained(m, nm) || chained(b, nb) || chained(i, ni)) {
        order(cb);
        return R.vkCmdPipelineBarrier(cb, src, dst, dep, nm, m, nb, b, ni, i);
    }
    const uint32_t n = a8(sizeof(Hdr)) + a8(sizeof(ABarrier)) + bytes<VkMemoryBarrier>(nm) +
                       bytes<VkBufferMemoryBarrier>(nb) + bytes<VkImageMemoryBarrier>(ni);
    Writer w{reserve(n), 0};
    w.put(Hdr{E_vkCmdPipelineBarrier, n});
    ABarrier* a = w.put(ABarrier{cb, src, dst, dep, nm, 0, nb, 0, ni, 0});
    a->m = w.array(m, nm);
    a->b = w.array(b, nb);
    a->i = w.array(i, ni);
    commit(n);
}

struct ABeginRP {
    VkCommandBuffer cb;
    VkRenderPassBeginInfo info;
    VkSubpassContents contents;
    uint32_t clears;
};
VKAPI_ATTR void VKAPI_CALL W_vkCmdBeginRenderPass(VkCommandBuffer cb, const VkRenderPassBeginInfo* info,
                                                  VkSubpassContents contents) {
    if (!mine(cb)) return R.vkCmdBeginRenderPass(cb, info, contents);
    if (info->pNext) {
        order(cb);
        return R.vkCmdBeginRenderPass(cb, info, contents);
    }
    const uint32_t n = a8(sizeof(Hdr)) + a8(sizeof(ABeginRP)) + bytes<VkClearValue>(info->clearValueCount);
    Writer w{reserve(n), 0};
    w.put(Hdr{E_vkCmdBeginRenderPass, n});
    ABeginRP* a = w.put(ABeginRP{cb, *info, contents, 0});
    a->clears = w.array(info->pClearValues, info->clearValueCount);
    commit(n);
}

struct ACopyBuffer { VkCommandBuffer cb; VkBuffer src, dst; uint32_t count, regions; };
VKAPI_ATTR void VKAPI_CALL W_vkCmdCopyBuffer(VkCommandBuffer cb, VkBuffer src, VkBuffer dst, uint32_t count,
                                             const VkBufferCopy* regions) {
    if (!mine(cb)) return R.vkCmdCopyBuffer(cb, src, dst, count, regions);
    const uint32_t n = a8(sizeof(Hdr)) + a8(sizeof(ACopyBuffer)) + bytes<VkBufferCopy>(count);
    Writer w{reserve(n), 0};
    w.put(Hdr{E_vkCmdCopyBuffer, n});
    ACopyBuffer* a = w.put(ACopyBuffer{cb, src, dst, count, 0});
    a->regions = w.array(regions, count);
    commit(n);
}

struct AClearAtt { VkCommandBuffer cb; uint32_t na, a, nr, r; };
VKAPI_ATTR void VKAPI_CALL W_vkCmdClearAttachments(VkCommandBuffer cb, uint32_t na, const VkClearAttachment* att,
                                                   uint32_t nr, const VkClearRect* rects) {
    if (!mine(cb)) return R.vkCmdClearAttachments(cb, na, att, nr, rects);
    const uint32_t n = a8(sizeof(Hdr)) + a8(sizeof(AClearAtt)) + bytes<VkClearAttachment>(na) + bytes<VkClearRect>(nr);
    Writer w{reserve(n), 0};
    w.put(Hdr{E_vkCmdClearAttachments, n});
    AClearAtt* a = w.put(AClearAtt{cb, na, 0, nr, 0});
    a->a = w.array(att, na);
    a->r = w.array(rects, nr);
    commit(n);
}

struct ACopyBI { VkCommandBuffer cb; VkBuffer b; VkImage i; VkImageLayout l; uint32_t count, regions; };
VKAPI_ATTR void VKAPI_CALL W_vkCmdCopyBufferToImage(VkCommandBuffer cb, VkBuffer b, VkImage i, VkImageLayout l, uint32_t count,
                                                    const VkBufferImageCopy* regions) {
    if (!mine(cb)) return R.vkCmdCopyBufferToImage(cb, b, i, l, count, regions);
    const uint32_t n = a8(sizeof(Hdr)) + a8(sizeof(ACopyBI)) + bytes<VkBufferImageCopy>(count);
    Writer w{reserve(n), 0};
    w.put(Hdr{E_vkCmdCopyBufferToImage, n});
    ACopyBI* a = w.put(ACopyBI{cb, b, i, l, count, 0});
    a->regions = w.array(regions, count);
    commit(n);
}

struct AClearColor { VkCommandBuffer cb; VkImage i; VkImageLayout l; VkClearColorValue c; uint32_t count, ranges; };
VKAPI_ATTR void VKAPI_CALL W_vkCmdClearColorImage(VkCommandBuffer cb, VkImage i, VkImageLayout l, const VkClearColorValue* c,
                                                  uint32_t count, const VkImageSubresourceRange* ranges) {
    if (!mine(cb)) return R.vkCmdClearColorImage(cb, i, l, c, count, ranges);
    const uint32_t n = a8(sizeof(Hdr)) + a8(sizeof(AClearColor)) + bytes<VkImageSubresourceRange>(count);
    Writer w{reserve(n), 0};
    w.put(Hdr{E_vkCmdClearColorImage, n});
    AClearColor* a = w.put(AClearColor{cb, i, l, *c, count, 0});
    a->ranges = w.array(ranges, count);
    commit(n);
}

struct AVertexInput { VkCommandBuffer cb; uint32_t nb, b, na, a; };
VKAPI_ATTR void VKAPI_CALL W_vkCmdSetVertexInputEXT(VkCommandBuffer cb, uint32_t nb,
                                                    const VkVertexInputBindingDescription2EXT* b, uint32_t na,
                                                    const VkVertexInputAttributeDescription2EXT* attrs) {
    if (!mine(cb)) return R.vkCmdSetVertexInputEXT(cb, nb, b, na, attrs);
    if (chained(b, nb) || chained(attrs, na)) {
        order(cb);
        return R.vkCmdSetVertexInputEXT(cb, nb, b, na, attrs);
    }
    const uint32_t n = a8(sizeof(Hdr)) + a8(sizeof(AVertexInput)) + bytes<VkVertexInputBindingDescription2EXT>(nb) +
                       bytes<VkVertexInputAttributeDescription2EXT>(na);
    Writer w{reserve(n), 0};
    w.put(Hdr{E_vkCmdSetVertexInputEXT, n});
    AVertexInput* a = w.put(AVertexInput{cb, nb, 0, na, 0});
    a->b = w.array(b, nb);
    a->a = w.array(attrs, na);
    commit(n);
}

// Push descriptors: the writes, and for each the image, buffer or texel buffer view infos it points to (as offsets
// in the record, made pointers again when it's played)
struct APush { VkCommandBuffer cb; VkPipelineBindPoint bp; VkPipelineLayout layout; uint32_t set, count, writes; };
bool push_plain(const VkWriteDescriptorSet& w) {
    if (w.pNext) return false;
    switch (w.descriptorType) {
        case VK_DESCRIPTOR_TYPE_SAMPLER:
        case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
        case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
        case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
        case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
        case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
        case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
        case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
        case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
        case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
        case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
            return true;
        default:
            return false;
    }
}
bool is_image(VkDescriptorType t) {
    return t == VK_DESCRIPTOR_TYPE_SAMPLER || t == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
           t == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE || t == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
           t == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
}
bool is_texel(VkDescriptorType t) {
    return t == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER || t == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
}
// Descriptor writes in a record: the bytes they take (0: one of them can't be copied), and their copy, where the pointers
// become offsets within the record
uint32_t writes_size(const VkWriteDescriptorSet* writes, uint32_t count) {
    uint32_t n = bytes<VkWriteDescriptorSet>(count);
    for (uint32_t k = 0; k < count; k++) {
        const VkWriteDescriptorSet& wr = writes[k];
        if (!push_plain(wr)) return 0;
        n += is_image(wr.descriptorType)   ? bytes<VkDescriptorImageInfo>(wr.descriptorCount)
             : is_texel(wr.descriptorType) ? bytes<VkBufferView>(wr.descriptorCount)
                                           : bytes<VkDescriptorBufferInfo>(wr.descriptorCount);
    }
    return n;
}
uint32_t put_writes(Writer& w, const VkWriteDescriptorSet* writes, uint32_t count) {
    const uint32_t off = w.array(writes, count);
    auto* copies = reinterpret_cast<VkWriteDescriptorSet*>(w.base + off);
    for (uint32_t k = 0; k < count; k++) {
        VkWriteDescriptorSet& c = copies[k];
        if (is_image(c.descriptorType))
            c.pImageInfo = reinterpret_cast<const VkDescriptorImageInfo*>(uintptr_t{w.array(writes[k].pImageInfo, c.descriptorCount)});
        else if (is_texel(c.descriptorType))
            c.pTexelBufferView = reinterpret_cast<const VkBufferView*>(uintptr_t{w.array(writes[k].pTexelBufferView, c.descriptorCount)});
        else
            c.pBufferInfo = reinterpret_cast<const VkDescriptorBufferInfo*>(uintptr_t{w.array(writes[k].pBufferInfo, c.descriptorCount)});
    }
    return off;
}
// On the consumer: the offsets are pointers again, in the record itself (it's this thread's until g_tail passes it)
VkWriteDescriptorSet* take_writes(const uint8_t* rec, uint32_t off, uint32_t count) {
    auto* writes = reinterpret_cast<VkWriteDescriptorSet*>(const_cast<uint8_t*>(rec) + off);
    const auto offset = [](const void* o) { return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(o)); };
    for (uint32_t k = 0; k < count; k++) {
        VkWriteDescriptorSet& c = writes[k];
        if (is_image(c.descriptorType)) c.pImageInfo = at<VkDescriptorImageInfo>(rec, offset(c.pImageInfo));
        else if (is_texel(c.descriptorType)) c.pTexelBufferView = at<VkBufferView>(rec, offset(c.pTexelBufferView));
        else c.pBufferInfo = at<VkDescriptorBufferInfo>(rec, offset(c.pBufferInfo));
    }
    return writes;
}

VKAPI_ATTR void VKAPI_CALL W_vkCmdPushDescriptorSetKHR(VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipelineLayout layout,
                                                       uint32_t set, uint32_t count, const VkWriteDescriptorSet* writes) {
    if (!mine(cb)) return R.vkCmdPushDescriptorSetKHR(cb, bp, layout, set, count, writes);
    const uint32_t size = writes_size(writes, count);
    if (!size) {
        order(cb);
        return R.vkCmdPushDescriptorSetKHR(cb, bp, layout, set, count, writes);
    }
    const uint32_t n = a8(sizeof(Hdr)) + a8(sizeof(APush)) + size;
    Writer w{reserve(n), 0};
    w.put(Hdr{E_vkCmdPushDescriptorSetKHR, n});
    APush* a = w.put(APush{cb, bp, layout, set, count, 0});
    a->writes = put_writes(w, writes, count);
    commit(n);
}

// The contents of a new descriptor set, written in its place among the calls (cmd_thread_update_sets / _template)
struct AUpdateSets { uint32_t count, writes; };
struct AUpdateTemplate { PFN_vkUpdateDescriptorSetWithTemplate update; VkDescriptorSet set; VkDescriptorUpdateTemplate t; uint32_t data; };
constexpr uint32_t kMaxSetRecord = 1u << 20;  // (a bigger one is written at once, on the submit thread)

// ---- made directly, in order ----------------------------------------------------------------------------------------------
VKAPI_ATTR void VKAPI_CALL W_vkCmdCopyImageToBuffer(VkCommandBuffer cb, VkImage i, VkImageLayout l, VkBuffer b, uint32_t n,
                                                    const VkBufferImageCopy* r) {
    order(cb);
    R.vkCmdCopyImageToBuffer(cb, i, l, b, n, r);
}
VKAPI_ATTR void VKAPI_CALL W_vkCmdBlitImage(VkCommandBuffer cb, VkImage s, VkImageLayout sl, VkImage d, VkImageLayout dl,
                                            uint32_t n, const VkImageBlit* r, VkFilter f) {
    order(cb);
    R.vkCmdBlitImage(cb, s, sl, d, dl, n, r, f);
}
VKAPI_ATTR void VKAPI_CALL W_vkCmdCopyImage(VkCommandBuffer cb, VkImage s, VkImageLayout sl, VkImage d, VkImageLayout dl,
                                            uint32_t n, const VkImageCopy* r) {
    order(cb);
    R.vkCmdCopyImage(cb, s, sl, d, dl, n, r);
}
VKAPI_ATTR void VKAPI_CALL W_vkCmdResetQueryPool(VkCommandBuffer cb, VkQueryPool p, uint32_t first, uint32_t n) {
    order(cb);
    R.vkCmdResetQueryPool(cb, p, first, n);
}
VKAPI_ATTR void VKAPI_CALL W_vkCmdWriteTimestamp(VkCommandBuffer cb, VkPipelineStageFlagBits s, VkQueryPool p, uint32_t q) {
    order(cb);
    R.vkCmdWriteTimestamp(cb, s, p, q);
}
VKAPI_ATTR void VKAPI_CALL W_vkCmdUpdateBuffer(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkDeviceSize s, const void* d) {
    order(cb);
    R.vkCmdUpdateBuffer(cb, b, o, s, d);
}
VKAPI_ATTR void VKAPI_CALL W_vkCmdClearDepthStencilImage(VkCommandBuffer cb, VkImage i, VkImageLayout l,
                                                         const VkClearDepthStencilValue* v, uint32_t n,
                                                         const VkImageSubresourceRange* r) {
    order(cb);
    R.vkCmdClearDepthStencilImage(cb, i, l, v, n, r);
}

void stop_if_mine(VkCommandBuffer cb);
VKAPI_ATTR VkResult VKAPI_CALL W_vkEndCommandBuffer(VkCommandBuffer cb) {
    stop_if_mine(cb);
    return R.vkEndCommandBuffer(cb);
}
VKAPI_ATTR VkResult VKAPI_CALL W_vkResetCommandBuffer(VkCommandBuffer cb, VkCommandBufferResetFlags f) {
    stop_if_mine(cb);
    return R.vkResetCommandBuffer(cb, f);
}

// ---- the consumer -----------------------------------------------------------------------------------------------------------
void play(const uint8_t* rec, uint32_t id) {
    const uint8_t* p = rec + a8(sizeof(Hdr));
#define ARGS(T) const T& a = *reinterpret_cast<const T*>(p)
    switch (id) {
        case E_vkCmdBindPipeline: { ARGS(ABindPipeline); R.vkCmdBindPipeline(a.cb, a.bp, a.p); break; }
        case E_vkCmdBindDescriptorSets: {
            ARGS(ABindSets);
            R.vkCmdBindDescriptorSets(a.cb, a.bp, a.layout, a.first, a.count, at<VkDescriptorSet>(rec, a.sets), a.ndyn,
                                      at<uint32_t>(rec, a.dyn));
            break;
        }
        case E_vkCmdPushConstants: {
            ARGS(APushConstants);
            R.vkCmdPushConstants(a.cb, a.layout, a.stages, a.offset, a.size, at<uint8_t>(rec, a.data));
            break;
        }
        case E_vkCmdBindVertexBuffers: {
            ARGS(ABindVB);
            R.vkCmdBindVertexBuffers(a.cb, a.first, a.count, at<VkBuffer>(rec, a.buffers), at<VkDeviceSize>(rec, a.offsets));
            break;
        }
        case E_vkCmdBindIndexBuffer: { ARGS(ABindIB); R.vkCmdBindIndexBuffer(a.cb, a.b, a.off, a.type); break; }
        case E_vkCmdDraw: { ARGS(A_vkCmdDraw); R.vkCmdDraw(a.cb, a.a, a.b, a.c, a.d); break; }
        case E_vkCmdDrawIndexed: { ARGS(A_vkCmdDrawIndexed); R.vkCmdDrawIndexed(a.cb, a.a, a.b, a.c, a.d, a.e); break; }
        case E_vkCmdDrawIndirect: { ARGS(A_vkCmdDrawIndirect); R.vkCmdDrawIndirect(a.cb, a.b, a.o, a.n, a.s); break; }
        case E_vkCmdDrawIndexedIndirect: {
            ARGS(A_vkCmdDrawIndexedIndirect);
            R.vkCmdDrawIndexedIndirect(a.cb, a.b, a.o, a.n, a.s);
            break;
        }
        case E_vkCmdDrawIndirectCountKHR: {
            ARGS(A_vkCmdDrawIndirectCountKHR);
            R.vkCmdDrawIndirectCountKHR(a.cb, a.b, a.o, a.cbuf, a.co, a.m, a.s);
            break;
        }
        case E_vkCmdDrawIndexedIndirectCountKHR: {
            ARGS(A_vkCmdDrawIndexedIndirectCountKHR);
            R.vkCmdDrawIndexedIndirectCountKHR(a.cb, a.b, a.o, a.cbuf, a.co, a.m, a.s);
            break;
        }
        case E_vkCmdDispatch: { ARGS(A_vkCmdDispatch); R.vkCmdDispatch(a.cb, a.x, a.y, a.z); break; }
        case E_vkCmdDispatchIndirect: { ARGS(A_vkCmdDispatchIndirect); R.vkCmdDispatchIndirect(a.cb, a.b, a.o); break; }
        case E_vkCmdSetViewport: {
            ARGS(AViewports);
            R.vkCmdSetViewport(a.cb, a.first, a.count, at<VkViewport>(rec, a.items));
            break;
        }
        case E_vkCmdSetScissor: {
            ARGS(AViewports);
            R.vkCmdSetScissor(a.cb, a.first, a.count, at<VkRect2D>(rec, a.items));
            break;
        }
        case E_vkCmdSetDepthBias: { ARGS(A_vkCmdSetDepthBias); R.vkCmdSetDepthBias(a.cb, a.a, a.b, a.c); break; }
        case E_vkCmdSetBlendConstants: { ARGS(ABlend); R.vkCmdSetBlendConstants(a.cb, a.c); break; }
        case E_vkCmdSetStencilCompareMask: {
            ARGS(A_vkCmdSetStencilCompareMask);
            R.vkCmdSetStencilCompareMask(a.cb, a.f, a.v);
            break;
        }
        case E_vkCmdSetStencilWriteMask: { ARGS(A_vkCmdSetStencilWriteMask); R.vkCmdSetStencilWriteMask(a.cb, a.f, a.v); break; }
        case E_vkCmdSetStencilReference: { ARGS(A_vkCmdSetStencilReference); R.vkCmdSetStencilReference(a.cb, a.f, a.v); break; }
        case E_vkCmdSetCullModeEXT: { ARGS(A_vkCmdSetCullModeEXT); R.vkCmdSetCullModeEXT(a.cb, a.v); break; }
        case E_vkCmdSetFrontFaceEXT: { ARGS(A_vkCmdSetFrontFaceEXT); R.vkCmdSetFrontFaceEXT(a.cb, a.v); break; }
        case E_vkCmdSetDepthTestEnableEXT: { ARGS(A_vkCmdSetDepthTestEnableEXT); R.vkCmdSetDepthTestEnableEXT(a.cb, a.v); break; }
        case E_vkCmdSetDepthWriteEnableEXT: { ARGS(A_vkCmdSetDepthWriteEnableEXT); R.vkCmdSetDepthWriteEnableEXT(a.cb, a.v); break; }
        case E_vkCmdSetDepthCompareOpEXT: { ARGS(A_vkCmdSetDepthCompareOpEXT); R.vkCmdSetDepthCompareOpEXT(a.cb, a.v); break; }
        case E_vkCmdSetStencilTestEnableEXT: {
            ARGS(A_vkCmdSetStencilTestEnableEXT);
            R.vkCmdSetStencilTestEnableEXT(a.cb, a.v);
            break;
        }
        case E_vkCmdSetStencilOpEXT: { ARGS(A_vkCmdSetStencilOpEXT); R.vkCmdSetStencilOpEXT(a.cb, a.f, a.a, a.b, a.c, a.d); break; }
        case E_vkCmdPipelineBarrier: {
            ARGS(ABarrier);
            R.vkCmdPipelineBarrier(a.cb, a.src, a.dst, a.dep, a.nm, at<VkMemoryBarrier>(rec, a.m), a.nb,
                                   at<VkBufferMemoryBarrier>(rec, a.b), a.ni, at<VkImageMemoryBarrier>(rec, a.i));
            break;
        }
        case E_vkCmdBeginRenderPass: {
            ARGS(ABeginRP);
            VkRenderPassBeginInfo info = a.info;
            info.pClearValues = at<VkClearValue>(rec, a.clears);
            R.vkCmdBeginRenderPass(a.cb, &info, a.contents);
            break;
        }
        case E_vkCmdEndRenderPass: { ARGS(A_vkCmdEndRenderPass); R.vkCmdEndRenderPass(a.cb); break; }
        case E_vkCmdCopyBuffer: {
            ARGS(ACopyBuffer);
            R.vkCmdCopyBuffer(a.cb, a.src, a.dst, a.count, at<VkBufferCopy>(rec, a.regions));
            break;
        }
        case E_vkCmdFillBuffer: { ARGS(A_vkCmdFillBuffer); R.vkCmdFillBuffer(a.cb, a.b, a.o, a.s, a.d); break; }
        case E_vkCmdClearAttachments: {
            ARGS(AClearAtt);
            R.vkCmdClearAttachments(a.cb, a.na, at<VkClearAttachment>(rec, a.a), a.nr, at<VkClearRect>(rec, a.r));
            break;
        }
        case E_vkCmdCopyBufferToImage: {
            ARGS(ACopyBI);
            R.vkCmdCopyBufferToImage(a.cb, a.b, a.i, a.l, a.count, at<VkBufferImageCopy>(rec, a.regions));
            break;
        }
        case E_vkCmdClearColorImage: {
            ARGS(AClearColor);
            R.vkCmdClearColorImage(a.cb, a.i, a.l, &a.c, a.count, at<VkImageSubresourceRange>(rec, a.ranges));
            break;
        }
        case E_vkCmdSetVertexInputEXT: {
            ARGS(AVertexInput);
            R.vkCmdSetVertexInputEXT(a.cb, a.nb, at<VkVertexInputBindingDescription2EXT>(rec, a.b), a.na,
                                     at<VkVertexInputAttributeDescription2EXT>(rec, a.a));
            break;
        }
        case E_vkCmdPushDescriptorSetKHR: {
            ARGS(APush);
            R.vkCmdPushDescriptorSetKHR(a.cb, a.bp, a.layout, a.set, a.count, take_writes(rec, a.writes, a.count));
            break;
        }
        case E_updateSets: {
            ARGS(AUpdateSets);
            vkUpdateDescriptorSets(vk()->device, a.count, take_writes(rec, a.writes, a.count), 0, nullptr);
            break;
        }
        case E_updateTemplate: { ARGS(AUpdateTemplate); a.update(vk()->device, a.set, a.t, at<uint8_t>(rec, a.data)); break; }
        default:
            break;
    }
#undef ARGS
}

void consumer() {
    pthread_setname_np(pthread_self(), "VkRecord");
    pin_critical_thread();  // (the big cores, with the submit thread: os.cpp)
    uint64_t tail = 0;
    for (;;) {
        uint64_t head = g_head.load(std::memory_order_acquire);
        if (head == tail) {
            // A short spin (a few µs, the CPU's yield hint between looks), then sleep until woken (commit, at kWakeBatch,
            // or a wait). It spun up to 4000 times with sched_yield before: the CPU profile of a hunt had 88 % of this
            // thread's time in sched_yield, most of a big core (650-800 ms/s) spent waiting, heating the phone the
            // frame rate depends on.
            bool got = false;
            for (int spin = 0; spin < 256 && !got; spin++) {
                head = g_head.load(std::memory_order_acquire);
                got = head != tail;
                if (!got) asm volatile("yield" ::: "memory");
            }
            if (!got) {
                const uint32_t seq = g_cseq.load(std::memory_order_acquire);
                g_csleep.store(1);
                if (g_head.load() == tail) futex_wait(&g_cseq, seq);
                g_csleep.store(0);
                continue;
            }
        }
        while (tail != head) {
            const uint8_t* rec = g_ring + tail % kRing;
            Hdr h;
            memcpy(&h, rec, sizeof h);
            if (h.id != E_WRAP) play(rec, h.id);
            tail += h.size;
            if ((tail & 0xffff) < h.size || tail == head) {  // (every 64 KB, and when it caught up)
                g_tail.store(tail);
                if (g_pwait.load()) {
                    g_pseq.fetch_add(1, std::memory_order_release);
                    futex_wake(&g_pseq);
                }
            }
        }
        g_tail.store(tail);
        if (g_pwait.load()) {
            g_pseq.fetch_add(1, std::memory_order_release);
            futex_wake(&g_pseq);
        }
    }
}

void stop_if_mine(VkCommandBuffer cb) {
    if (!mine(cb)) return;
    wait_tail(g_ph);
    g_cb.store(VK_NULL_HANDLE, std::memory_order_relaxed);
}

}  // namespace

void cmd_thread_install() {
    if (g_up.load()) return;
#define CMD_SAVE(f)                                                                                                        \
    R.f = f;                                                                                                               \
    if (R.f) f = W_##f;
    CMD_DEFERRED(CMD_SAVE)
    CMD_ORDERED(CMD_SAVE)
    R.vkEndCommandBuffer = vkEndCommandBuffer;
    R.vkResetCommandBuffer = vkResetCommandBuffer;
    vkEndCommandBuffer = W_vkEndCommandBuffer;
    vkResetCommandBuffer = W_vkResetCommandBuffer;
    g_ring = static_cast<uint8_t*>(aligned_alloc(64, kRing));
    if (!g_ring) {
        NVN_LOG("command recording thread: no memory for its ring\n");
        return;
    }
    std::thread(consumer).detach();
    g_up = true;
    NVN_LOG("command recording thread: the executor's Vulkan calls are recorded on a thread of their own "
            "(no_cmd_thread: on the submit thread)\n");
}

// The count draws come from vkGetDeviceProcAddr (vk.cpp keeps them in the context), not volk's entries: wrapped there
PFN_vkCmdDrawIndexedIndirectCountKHR cmd_thread_wrap_indexed_count(PFN_vkCmdDrawIndexedIndirectCountKHR real) {
    if (!real || !g_up.load()) return real;
    R.vkCmdDrawIndexedIndirectCountKHR = real;
    return W_vkCmdDrawIndexedIndirectCountKHR;
}
PFN_vkCmdDrawIndirectCountKHR cmd_thread_wrap_count(PFN_vkCmdDrawIndirectCountKHR real) {
    if (!real || !g_up.load()) return real;
    R.vkCmdDrawIndirectCountKHR = real;
    return W_vkCmdDrawIndirectCountKHR;
}

void cmd_thread_start(VkCommandBuffer cb) {
    if (!g_up.load() || NVN_FLAG("no_cmd_thread")) return;
    // A wrapper missing for a function the executor calls (the driver lacks the extension): those calls go directly,
    // and that's only safe if none were left out; every one the executor uses is above
    g_defer_sets = !NVN_FLAG("no_set_thread");
    g_cb.store(cb, std::memory_order_relaxed);
}

void cmd_thread_update_sets(VkCommandBuffer cb, uint32_t count, const VkWriteDescriptorSet* writes) {
    if (!count) return;
    const uint32_t size = mine(cb) && g_defer_sets ? writes_size(writes, count) : 0;
    const uint32_t n = a8(sizeof(Hdr)) + a8(sizeof(AUpdateSets)) + size;
    if (!size || n > kMaxSetRecord) return vkUpdateDescriptorSets(vk()->device, count, writes, 0, nullptr);
    Writer w{reserve(n), 0};
    w.put(Hdr{E_updateSets, n});
    AUpdateSets* a = w.put(AUpdateSets{count, 0});
    a->writes = put_writes(w, writes, count);
    commit(n);
    g_sets.fetch_add(1, std::memory_order_relaxed);
}

void cmd_thread_update_template(VkCommandBuffer cb, PFN_vkUpdateDescriptorSetWithTemplate update, VkDescriptorSet set,
                                VkDescriptorUpdateTemplate t, const uint8_t* data, uint32_t size) {
    const uint32_t n = a8(sizeof(Hdr)) + a8(sizeof(AUpdateTemplate)) + a8(size);
    if (!mine(cb) || !g_defer_sets || !size || n > kMaxSetRecord) return update(vk()->device, set, t, data);
    Writer w{reserve(n), 0};
    w.put(Hdr{E_updateTemplate, n});
    AUpdateTemplate* a = w.put(AUpdateTemplate{update, set, t, 0});
    a->data = w.array(data, size);
    commit(n);
    g_sets.fetch_add(1, std::memory_order_relaxed);
}

void cmd_thread_stop() { stop_if_mine(g_cb.load(std::memory_order_relaxed)); }

void cmd_thread_stats(uint64_t* calls, uint64_t* direct, uint64_t* waits, uint64_t* wait_ns, uint64_t* sets) {
    *sets = g_sets.exchange(0, std::memory_order_relaxed);
    *calls = g_calls.exchange(0, std::memory_order_relaxed);
    *direct = g_direct.exchange(0, std::memory_order_relaxed);
    *waits = g_waits.exchange(0, std::memory_order_relaxed);
    *wait_ns = g_wait_ns.exchange(0, std::memory_order_relaxed);
}

}  // namespace nvn
