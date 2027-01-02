// Where a frame goes besides the executor's own work (perf_stats): what NvnSubmit, the Presenter and the game's threads
// wait for, and how long the GPU really works. "GPU del juego" is the time from the first to the last timestamp of a
// frame, waits for the next submission included; here every command buffer has one at each end, so the gaps show.
// The waits are always timed (a couple of dozen clock reads a frame); the GPU's timestamps only with perf_stats.
#pragma once

#include <pthread.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace nvn::probe {

enum Wait {
    // NvnSubmit, outside a submission
    kIdleFirst,      // nothing queued, right after a present: the game's next frame hasn't got here
    kIdleNext,       // nothing queued, between two submissions of a frame
    kRun,            // a submission, whole
    kRunLock,        // (in it) for the executor's lock
    kPresent,        // presenting, whole (kPresenterBusy + kPace + kFrameLock + kFrameEnd are in it)
    kPresenterBusy,  // the Presenter isn't done with the frame before
    kPace,           // the frame limit's sleep
    kFrameLock,      // for the executor's lock
    kFrameEnd,       // next_frame: counters, and every 300 frames the profile
    // Presenter
    kShow,           // whole
    kShowFence,      // the GPU's present of three frames ago
    kShowImage,      // an image of the swapchain
    kShowLock,       // for the executor's lock
    kShowRecord,     // recording and submitting the scaling to the screen
    kShowGenerated,  // the GPU's generated picture, before presenting the real one (framegen.h: wait_presented)
    kShowQueue,      // vkQueuePresentKHR, the queue's lock included
    kShowQueueLock,  // (in it) the lock
    kShowToQueue,    // from NvnSubmit being done with the frame to its present on the GPU's queue
    kShowDirect,     // (counted) presents without the executor's lock
    // Frame generation, before the real picture (lsfg/framegen.cpp; not in kShow)
    kGen,            // whole
    kGenDirect,      // (counted) without the executor's lock
    kGenLock,        // for the executor's lock
    kGenQueueLock,   // for the queue's (the submissions given before, on the queue)
    kGenFence,       // the GPU's generation of three frames ago
    kGenImage,       // an image of the swapchain
    kGenRecord,      // recording it
    kGenSubmit,      // vkQueueSubmit
    kGenBefore,      // the GPU's picture presented before (framegen.h: wait_presented)
    kGenPresent,     // vkQueuePresentKHR
    kGenGpu,         // the GPU's time on it, without its scaling to the screen (one each)
    kGenMade,        // (counted) pictures generated, and the real frames without one, by why:
    kGenWarming, kGenHitch, kGenPace, kGenBusy, kGenNoImage,
    kGenGame,        // (counted) of those made, from the game's own motion (game_motion.h)
    // What the screen showed (VK_GOOGLE_display_timing; one each)
    // The motion search on the NPU (lsfg/npu.h), by frame
    kNpuEarly,       // (counted) begun as the frame ended, before the frame limit
    kNpuPrepare,     // NvnSubmit, for that (waiting for the last frame's generated picture to be on the queue included)
    kNpuWait,        // the Presenter, for it
    kNpuArrive, kNpuCall, kNpuDsp,  // its thread: for the GPU to finish the picture; the call; the DSP's own time in it
    kSeenGenerated,  // a generated picture, after its present
    kSeenGap,        // the real one, after the generated one before it
    kSeenReal,       // the real one, after NvnSubmit was done with its frame
    kSeenDropped,    // (counted) generated pictures that were never on screen
    kSeenRealDropped,  // (1 ms for each) and real ones
    // The game's threads
    kGamePresent,    // two frames queued already
    kGameSyncReplay, // a sync of a submission the executor hasn't replayed
    kGameSyncGpu,    // a sync of a submission the GPU hasn't finished
    kGameDrain,      // everything done (nvnQueueFinish and the like)
    kWaits
};

struct Cell {
    std::atomic<uint64_t> ns{0}, n{0}, worst{0};
};
inline Cell g_waits[kWaits];

inline void add(Wait w, uint64_t ns) {
    Cell& c = g_waits[w];
    c.ns.fetch_add(ns, std::memory_order_relaxed);
    c.n.fetch_add(1, std::memory_order_relaxed);
    uint64_t worst = c.worst.load(std::memory_order_relaxed);
    while (ns > worst && !c.worst.compare_exchange_weak(worst, ns, std::memory_order_relaxed)) {
    }
}

class Timer {
public:
    explicit Timer(Wait w) : w_(w), t0_(std::chrono::steady_clock::now()) {}
    ~Timer() { stop(); }
    Timer(const Timer&) = delete;
    Timer& operator=(const Timer&) = delete;
    uint64_t stop() {
        if (stopped_) return 0;
        stopped_ = true;
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0_).count();
        add(w_, static_cast<uint64_t>(ns));
        return static_cast<uint64_t>(ns);
    }

private:
    Wait w_;
    std::chrono::steady_clock::time_point t0_;
    bool stopped_ = false;
};

// Which of the game's threads wait (kGame*), by name
struct Waiter {
    char name[16] = {};
    uint64_t ns = 0, n = 0;
};
inline std::mutex g_waiters_mutex;
inline std::vector<Waiter> g_waiters;
inline void waited(uint64_t ns) {
    if (ns < 20'000) return;  // (nothing to speak of)
    char name[16] = {};
    pthread_getname_np(pthread_self(), name, sizeof name);
    std::lock_guard lock(g_waiters_mutex);
    for (Waiter& w : g_waiters)
        if (std::equal(name, name + sizeof name, w.name)) {
            w.ns += ns, w.n++;
            return;
        }
    if (g_waiters.size() >= 16) return;
    Waiter w;
    std::copy(name, name + sizeof name, w.name);
    w.ns = ns, w.n = 1;
    g_waiters.push_back(w);
}

// The GPU's work, one span per command buffer, in ns of its own clock. One queue: they never overlap.
enum SpanKind : uint8_t { kSpanFirst, kSpanNext, kSpanPresent };  // a frame's first submission, its others, the present
struct Span {
    uint64_t from, to;
    SpanKind kind;
    uint64_t frame = 0;
};
inline std::mutex g_spans_mutex;
inline std::vector<Span> g_spans;
inline std::atomic<uint64_t> g_stamp_mask{0};  // valid bits of a timestamp (0: the queue has none)
inline void gpu_span(uint64_t from, uint64_t to, SpanKind kind, uint64_t frame) {
    if (to < from) return;  // (the counter went round)
    std::lock_guard lock(g_spans_mutex);
    if (g_spans.size() < 16384) g_spans.push_back({from, to, kind, frame});
}

struct GpuUse {
    uint64_t frames = 0;               // presents
    double span = 0;                   // ms a frame, all of it
    double busy[3] = {}, idle[3] = {};  // by kind: working on it, and idle just before it
    uint64_t full = 0;                 // frames with the GPU idle for less than half a millisecond
};
// Up to the last present seen (its span comes three frames late: what's after it stays for the next time)
inline GpuUse gpu_use(std::vector<Span> spans, std::vector<Span>* rest) {
    GpuUse u;
    std::sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) { return a.from != b.from ? a.from < b.from : a.to < b.to; });
    size_t end = spans.size();
    while (end && spans[end - 1].kind != kSpanPresent) end--;
    if (rest) rest->assign(spans.begin() + static_cast<ptrdiff_t>(end), spans.end());
    if (end < 2) return u;
    uint64_t done = 0, frame_idle = 0, busy[3] = {}, idle[3] = {};
    bool started = false;
    for (size_t k = 0; k < end; k++) {
        const Span& s = spans[k];
        if (!started) {  // counted from the end of the first present on: whole frames
            if (s.kind == kSpanPresent) started = true, done = s.to;
            continue;
        }
        if (s.from > done) idle[s.kind] += s.from - done, frame_idle += s.from - done, done = s.from;
        if (s.to > done) busy[s.kind] += s.to - done, done = s.to;
        if (s.kind == kSpanPresent) {
            u.frames++;
            u.full += frame_idle < 500'000;
            frame_idle = 0;
        }
    }
    if (!u.frames) return u;
    for (int k = 0; k < 3; k++) {
        u.busy[k] = static_cast<double>(busy[k]) / 1e6 / static_cast<double>(u.frames);
        u.idle[k] = static_cast<double>(idle[k]) / 1e6 / static_cast<double>(u.frames);
        u.span += u.busy[k] + u.idle[k];
    }
    return u;
}

// How long after its frame's last work the GPU got to each picture: the next frame's work queued ahead of it
struct PresentLag {
    uint64_t frames = 0, late = 0;  // late: over a millisecond
    double ms = 0, worst_ms = 0;
};
inline PresentLag present_lag(const std::vector<Span>& spans) {
    PresentLag l;
    std::unordered_map<uint64_t, uint64_t> last;  // frame -> the end of its last submission
    for (const Span& s : spans)
        if (s.kind != kSpanPresent) last[s.frame] = std::max(last[s.frame], s.to);
    for (const Span& s : spans) {
        if (s.kind != kSpanPresent) continue;
        const auto it = last.find(s.frame);
        if (it == last.end()) continue;  // (its frame went with the period before)
        const double ms = s.from > it->second ? static_cast<double>(s.from - it->second) / 1e6 : 0.0;
        l.frames++, l.late += ms > 1.0, l.ms += ms, l.worst_ms = std::max(l.worst_ms, ms);
    }
    if (l.frames) l.ms /= static_cast<double>(l.frames);
    return l;
}

// A clock for the short steps inside a draw: the CPU's counter, read without waiting for the instructions before it
inline uint64_t ticks() {
#if defined(__aarch64__)
    uint64_t t;
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(t));
    return t;
#else
    return static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
#endif
}
inline double ns_per_tick() {
#if defined(__aarch64__)
    uint64_t f;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f));
    return f ? 1e9 / static_cast<double>(f) : 1.0;
#else
    return 1.0;
#endif
}
// What one reading costs, in ns (it's in every step that's timed)
inline double tick_cost() {
    static const double cost = [] {
        constexpr int kReads = 20000;
        const uint64_t t0 = ticks();
        uint64_t last = t0;
        for (int k = 0; k < kReads; k++) last = ticks();
        return static_cast<double>(last - t0) * ns_per_tick() / kReads;
    }();
    return cost;
}

}  // namespace nvn::probe
