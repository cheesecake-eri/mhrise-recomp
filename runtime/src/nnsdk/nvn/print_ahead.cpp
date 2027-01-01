// The checks of the game's memory, ahead of the executor: see print_ahead.h.

#include "nnsdk/nvn/print_ahead.h"

#include <pthread.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

namespace nvn {
void pin_critical_thread();  // os.cpp
}

namespace nvn::print_ahead {
namespace {

constexpr uint32_t kMaxItems = 4096;         // ranges kept per submission (a town: ~700)
constexpr uint32_t kTable = kMaxItems * 2;   // a power of two
constexpr uint32_t kPlaces = 16;             // submissions of a frame followed
constexpr uint32_t kMinItems = 8;            // under this, not worth waking the thread
enum : uint8_t { kWaiting = 0, kDone = 1, kTaken = 2 };

struct Item {
    Print print = nullptr;
    uint64_t address = 0;
    size_t size = 0;
    uint64_t value = 0;                 // written by the thread before state = kDone
    std::atomic<uint8_t> state{kWaiting};
};

struct Batch {
    std::unique_ptr<Item[]> items{new Item[kMaxItems]};
    uint32_t count = 0;
    uint16_t table[kTable] = {};        // item + 1, by address and size
    bool used = false;                  // the executor's: being filled, kept for the next frame or being asked
    std::atomic<bool> busy{false};      // given to the thread and not let go yet
    std::atomic<bool> stop{false};

    static uint32_t slot(uint64_t address, size_t size) {
        return static_cast<uint32_t>(((address ^ (uint64_t{size} << 40)) * 0x9E3779B97F4A7C15ull) >> 40) & (kTable - 1);
    }
    void clear() {
        count = 0;
        memset(table, 0, sizeof table);
        stop.store(false, std::memory_order_relaxed);
    }
    Item* find(Print print, uint64_t address, size_t size) {
        for (uint32_t s = slot(address, size); table[s]; s = (s + 1) & (kTable - 1)) {
            Item& i = items[table[s] - 1];
            if (i.address == address && i.size == size && i.print == print) return &i;
        }
        return nullptr;
    }
    void add(Print print, uint64_t address, size_t size) {
        if (count >= kMaxItems) return;
        uint32_t s = slot(address, size);
        for (; table[s]; s = (s + 1) & (kTable - 1)) {
            const Item& i = items[table[s] - 1];
            if (i.address == address && i.size == size && i.print == print) return;
        }
        Item& i = items[count++];
        i.print = print, i.address = address, i.size = size;
        i.state.store(kWaiting, std::memory_order_relaxed);
        table[s] = static_cast<uint16_t>(count);
    }
};

// The executor's
std::vector<std::unique_ptr<Batch>>& g_batches = *new std::vector<std::unique_ptr<Batch>>;
Batch* g_last[kPlaces] = {};   // what the submission in that place of the frame before checked
Batch* g_asked = nullptr;      // the one the thread is on for this submission
Batch* g_filled = nullptr;     // what this submission checks
uint32_t g_place = 0;
uint64_t g_frame = ~0ull;

// What the port wrote during this submission, by 16 KB block (blocks share slots: at worst a check too many)
constexpr uint32_t kBlockShift = 14, kBlocks = 1u << 14;
std::atomic<uint32_t> g_written[kBlocks];
std::atomic<uint32_t> g_all_written{0};
std::atomic<uint32_t> g_serial{1};

// The readable memory
std::shared_mutex& g_memory = *new std::shared_mutex;
struct Range {
    uintptr_t base;
    size_t size;
};
std::vector<Range>& g_ranges = *new std::vector<Range>;

// The thread's
std::mutex& g_m = *new std::mutex;
std::condition_variable& g_cv = *new std::condition_variable;
Batch* g_job = nullptr;
bool g_started = false;

std::atomic<uint64_t> g_served{0}, g_late{0}, g_other{0}, g_prints{0}, g_ns{0};

bool readable(uint64_t address, size_t size) {  // (with g_memory held)
    for (const Range& r : g_ranges)
        if (address >= r.base && size <= r.size && address - r.base <= r.size - size) return true;
    return false;
}

void work(Batch& b) {
    const auto t0 = std::chrono::steady_clock::now();
    uint64_t prints = 0;
    for (uint32_t k = 0; k < b.count && !b.stop.load(std::memory_order_relaxed); k++) {
        Item& i = b.items[k];
        if (i.state.load(std::memory_order_relaxed) != kWaiting) continue;  // the executor got there first
        {
            std::shared_lock lock(g_memory);  // (per range, so whoever takes memory away waits for one at most)
            if (!readable(i.address, i.size)) continue;
            i.value = i.print(reinterpret_cast<const uint8_t*>(i.address), i.size);
        }
        i.state.store(kDone, std::memory_order_release);
        prints++;
    }
    g_prints.fetch_add(prints, std::memory_order_relaxed);
    g_ns.fetch_add(static_cast<uint64_t>((std::chrono::steady_clock::now() - t0) / std::chrono::nanoseconds(1)),
                   std::memory_order_relaxed);
}

void loop() {
    pthread_setname_np(pthread_self(), "VkAhead");
    pin_critical_thread();  // (the big cores, with the executor: on a little one it wouldn't get ahead of it)
    std::unique_lock lock(g_m);
    for (;;) {
        g_cv.wait(lock, [] { return g_job != nullptr; });
        Batch* b = g_job;
        g_job = nullptr;
        lock.unlock();
        work(*b);
        b->busy.store(false, std::memory_order_release);
        lock.lock();
    }
}

void give(Batch* b) {
    std::lock_guard lock(g_m);
    if (g_job) g_job->busy.store(false, std::memory_order_release);  // never picked up
    b->busy.store(true, std::memory_order_relaxed);
    g_job = b;
    if (!g_started) {
        g_started = true;
        std::thread(loop).detach();
    }
    g_cv.notify_one();
}

Batch* free_batch() {
    for (auto& b : g_batches)
        if (!b->used && !b->busy.load(std::memory_order_acquire)) {
            b->clear();
            b->used = true;
            return b.get();
        }
    if (g_batches.size() >= kPlaces + 4) return nullptr;
    g_batches.push_back(std::make_unique<Batch>());
    g_batches.back()->used = true;
    return g_batches.back().get();
}

void let_go(Batch*& b) {
    if (!b) return;
    b->stop.store(true, std::memory_order_relaxed);
    b->used = false;
    b = nullptr;
}

}  // namespace

void start(uint64_t frame, bool on) {
    let_go(g_asked);  // the submission before is over
    if (g_filled) {
        let_go(g_last[g_place]);
        g_last[g_place] = g_filled;
        g_filled = nullptr;
    }
    if (!on) {
        for (Batch*& b : g_last) let_go(b);
        g_frame = ~0ull;
        return;
    }
    g_place = frame == g_frame ? g_place + 1 : 0;
    g_frame = frame;
    if (g_place >= kPlaces) {
        g_place = kPlaces;  // (no more followed until the next frame)
        return;
    }
    g_serial.fetch_add(1, std::memory_order_relaxed);  // what was written before now, the thread sees
    g_asked = g_last[g_place];
    g_last[g_place] = nullptr;
    g_filled = free_batch();
    if (!g_asked) return;
    if (g_asked->count < kMinItems) let_go(g_asked);
    else give(g_asked);
}

bool same(Print print, uint64_t address, size_t size, uint64_t expected) {
    if (g_filled) g_filled->add(print, address, size);
    if (!g_asked) return false;
    Item* i = g_asked->find(print, address, size);
    if (!i) return g_other.fetch_add(1, std::memory_order_relaxed), false;
    if (i->state.load(std::memory_order_acquire) != kDone) {
        uint8_t waiting = kWaiting;
        i->state.compare_exchange_strong(waiting, kTaken, std::memory_order_relaxed);  // the thread needn't, then
        g_late.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    bool good = i->value == expected;
    const uint32_t serial = g_serial.load(std::memory_order_relaxed);
    if (g_all_written.load(std::memory_order_relaxed) == serial) good = false;
    for (uint64_t b = address >> kBlockShift; good && b <= (address + size - 1) >> kBlockShift; b++)
        good = g_written[b & (kBlocks - 1)].load(std::memory_order_relaxed) != serial;
    (good ? g_served : g_other).fetch_add(1, std::memory_order_relaxed);
    return good;
}

void wrote(uint64_t address, uint64_t size) {
    if (!size) return;
    const uint32_t serial = g_serial.load(std::memory_order_relaxed);
    const uint64_t first = address >> kBlockShift, last = (address + size - 1) >> kBlockShift;
    if (last - first >= kBlocks) {
        g_all_written.store(serial, std::memory_order_relaxed);
        return;
    }
    for (uint64_t b = first; b <= last; b++) g_written[b & (kBlocks - 1)].store(serial, std::memory_order_relaxed);
}

MemoryChange::MemoryChange() : lock_(g_memory) {}

void MemoryChange::set(uintptr_t base, size_t size) {
    g_ranges.erase(std::remove_if(g_ranges.begin(), g_ranges.end(), [&](const Range& r) { return r.base == base; }), g_ranges.end());
    if (size) g_ranges.push_back({base, size});
}

Stats take_stats() {
    auto take = [](std::atomic<uint64_t>& a) { return a.exchange(0, std::memory_order_relaxed); };
    return {take(g_served), take(g_late), take(g_other), take(g_prints), take(g_ns)};
}

}  // namespace nvn::print_ahead
