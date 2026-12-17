#include "loader/spin.h"

#include <sys/mman.h>
#include <time.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "loader/spin_detect.h"
#include "nnsdk/ini.h"

namespace spin {

// One per patched loop; the stub counts passes in the first word.
struct Site {
    uint32_t passes;
    uint32_t id;
    uint64_t offset;  // the back edge's offset in the module's text, for the log
    std::atomic<uint64_t> slept_ns;
    std::atomic<uint32_t> logged;
};

}  // namespace spin

extern "C" void nier_spin_slow();

namespace {

constexpr int64_t kPollNs = 2'000'000;    // a wait polls at full speed this long before it sleeps
constexpr int64_t kNewWaitNs = 1'000'000; // longer than this between two samples: a different wait
constexpr int64_t kMinSleepNs = 10'000, kMaxSleepNs = 200'000;
constexpr int64_t kReportNs = 10'000'000'000;
constexpr size_t kStubBytes = 80;

int64_t mono_ns() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<int64_t>(ts.tv_sec) * 1'000'000'000 + ts.tv_nsec;
}

std::atomic<uint64_t> g_sleeps{0}, g_slept_ns{0};
std::atomic<int64_t> g_report_at{0};
std::atomic<uint32_t> g_logged_sites{0};

struct Wait {
    const spin::Site* site = nullptr;
    int64_t start = 0, last = 0;
};
thread_local Wait t_wait;

}  // namespace

// Called from nier_spin_slow (spin_slow.S) once every 1024 passes through a gate, with everything saved.
extern "C" void nier_spin_gate(spin::Site* s) {
    const int64_t now = mono_ns();
    Wait& w = t_wait;
    if (w.site != s || now - w.last > kNewWaitNs) {
        w = {s, now, now};
        return;
    }
    w.last = now;
    const int64_t waited = now - w.start;
    if (waited < kPollNs) return;

    const int64_t ns = std::clamp<int64_t>(waited / 8, kMinSleepNs, kMaxSleepNs);
    timespec ts{0, static_cast<long>(ns)};
    nanosleep(&ts, nullptr);
    w.last = mono_ns();

    s->slept_ns.fetch_add(ns, std::memory_order_relaxed);
    g_sleeps.fetch_add(1, std::memory_order_relaxed);
    g_slept_ns.fetch_add(ns, std::memory_order_relaxed);
    if (s->logged.exchange(1, std::memory_order_relaxed) == 0 && g_logged_sites.fetch_add(1) < 24)
        printf("[spin] main+%#llx: a wait lasted over 2 ms, sleeping between polls now\n",
               static_cast<unsigned long long>(s->offset));
    int64_t due = g_report_at.load(std::memory_order_relaxed);
    if (w.last >= due && g_report_at.compare_exchange_strong(due, w.last + kReportNs)) {
        if (due != 0)
            printf("[spin] %llu sleeps in the last 10 s, %.0f ms slept in all\n",
                   static_cast<unsigned long long>(g_sleeps.exchange(0)), g_slept_ns.exchange(0) / 1e6);
    }
}

namespace spin {
namespace {

uint32_t branch(const void* from, const void* to, uint32_t opcode) {
    const intptr_t delta = (reinterpret_cast<intptr_t>(to) - reinterpret_cast<intptr_t>(from)) / 4;
    return opcode | (static_cast<uint32_t>(delta) & 0x3FFFFFF);
}

bool in_reach(const void* a, const void* b) {
    const intptr_t d = reinterpret_cast<intptr_t>(a) - reinterpret_cast<intptr_t>(b);
    return d < (intptr_t{1} << 27) && -d < (intptr_t{1} << 27);
}

// The code a back edge goes through. With `edge` the original branch at the site (b, b.cond, cbz, cbnz, tbz, tbnz):
//   0  edge, retargeted to 2        (a conditional one: taken means "go round again")
//   1  b site+1                     (not taken: on with the code after the loop)
//   2  push x16, x17
//   3-6  bump the site's pass counter
//   7-8  every 1024th pass: call nier_spin_slow (x16 = the site)
//  13  pop x16, x17
//  14  b head
//  16  the site's address, 18  nier_spin_slow's
// The counter code sets no flags, and the call saves everything else it touches.
void make_stub(uint32_t* stub, uint32_t* site, uint32_t* head, Site* rec) {
    const uint32_t edge = *site;
    const bool unconditional = (edge & 0xFC000000) == 0x14000000;
    if (unconditional) {
        stub[0] = stub[1] = 0xD503201F;  // nop
    } else {
        // Same condition, field at bits 5.. (19 bits; tbz/tbnz have 14), new target two words on.
        const bool tb = (edge & 0x7E000000) == 0x36000000;
        const uint32_t mask = tb ? 0x3FFF : 0x7FFFF;
        stub[0] = (edge & ~(mask << 5)) | ((2u & mask) << 5);
        stub[1] = branch(&stub[1], site + 1, 0x14000000);
    }
    stub[2] = 0xA9BF47F0;                                   // stp x16, x17, [sp, #-16]!
    stub[3] = 0x58000000 | (uint32_t(16 - 3) << 5) | 16;    // ldr x16, [the site]
    stub[4] = 0xB9400211;                                   // ldr w17, [x16]
    stub[5] = 0x11000631;                                   // add w17, w17, #1
    stub[6] = 0xB9000211;                                   // str w17, [x16]
    stub[7] = 0x12002631;                                   // and w17, w17, #0x3ff
    stub[8] = 0x35000000 | (uint32_t(13 - 8) << 5) | 17;    // cbnz w17, 13
    stub[9] = 0x58000000 | (uint32_t(18 - 9) << 5) | 17;    // ldr x17, [nier_spin_slow]
    stub[10] = 0xF81F0FFE;                                  // str x30, [sp, #-16]!
    stub[11] = 0xD63F0220;                                  // blr x17
    stub[12] = 0xF84107FE;                                  // ldr x30, [sp], #16
    stub[13] = 0xA8C147F0;                                  // ldp x16, x17, [sp], #16
    stub[14] = branch(&stub[14], head, 0x14000000);         // b head
    stub[15] = 0xD503201F;
    const uint64_t r = reinterpret_cast<uint64_t>(rec), slow = reinterpret_cast<uint64_t>(&nier_spin_slow);
    memcpy(&stub[16], &r, 8);
    memcpy(&stub[18], &slow, 8);
}

}  // namespace

void patch(Module& mod) {
    const auto values = nnsdk::ini::read();
    // Off unless spin_gate = 1 (since 1.0.139's report of uneven frame rates): a gated wait sleeps between polls, and on
    // Android a short sleep often oversleeps, so the frame that waited ends late.
    const auto it = values.find("spin_gate");
    if (it == values.end() || !nnsdk::ini::truthy(it->second)) {
        printf("[spin] off (spin_gate = 1 turns it on)\n");
        return;
    }
    auto* text = reinterpret_cast<uint32_t*>(mod.base + mod.seg_off[0]);
    const size_t words = mod.seg_size[0] / 4;
    uint8_t* area = mod.patch_area + Module::kPatchAreaSize - Module::kProbeAreaSize - Module::kSpinAreaSize;
    const size_t max_sites = Module::kSpinAreaSize / kStubBytes;

    const std::vector<Loop> loops = find_loops(text, words);
    if (loops.empty()) {
        printf("[spin] no busy-wait loops found\n");
        return;
    }
    const size_t n = std::min(loops.size(), max_sites);
    auto* sites = static_cast<Site*>(calloc(n, sizeof(Site)));  // lives as long as the process
    if (!sites) return;

    size_t count = 0;
    for (const Loop& l : loops) {
        if (count == n) break;
        uint32_t* site = &text[l.edge];
        auto* stub = reinterpret_cast<uint32_t*>(area + count * kStubBytes);
        if (!in_reach(site, stub) || !in_reach(&text[l.head], stub)) continue;
        sites[count].id = static_cast<uint32_t>(count);
        sites[count].offset = mod.seg_off[0] + l.edge * 4;
        make_stub(stub, site, &text[l.head], &sites[count]);
        *site = branch(site, stub, 0x14000000);
        count++;
    }
    __builtin___clear_cache(reinterpret_cast<char*>(area), reinterpret_cast<char*>(area + count * kStubBytes));
    printf("[spin] %zu busy-wait loops found, %zu gated (a wait over 2 ms sleeps a little between polls)\n", loops.size(),
           count);
}

}  // namespace spin
