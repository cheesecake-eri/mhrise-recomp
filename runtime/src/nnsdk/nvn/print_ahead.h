#pragma once
// The executor's checks of the game's memory (has the CPU changed this texture, these vertices, this overlay since the
// last look?), worked out ahead of it on a thread of their own ("VkAhead").
//
// Every submission checks nearly the same ranges as the one in its place in the frame before, so those ranges are kept,
// and when a submission starts the thread goes over them in the same order. Where the executor would work out a print,
// it asks same() first. Only a "yes, unchanged" is taken from here: a range the thread hasn't reached, one that was not
// there the frame before, or one whose print differs is checked on the executor's thread as always.
//
// What makes the answer as good as the executor's own:
//  - It's worked out after the submission started, so it sees all the game wrote before submitting.
//  - What the port itself writes to the game's memory while it plays the submission (UpdateUniformBuffer, copies,
//    results handed back) is marked with wrote(): a range touched by it is checked again.
//  - The game can give memory back at any time and the ranges are the last frame's, so the thread reads only what is
//    known to be readable (MemoryChange), and memory isn't taken away while it reads.
// <data>/no_print_ahead (live) turns it off.

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <shared_mutex>

namespace nvn::print_ahead {

using Print = uint64_t (*)(const uint8_t* p, size_t size);

// On the executor's thread (under its mutex), when a submission starts: frame, the number of the frame it is part of.
void start(uint64_t frame, bool on);
// On the executor's thread: is the print of [address, address + size) known to be still `expected`? It also keeps the
// range for the same submission of the next frame.
bool same(Print print, uint64_t address, size_t size, uint64_t expected);
// Any thread: the port wrote there.
void wrote(uint64_t address, uint64_t size);

// While one of these lives the thread reads none of the game's memory: around taking memory away (and to say which
// there is). set: the readable memory that starts at base is now `size` bytes (0: none).
class MemoryChange {
public:
    MemoryChange();
    void set(uintptr_t base, size_t size);

private:
    std::unique_lock<std::shared_mutex> lock_;
};

struct Stats {
    uint64_t served = 0;   // answered from here
    uint64_t late = 0;     // the thread hadn't got there
    uint64_t other = 0;    // new, changed, or written by the port meanwhile
    uint64_t prints = 0, ns = 0;  // worked out on the thread, and its time
};
Stats take_stats();

}  // namespace nvn::print_ahead
