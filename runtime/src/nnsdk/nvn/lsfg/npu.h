// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
// The Snapdragon's Hexagon DSP (the "NPU") as the built-in frame generator's motion search (Settings → Frame generation →
// Motion source, fg_npu): the app's end of dsp/fgflow.cpp, which does fg_down, fg_patch, fg_densify and fg_median. Through
// the phone's own libcdsprpc.so (FastRPC), as an unsigned library: nothing is installed and no permission asked for; a phone
// that has no such DSP or doesn't let apps use it says so in create(), and the GPU does it all as before.

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace nvn::lsfg {

class NpuFlow {
public:
    // ms: for the picture to come (arrive), the whole call, the DSP's own time, and its clock
    struct Times { float arrive = 0, call = 0, dsp = 0, mhz = 0; };
    enum class Done { Yes, Late, Failed };
    // Null, and why, where it can't be. folder: where libfgflow_skel.so is. fast: a higher clock
    static std::unique_ptr<NpuFlow> create(const std::string& folder, uint32_t w, uint32_t h, int steps, bool fast, std::string* why);
    ~NpuFlow();
    NpuFlow(const NpuFlow&) = delete;
    NpuFlow& operator=(const NpuFlow&) = delete;

    // The next frame, on a thread of its own: arrive() waits for its luma (false: it never came), in() writes it (w * h
    // floats, 0 to 1), then with flows, out(A to B, B to A) gets w * h pairs of half floats each, in texels.
    // first: no frame before it counts. false: the last one isn't done yet (after wait_ms), and nothing is begun.
    bool begin(bool first, bool flows, std::function<bool()> arrive, std::function<void(float*)> in,
               std::function<void(const uint8_t*, const uint8_t*)> out, int wait_ms);
    // What was begun. Late: not within that time (ask again, or go on without it). Failed: this object is of no more use
    Done wait(int ms, Times* times = nullptr);
    const std::string& about() const;

private:
    struct Impl;
    NpuFlow() = default;
    std::shared_ptr<Impl> i_;  // (its thread has it too: one stuck in a call keeps what the DSP may still write)
};

}  // namespace nvn::lsfg
