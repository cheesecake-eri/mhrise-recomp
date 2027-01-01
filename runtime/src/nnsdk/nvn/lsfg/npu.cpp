// SPDX-License-Identifier: GPL-3.0-or-later
#include "nnsdk/nvn/lsfg/npu.h"

#include <dlfcn.h>
#include <pthread.h>

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <type_traits>

namespace nvn::lsfg {
namespace {

using Clock = std::chrono::steady_clock;
constexpr int kHungMs = 300;  // a call takes 5 to 25 ms: one that takes this long won't come back

// FastRPC as the phone's libcdsprpc.so has it (https://github.com/qualcomm/fastrpc, BSD-3-Clause: inc/remote.h, inc/rpcmem.h)
union Arg {
    struct { void* p; size_t n; } buf;
    uint64_t handle;
};
struct Rpc {
    int (*session_control)(uint32_t, void*, uint32_t) = nullptr;
    int (*open)(const char*, uint64_t*) = nullptr;
    int (*invoke)(uint64_t, uint32_t, Arg*) = nullptr;
    int (*close)(uint64_t) = nullptr;
    int (*control)(uint64_t, uint32_t, void*, uint32_t) = nullptr;
    void* (*alloc)(int, uint32_t, int) = nullptr;
    void (*free)(void*) = nullptr;
    std::string error;
    Rpc() {
        void* lib = dlopen("libcdsprpc.so", RTLD_NOW);  // (AndroidManifest.xml: uses-native-library)
        if (!lib) {
            const char* e = dlerror();
            error = e ? e : "libcdsprpc.so can't be loaded";
            return;
        }
        const auto get = [&](auto& f, const char* name) {
            f = reinterpret_cast<std::remove_reference_t<decltype(f)>>(dlsym(lib, name));
            if (!f && error.empty()) error = std::string("libcdsprpc.so has no ") + name;
        };
        get(session_control, "remote_session_control");
        get(open, "remote_handle64_open");
        get(invoke, "remote_handle64_invoke");
        get(close, "remote_handle64_close");
        get(control, "remote_handle64_control");
        get(alloc, "rpcmem_alloc");
        get(free, "rpcmem_free");
    }
};
const Rpc& rpc() {
    static const Rpc r;
    return r;
}
constexpr uint32_t scalars(uint32_t method, uint32_t in, uint32_t out) { return method << 24 | in << 16 | out << 8; }
std::string failed(const char* what, int rc) {
    char b[96];
    snprintf(b, sizeof b, "%s (error 0x%x)", what, static_cast<unsigned>(rc));
    return b;
}
float ms_since(Clock::time_point t) { return std::chrono::duration<float, std::milli>(Clock::now() - t).count(); }

}  // namespace

struct NpuFlow::Impl {
    uint32_t w = 0, h = 0;
    int steps = 0;
    bool fast = false;
    uint64_t handle = 0;
    uint8_t *in = nullptr, *out = nullptr;  // (memory the DSP sees too: nothing is copied on the way)
    size_t one = 0, second = 0, in_bytes = 0, out_bytes = 0;
    std::string about, why;

    std::mutex m;
    std::condition_variable cv;
    bool ready = false, busy = false, quit = false, ok = false;
    Clock::time_point called{};  // in a call to the DSP since (none: not in one)
    bool first = false, flows = false;
    std::function<bool()> arrive;
    std::function<void(float*)> put;
    std::function<void(const uint8_t*, const uint8_t*)> get;
    Times times;
    std::mutex gate;  // held around put and get, which touch what the owner destroys

    bool start(const std::string& folder) {
        const Rpc& r = rpc();
        if (!r.error.empty()) return why = r.error, false;
        // Where the DSP's loader looks (it asks this process for the file): the app's libraries, then the phone's own places
        const std::string path = folder + ";/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/vendor/dsp";
        setenv("ADSP_LIBRARY_PATH", path.c_str(), 1);
        setenv("DSP_LIBRARY_PATH", path.c_str(), 1);
        struct { int domain, enable; } unsigned_library{3, 1};
        r.session_control(2, &unsigned_library, sizeof unsigned_library);
        int rc = r.open("file:///libfgflow_skel.so?fgflow_skel_handle_invoke&_modver=1.0&_dom=cdsp", &handle);
        if (rc) return handle = 0, why = failed("the DSP doesn't take the library", rc), false;
        struct { uint32_t enable, us; } latency{1, 100};
        r.control(handle, 1, &latency, sizeof latency);
        in = static_cast<uint8_t*>(r.alloc(25, 1, static_cast<int>(in_bytes)));
        out = static_cast<uint8_t*>(r.alloc(25, 1, static_cast<int>(out_bytes)));
        if (!in || !out) return why = "no memory to share with the DSP", false;
        memset(in, 0, in_bytes);
        memset(out, 0, out_bytes);
        int v[4] = {static_cast<int>(w), static_cast<int>(h), steps, fast ? 3 : 2}, info[8] = {};
        Arg a[2];
        a[0].buf = {v, sizeof v};
        a[1].buf = {info, sizeof info};
        if ((rc = r.invoke(handle, scalars(2, 1, 1), a))) return why = failed("the DSP can't start", rc), false;
        char b[160];
        snprintf(b, sizeof b, "%ux%u, %d levels (in on-chip memory from %d, %d of %d KB), %d vector units, clock vote %d", w, h,
                 info[0], info[1], info[2], info[3], info[5], info[4]);
        about = b;
        return true;
    }

    void loop(const std::string& folder) {
        pthread_setname_np(pthread_self(), "NpuFlow");
        const bool started = start(folder);
        std::unique_lock lock(m);
        ready = true;
        ok = started;
        cv.notify_all();
        while (started) {
            cv.wait(lock, [&] { return busy || quit; });
            if (quit) break;
            int flags = (first ? 1 : 0) | (flows ? 0 : 2);
            lock.unlock();
            Times t;
            Clock::time_point at = Clock::now();
            int64_t stats[8] = {};
            bool good = arrive();
            t.arrive = ms_since(at);
            if (good) {
                std::lock_guard g(gate);
                if (!quit) put(reinterpret_cast<float*>(in));
            }
            if (good) {
                Arg a[4];
                a[0].buf = {&flags, sizeof flags};
                a[1].buf = {in, in_bytes};
                a[2].buf = {out, out_bytes};
                a[3].buf = {stats, sizeof stats};
                lock.lock();
                called = at = Clock::now();
                lock.unlock();
                const int rc = rpc().invoke(handle, scalars(3, 2, 2), a);
                t.call = ms_since(at);
                if (rc) why = failed("the DSP failed on a frame", rc), good = false;
            } else {
                why = "the GPU never finished the picture";
            }
            if (good && flows) {
                std::lock_guard g(gate);
                if (!quit) get(out, out + second);
            }
            t.dsp = static_cast<float>(stats[0]) / 19200.0f;
            t.mhz = stats[0] ? static_cast<float>(stats[6]) * 19.2f / static_cast<float>(stats[0]) : 0.0f;
            lock.lock();
            called = {};
            times = t;
            ok = good;
            busy = false;
            cv.notify_all();
        }
        lock.unlock();
        if (handle) rpc().close(handle);
        if (in) rpc().free(in);
        if (out) rpc().free(out);
    }
};

std::unique_ptr<NpuFlow> NpuFlow::create(const std::string& folder, uint32_t w, uint32_t h, int steps, bool fast, std::string* why) {
    auto i = std::make_shared<Impl>();
    i->w = w;
    i->h = h;
    i->steps = steps;
    i->fast = fast;
    i->one = size_t{w} * h * 4;
    i->in_bytes = i->one + 128;  // (room for the last vector)
    i->second = (i->one + 383) & ~size_t{127};
    i->out_bytes = i->second + i->one + 256;
    std::thread([i, folder] { i->loop(folder); }).detach();
    std::unique_lock lock(i->m);
    if (!i->cv.wait_for(lock, std::chrono::seconds(4), [&] { return i->ready; })) {
        i->quit = true;
        *why = "the DSP doesn't answer";
        return nullptr;
    }
    if (!i->ok) return *why = i->why, nullptr;
    std::unique_ptr<NpuFlow> n(new NpuFlow);
    n->i_ = std::move(i);
    return n;
}

NpuFlow::~NpuFlow() {
    std::lock_guard gate(i_->gate);  // (not in the middle of put or get, and neither after this)
    std::lock_guard lock(i_->m);
    i_->quit = true;
    i_->cv.notify_all();
}

const std::string& NpuFlow::about() const { return i_->about; }

bool NpuFlow::begin(bool first, bool flows, std::function<bool()> arrive, std::function<void(float*)> in,
                    std::function<void(const uint8_t*, const uint8_t*)> out, int wait_ms) {
    std::unique_lock lock(i_->m);
    if (!i_->cv.wait_for(lock, std::chrono::milliseconds(wait_ms), [&] { return !i_->busy; }) || !i_->ok) return false;
    i_->first = first;
    i_->flows = flows;
    i_->arrive = std::move(arrive);
    i_->put = std::move(in);
    i_->get = std::move(out);
    i_->busy = true;
    i_->cv.notify_all();
    return true;
}

NpuFlow::Done NpuFlow::wait(int ms, Times* times) {
    std::unique_lock lock(i_->m);
    if (!i_->cv.wait_for(lock, std::chrono::milliseconds(ms), [&] { return !i_->busy; })) {
        if (i_->called == Clock::time_point{} || ms_since(i_->called) < kHungMs) return Done::Late;
        i_->about += "; a call never came back";
        return Done::Failed;
    }
    if (times) *times = i_->times;
    if (i_->ok) return Done::Yes;
    i_->about += "; " + i_->why;
    return Done::Failed;
}

}  // namespace nvn::lsfg
