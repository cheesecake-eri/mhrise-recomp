// CPU profile by function (Settings → Debug → CPU profile, mhr.ini cpu_profile = 1): which functions the port's busiest
// threads spend their time in, written to the log every minute ("[perfil cpu]" lines). The "perfil" lines of
// Performance stats say how long each kind of work takes (descriptors, textures, vertices...); this says in which code,
// down to the function, so a slow frame can be fixed where it's slow instead of guessed at.
//
// How: every 60 s, the threads that used more than 5 % of a core in the last second get a timer on their own CPU clock
// (timer_create on the thread's CPUCLOCK_SCHED, SIGEV_THREAD_ID): each millisecond of CPU a thread uses, SIGPROF stops it
// on itself and the handler keeps its PC and its frame-pointer chain (16 frames, read with process_vm_readv so a bad
// frame pointer is an error, not a crash). A clock of CPU time only runs while the thread does, so a waiting thread
// isn't woken. After 10 s the timers go and the samples are counted: by function where it stopped ("propio") and by
// every function on the stack ("incluido"), the top of each per thread. Our own libraries are named from their symbol
// table (the release build keeps .symtab now: -Wl,--strip-debug instead of -s), other libraries by their dynamic
// symbols, and the game's code as main+offset (to the 256 bytes: the game has no symbols here).
//
// Cost while it samples: about 1000 signals a second per thread (a few µs each, under 1 %), nothing between windows.

#include <cxxabi.h>
#include <cerrno>
#include <dirent.h>
#include <dlfcn.h>
#include <elf.h>
#include <fcntl.h>
#include <link.h>
#include <pthread.h>
#include <signal.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <time.h>
#include <ucontext.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "nnsdk/ini.h"
#include "nnsdk/runtime.h"

namespace {

constexpr int kDepth = 16;
constexpr size_t kMaxSamples = 1 << 16;
constexpr int kMaxThreads = 16;
constexpr int kWindowSeconds = 10, kEverySeconds = 60, kTop = 22;

struct Sample {
    int8_t slot;   // which profiled thread
    uint8_t depth;
    uint64_t pc[kDepth];
};

Sample* g_samples = nullptr;
std::atomic<size_t> g_count{0};
std::atomic<bool> g_on{false};
pid_t g_tids[kMaxThreads];
int g_slots = 0;
long hz_ = 100;  // clock ticks a second (/proc's utime and stime)

bool read_word(uint64_t address, uint64_t* out) {
    iovec local{out, 8}, remote{reinterpret_cast<void*>(address), 8};
    return syscall(SYS_process_vm_readv, getpid(), &local, 1, &remote, 1, 0) == 8;
}

void on_sigprof(int, siginfo_t*, void* context) {
    if (!g_on.load(std::memory_order_relaxed)) return;
    const int saved = errno;
    const pid_t tid = static_cast<pid_t>(syscall(SYS_gettid));
    int slot = -1;
    for (int i = 0; i < g_slots; i++)
        if (g_tids[i] == tid) slot = i;
    const size_t at = slot < 0 ? kMaxSamples : g_count.fetch_add(1, std::memory_order_relaxed);
    if (at < kMaxSamples) {
        Sample& s = g_samples[at];
        const auto* uc = static_cast<const ucontext_t*>(context);
        s.slot = static_cast<int8_t>(slot);
        uint8_t n = 0;
        s.pc[n++] = uc->uc_mcontext.pc;
        const uint64_t lr = uc->uc_mcontext.regs[30];
        uint64_t fp = uc->uc_mcontext.regs[29];
        const uint64_t sp = uc->uc_mcontext.sp;
        // The caller from the link register (a leaf, or before the frame is set up), then the frame records: [fp] the
        // caller's fp, [fp+8] where it returns. A return address already taken from lr isn't counted twice.
        if (lr) s.pc[n++] = lr - 4;
        while (n < kDepth && fp >= sp && (fp & 15) == 0) {
            uint64_t next = 0, ret = 0;
            if (!read_word(fp, &next) || !read_word(fp + 8, &ret) || !ret) break;
            if (!(n == 2 && ret - 4 == s.pc[1])) s.pc[n++] = ret - 4;
            if (next <= fp || next - fp > (8u << 20)) break;
            fp = next;
        }
        s.depth = n;
    }
    errno = saved;
}

// Our libraries' .symtab and every module's place, for naming a PC
struct Symbol {
    uint64_t start, size;
    std::string name;
};

struct Module {
    uint64_t start, end, bias;
    std::string path, shortname;
    std::vector<Symbol> symbols;  // sorted by start (from .symtab; empty: dladdr)
};

std::vector<Symbol> read_symtab(const std::string& path, uint64_t bias) {
    std::vector<Symbol> out;
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return out;
    std::vector<uint8_t> file;
    fseek(f, 0, SEEK_END);
    const long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (size > 0 && size < (512l << 20)) {
        file.resize(static_cast<size_t>(size));
        if (fread(file.data(), 1, file.size(), f) != file.size()) file.clear();
    }
    fclose(f);
    if (file.size() < sizeof(Elf64_Ehdr)) return out;
    const auto* eh = reinterpret_cast<const Elf64_Ehdr*>(file.data());
    if (memcmp(eh->e_ident, ELFMAG, SELFMAG) != 0 || eh->e_shoff == 0 ||
        eh->e_shoff + uint64_t(eh->e_shnum) * sizeof(Elf64_Shdr) > file.size())
        return out;
    const auto* sh = reinterpret_cast<const Elf64_Shdr*>(file.data() + eh->e_shoff);
    for (int i = 0; i < eh->e_shnum; i++) {
        if (sh[i].sh_type != SHT_SYMTAB || sh[i].sh_link >= eh->e_shnum) continue;
        const Elf64_Shdr& strs = sh[sh[i].sh_link];
        if (sh[i].sh_offset + sh[i].sh_size > file.size() || strs.sh_offset + strs.sh_size > file.size()) continue;
        const auto* sym = reinterpret_cast<const Elf64_Sym*>(file.data() + sh[i].sh_offset);
        const size_t count = sh[i].sh_size / sizeof(Elf64_Sym);
        const char* names = reinterpret_cast<const char*>(file.data() + strs.sh_offset);
        for (size_t k = 0; k < count; k++) {
            if (ELF64_ST_TYPE(sym[k].st_info) != STT_FUNC || !sym[k].st_value || sym[k].st_name >= strs.sh_size) continue;
            out.push_back({sym[k].st_value + bias, std::max<uint64_t>(sym[k].st_size, 4), names + sym[k].st_name});
        }
    }
    std::sort(out.begin(), out.end(), [](const Symbol& a, const Symbol& b) { return a.start < b.start; });
    return out;
}

std::string demangle(const std::string& name) {
    int status = 0;
    char* d = abi::__cxa_demangle(name.c_str(), nullptr, nullptr, &status);
    std::string out = status == 0 && d ? d : name;
    free(d);
    // Shorter: no argument lists (the name says enough, the log line stays readable)
    if (const size_t paren = out.find('('); paren != std::string::npos && paren > 0) {
        int depth = 0;
        size_t end = paren;
        for (; end < out.size(); end++) {
            if (out[end] == '(') depth++;
            else if (out[end] == ')' && --depth == 0) break;
        }
        out = out.substr(0, paren) + (end + 1 < out.size() ? out.substr(end + 1) : "");
    }
    if (out.size() > 110) out = out.substr(0, 107) + "...";
    return out;
}

class Namer {
public:
    Namer() {
        dl_iterate_phdr(
            [](dl_phdr_info* info, size_t, void* self) {
                auto* mods = static_cast<std::vector<Module>*>(self);
                uint64_t lo = UINT64_MAX, hi = 0;
                for (int i = 0; i < info->dlpi_phnum; i++)
                    if (info->dlpi_phdr[i].p_type == PT_LOAD && (info->dlpi_phdr[i].p_flags & PF_X)) {
                        lo = std::min<uint64_t>(lo, info->dlpi_addr + info->dlpi_phdr[i].p_vaddr);
                        hi = std::max<uint64_t>(hi, info->dlpi_addr + info->dlpi_phdr[i].p_vaddr + info->dlpi_phdr[i].p_memsz);
                    }
                if (hi > lo && info->dlpi_name && *info->dlpi_name) {
                    Module m{lo, hi, info->dlpi_addr, info->dlpi_name, info->dlpi_name, {}};
                    if (const size_t slash = m.shortname.rfind('/'); slash != std::string::npos)
                        m.shortname = m.shortname.substr(slash + 1);
                    mods->push_back(std::move(m));
                }
                return 0;
            },
            &modules_);
        for (Module& m : modules_)
            if (m.shortname == "libnnsdk.so" || m.shortname == "libnier.so") m.symbols = read_symtab(m.path, m.bias);
        const NnsdkHost& h = nnsdk::host();
        main_lo_ = reinterpret_cast<uint64_t>(h.main_base);
        main_hi_ = main_lo_ + h.main_size;
    }

    // A function's name and where it starts (the key the counts go by)
    std::pair<uint64_t, std::string> name(uint64_t pc) {
        if (pc >= main_lo_ && pc < main_hi_) {
            const uint64_t key = pc & ~uint64_t(0xff);
            char b[48];
            snprintf(b, sizeof b, "main+0x%llx", static_cast<unsigned long long>(key - main_lo_));
            return {key, b};
        }
        for (Module& m : modules_) {
            if (pc < m.start || pc >= m.end) continue;
            if (!m.symbols.empty()) {
                auto it = std::upper_bound(m.symbols.begin(), m.symbols.end(), pc,
                                           [](uint64_t v, const Symbol& s) { return v < s.start; });
                if (it != m.symbols.begin()) {
                    --it;
                    if (pc < it->start + it->size + 64) {
                        auto& cached = names_[it->start];
                        if (cached.empty()) cached = demangle(it->name);
                        return {it->start, cached};
                    }
                }
            }
            Dl_info info{};
            if (dladdr(reinterpret_cast<void*>(pc), &info) && info.dli_sname && info.dli_saddr) {
                const uint64_t key = reinterpret_cast<uint64_t>(info.dli_saddr);
                auto& cached = names_[key];
                if (cached.empty()) cached = demangle(info.dli_sname) + " [" + m.shortname + "]";
                return {key, cached};
            }
            const uint64_t key = pc & ~uint64_t(0xff);
            char b[160];
            snprintf(b, sizeof b, "%s+0x%llx", m.shortname.c_str(), static_cast<unsigned long long>(key - m.bias));
            return {key, b};
        }
        const uint64_t key = pc & ~uint64_t(0xfff);
        char b[48];
        snprintf(b, sizeof b, "?0x%llx", static_cast<unsigned long long>(key));
        return {key, b};
    }

private:
    std::vector<Module> modules_;
    std::unordered_map<uint64_t, std::string> names_;
    uint64_t main_lo_ = 0, main_hi_ = 0;
};

struct ThreadCpu {
    pid_t tid;
    std::string name;
    uint64_t ticks;
};

std::vector<ThreadCpu> threads_now() {
    std::vector<ThreadCpu> out;
    DIR* d = opendir("/proc/self/task");
    if (!d) return out;
    while (dirent* e = readdir(d)) {
        const pid_t tid = static_cast<pid_t>(atoi(e->d_name));
        if (tid <= 0) continue;
        char path[64], buf[512];
        snprintf(path, sizeof path, "/proc/self/task/%d/stat", tid);
        const int fd = open(path, O_RDONLY | O_CLOEXEC);
        if (fd < 0) continue;
        const ssize_t n = read(fd, buf, sizeof buf - 1);
        close(fd);
        if (n <= 0) continue;
        buf[n] = 0;
        const char* open_paren = strchr(buf, '(');
        const char* close_paren = strrchr(buf, ')');
        if (!open_paren || !close_paren) continue;
        // After ") ": state, then fields 4..; utime and stime are fields 14 and 15
        unsigned long long utime = 0, stime = 0;
        const char* p = close_paren + 2;
        for (int field = 3; field < 14 && p; field++) p = strchr(p + 1, ' ');
        if (!p || sscanf(p, " %llu %llu", &utime, &stime) != 2) continue;
        out.push_back({tid, std::string(open_paren + 1, close_paren), utime + stime});
    }
    closedir(d);
    return out;
}

void report(const std::vector<ThreadCpu>& chosen, size_t count) {
    Namer namer;
    for (int slot = 0; slot < static_cast<int>(chosen.size()); slot++) {
        std::unordered_map<uint64_t, uint32_t> self, incl;
        std::unordered_map<uint64_t, std::string> names;
        uint32_t total = 0;
        std::vector<uint64_t> seen;
        for (size_t i = 0; i < count; i++) {
            const Sample& s = g_samples[i];
            if (s.slot != slot || !s.depth) continue;
            total++;
            seen.clear();
            for (int k = 0; k < s.depth; k++) {
                auto [key, name] = namer.name(s.pc[k]);
                if (k == 0) self[key]++;
                if (std::find(seen.begin(), seen.end(), key) == seen.end()) {
                    seen.push_back(key);
                    incl[key]++;
                }
                if (!names.count(key)) names.emplace(key, std::move(name));
            }
        }
        if (total < 50) continue;
        auto top = [&](const std::unordered_map<uint64_t, uint32_t>& counts) {
            std::vector<std::pair<uint32_t, uint64_t>> v;
            v.reserve(counts.size());
            for (const auto& [key, n] : counts) v.push_back({n, key});
            std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            if (v.size() > kTop) v.resize(kTop);
            return v;
        };
        // (a CPU timer is checked at the scheduler's tick, so 1 ms timers come as one signal per tick: fewer samples
        // than milliseconds, each worth the same; the share is what counts. The CPU use is from /proc, before the window.)
        printf("[perfil cpu] %s (tid %d): %u muestras en %d s, %.0f ms/s de CPU\n", chosen[slot].name.c_str(), chosen[slot].tid,
               total, kWindowSeconds, chosen[slot].ticks * 1000.0 / hz_);
        for (const auto& [n, key] : top(self))
            printf("[perfil cpu]   propio %5.1f%%  %s\n", 100.0 * n / total, names[key].c_str());
        for (const auto& [n, key] : top(incl))
            printf("[perfil cpu]   incluido %5.1f%%  %s\n", 100.0 * n / total, names[key].c_str());
    }
}

void profile_window() {
    // The busy threads: CPU over one second
    const std::vector<ThreadCpu> before = threads_now();
    sleep(1);
    const std::vector<ThreadCpu> after = threads_now();
    const long hz = sysconf(_SC_CLK_TCK) > 0 ? sysconf(_SC_CLK_TCK) : 100;
    hz_ = hz;
    std::vector<ThreadCpu> chosen;
    for (const ThreadCpu& a : after)
        for (const ThreadCpu& b : before)
            if (a.tid == b.tid && a.tid != static_cast<pid_t>(syscall(SYS_gettid)) && (a.ticks - b.ticks) * 20 > uint64_t(hz))
                chosen.push_back({a.tid, a.name, a.ticks - b.ticks});
    std::sort(chosen.begin(), chosen.end(), [](const ThreadCpu& x, const ThreadCpu& y) { return x.ticks > y.ticks; });
    if (chosen.size() > kMaxThreads) chosen.resize(kMaxThreads);
    if (chosen.empty()) return;

    g_slots = 0;
    for (const ThreadCpu& t : chosen) g_tids[g_slots++] = t.tid;
    g_count.store(0);
    std::vector<int> timers;  // (the kernel's timer ids: the raw syscalls take and give an int)
    g_on.store(true);
    for (const ThreadCpu& t : chosen) {
        // The thread's CPU clock: CPUCLOCK_SCHED (2) | CPUCLOCK_PERTHREAD_MASK (4), with ~tid in the upper bits
        const clockid_t clock = static_cast<clockid_t>((~static_cast<unsigned>(t.tid) << 3) | 6);
        sigevent ev{};
        ev.sigev_notify = SIGEV_THREAD_ID;
        ev.sigev_signo = SIGPROF;
        ev.sigev_notify_thread_id = t.tid;
        int timer = 0;
        if (syscall(SYS_timer_create, clock, &ev, &timer) != 0) continue;
        itimerspec spec{};
        spec.it_interval.tv_nsec = spec.it_value.tv_nsec = 1000000;
        if (syscall(SYS_timer_settime, timer, 0, &spec, nullptr) != 0) {
            syscall(SYS_timer_delete, timer);
            continue;
        }
        timers.push_back(timer);
    }
    sleep(kWindowSeconds);
    for (int timer : timers) syscall(SYS_timer_delete, timer);
    usleep(20000);  // (a signal already on its way lands while g_on still lets the handler run harmlessly)
    g_on.store(false);
    const size_t count = std::min(g_count.load(), kMaxSamples);
    printf("[perfil cpu] ventana de %d s: %zu hilos, %zu muestras%s\n", kWindowSeconds, timers.size(), count,
           g_count.load() > kMaxSamples ? " (lleno: el resto sin contar)" : "");
    report(chosen, count);
}

void profiler_thread() {
    pthread_setname_np(pthread_self(), "CpuProfile");
    sleep(kEverySeconds / 2);  // (past the start, into the game)
    for (;;) {
        if (nnsdk::ini::on("cpu_profile")) {
            if (!g_samples) g_samples = static_cast<Sample*>(calloc(kMaxSamples, sizeof(Sample)));
            if (g_samples) profile_window();
        }
        sleep(kEverySeconds - kWindowSeconds);
    }
}

}  // namespace

namespace nnsdk {
void start_cpu_profile() {
    static std::once_flag once;
    std::call_once(once, [] {
        struct sigaction sa{};
        sa.sa_sigaction = on_sigprof;
        sa.sa_flags = SA_SIGINFO | SA_RESTART | SA_ONSTACK;
        sigemptyset(&sa.sa_mask);
        sigaction(SIGPROF, &sa, nullptr);
        std::thread(profiler_thread).detach();
    });
}
}  // namespace nnsdk
