#include "loader/run.h"
#include "loader/game_frame.h"
#include "loader/game_window.h"

#include <dlfcn.h>
#include <pthread.h>
#include <signal.h>
#include <unistd.h>
#include <string>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>

#include "loader/crash.h"
#include "loader/imports.h"
#include "loader/nso.h"
#include "loader/probe.h"
#include "loader/spin.h"
#include "loader/tls.h"
#include "nnsdk/host.h"

// Después de nso.h: <link.h> define STB_WEAK y STT_OBJECT como macros.
#include <link.h>

namespace {

Module g_main, g_sdk;
std::atomic<bool> g_done{false};

[[noreturn]] void die(const std::string& msg) {
    fprintf(stdout, "error: %s\n", msg.c_str());
    fflush(stdout);
    exit(1);
}

// MainThreadStackSize del main.npdm (META, offset 0x1C).
uint32_t npdm_stack_size(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    char buf[0x20] = {};
    if (!f.read(buf, sizeof buf) || memcmp(buf, "META", 4) != 0) return 0;
    uint32_t v;
    memcpy(&v, buf + 0x1C, sizeof v);
    return v;
}

template <typename Fn>
Fn game_fn(const Module& m, const char* name) {
    const ElfSym* s = m.find_export(name);
    return s ? reinterpret_cast<Fn>(m.addr(s->value)) : nullptr;
}

// Orden de arranque del SDK: nninitStartup (monta el heap) antes de los constructores, luego nnMain.
// Al empezar cada hilo del juego (el principal y los de nn::os).
void game_thread_start() {
    install_thread_altstack();
    tls::thread_start();
}

void* game_thread(void*) {
    game_thread_start();
    using VoidFn = void (*)();
    if (auto startup = game_fn<VoidFn>(g_main, "nninitStartup")) {
        printf("→ nninitStartup\n");
        startup();
    }
    if (g_main.init) {
        // El DT_INIT del crt0 de Nintendo recorre él mismo el .init_array
        // (cuando __nnmusl_init_dso devuelve 0): no hay que correrlo otra vez.
        printf("→ DT_INIT (constructores)\n");
        reinterpret_cast<VoidFn>(g_main.addr(g_main.init))();
    } else {
        auto* ctors = reinterpret_cast<uint64_t*>(g_main.addr(g_main.init_array));
        size_t count = g_main.init_array_size / sizeof(uint64_t);
        printf("→ %zu constructores\n", count);
        for (size_t k = 0; k < count; k++)
            if (ctors[k] && ctors[k] != ~uint64_t{0}) reinterpret_cast<VoidFn>(ctors[k])();
    }
    printf("→ nnMain\n");
    game_fn<VoidFn>(g_main, "nnMain")();
    printf("nnMain volvió\n");
    g_done = true;
    return nullptr;
}

}  // namespace

#ifdef __ANDROID__
// libunwind (el de nuestra libc++abi, la que lanza y captura por el juego) busca las tablas de cada pc con
// dl_iterate_phdr. main no es un ELF cargado por bionic: se le añade a la lista con su text y su .eh_frame_hdr
// (la tabla de búsqueda binaria de sus ~360k FDE), o una excepción del juego no cruzaría sus propios frames.
// Oculta: solo la ve el libunwind enlazado en este mismo binario.
extern "C" __attribute__((visibility("hidden"))) int dl_iterate_phdr(int (*cb)(dl_phdr_info*, size_t, void*),
                                                                    void* data) {
    using Fn = int (*)(int (*)(dl_phdr_info*, size_t, void*), void*);
    static const Fn real = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, "dl_iterate_phdr"));
    if (int r = real(cb, data)) return r;
    if (!g_main.base || !g_main.eh_frame_hdr) return 0;
    ElfW(Phdr) ph[2] = {};
    ph[0].p_type = PT_LOAD;
    ph[0].p_vaddr = g_main.seg_off[0];
    ph[0].p_memsz = g_main.seg_size[0];
    ph[1].p_type = PT_GNU_EH_FRAME;
    ph[1].p_vaddr = g_main.eh_frame_hdr;
    ph[1].p_memsz = g_main.eh_frame_hdr_end - g_main.eh_frame_hdr;
    dl_phdr_info info{};
    info.dlpi_addr = reinterpret_cast<ElfW(Addr)>(g_main.base);
    info.dlpi_name = "main";
    info.dlpi_phdr = ph;
    info.dlpi_phnum = 2;
    return cb(&info, sizeof info, data);
}
#else
// libgcc's unwinder asks glibc for each pc's tables. main isn't an ELF that ld.so loaded: this one, exported by the
// executable, comes before glibc's.
extern "C" __attribute__((visibility("default"))) int _dl_find_object(void* pc, dl_find_object* result) noexcept {
    if (!g_main.eh_frame_hdr || !g_main.contains(reinterpret_cast<uint64_t>(pc))) {
        static const auto real = reinterpret_cast<decltype(&_dl_find_object)>(dlsym(RTLD_NEXT, "_dl_find_object"));
        return real(pc, result);
    }
    *result = {};
    result->dlfo_map_start = g_main.base;
    result->dlfo_map_end = g_main.base + g_main.size;
    result->dlfo_eh_frame = g_main.base + g_main.eh_frame_hdr;
    return 0;
}
#endif

#ifdef MHRISE_LUA_DEBUG
#include "loader/tdb_lua.h"
#include "nnsdk/ini.h"
#include <filesystem>
#endif

int nier_run(const RunConfig& cfg) {
    install_crash_handler();
    std::string err;
    if (!init_imports(cfg.nnsdk, err)) die(err);
    if (!load_nso(cfg.exefs + "/main", g_main, err)) die(err);
    game_window::configure(g_main, cfg.window_width, cfg.window_height);
#ifdef MHRISE_LUA_DEBUG
    if (const char* priv = getenv("NIER_INTERNO")) {
        const auto framework = std::filesystem::path(priv) / "reframework";
        const auto scripts = framework / "autorun";
        // The Lua runtime only starts with a script folder, so there's always one: a script mod added while the game
        // runs then loads in place (the settings menu asks for a reload) instead of waiting for the next start. The
        // other folders mods and Quest Loader read are made with it, as REFramework makes them on PC, so a file
        // dropped in by hand has its place (and a script writing into data/ finds it there)
        std::error_code ignored;
        for (const char* dir : {"autorun", "data", "images", "fonts", "quests/spawn/stage", "data/quests/spawn/stage"})
            std::filesystem::create_directories(framework / dir, ignored);
        run_tdb_autorun(g_main, scripts);
    }
#endif
    bool have_sdk = load_nso(cfg.exefs + "/sdk", g_sdk, err);
    if (!have_sdk) printf("[aviso] sin sdk para las constantes: %s\n", err.c_str());
    register_module(&g_main);
    printf("main en %p (%.1f MB), %zu símbolos, %zu relocaciones\n", g_main.base, g_main.size / 1048576.0,
           g_main.symbols.size(), g_main.relocs.size());

    auto resolve = [&](const ElfSym& s) { return resolve_import(s, have_sdk ? &g_sdk : nullptr); };
    size_t lua_update = 0;
#ifdef MHRISE_LUA_DEBUG
    if (const char* priv = getenv("NIER_INTERNO"))
        lua_update = prepare_player_probe(g_main, std::filesystem::path(priv) / "reframework");
#endif
    const size_t frame_update = game_frame::prepare(g_main);  // (the same function: one hook for both)
    const size_t player_update = frame_update ? frame_update : lua_update;
    if (!relocate(g_main, resolve, err) || !probe::install(g_main, err, player_update, lua_update != 0))
        die(err);
    spin::patch(g_main);  // (before tls::patch, which protects the patch area)
    if (!tls::patch(g_main, err) || !protect(g_main, err)) die(err);
    report_imports(cfg.list_stubs);

    NnsdkHost host{};
    host.game_malloc = game_fn<void* (*)(size_t)>(g_main, "malloc");
    host.game_free = game_fn<void (*)(void*)>(g_main, "free");
    host.game_new = game_fn<void* (*)(size_t)>(g_main, "_Znwm");
    host.game_delete = game_fn<void (*)(void*)>(g_main, "_ZdlPv");
    host.thread_start = game_thread_start;
    host.tls_template = tls::set_template;
    host.make_stub = make_named_stub;
    host.watch_writes = watch_writes;
    host.native_window = cfg.native_window;
    host.input = cfg.input;
    host.window_state = cfg.window_state;
    host.text_input = cfg.text_input;
    host.ask_text = cfg.ask_text;
    host.main_base = g_main.base;
    host.main_size = g_main.size;
    host.main_text_size = (size_t{g_main.seg_off[0]} + g_main.seg_size[0] + 0xFFF) & ~size_t{0xFFF};
    memcpy(host.main_build_id, g_main.build_id, sizeof host.main_build_id);
    if (!host.game_malloc || !host.game_free || !host.game_new || !host.game_delete)
        die("main no exporta malloc/free/new/delete");
    reinterpret_cast<void (*)(const NnsdkHost*)>(nnsdk_symbol("nnsdk_attach"))(&host);

    uint32_t stack = std::max<uint32_t>(npdm_stack_size(cfg.exefs + "/main.npdm"), 1 << 20);
    printf("hilo principal con %u KB de pila\n", stack / 1024);
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, stack);
    pthread_t thread;
    if (pthread_create(&thread, &attr, game_thread, nullptr) != 0) die("pthread_create");

    // Watchdog: cada watchdog_seconds vuelca dónde está el hilo principal, sin pararlo. En la
    // segunda instantánea vuelca además todos los hilos del juego, uno detrás de otro.
    auto list_threads = reinterpret_cast<int (*)(pthread_t*, int)>(nnsdk_symbol("nnsdk_list_threads"));
    // DEPURACIÓN: con el fichero <datos>/hilos se vuelcan todos los hilos del juego en ese momento (p. ej. uno que
    // gasta un núcleo entero) y se borra el fichero.
    const char* data = getenv("NIER_DATA");
    const std::string threads_request = std::string(data ? data : ".") + "/hilos";
    for (int tenths = 1, snapshots = 0; !g_done; tenths++) {
        usleep(100'000);
#ifdef MHRISE_LUA_DEBUG
        if (tenths % 10 == 0) poll_player_request();
#endif
        if (tenths % 10 == 0 && list_threads && access(threads_request.c_str(), F_OK) == 0) {
            unlink(threads_request.c_str());
            pthread_t others[64];
            int n = list_threads(others, 64);
            for (int k = 0; k < n; k++) {
                usleep(50'000);
                pthread_kill(others[k], SIGUSR2);
            }
        }
        if (cfg.watchdog_seconds <= 0 || tenths % (cfg.watchdog_seconds * 10) != 0) continue;
        pthread_kill(thread, SIGUSR2);
        if (++snapshots != 2 || !list_threads) continue;
        pthread_t others[64];
        int n = list_threads(others, 64);
        for (int k = 0; k < n; k++) {
            usleep(50'000);
            pthread_kill(others[k], SIGUSR2);
        }
    }
    pthread_join(thread, nullptr);
    return 0;
}
