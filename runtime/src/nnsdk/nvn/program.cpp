// SPDX-License-Identifier: GPL-3.0-or-later
// nvnProgram*: el motor usa un programa por etapa. Cada etapa trae su código (dirección de GPU =
// de CPU, dentro de un memory pool) y su sección de control. Al fijar los shaders se traducen a
// SPIR-V con el recompilador de Eden (runtime/recompiler) y se crea el VkShaderModule.
// Los que fallan se vuelcan a <datos>/shaders/ para estudiarlos con tools/shadertool.
// Las traducciones se guardan en nvn::spirv_cache (memoria y <datos>/spirv.bin): el mismo código con las mismas opciones
// no se vuelve a traducir, ni en esta partida ni en las siguientes con el mismo traductor.

#include <pthread.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <cxxabi.h>
#include <cstdarg>
#include <exception>

#include "nnsdk/ini.h"
#include "nnsdk/nvn/commands.h"
#include "nnsdk/nvn/count_check.h"
#include "nnsdk/nvn/nvn.h"
#include "nnsdk/nvn/flags.h"
#include "nnsdk/nvn/objects.h"
#include "nnsdk/nvn/spirv_cache.h"
#include "nvn_shader.h"
#include "nvn_traductor_huella.h"  // NVN_TRADUCTOR_HUELLA (la genera runtime/recompiler/CMakeLists.txt)

namespace {

struct ShaderData {
    uint64_t code;        // dirección del código
    const void* control;  // sección de control
};

nvn::Objects<nvn::Program> g_programs;
std::atomic<int> g_translated{0}, g_failed{0};
// DEPURACIÓN: huellas distintas traducidas. Si son muchas menos que las traducciones, el juego crea varios programas con
// el mismo código y cada uno se traduce (2,5-4 ms en NvnSubmit) y lleva sus propias pipelines (ver translate_stage).
std::mutex g_prints_mutex;
std::unordered_set<uint64_t> g_prints;
std::atomic<int64_t> g_translate_us{0};
std::atomic<int> g_cache_hits{0};
std::atomic<int64_t> g_cache_us{0};
std::atomic<int> g_opt_done{0}, g_opt_failed{0};  // traducciones pasadas por spirv-opt y las que no pudo
std::atomic<int64_t> g_opt_us{0};
// El hilo de la precarga (prefetch_loop): sus fallos no se cuentan ni se vuelcan (el código pudo cambiar o liberarse entre
// SetShaders y la traducción; el ejecutor lo vuelve a intentar al enlazarlo).
thread_local bool t_prefetch = false;
// translate_or_queue: only from the SPIR-V cache (translate_stage gives up on a miss, saying so in t_cache_missed)
thread_local bool t_cache_only = false, t_cache_missed = false;
// The shader warm-up's thread (warmup_loop): its translations aren't logged one by one
thread_local bool t_warm = false;
bool shader_banned(uint64_t print);  // (the warm-up's bans, below)
void forget_verdicts_of_old_translator();

// Cambia si cambia lo que entra en la clave de la caché (translation_key) o cómo se usa lo traducido.
// 2: Options::optimize_stages (spirv-opt).
// 3: butterflies by 1..3 in pixel shaders become quad swaps (tools/patches/eden-quad-butterfly.patch).
// 4: Options::warp_barriers.
// 5: those quad swaps also where the other subgroup operations are off (ARM's driver).
// 6: tessellation control shaders always define gl_InvocationID (runtime/eden/README.md).
constexpr uint32_t kKeyVersion = 6;

// <datos>/spirv.bin: se empieza a leer con el primer programa del juego, bastante antes de su primer draw.
// <datos>/no_spirv_cache al arrancar: sin fichero (y, en vivo, sin buscar ni guardar: se traduce todo como antes).
void start_warmup();  // (the shader warm-up, below)
void record_shader(const nvn::ProgramStage& stage, size_t bound, uint64_t print);  // (the shader pack, below)

// Where spirv.bin (and spirv_warm.done, the list of what the warm-up has put in it, which only means something with that
// file) live: the app's own storage (<NIER_INTERNO>/shader_cache, /data/data/<app>/files): as with the ASTC cache, no FUSE layer
// of the shared storage, which costs time on every open and read, and every translation is one read. <data>/spirv_cache_in_data_folder
// (at start-up) keeps it in the data folder as before: it then survives a reinstall and can be copied to another phone
// (an export zip carries it either way). Settings → Memory and shaders → Clear the SPIR-V cache empties it.
std::string spirv_cache_dir() {
    static const std::string dir = [] {
        const char* data = getenv("NIER_DATA");
        const std::string shared = data ? data : "/sdcard/NieR";
        const char* app = getenv("NIER_INTERNO");
        if (!app || !*app || NVN_FLAG("spirv_cache_in_data_folder")) return shared;
        const std::string d = std::string(app) + "/shader_cache";
        mkdir(d.c_str(), 0755);
        return d;
    }();
    return dir;
}

void open_spirv_cache() {
    static std::once_flag once;
    std::call_once(once, [] {
        if (NVN_FLAG("no_spirv_cache")) return;
        const char* data = getenv("NIER_DATA");
        const std::string shared = data ? data : "/sdcard/NieR";
        const std::string dir = spirv_cache_dir();
        std::string legacy;
        if (dir != shared) {
            legacy = shared + "/spirv.bin";
            // The warm-up list goes with it (a few hundred KB): moved if the new place has none
            const std::string from = shared + "/spirv_warm.done", to = dir + "/spirv_warm.done";
            if (access(to.c_str(), F_OK) != 0 && access(legacy.c_str(), F_OK) == 0) {
                if (FILE* in = fopen(from.c_str(), "rb")) {
                    if (FILE* out = fopen(to.c_str(), "wb")) {
                        char buf[1 << 14];
                        size_t n;
                        bool ok = true;
                        while (ok && (n = fread(buf, 1, sizeof buf, in)) > 0) ok = fwrite(buf, 1, n, out) == n;
                        ok = fclose(out) == 0 && ok;
                        if (!ok) unlink(to.c_str());
                    }
                    fclose(in);
                    unlink(from.c_str());
                }
            }
        }
        nvn::spirv_cache::global().open(dir + "/spirv.bin", NVN_TRADUCTOR_HUELLA, legacy, kKeyVersion);
    });
    // (The warm-up is started by the game's first program, nvnProgramInitialize, outside this call_once: started in here,
    // its hold kept the call_once running, and every other caller, the warm-up's own threads in translate_stage among
    // them, waited for it: nothing was translated during the hold until it gave up after three minutes.)
}

void cache_insert(const nvn::spirv_cache::Key& key, const nvnshader::Translated& t) {
    nvn::spirv_cache::global().insert(key, t);
}

// Copia hasta size bytes sin caerse si la memoria se acaba antes (devuelve lo copiado).
size_t safe_copy(void* dst, const void* src, size_t size) {
    iovec local{dst, size}, remote{const_cast<void*>(src), size};
    ssize_t n = process_vm_readv(getpid(), &local, 1, &remote, 1, 0);
    return n > 0 ? static_cast<size_t>(n) : 0;
}

void dump_code(uint64_t code, const std::string& name) {
    const char* data = getenv("NIER_DATA");
    std::string dir = std::string(data ? data : "/sdcard/NieR") + "/shaders";
    mkdir(dir.c_str(), 0775);
    std::vector<uint8_t> buf(64 * 1024);
    size_t n = safe_copy(buf.data(), reinterpret_cast<const void*>(code), buf.size());
    if (FILE* f = fopen((dir + "/" + name + ".code").c_str(), "wb")) {
        fwrite(buf.data(), 1, n, f);
        fclose(f);
    }
}

// Hasta dónde se puede leer código: el final del memory pool que lo contiene.
size_t code_bound(uint64_t address) {
    size_t bound = 0;
    nvn::g_memory_pools.find_if([&](const void*, const nvn::MemoryPool& p) {
        auto start = reinterpret_cast<uint64_t>(p.storage);
        if (address < start || address >= start + p.size) return false;
        bound = start + p.size - address;
        return true;
    });
    return bound;
}

// Dónde acaba el código: donde empiezan sus constantes, code + control[0x700]. También sin constantes (c1 vacía: en la
// sección de control 0x700 == 0x704, ensure_translated no le pone constants): en MH Rise son el 39 % de los shaders
// volcados (266 de 680, casi todos los vertex y muchos compute), que antes no tenían huella (0) ni clave de la caché de
// SPIR-V y se volvían a traducir siempre, en cada programa repetido y en cada partida (segunda partida con la caché, 4-11:
// 824 de 1700 etapas no salieron de ella). Lo que el traductor lee acaba ahí: con todo lo de detrás cambiado al azar, los
// 680 shaders volcados salen iguales (comprobado en el Mac con el traductor de este commit). 0 si no se sabe (sin sección
// de control).
size_t code_length(const nvn::ProgramStage& stage) {
    if (stage.constants > stage.code) return static_cast<size_t>(stage.constants - stage.code);
    if (!stage.control) return 0;
    uint32_t begin = 0;
    memcpy(&begin, static_cast<const uint8_t*>(stage.control) + 0x700, 4);
    return begin <= 0x100000 ? begin : 0;
}

// Huella del código de un shader (FNV-1a hasta donde empiezan sus constantes): identifica el programa entre partidas.
// bound: hasta dónde se puede leer (code_bound).
uint64_t code_print(const nvn::ProgramStage& stage, size_t bound) {
    const size_t n = code_length(stage);
    if (!n || n > bound) return 0;
    const auto* p = reinterpret_cast<const uint8_t*>(stage.code);
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t k = 0; k < n; k++) h = (h ^ p[k]) * 0x100000001b3ULL;
    return h;
}

// ¿Está la huella en <datos>/<file>? Una huella hexadecimal por línea, o "*": todas. Cada lista se lee una vez.
bool listed_in(const char* file, uint64_t print) {
    static std::mutex m;
    static std::unordered_map<std::string, std::vector<uint64_t>> lists;
    std::lock_guard lock(m);
    auto [it, fresh] = lists.try_emplace(file);
    if (fresh) {
        const char* data = getenv("NIER_DATA");
        if (FILE* f = fopen((std::string(data ? data : ".") + "/" + file).c_str(), "r")) {
            char line[64];
            while (fgets(line, sizeof line, f)) it->second.push_back(line[0] == '*' ? ~0ULL : strtoull(line, nullptr, 16));
            fclose(f);
        }
    }
    for (uint64_t x : it->second)
        if (x == print || x == ~0ULL) return true;
    return false;
}

// Compute con switch que se traducen con sus tablas de c1 a pesar de todo: los de <datos>/with_c1.
bool c1_allowed(uint64_t print) { return listed_in("with_c1", print); }

// Etapas cuyo SPIR-V pasa por el optimizador de SPIRV-Tools (nvnshader::Options::optimize_stages; recompiler/spirv_opt.cpp:
// el -O de spirv-opt sin tocar la interfaz ni los bindings). El driver de Qualcomm compila mal el flujo con banderas que
// deja Eden al deshacer un BRX (el skinning de la cara del cazador, 793657b4, tomaba el caso de los pesos a cero) y con
// -O sale bien. Los compute; con <datos>/spirv_opt_all, todas las etapas. <datos>/no_spirv_opt: ninguna, como antes.
// Se miran una vez, con el primer shader (al arrancar): van en la clave de la caché, así que cambiarlos solo retraduce.
// Mesa's drivers (Turnip, PanVK) compile Eden's flag-based flow fine: there only compute shaders with a BRX go through
// spirv-opt (the BRX rule below), not every compute. spirv-opt on a new compute shader froze the game for seconds the
// first time an attack or effect used it (4 shaders, 4.3 s on an A725 with Turnip). <data>/spirv_opt_compute: every
// compute shader again, as before.
VkDriverId driver_id() {
    static const VkDriverId id = [] {
        VkPhysicalDeviceDriverProperties driver{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &driver};
        if (nvn::VkContext* c = nvn::vk(); c && vkGetPhysicalDeviceProperties2) vkGetPhysicalDeviceProperties2(c->gpu, &p2);
        return driver.driverID;
    }();
    return id;
}

bool mesa_driver() {
    switch (driver_id()) {
        case VK_DRIVER_ID_MESA_TURNIP:
        case VK_DRIVER_ID_MESA_PANVK:
        case VK_DRIVER_ID_MESA_RADV:
        case VK_DRIVER_ID_MESA_LLVMPIPE:
        case VK_DRIVER_ID_INTEL_OPEN_SOURCE_MESA:
            return true;
        default:
            return false;
    }
}

// Turnip compiles a BRX's flow fine without spirv-opt, which took 0.4 s for each of an attack's particle shaders (the
// game stood still 1.4 s). <data>/spirv_opt_brx: through spirv-opt there too
bool optimize_switches() {
    if (driver_id() == VK_DRIVER_ID_MESA_TURNIP) return NVN_FLAG("spirv_opt_brx");
    return !NVN_FLAG("no_spirv_opt_brx");
}

uint32_t spirv_opt_stages() {
    static const uint32_t stages = [] {
        uint32_t s = mesa_driver() && !NVN_FLAG("spirv_opt_compute") ? 0 : 1u << static_cast<uint32_t>(nvnshader::Stage::Compute);
        if (NVN_FLAG("no_spirv_opt")) s = 0;
        else if (NVN_FLAG("spirv_opt_all")) s = 0x3F;
        NVN_LOG("spirv-opt: %s\n", NVN_FLAG("no_spirv_opt") ? "apagado (no_spirv_opt)" : s == 0x3F ? "todas las etapas (spirv_opt_all)"
                                    : s ? "compute" : "shaders with a BRX only (Mesa driver)");
        return s;
    }();
    return stages;
}

// Lo que hizo spirv-opt con una traducción recién hecha (las de la caché no lo dicen): cuenta, y una línea por huella.
void note_spirv_opt(uint64_t print, const nvnshader::Translated& t) {
    if (!t.spirv_opt || t_warm) return;  // (the warm-up has its own lines)
    (t.spirv_opt > 0 ? g_opt_done : g_opt_failed)++;
    g_opt_us += t.spirv_opt_us;
    static std::mutex m;
    static std::unordered_set<uint64_t> seen;
    {
        std::lock_guard lock(m);
        if (!seen.insert(print).second) return;
    }
    if (t.spirv_opt > 0)
        NVN_LOG("shader %016llx (%s): spirv-opt, %u → %zu palabras en %.1f ms\n", static_cast<unsigned long long>(print),
                nvnshader::stage_name(t.stage), t.spirv_opt_from, t.spirv.size(), t.spirv_opt_us / 1000.0);
    else
        NVN_LOG("shader %016llx (%s): spirv-opt no pudo (%s, %.1f ms); queda el SPIR-V de Eden\n",
                static_cast<unsigned long long>(print), nvnshader::stage_name(t.stage), t.spirv_opt_error.c_str(),
                t.spirv_opt_us / 1000.0);
}

// Compute cuyas barreras "en flujo condicional" están en bucles uniformes (el mismo número de vueltas en todo el grupo,
// sin returns antes: Eden las marca solo por estar dentro del bucle): dejarlas es lo correcto, y sin ellas la memoria
// compartida queda en carrera entre los waves de 64 del Adreno. Se dejan siempre, sin <datos>/keep_barrier (que sigue
// valiendo para otras huellas). La traducción sin ellas se guarda en ProgramStage::stripped_module: cada una tiene su
// interruptor en vivo para volver a ella, y <datos>/no_uniform_barrier las vuelve todas.
// - 4be66a3c6a29b5be: la exposición automática (grupo de 1024, dispatch 1 1 1 tras el histograma 7 4 1 del 60x33).
//   Suma prefija Hillis-Steele de los 1024 bins en memoria compartida (paso 1, 2, 4… 512: leer el vecino, barrera,
//   escribir, barrera; la salida del bucle solo depende del paso), primer bin B con acumulado > total·c3[6], medida =
//   c3[2]·c3[3]^((B − 0,5)/1024) media con las 8 anteriores (s2: exposición + 8 medidas) y exposición = 1/media. Sin las
//   dos barreras del bucle los 16 waves suman a destiempo: en Kamura de día B salía ~704 (medida 0,827, exposición 1,21)
//   cuando el 91 % del 60x33 está bajo c3[2] = 0,15 (B = 0, exposición 6,67). El tonemap usa s0·ubo1[0] (EV de la escena
//   en el ubo1 del vertex shader: 0,574 en Kamura), así que salía 0,69 en vez de 3,83: unas 5,5 veces más oscuro. El
//   título no lo nota (rango [1, 1]: exposición 1) y la selección de personaje tampoco (no mide: usa la última
//   exposición, con EV 4).
// - acb571ff14d6945f: reducciones en árbol de 8 pasos (grupo de 256, min/max de floats en memoria compartida, una
//   barrera por vuelta, dos bucles con contador de 7 a 0). Mismo defecto; qué calcula aún sin confirmar.
struct UniformBarrierShader {
    uint64_t print;
    const char* name;  // para el log
};
constexpr UniformBarrierShader kUniformBarrierShaders[] = {
    {0x4be66a3c6a29b5beull, "exposición automática (no_exposure_barrier)"},
    {0xacb571ff14d6945full, "reducción de 256 (no_reduction_barrier)"},
};

int uniform_barrier_entry(uint64_t print) {
    for (size_t k = 0; k < std::size(kUniformBarrierShaders); k++)
        if (kUniformBarrierShaders[k].print == print) return static_cast<int>(k);
    return -1;
}

// Clave de la caché: todo lo que decide la traducción. El código hasta sus constantes (lo que hay tras ellas no es del
// programa), las constantes que se le dan (c1), las opciones (las del dispositivo y los interruptores incluidos) y las
// listas y variables de depuración que la cambian. Sin sección de control no se sabe dónde acaba el código: sin clave.
// Texture handles each shader reads from places the game binds to integer formats (nvnshader::Options::integer_handles),
// as the executor sees them (note_integer_texture). Kept in <data>/integer_textures.txt, one "print cbuf offset" in hex
// per line, so the next start translates those shaders with them.
std::mutex g_integer_mutex;
std::unordered_map<uint64_t, std::vector<uint32_t>> g_integer_handles;
bool g_integer_loaded = false;

std::string integer_file() { return nnsdk::ini::data_dir() + "/integer_textures.txt"; }

void load_integer_handles() {  // (with g_integer_mutex held)
    if (g_integer_loaded) return;
    g_integer_loaded = true;
    FILE* f = fopen(integer_file().c_str(), "r");
    if (!f) return;
    unsigned long long print;
    unsigned index, offset;
    size_t n = 0;
    while (fscanf(f, "%llx %x %x", &print, &index, &offset) == 3) {
        std::vector<uint32_t>& list = g_integer_handles[print];
        const uint32_t at = index << 16 | (offset & 0xffff);
        if (std::find(list.begin(), list.end(), at) == list.end()) list.push_back(at), n++;
    }
    fclose(f);
    NVN_LOG("integer textures: %zu handles in %zu shaders\n", n, g_integer_handles.size());
}

std::vector<uint32_t> integer_handles(uint64_t print) {
    std::lock_guard lock(g_integer_mutex);
    load_integer_handles();
    auto it = g_integer_handles.find(print);
    return it == g_integer_handles.end() ? std::vector<uint32_t>{} : it->second;
}

bool translation_key(const nvn::ProgramStage& stage, size_t bound, const nvnshader::Options& o, bool keep_barriers,
                     nvn::spirv_cache::Key& key) {
    const size_t n = code_length(stage);
    if (!n || n > bound) return false;
    nvn::spirv_cache::Hasher h;
    h.u32(kKeyVersion);
    h.u64(n);
    h.bytes(reinterpret_cast<const void*>(stage.code), n);
    h.u32(o.spirv_version);
    h.u32(o.texture_bound_buffer);
    h.u32(o.convert_depth_mode);
    h.u32(o.compute_code_offset);
    h.u32(o.compute_hint);
    for (uint32_t w : o.workgroup) h.u32(w);
    h.u32(o.shared_memory);
    h.u32(o.local_memory);
    h.u32(o.bindless_arrays);
    h.u32(o.nonuniform_indexing);
    h.u64(o.previous_stores);
    h.u32(static_cast<uint32_t>(o.input_topology));
    if (o.input_types) h.u32(0x54495053), h.u64(o.input_types);  // (solo con atributos enteros: las claves de siempre no cambian)
    h.u32(o.subgroup_size);
    h.u32(o.subgroup_stages);
    h.u32(o.subgroup_operations);
    h.u32(o.broken_subgroup_shuffle);
    h.u32(o.broken_unreachable);
    if (o.precise_trig || o.finite_colors) h.u32(0x7716u | (o.precise_trig ? 1u : 0u) << 16 | (o.finite_colors ? 1u : 0u) << 17);
    if (o.broken_pack_half) h.u32(0x48414C34);  // (only where it's on; 4: integer packing, F2F.F16.F32 and the point size)
    if (o.early_depth_test) h.u32(0x4541525A);  // (only the shaders that ask for it: the rest keep their keys)
    if (o.demote_reorder) h.u32(0x44454D4F);  // (only where it's on: other GPUs keep their keys)
    if (o.warp_barriers) h.u32(0x57415250);  // (only where it's on: other GPUs keep their keys)
    if (o.integer_handles_count) {  // (only shaders with some: the rest keep their keys)
        h.u32(0x494E5448);
        for (uint32_t k = 0; k < o.integer_handles_count; k++) h.u32(o.integer_handles[k]);
    }
    if (!o.multi_viewport) h.u32(0x4D56);  // (solo sin multiViewport: las claves de siempre no cambian)
    h.u32(o.shared_to_local);
    h.u32(o.optimize_stages);
    h.u32(o.constants ? o.constants_size : ~0u);
    if (o.constants) h.bytes(o.constants, o.constants_size);
    h.u32(keep_barriers);
    const char* no_discard = getenv("NIER_SIN_DESCARTE");
    h.u32(no_discard && *no_discard);
    key = h.key();
    return true;
}

// bound: hasta dónde se puede leer el código; 0, el final de su memory pool (la precarga traduce una copia suya).
// El driver propio de Qualcomm en una Adreno de la serie 7 u 8 ("Adreno (TM) 730"; Turnip dice "Turnip Adreno (TM) …")
bool qualcomm_7xx_stock() {
    static const bool yes = [] {
        nvn::VkContext* c = nvn::vk();
        if (!c || c->props.vendorID != 0x5143) return false;
        const char* name = c->props.deviceName;
        // By the driver's id when it tells us: some Turnip builds for the A8xx keep Qualcomm's name ("Adreno (TM) 830v1"),
        // and took the stock driver's workaround, which cost every shader its fixed sampler (no shadows on the A8xx).
        VkPhysicalDeviceDriverProperties driver{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &driver};
        if (vkGetPhysicalDeviceProperties2) vkGetPhysicalDeviceProperties2(c->gpu, &p2);
        const bool stock = driver.driverID ? driver.driverID == VK_DRIVER_ID_QUALCOMM_PROPRIETARY
                                           : strncmp(name, "Adreno", 6) == 0;
        const char* digits = strpbrk(name, "0123456789");
        const bool newer = digits && (digits[0] == '7' || digits[0] == '8');
        if (stock && newer)
            NVN_LOG("bindless arrays: %s on Qualcomm's driver, off by default (<datos>/bindless_arrays turns them on)\n",
                    name);
        return stock && newer;
    }();
    return yes;
}

// A compute's spirv-opt translation, to the background thread (defined with it, below)
void queue_optimized(const nvn::ProgramStage& stage, const nvn::spirv_cache::Key& opt_key);

// safe: el nivel de traducción prudente (nvn::safe_variant; 0, la de siempre). input_types: los de los atributos de un
// vertex shader (nvnshader::Options; nvn::vertex_variant)
bool translate_stage(nvn::ProgramStage& out, uint64_t previous_stores = ~0ull, int input_topology = 0, size_t bound = 0,
                     int safe = 0, uint64_t input_types = 0) {
    if (!bound) bound = code_bound(out.code);
    if (!bound) {
        if (!t_prefetch) NVN_LOG("shader en 0x%llx fuera de cualquier memory pool\n", static_cast<unsigned long long>(out.code));
        return false;
    }
    auto start = std::chrono::steady_clock::now();
    nvnshader::Options options;
    options.convert_depth_mode = nvn::g_depth_mode == 0;
    if (out.control) {  // compute: inicio del código (+0x708), workgroup (+0x748) y memoria compartida (+0x754)
        const auto* control = static_cast<const uint8_t*>(out.control);
        memcpy(&options.compute_code_offset, control + 0x708, 4);
        memcpy(options.workgroup, control + 0x748, 12);
        memcpy(&options.shared_memory, control + 0x754, 4);
        // Más memoria compartida de la que admite la GPU (la Switch da 48 KB; las Mali, 32): recortada al máximo, como
        // Eden en las Mali y las Adreno. Sin recortar, la pipeline no es válida.
        if (nvn::VkContext* c = nvn::vk(); c && options.shared_memory > c->props.limits.maxComputeSharedMemorySize) {
            NVN_LOG("compute: %u KB of shared memory, the GPU allows %u KB: clamped\n", options.shared_memory / 1024,
                    c->props.limits.maxComputeSharedMemorySize / 1024);
            options.shared_memory = c->props.limits.maxComputeSharedMemorySize;
        }
        for (uint32_t& w : options.workgroup) w = std::max(w, 1u);
        uint32_t stage = 0;
        memcpy(&stage, control + 0x714, 4);
        options.compute_hint = stage == 5;
        // The depth test before the shader: in MH Rise only the four of the GPU occlusion test (they mark the box as
        // visible in a buffer) and one more of 13,356 pixel shaders have it. Without it the test comes after a shader
        // with storage writes, so every box on the screen was marked, hidden or not. <data>/no_early_depth: as before.
        uint32_t early = 0;
        memcpy(&early, control + 0x718, 4);
        options.early_depth_test = stage == 1 && (early & 0xFF) == 1 && !NVN_FLAG("no_early_depth");
    }
    // c1 (constantes tras el código): Eden lee de ahí las tablas de salto de los BRX (switch del shader). En los shaders
    // gráficos sí: sin ellas los casos no se traducen y el valor del switch queda con basura (la piel mojada de 2B y 9S,
    // con el azul a 13000-64512 y un halo de bloom enorme). En compute no: el único con switch que hemos visto (huella
    // 3e672e96e2eb85c5, un evaluador de curvas de 12 casos) con sus casos colgaba la GPU (en la demo del título, al
    // cargar las Ruinas, en combate) y sus resultados salían magenta (menú, salpicaduras, objetos resaltados). Sin
    // tablas cae siempre en el mismo camino, como hasta ahora. <datos>/with_c1 añade huellas (o "*": todos).
    uint32_t magic = 0;
    memcpy(&magic, reinterpret_cast<const void*>(out.code), 4);
    // Los compute de MH Rise no llevan la cabecera y sí usan sus tablas de c1: el skinning de los personajes es un compute
    // con switch y sin tablas los cuerpos desaparecen (solo quedaba el pelo). La excepción de NieR no aplica a ellos.
    const bool compute = magic == nvnshader::kNvnComputeCodeMagic;
    const uint64_t print = code_print(out, bound);
    out.print = print;
    if (options.early_depth_test && !t_prefetch && !t_warm)
        NVN_LOG("pixel %016llx: depth test before the shader, as it asks (no_early_depth: ignored)\n", static_cast<unsigned long long>(print));
    const std::vector<uint32_t> integers = integer_handles(print);
    options.integer_handles = integers.data();
    options.integer_handles_count = static_cast<uint32_t>(integers.size());
    {
        std::lock_guard lock(g_prints_mutex);
        g_prints.insert(print);
    }
    // Into the shader pack the first time (the game's own memory only: not the warm-up's copies, nor the background
    // threads', whose shader the executor already looked up here first)
    if (!t_prefetch && !t_warm) record_shader(out, bound, print);
    if (out.constants && (!compute || c1_allowed(print))) {
        options.constants = reinterpret_cast<const uint8_t*>(out.constants);
        options.constants_size = out.constants_size;
    }
    options.previous_stores = previous_stores;
    options.input_topology = input_topology;
    options.input_types = input_types;
    if (nvn::VkContext* c = nvn::vk()) {
        options.subgroup_size = c->subgroup.subgroupSize;
        // Subgroups smaller than the Switch's warp of 32 (Mali: 16): barriers for the compute shaders of one warp that
        // count on lockstep (Options::warp_barriers). Mining and attacks hung a Dimensity 8300's GPU on a5411674ebfff7ec
        // (32 invocations, counts read back from shared memory with no barrier: the loops ran on garbage).
        // <datos>/no_warp_barriers at translation (at start-up): without them, as before.
        options.warp_barriers = c->subgroup.subgroupSize < 32 && !NVN_FLAG("no_warp_barriers");
        options.subgroup_stages = c->subgroup.supportedStages;
        options.subgroup_operations = c->subgroup.supportedOperations;
        // Subgrupos más pequeños que el warp de 32 de Maxwell (las Mali Valhall: 16): Eden solo sabe de iguales o mayores,
        // y un voto o un ballot del juego vería medio warp (un bucle que espera a que todo el warp acabe puede no salir).
        // Ahí, sin operaciones de subgrupo: Eden emula los votos como si cada invocación fuera su propio warp.
        // <datos>/short_subgroups al traducir: las del dispositivo, como antes. PanVK (Mesa) las da bien con 16: con ellas
        // la escena sale entera y sin ellas faltaba el suelo (la emulación de Eden pierde las derivadas de los quads);
        // ahí van por defecto, y <datos>/no_short_subgroups las quita. Los cortes de 700 ms eran del driver de ARM.
        static const bool panvk = [c] {
            VkPhysicalDeviceDriverProperties driver{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
            VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
            p2.pNext = &driver;
            if (vkGetPhysicalDeviceProperties2) vkGetPhysicalDeviceProperties2(c->gpu, &p2);
            return driver.driverID == VK_DRIVER_ID_MESA_PANVK;
        }();
        // El driver de ARM sin draw-indirect-count (Dimensity 720): sin ellas el culling de la GPU da cuentas malas y,
        // con exact draw counts, faltaba el suelo; con ellas salía bien. That culling is off on Mali now (game_tweaks.cpp),
        // and with them that driver lit scenes by their glowing parts only (the forward pass's light lists came out
        // empty): so there they come with the culling only, when gpu_occlusion turns it back on.
        const bool old_arm = !c->draw_indexed_indirect_count && c->props.vendorID == 0x13B5 && NVN_FLAG("gpu_occlusion");
        const bool short_ok = NVN_FLAG("short_subgroups") || ((panvk || old_arm) && !NVN_FLAG("no_short_subgroups"));
        if (options.subgroup_size < 32 && !short_ok) {
            static bool logged = false;
            if (!logged) {
                logged = true;
                NVN_LOG("subgroups of %u (under the warp of 32): no subgroup operations in shaders%s\n",
                        options.subgroup_size, NVN_FLAG("no_quad_derivatives") ? "" : " but quad swaps");
            }
            // Quad operations are the exception: a quad is 4 invocations on any GPU, so the game's hand-made
            // derivatives (SHFL.BFLY by 1 and 2 in about 80 scenery pixel shaders) still work. Without them Eden's
            // fallback returns each pixel's own value and every slope comes out zero (the same loss that left PanVK
            // without ground). <data>/no_quad_derivatives: nothing, as before.
            constexpr uint32_t kBasic = 0x1, kQuad = 0x80;
            options.subgroup_operations &= NVN_FLAG("no_quad_derivatives") ? 0u : (kBasic | kQuad);
        }
        // Como Eden con el driver propietario de Qualcomm (vendorID 0x5143): shuffle con índice dinámico emulado.
        // <datos>/no_shuffle_qualcomm al traducir (al arrancar): el OpGroupNonUniformShuffle de siempre.
        options.broken_subgroup_shuffle = c->props.vendorID == 0x5143 && !NVN_FLAG("no_shuffle_qualcomm");
        // <datos>/no_return_qualcomm al traducir (al arrancar): el OpUnreachable de siempre.
        // En las Mali (vendorID 0x13B5: el driver de ARM y PanVK) también: nunca se ejecuta, y sus compiladores son los
        // que menos hemos podido probar con el skinning de la cara (el caso que se cuelga en el 512.8xx).
        // <datos>/no_return_mali: el OpUnreachable de siempre en ellas.
        options.broken_unreachable = (c->props.vendorID == 0x5143 && !NVN_FLAG("no_return_qualcomm")) ||
                                     (c->props.vendorID == 0x13B5 && !NVN_FLAG("no_return_mali"));
        // Mali (ARM's driver; not PanVK): sin/cos of big angles taken to [-pi, pi] first, and pixel colours kept finite
        // (nvnshader::Options::precise_trig / finite_colors, from the GOD EATER 3 port: its floors and lights glowing
        // after some minutes or a few missions on MediaTek). <data>/no_mali_trig, <data>/no_mali_finite at translation:
        // as before; <data>/precise_trig, <data>/finite_colors on any GPU. In the cache key: a new set of translations.
        const bool arm = c->props.vendorID == 0x13B5 && !panvk;
        options.precise_trig = (arm || NVN_FLAG("precise_trig")) && !NVN_FLAG("no_mali_trig");
        options.finite_colors = (arm || NVN_FLAG("finite_colors")) && !NVN_FLAG("no_mali_finite");
        static bool trig_logged = false;
        if (!trig_logged && (options.precise_trig || options.finite_colors)) {
            trig_logged = true;
            NVN_LOG("Mali: sin/cos with their angles brought into range%s, pixel colours kept finite%s\n",
                    options.precise_trig ? "" : " (off)", options.finite_colors ? "" : " (off)");
        }
        // ARM's older drivers (no draw-indirect-count, as for short subgroups): packHalf2x16 in vertex stages from integer
        // operations, and plain f32-to-f16 conversions through them. A Mali-G68's and a G57's (Vulkan 1.1.177) aborted
        // the game compiling either; the G615's newer driver compiles it fine
        // and keeps its single instruction. <data>/pack_half_fix forces it on any Mali, <data>/no_pack_half_fix turns it off.
        options.broken_pack_half = c->props.vendorID == 0x13B5 && !NVN_FLAG("no_pack_half_fix") &&
                                   (NVN_FLAG("pack_half_fix") || !c->draw_indexed_indirect_count);
        static bool pack_half_logged = false;
        if (c->props.vendorID == 0x13B5 && !pack_half_logged && (pack_half_logged = true))
            NVN_LOG("Mali f16 fix (packHalf2x16 and f32-to-f16 in vertex stages as integer operations): %s\n",
                    options.broken_pack_half ? "on" : "off");
        // Samsung's Xclipse (vendor 0x144D, AMD RDNA inside) and AMD (0x1002): discards moved to the end, as Eden does
        // for them. <data>/no_demote_reorder at translation: as before; <data>/demote_reorder forces it on any GPU.
        options.demote_reorder = NVN_FLAG("demote_reorder") ||
                                 ((c->props.vendorID == 0x144D || c->props.vendorID == 0x1002) && !NVN_FLAG("no_demote_reorder"));
        // <datos>/no_nonuniform al traducir: sin la decoración NonUniform (si el driver se lleva mal con ella).
        options.nonuniform_indexing = c->nonuniform_sampled && !NVN_FLAG("no_nonuniform");
        options.multi_viewport = c->multi_viewport;
    }
    // Bindless de los uniform buffers del juego (arrays hasta el final del cbuf, máscara y sampler fijo del handle; ver
    // nvnshader::Options). <datos>/no_bindless_arrays al traducir (al arrancar): como antes; los arrays que ya hacía Eden
    // siguen en el set 1. <datos>/no_bindless apaga la resolución en vivo.
    // Auto: sin ellos con el driver propio de Qualcomm en las Adreno 7xx y posteriores (Turnip se presenta como "Turnip
    // Adreno"): el 512.863 de una Adreno 730 rechazaba (VK_ERROR_UNKNOWN) casi todos los pixel shaders que indexan esos
    // arrays, el 94 % de los que fallaban frente al 55 % de todos, con NonUniform o sin él. En la Adreno 650 (512.746),
    // donde se hicieron, van bien. <datos>/bindless_arrays: con ellos siempre (el menú de opciones: Gráficos).
    options.bindless_arrays = !NVN_FLAG("no_bindless_arrays") && (NVN_FLAG("bindless_arrays") || !qualcomm_7xx_stock());
    // Memoria compartida privada de cada invocación (spill del compilador de NVN) a memoria local: el skinning de la cara
    // (793657b4f1e65631) salía NaN en el Adreno con esos stores a Workgroup en los casos de su switch.
    // <datos>/no_private_shared al traducir (al arrancar): se queda en Workgroup, como antes.
    options.shared_to_local = !NVN_FLAG("no_private_shared");
    // spirv-opt (spirv_opt_stages). <datos>/no_spirv_opt_prints: sin él para esas huellas (una por línea), para aislar
    // un shader que salga mal.
    options.optimize_stages = spirv_opt_stages();
    if (options.optimize_stages && listed_in("no_spirv_opt_prints", print)) options.optimize_stages = 0;
    // Traducción prudente (safe_variant): lo que más se ha visto que rompe los compiladores de los drivers, quitado por
    // pasos. Todo entra en la clave de la caché (cada nivel es su propia entrada).
    if (safe >= 1) options.nonuniform_indexing = false;
    if (safe >= 2) options.optimize_stages = 0x3F;
    if (safe >= 3) options.subgroup_operations = 0;
    // Barreras de grupo dentro de un if o un bucle: Eden las quita (una barrera que no todos alcanzan cuelga la GPU),
    // pero sin ellas la memoria compartida queda en carrera. Se dejan en las de kUniformBarrierShaders (bucles uniformes)
    // y en las de <datos>/keep_barrier (huellas o "*"). De las primeras también se guarda la traducción sin ellas
    // (stripped), para sus interruptores en vivo (use_stripped_module); en la caché, con su propia clave (keep = false).
    const int barrier_entry = uniform_barrier_entry(print);
    const bool keep = barrier_entry >= 0 || listed_in("keep_barrier", print);
    out.uniform_barrier_entry = static_cast<int8_t>(barrier_entry);
    open_spirv_cache();
    // A new compute where every compute goes through spirv-opt (Qualcomm's driver: spirv_opt_stages) and its optimized
    // translation isn't in the cache yet: the plain one now and spirv-opt on the background thread (queue_optimized,
    // swapped in by take_optimized), as for the ones with a BRX on Mesa. In NvnSubmit it froze the game for 3.9 s in a
    // hunt: two skinning computes of 105000 and 116000 words, 1.1 and 1.3 s each in spirv-opt, then their pipelines.
    // Until the swap the driver gets the flag-based flow it may compile wrong (the face skinning, see spirv_opt_stages),
    // a moment the first time only. <data>/sync_spirv_opt (live): in NvnSubmit, as before.
    constexpr uint32_t kComputeBit = 1u << static_cast<uint32_t>(nvnshader::Stage::Compute);
    const bool live_compute = !t_prefetch && !t_cache_only &&
                              (compute || (magic != nvnshader::kNvnCodeMagic && options.compute_hint));
    nvn::spirv_cache::Key optimized_key;
    bool optimize_later = false;
    if (live_compute && safe == 0 && (options.optimize_stages & kComputeBit) && barrier_entry < 0 && !NVN_FLAG("sync_spirv_opt") &&
        !NVN_FLAG("no_spirv_cache") && translation_key(out, bound, options, keep, optimized_key)) {
        nvnshader::Translated found;
        if (!nvn::spirv_cache::global().find(optimized_key, found)) {
            options.optimize_stages &= ~kComputeBit;
            optimize_later = true;
        }
    }
    nvn::spirv_cache::Key key, stripped_key;
    const bool cacheable = !NVN_FLAG("no_spirv_cache") && translation_key(out, bound, options, keep, key);
    // La clave de la traducción sin barreras: la que se guarda de las de la lista y la que queda si con ellas no se puede.
    const bool stripped_cacheable = cacheable && keep && translation_key(out, bound, options, false, stripped_key);
    const bool cached = cacheable && nvn::spirv_cache::global().find(key, out.shader);
    if (!cached && !t_warm && shader_banned(print)) {
        static std::atomic<int> said{0};
        if (said++ < 16)
            NVN_LOG("shader %016llx: banned by the warm-up (it hangs or ends the process when translated), its draws are "
                    "skipped; its code is in <data>/shader_bad\n", static_cast<unsigned long long>(print));
        return false;
    }
    if (!cached && t_cache_only) {
        t_cache_missed = cacheable;
        return false;
    }
    if (cached) out.cache_key = key;  // el precalentado de pipelines la apunta
    nvnshader::Translated stripped;
    bool have_stripped = false, barriers_kept = cached;
    bool ok = cached;
    if (!cached) {
        ok = nvnshader::translate(reinterpret_cast<const uint8_t*>(out.code), bound, options, out.shader);
        // Con qué clave queda out.shader en la caché: la de keep, salvo que con las barreras no se haya podido traducir
        // (entonces es la de sin ellas, y la de keep se vuelve a intentar en la partida siguiente).
        const nvn::spirv_cache::Key* final_key = cacheable ? &key : nullptr;
        if (ok && out.shader.shared_to_local)
            NVN_LOG("shader %016llx (%s): memoria compartida privada de cada invocación a memoria local (%d accesos)\n",
                    static_cast<unsigned long long>(print), nvnshader::stage_name(out.shader.stage), out.shader.shared_to_local);
        if (ok && out.shader.warp_barriers)
            NVN_LOG("shader %016llx (%s): one Switch warp on smaller subgroups, %d barriers added in its main flow\n",
                    static_cast<unsigned long long>(print), nvnshader::stage_name(out.shader.stage), out.shader.warp_barriers);
        if (ok && out.shader.conditional_barriers) {
            NVN_LOG("shader %016llx (%s): %d barreras en flujo condicional, %s%s%s\n", static_cast<unsigned long long>(print),
                    nvnshader::stage_name(out.shader.stage), out.shader.conditional_barriers, keep ? "se dejan" : "quitadas",
                    barrier_entry >= 0 ? ", bucle uniforme conocido: " : "",
                    barrier_entry >= 0 ? kUniformBarrierShaders[barrier_entry].name : "");
            char name[40];
            snprintf(name, sizeof name, "barrera_%016llx", static_cast<unsigned long long>(print));
            dump_code(out.code, name);
            if (out.control) dump_code(reinterpret_cast<uint64_t>(out.control), std::string(name) + "_ctrl");
            if (keep) {
                options.keep_conditional_barriers = true;
                nvnshader::Translated kept;
                // Las barreras no cambian los recursos (el mismo layout vale para las dos). Si con ellas no se puede
                // traducir, se queda la de siempre (antes el fallo dejaba el shader sin traducir).
                if (nvnshader::translate(reinterpret_cast<const uint8_t*>(out.code), bound, options, kept) &&
                    kept.resources.size() == out.shader.resources.size()) {
                    if (barrier_entry >= 0) {
                        stripped = std::move(out.shader);
                        have_stripped = true;
                        if (stripped_cacheable) cache_insert(stripped_key, stripped);
                    }
                    out.shader = std::move(kept);
                    barriers_kept = true;
                } else {
                    NVN_LOG("shader %016llx: con las barreras no se pudo traducir (%s); se quedan quitadas\n",
                            static_cast<unsigned long long>(print), kept.error.c_str());
                    final_key = stripped_cacheable ? &stripped_key : nullptr;
                }
            }
        } else if (ok) {
            barriers_kept = true;  // no tenía: con o sin keep es la misma
        }
        if (ok && final_key) {
            cache_insert(*final_key, out.shader);
            out.cache_key = *final_key;
            // On the Mali drivers whose compiler aborts the game on some vertex stages, a new one is on disk before
            // its pipeline is built (the writer thread would lose it to the abort): spirv.bin then has the culprit.
            if (options.broken_pack_half && out.shader.stage != nvnshader::Stage::Fragment &&
                out.shader.stage != nvnshader::Stage::Compute)
                nvn::spirv_cache::global().wait_idle();
        }
        if (ok) note_spirv_opt(print, out.shader);
    }
    // Un BRX (switch) en un shader gráfico, también por spirv-opt: el flujo con banderas que deja Eden al deshacerlo es el
    // que el driver de Qualcomm compilaba mal en el skinning de la cara (ver spirv_opt_stages), y en la Mali-G615 de un
    // Dimensity 8300 el pase que el driver abortaba cada frame (pantalla negra) era el de un pixel shader con BRX
    // (9ba7ca38dd1316de). Se sabe después de traducir (has_brx va en la caché): con su propia clave. <datos>/no_spirv_opt_brx
    // al arrancar: como antes.
    const uint32_t stage_bit = 1u << static_cast<uint32_t>(out.shader.stage);
    // (Compute shaders too, on Mesa drivers, where they don't all go through spirv-opt.)
    if (ok && out.shader.has_brx && !(options.optimize_stages & stage_bit) && optimize_switches()) {
        nvnshader::Options opt = options;
        opt.optimize_stages |= stage_bit;
        nvn::spirv_cache::Key opt_key;
        const bool opt_cacheable = cacheable && translation_key(out, bound, opt, barriers_kept && keep, opt_key);
        nvnshader::Translated optimized;
        bool got = opt_cacheable && nvn::spirv_cache::global().find(opt_key, optimized);
        // A new compute: spirv-opt on its own thread, and the plain translation meanwhile. On the executor it stopped the
        // game for seconds (a 200000-word one, 3.1 s on an A725 with Turnip; 6.7 s in one submit with the rest), and an
        // online hunt took that for a lost connection and closed the session. The first dispatches use the flag-based
        // flow the driver may get wrong (see spirv_opt_stages), for a moment. <data>/sync_spirv_opt (live): as before.
        const bool defer = !got && out.shader.stage == nvnshader::Stage::Compute && !t_prefetch && opt_cacheable &&
                           (out.cache_key.a | out.cache_key.b) != 0 && barrier_entry < 0 && !NVN_FLAG("sync_spirv_opt");
        if (defer) {
            queue_optimized(out, opt_key);
            out.optimize_pending = true;
        } else if (!got) {
            got = nvnshader::translate(reinterpret_cast<const uint8_t*>(out.code), bound, opt, optimized);
            if (got) {
                note_spirv_opt(print, optimized);
                if (opt_cacheable) cache_insert(opt_key, optimized);
            }
        }
        if (got && optimized.resources.size() == out.shader.resources.size()) {
            out.shader = std::move(optimized);
            out.cache_key = opt_cacheable ? opt_key : nvn::spirv_cache::Key{};
            static std::atomic<int> logged{0};
            if (logged++ < 16)
                NVN_LOG("shader %016llx (%s) with BRX: run through spirv-opt\n", static_cast<unsigned long long>(print),
                        nvnshader::stage_name(out.shader.stage));
        }
    }
    // (A compute with a BRX was queued just above, by the same key)
    if (optimize_later && ok && !out.optimize_pending && out.shader.stage == nvnshader::Stage::Compute &&
        (out.cache_key.a | out.cache_key.b) != 0) {
        queue_optimized(out, optimized_key);
        out.optimize_pending = true;
    }
    if (out.optimize_pending) {
        static std::atomic<int> logged{0};
        if (logged++ < 16)
            NVN_LOG("shader %016llx (compute): plain translation for now, spirv-opt in the background\n",
                    static_cast<unsigned long long>(print));
    }
    // Reemplazo: <datos>/spirv_reemplazo/<huella>.spv, el mismo SPIR-V (mismos recursos y bindings) pasado por spirv-opt
    // fuera. El driver de Qualcomm compila mal el flujo con banderas que deja Eden al deshacer un BRX en el skinning de la
    // cara del cazador (793657b4): toma el caso que pone los pesos a cero (1/0 → NaN y la cabeza no se dibuja); con el
    // switch reconstruido por spirv-opt -O sale bien (el intérprete da lo mismo bit a bit que el original). Es el mismo
    // shader para cualquier cara. Ahora lo hace spirv_opt_stages en la Flip con todos los compute (sale el mismo módulo);
    // si hay fichero, gana el fichero. <datos>/no_spirv_replace al arrancar: el traducido de siempre.
    if (ok && !NVN_FLAG("no_spirv_replace")) {
        const char* data = getenv("NIER_DATA");
        char file[96];
        snprintf(file, sizeof file, "/spirv_reemplazo/%016llx.spv", static_cast<unsigned long long>(print));
        if (FILE* f = fopen((std::string(data ? data : ".") + file).c_str(), "rb")) {
            std::vector<uint32_t> words;
            uint32_t w;
            while (fread(&w, 4, 1, f) == 1) words.push_back(w);
            fclose(f);
            if (words.size() > 5 && words[0] == 0x07230203u) {
                out.shader.spirv = std::move(words);
                NVN_LOG("shader %016llx (%s): SPIR-V reemplazado por <datos>%s (%zu palabras)\n", static_cast<unsigned long long>(print),
                        nvnshader::stage_name(out.shader.stage), file, out.shader.spirv.size());
            }
        }
    }
    if (cached && barrier_entry >= 0) {  // de la caché: la sin barreras, de la suya o traducida ahora (una vez por partida)
        have_stripped = stripped_cacheable && nvn::spirv_cache::global().find(stripped_key, stripped);
        if (!have_stripped) {
            nvnshader::Options plain = options;
            plain.keep_conditional_barriers = false;
            have_stripped = nvnshader::translate(reinterpret_cast<const uint8_t*>(out.code), bound, plain, stripped) &&
                            stripped.resources.size() == out.shader.resources.size();
            if (have_stripped && stripped_cacheable) cache_insert(stripped_key, stripped);
        }
    }
    if (ok && barrier_entry >= 0)
        NVN_LOG("shader %016llx: %s, %s%s\n", static_cast<unsigned long long>(print), kUniformBarrierShaders[barrier_entry].name,
                barriers_kept ? "con las barreras de sus bucles" : "SIN las barreras de sus bucles (no se pudo con ellas)",
                barriers_kept && !have_stripped ? " (sin la traducción de antes para su interruptor)" : "");
    const int64_t us =
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count();
    if (cached) {
        g_cache_hits++;
        g_cache_us += us;
    } else {
        g_translate_us += us;
        nvn::DropStats& d = nvn::g_drop_stats;
        (t_prefetch ? d.prefetched : d.translated_live).fetch_add(1, std::memory_order_relaxed);
        (t_prefetch ? d.prefetch_ns : d.translated_live_ns).fetch_add(static_cast<uint64_t>(us) * 1000, std::memory_order_relaxed);
    }
    if (!ok && t_prefetch) return false;
    if (!ok) {
        int n = g_failed++;
        NVN_LOG("shader %d no se pudo traducir: %s\n", n, out.shader.error.c_str());
        if (n < 32) {
            dump_code(out.code, "fallo" + std::to_string(n));
            if (out.control) dump_code(reinterpret_cast<uint64_t>(out.control), "fallo" + std::to_string(n) + "_ctrl");
        }
        return false;
    }
    if (listed_in("dump_prints", print)) {  // DEPURACIÓN: el código de esas huellas, para shadertool
        char name[40];
        snprintf(name, sizeof name, "huella_%016llx", static_cast<unsigned long long>(print));
        dump_code(out.code, name);
        if (out.control) dump_code(reinterpret_cast<uint64_t>(out.control), std::string(name) + "_ctrl");
        NVN_LOG("shader %016llx (%s) volcado\n", static_cast<unsigned long long>(print), nvnshader::stage_name(out.shader.stage));
    }
    if (out.shader.has_brx) {  // para ampliar la lista de c1_allowed sin adivinar
        NVN_LOG("shader %016llx (%s) con switch: tablas de c1 %s\n", static_cast<unsigned long long>(print),
                nvnshader::stage_name(out.shader.stage), options.constants ? "sí" : "no");
        if (NVN_FLAG("dump_brx")) {  // DEPURACIÓN: su código y su sección de control, para estudiarlo con shadertool
            char name[40];
            snprintf(name, sizeof name, "brx_%016llx", static_cast<unsigned long long>(print));
            dump_code(out.code, name);
            if (out.control) dump_code(reinterpret_cast<uint64_t>(out.control), std::string(name) + "_ctrl");
        }
    }
    // The draw count check goes in after the cache (which keeps the plain translation, shared with the stage without it)
    if (out.count_check && out.shader.stage == nvnshader::Stage::Vertex) {
        if (!nvn::add_count_check(out.shader.spirv)) {
            NVN_LOG("vertex %016llx: the draw count check didn't go in\n", static_cast<unsigned long long>(print));
            return false;
        }
        out.shader.count_check = true;
    }
    nvn::VkContext* c = nvn::vk();
    if (VkResult r = nvn::create_shader_module(c->device, out.shader.spirv, &out.module); r != VK_SUCCESS) {
        NVN_LOG("vkCreateShaderModule: %s\n", nvn::vk_result_name(r));
        return false;
    }
    out.spirv_id = nvn::spirv_identity(out.shader);
    if (have_stripped) {  // la sin las barreras de sus bucles, para el interruptor en vivo
        if (nvn::create_shader_module(c->device, stripped.spirv, &out.stripped_module) != VK_SUCCESS)
            out.stripped_module = VK_NULL_HANDLE;
    }
    int n = ++g_translated;
    if (n % 100 == 0) {
        size_t distinct = 0;
        {
            std::lock_guard lock(g_prints_mutex);
            distinct = g_prints.size();
        }
        NVN_LOG("%d shaders traducidos (%lld ms en total, %zu huellas distintas), %d fallidos; %d de la caché de SPIR-V "
                "(%lld ms); spirv-opt: %d, %d que no pudo (%lld ms)\n",
                n, static_cast<long long>(g_translate_us / 1000), distinct, g_failed.load(), g_cache_hits.load(),
                static_cast<long long>(g_cache_us / 1000), g_opt_done.load(), g_opt_failed.load(),
                static_cast<long long>(g_opt_us / 1000));
    }
    return true;
}

}  // namespace

nvn::Program* nvn::find_program(const void* program) { return g_programs.get(program); }

bool nvn::note_integer_texture(uint64_t print, uint32_t cbuf_index, uint32_t cbuf_offset) {
    const uint32_t at = cbuf_index << 16 | (cbuf_offset & 0xffff);
    std::lock_guard lock(g_integer_mutex);
    load_integer_handles();
    std::vector<uint32_t>& list = g_integer_handles[print];
    if (std::find(list.begin(), list.end(), at) != list.end()) return false;
    list.push_back(at);
    if (FILE* f = fopen(integer_file().c_str(), "a")) {
        fprintf(f, "%016llx %x %x\n", static_cast<unsigned long long>(print), cbuf_index, cbuf_offset);
        fclose(f);
    }
    NVN_LOG("shader %016llx: c%u[0x%x] is an integer texture, translated as one from the next start\n",
            static_cast<unsigned long long>(print), cbuf_index, cbuf_offset);
    return true;
}

namespace {

// Las constantes del propio shader (su c1), tras el código: code + control[0x700] hasta code + control[0x704].
void set_stage_constants(nvn::ProgramStage& stage) {
    if (!stage.control) return;
    const auto* control = static_cast<const uint8_t*>(stage.control);
    uint32_t begin, end;
    memcpy(&begin, control + 0x700, 4);
    memcpy(&end, control + 0x704, 4);
    if (end > begin && end - begin <= 0x10000) {
        stage.constants = stage.code + begin;
        stage.constants_size = end - begin;
    }
}

// --- Precarga ---
// Cada etapa se traducía la primera vez que se enlazaba, en NvnSubmit con el frame parado: 2,5-4 ms por shader y, los
// compute (pasan por spirv-opt), hasta segundos: los dos de ~197000 palabras de un combate del 5-11 (01ad9d0bbb9cbfc2 y
// 22bdcda404f16a3f) costaron 2,5 y 2,7 s, el juego congelado. El juego fija los shaders al cargar lo que va a usar
// (monstruo, efectos), bastante antes de dibujar con ellos: un hilo de prioridad baja los traduce entonces, a la caché de
// SPIR-V (de ahí los saca ensure_translated en una fracción de ms), y de los compute crea también la pipeline (la toma
// warm_take). Si el ejecutor llega antes, traduce él como siempre. Solo los compute: son los caros (spirv-opt) y los
// gráficos (2,5-4 ms) no valen lo que cuestan; el juego fija ~6000 shaders de los que usa ~650, y traducirlos todos llenó
// la caché de SPIR-V (128 MB, en RAM) y, con dos hilos con spirv-opt de compute de 200000 palabras a la vez (cientos de MB
// cada uno), el lowmemorykiller cerró el juego en plena partida (5-11). Un hilo en los núcleos pequeños, lo último que se
// fijó primero, y nada si quedan menos de 1,5 GB libres en el sistema. Se empieza 50 ms después de SetShaders como pronto
// (el juego podría acabar de escribir el código justo después; si aun así cambia, la huella es otra y no estorba).
// APAGADA por defecto (<datos>/shader_preload, en vivo, la enciende): aun solo con los compute, en 25 minutos llenó
// spirv.bin hasta su tope (128 MB) y dobló pipelines.bin (35 → 72 MB, las pipelines que calienta); al guardarlos la SD
// se saturaba (69 % de espera de E/S) y el juego, que lee sus datos de la misma SD, iba a 1 fps en el tablón de misiones
// (5-11). Las pipelines gráficas en segundo plano (executor.cpp) son las que quitan los tirones del combate.
// On by default, on Linux and on Android (<data>/no_shader_preload, live, turns it off): an attack's particle shaders
// cost 0.5 s of freeze the first time on an Adreno 830. Only the large ones (kPreloadMinCode), about 250 of the 750
// compute shaders pinned in a hunt, so the cache doesn't fill as it did when every one of them was made (the note above;
// that was before the cache moved to the app's private storage). <data>/shader_preload: every size, as it was.
bool preload_on() { return NVN_FLAG("shader_preload") || !NVN_FLAG("no_shader_preload"); }
constexpr size_t kPreloadMinCode = 32 << 10;

struct PrefetchJob {
    uint64_t code;
    const void* control;
    std::chrono::steady_clock::time_point at;
    int tries = 0;
};

// Lo que se traduce en la precarga: una copia del código (hasta el final de sus constantes y 4 KB más, sin pasar del
// memory pool) y de la sección de control, para que el juego no la cambie a medias. El 5-11 el primer arranque con la
// precarga cayó en un abort de Sirit a los 5 s: una cabecera de tess-control (MH Rise no tiene) que el juego aún estaba
// escribiendo. Ahora se copia dos veces con 20 ms entre medias y solo se traduce si sale igual, y de los gráficos solo los
// tipos de MH Rise (vertex, geometry y pixel); los compute no llevan cabecera (su tipo va en el control, +0x714 == 5).
struct Snapshot {
    std::vector<uint8_t> code, control;
};
constexpr size_t kControlBytes = 0x760;  // lo que se lee de ella (hasta +0x754)

bool take_snapshot(uint64_t code, const void* control, Snapshot& out) {
    if (!code || !control) return false;
    const size_t bound = code_bound(code);
    uint32_t begin = 0, end = 0;
    memcpy(&begin, static_cast<const uint8_t*>(control) + 0x700, 4);
    memcpy(&end, static_cast<const uint8_t*>(control) + 0x704, 4);
    if (!begin || begin > 0x100000 || end > begin + 0x10000) return false;
    const size_t n = std::min<size_t>(std::max(begin, end) + 0x1000, bound);
    if (n < begin) return false;
    const auto* c = reinterpret_cast<const uint8_t*>(code);
    out.code.assign(c, c + n);
    out.control.assign(static_cast<const uint8_t*>(control), static_cast<const uint8_t*>(control) + kControlBytes);
    return true;
}

bool compute_snapshot(const Snapshot& s) {
    uint32_t magic = 0, stage = 0;
    memcpy(&magic, s.code.data(), 4);
    memcpy(&stage, s.control.data() + 0x714, 4);
    return magic == nvnshader::kNvnComputeCodeMagic || (magic != nvnshader::kNvnCodeMagic && stage == 5);
}

long available_mb() {
    long kb = -1;
    if (FILE* f = fopen("/proc/meminfo", "r")) {
        char line[128];
        while (fgets(line, sizeof line, f))
            if (sscanf(line, "MemAvailable: %ld kB", &kb) == 1) break;
        fclose(f);
    }
    return kb < 0 ? 1 << 20 : kb / 1024;
}

bool known_stage(const Snapshot& s) {
    uint32_t magic = 0, stage = 0;
    memcpy(&magic, s.code.data(), 4);
    memcpy(&stage, s.control.data() + 0x714, 4);
    if (magic == nvnshader::kNvnComputeCodeMagic) return true;
    if (magic != nvnshader::kNvnCodeMagic) return stage == 5;  // compute de MH Rise, sin cabecera
    if (s.code.size() < nvnshader::kNvnHeaderSize + 4) return false;
    uint32_t common0 = 0;
    memcpy(&common0, s.code.data() + nvnshader::kNvnHeaderSize, 4);
    const uint32_t type = common0 >> 10 & 0xF;  // SPH: 1 vertex, 2/3 teselación, 4 geometry, 5 pixel
    return type == 1 || type == 4 || type == 5;
}
std::mutex g_prefetch_mutex;
std::condition_variable g_prefetch_cv;
std::deque<PrefetchJob> g_prefetch_queue;
std::unordered_set<uint64_t> g_prefetch_seen;  // código y sección de control ya encolados (2200 etapas, ~500 códigos)

void prefetch_loop() {
    pthread_setname_np(pthread_self(), "PrecargaShaders");
    setpriority(PRIO_PROCESS, static_cast<id_t>(gettid()), 10);  // por debajo de los hilos del juego
    nvn::pin_background_thread();  // núcleos pequeños (el que lo crea puede ser un hilo crítico)
    t_prefetch = true;
    for (;;) {
        PrefetchJob job;
        {
            std::unique_lock lock(g_prefetch_mutex);
            g_prefetch_cv.wait(lock, [] { return !g_prefetch_queue.empty(); });
            job = g_prefetch_queue.back();
            g_prefetch_queue.pop_back();
        }
        std::this_thread::sleep_until(job.at + std::chrono::milliseconds(50));
        if (!preload_on()) continue;
        Snapshot first, second;
        if (!take_snapshot(job.code, job.control, first) || !known_stage(first) || !compute_snapshot(first)) continue;
        if (first.code.size() < kPreloadMinCode && !NVN_FLAG("shader_preload")) continue;
        if (available_mb() < 1536) {  // el sistema va justo: más tarde
            std::this_thread::sleep_for(std::chrono::seconds(2));
            job.at = std::chrono::steady_clock::now();
            std::lock_guard lock(g_prefetch_mutex);
            g_prefetch_queue.push_front(job);
            continue;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        if (!take_snapshot(job.code, job.control, second) || first.code != second.code || first.control != second.control) {
            if (++job.tries < 4) {  // aún cambia: más tarde (al fondo de la cola, que se atiende por el final)
                job.at = std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
                std::lock_guard lock(g_prefetch_mutex);
                g_prefetch_queue.push_front(job);
            }
            continue;
        }
        nvn::ProgramStage stage;
        stage.code = reinterpret_cast<uint64_t>(second.code.data());
        stage.control = second.control.data();
        set_stage_constants(stage);
        if (translate_stage(stage, ~0ull, 0, second.code.size()) && stage.shader.stage == nvnshader::Stage::Compute)
            nvn::prefetch_compute_pipeline(stage);
        const VkDevice device = nvn::vk()->device;
        if (stage.module) vkDestroyShaderModule(device, stage.module, nullptr);
        if (stage.stripped_module) vkDestroyShaderModule(device, stage.stripped_module, nullptr);
    }
}

void prefetch(uint64_t code, const void* control) {
    if (!code || !preload_on()) return;
    static std::once_flag started;
    std::call_once(started, [] {
        std::thread(prefetch_loop).detach();  // vive lo que el proceso
    });
    const uint64_t id = code ^ (reinterpret_cast<uint64_t>(control) * 0x9E3779B97F4A7C15ull);
    {
        std::lock_guard lock(g_prefetch_mutex);
        if (g_prefetch_seen.size() > 100000) g_prefetch_seen.clear();
        if (!g_prefetch_seen.insert(id).second) return;
        g_prefetch_queue.push_back({code, control, std::chrono::steady_clock::now()});
    }
    g_prefetch_cv.notify_one();
}

// --- Shader pack and warm-up ---
// The compute shaders the game first uses in the middle of a hunt stopped it for seconds there: spirv-opt (1.1-1.3 s for
// each of two skinning computes of 62 KB) and their pipelines, 3.9 s in all; and a graphics shader not translated yet
// shows a few frames late (it's translated in the background) or, without that, stops the frame. Two packs, both in the
// "RSPK" format (version 1, the count, then per shader its print (8 bytes), stage (4: 5 is compute), code size (4), the
// 0x880-byte control section and the code), one entry per variant (pack_variant, below), not per print:
//  - <data>/rise_shaders.pack: every shader the game uses goes in it the first time this runtime sees it (record_shader,
//    from GOD EATER 3's port), so a new build (whose translator starts spirv.bin over) or another phone given it
//    (Settings → Memory and shaders → Export) doesn't stutter on them again. A pack made by tools/rise_shader_pack.py or
//    imported in the settings is merged into it.
//  - <data>/rise_shaders_game.pack: every shader in the game's files (and the DLC's), made by the app on the phone
//    (ShaderPackBuilder: the SDF files in the paks). Read after the first one, never written here.
// A warm-up translates what's in them into the SPIR-V cache in the background, so the first use only reads it: every
// compute shader from 8 KB (the ones that stop a hunt; <data>/warmup_all: all of them, and every graphics shader of the
// game's pack too), the biggest first, then the graphics shaders this player has seen (the first pack). The prints done
// go in <data>/spirv_warm.done (started over with an empty cache), so a new session carries on where the last stopped.
// Settings → Memory and shaders → Shader preparation:
//  - Background (<data>/shader_warmup_background): one thread on the slow cores at the lowest priority, a minute after the start, a pause
//    between shaders, only with 1.5 GB free (2 GB for the biggest).
//  - Fast (<data>/shader_warmup_fast): 5 s after the start (the title screen), 2-4 threads at low priority on any core,
//    no pauses, while there's 1 GB free (it pauses below that). Translations only, no pipelines: no GPU memory, and
//    spirv.bin keeps only its index in RAM (spirv_cache.h).
//  - Complete (default; <data>/shader_warmup_all): Fast, and every shader of both packs as <data>/warmup_all asks: nothing is
//    left to translate in the middle of a hunt, so no draw is left out waiting for its shader.
//  - Off (<data>/no_shader_warmup, live): paused.
// It goes on until every shader of the list is in spirv.bin, which has no size limit (spirv_cache.h); it only stops if
// spirv.bin can't take more (the storage short of room). <data>/no_shader_record stops the recording.
constexpr uint32_t kPackControl = 0x880;
constexpr uint32_t kWarmMin = 8 * 1024;
constexpr char kPackName[] = "/rise_shaders.pack";
constexpr char kGamePackName[] = "/rise_shaders_game.pack";

std::string data_dir() {
    const char* data = getenv("NIER_DATA");
    return data ? data : "/sdcard/NieR";
}

struct PackShader {
    uint64_t print, offset;  // offset: its control section in the pack
    uint32_t stage, size;
    uint32_t file = 0;  // 0 rise_shaders.pack, 1 rise_shaders_game.pack
    // What spirv_warm.done records: this entry of this pack. Not the print: one print is many shaders (below).
    uint64_t entry() const { return offset | static_cast<uint64_t>(file) << 62; }
};

// One shader of the pack, as the translation sees it. The print is the code up to its constants (+0x700 in the control
// section); the translation key (translation_key) also takes the constants, and RE Engine bakes a material's values
// into them: one print, many shaders (the game's files: ~19,000 prints, ~63,000 shaders by control and code). The packs
// kept one per print, so the rest were translated in the middle of a hunt. So a pack keeps one per variant: FNV-1a
// carried on from the print over the constants (code[begin, end)) and then the control section. The same in
// ShaderPackBuilder.java, ShaderPack.java and tools/rise_shader_pack.py.
uint64_t pack_variant(uint64_t print, const uint8_t* control, const uint8_t* code, size_t code_size) {
    uint32_t begin = 0, end = 0;
    memcpy(&begin, control + 0x700, 4);
    memcpy(&end, control + 0x704, 4);
    uint64_t h = print;
    if (end > begin && begin < code_size)
        for (size_t k = begin; k < std::min<size_t>(end, code_size); k++) h = (h ^ code[k]) * 0x100000001b3ull;
    for (uint32_t k = 0; k < kPackControl; k++) h = (h ^ control[k]) * 0x100000001b3ull;
    return h;
}

// The variant of a pack's entry, from the file (its control section and constants)
bool read_variant(FILE* pack, const PackShader& s, uint64_t& out) {
    uint8_t control[kPackControl];
    if (fseeko(pack, static_cast<off_t>(s.offset), SEEK_SET) != 0 || fread(control, kPackControl, 1, pack) != 1) return false;
    uint32_t begin = 0, end = 0;
    memcpy(&begin, control + 0x700, 4);
    memcpy(&end, control + 0x704, 4);
    std::vector<uint8_t> code;
    if (end > begin && begin < s.size) {
        code.resize(std::min<size_t>(end, s.size));
        if (fseeko(pack, static_cast<off_t>(s.offset + kPackControl + begin), SEEK_SET) != 0 ||
            fread(code.data() + begin, code.size() - begin, 1, pack) != 1)
            return false;
    }
    out = pack_variant(s.print, control, code.data(), code.size());
    return true;
}

// The pack's shaders (false if it isn't one this runtime reads)
bool read_pack(FILE* pack, std::vector<PackShader>& out) {
    char magic[4] = {};
    uint32_t version = 0, count = 0;
    if (fseeko(pack, 0, SEEK_SET) != 0 || fread(magic, 4, 1, pack) != 1 || memcmp(magic, "RSPK", 4) != 0 ||
        fread(&version, 4, 1, pack) != 1 || fread(&count, 4, 1, pack) != 1 || version != 1)
        return false;
    uint64_t at = 12;
    for (uint32_t k = 0; k < count; k++) {
        PackShader s{};
        if (fseeko(pack, static_cast<off_t>(at), SEEK_SET) != 0 || fread(&s.print, 8, 1, pack) != 1 ||
            fread(&s.stage, 4, 1, pack) != 1 || fread(&s.size, 4, 1, pack) != 1)
            break;
        s.offset = at + 16;
        at = s.offset + kPackControl + s.size;
        out.push_back(s);
    }
    return true;
}

std::mutex g_pack_mutex;
std::mutex g_pack_file_mutex;  // the file: the writer and the warm-up's read
std::condition_variable g_pack_cv;
std::unordered_set<uint64_t> g_pack_variants;  // what this session queued (pack_variant); the writer checks the file
std::deque<std::vector<uint8_t>> g_pack_queue;  // entries to append (pack_writer)
bool g_pack_writer = false;

// Appends the queued entries, off the submitting thread. The pack's count is read each time: if the settings replaced
// the file meanwhile (an import), its own count is the one that goes up.
void pack_writer() {
    pthread_setname_np(pthread_self(), "ShaderPack");
    nvn::pin_background_thread();
    const std::string path = data_dir() + kPackName;
    // What the file has already, by variant (read here, off the game's threads: the controls and constants of every entry)
    std::unordered_set<uint64_t> in_file;
    {
        std::lock_guard file_lock(g_pack_file_mutex);
        if (FILE* f = fopen(path.c_str(), "rb")) {
            std::vector<PackShader> in;
            if (read_pack(f, in))
                for (const PackShader& p : in) {
                    uint64_t v;
                    if (read_variant(f, p, v)) in_file.insert(v);
                }
            fclose(f);
        }
    }
    std::unique_lock lock(g_pack_mutex);
    for (;;) {
        g_pack_cv.wait(lock, [] { return !g_pack_queue.empty(); });
        std::vector<uint8_t> entry = std::move(g_pack_queue.front());
        g_pack_queue.pop_front();
        lock.unlock();  // (the submitting thread doesn't wait for the storage)
        {
            uint64_t print;
            memcpy(&print, entry.data(), 8);
            const uint64_t variant = pack_variant(print, entry.data() + 16, entry.data() + 16 + kPackControl,
                                                  entry.size() - 16 - kPackControl);
            if (!in_file.insert(variant).second) {  // (in the file from an earlier session)
                lock.lock();
                continue;
            }
        }
        std::lock_guard file_lock(g_pack_file_mutex);
        struct Relock {
            std::unique_lock<std::mutex>& l;
            ~Relock() { l.lock(); }
        } relock{lock};
        FILE* f = fopen(path.c_str(), "r+b");
        uint32_t count = 0;
        if (f) {
            char magic[4] = {};
            uint32_t version = 0;
            if (fread(magic, 4, 1, f) != 1 || memcmp(magic, "RSPK", 4) != 0 || fread(&version, 4, 1, f) != 1 ||
                version != 1 || fread(&count, 4, 1, f) != 1) {  // (not a pack: left alone)
                fclose(f);
                continue;
            }
        } else {
            f = fopen(path.c_str(), "w+b");
            if (!f) continue;
            const uint32_t head[2] = {1, 0};
            fwrite("RSPK", 4, 1, f);
            fwrite(head, 8, 1, f);
        }
        fseeko(f, 0, SEEK_END);
        const bool ok = fwrite(entry.data(), entry.size(), 1, f) == 1;
        if (ok) {
            count++;
            fseeko(f, 8, SEEK_SET);
            fwrite(&count, 4, 1, f);
        }
        fclose(f);
        static int logged = 0;
        uint64_t print;
        memcpy(&print, entry.data(), 8);
        if (ok && logged++ < 20)
            NVN_LOG("shader pack: shader %016llx added (%zu bytes; %u in the pack)\n",
                    static_cast<unsigned long long>(print), entry.size() - 16 - kPackControl, count);
    }
}

void record_shader(const nvn::ProgramStage& stage, size_t bound, uint64_t print) {
    if (!print || !stage.control || NVN_FLAG("no_shader_record")) return;
    // The code and its constants: up to the end of both (+0x700 where its constants begin, +0x704 where they end)
    uint8_t control[kPackControl];
    if (safe_copy(control, stage.control, kPackControl) != kPackControl) return;
    uint32_t begin = 0, end = 0;
    memcpy(&begin, control + 0x700, 4);
    memcpy(&end, control + 0x704, 4);
    const size_t size = std::min<size_t>(std::max(begin, end), bound);
    if (!size || size > 0x110000) return;
    // Once per variant (its constants and control section), not per print (pack_variant)
    std::vector<uint8_t> constants;
    if (end > begin && begin < size) {
        constants.resize(std::min<size_t>(end, size));
        if (safe_copy(constants.data() + begin, reinterpret_cast<const uint8_t*>(stage.code) + begin, constants.size() - begin) !=
            constants.size() - begin)
            return;
    }
    const uint64_t variant = pack_variant(print, control, constants.data(), constants.size());
    std::lock_guard lock(g_pack_mutex);
    if (!g_pack_variants.insert(variant).second) return;
    uint32_t kind = 5;  // the stage, as the control section says it (0 vertex, 1 pixel, 2/3 tessellation, 4 geometry, 5 compute)
    memcpy(&kind, control + 0x714, 4);
    if (kind > 5) return;
    std::vector<uint8_t> entry(16 + kPackControl + size, 0);
    const uint32_t size32 = static_cast<uint32_t>(size);
    memcpy(entry.data(), &print, 8);
    memcpy(entry.data() + 8, &kind, 4);
    memcpy(entry.data() + 12, &size32, 4);
    memcpy(entry.data() + 16, control, kPackControl);
    if (safe_copy(entry.data() + 16 + kPackControl, reinterpret_cast<const void*>(stage.code), size) != size) return;
    g_pack_queue.push_back(std::move(entry));
    if (!g_pack_writer) {
        g_pack_writer = true;
        std::thread(pack_writer).detach();  // lives as long as the process
    }
    g_pack_cv.notify_one();
}

// --- The start-up hold: the game waits while the shaders are prepared ---
// With Complete or Fast preparation the first program the game makes waits (start_warmup) until the warm-up has gone through
// its list, so every shader is in spirv.bin before the first draw, as Peanuts' "Preparing shaders" screen does. The app
// (GameActivity, ShaderPrepDialog) shows the progress from <data>/shader_prep.txt ("done total") and writes
// <data>/shader_prep_skip if the player skips; the hold also lets go on its own if nothing is finished for three minutes
// (no memory to work in, say). Nothing is held when there's nothing left to translate. <data>/no_shader_hold: no hold
// (the warm-up then runs in the background as before).
std::mutex g_hold_mutex;
std::condition_variable g_hold_cv;
bool g_hold_released = true;
std::atomic<int64_t> g_prep_last_ms{0};

int64_t steady_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
bool hold_released() {
    std::lock_guard lock(g_hold_mutex);
    return g_hold_released;
}
void hold_release() {
    {
        std::lock_guard lock(g_hold_mutex);
        g_hold_released = true;
    }
    g_hold_cv.notify_all();
}
bool prep_skipped() { return access((data_dir() + "/shader_prep_skip").c_str(), F_OK) == 0; }
std::string banned_path() { return spirv_cache_dir() + "/spirv_warm.bad"; }
void write_prep(size_t done, size_t total) {
    g_prep_last_ms = steady_ms();
    const std::string path = data_dir() + "/shader_prep.txt", temp = path + ".tmp";
    if (FILE* f = fopen(temp.c_str(), "w")) {
        fprintf(f, "%zu %zu\n", done, total);
        fclose(f);
        rename(temp.c_str(), path.c_str());
    }
}
// Whether this start's preparation is the kind that holds the game (Complete or Fast, with a pack to read)
bool prep_holds() {
    if (NVN_FLAG("no_shader_warmup") || NVN_FLAG("no_shader_hold")) return false;
    return NVN_FLAG("shader_warmup_all") || NVN_FLAG("shader_warmup_fast") || !NVN_FLAG("shader_warmup_background");
}

// Shaders the warm-up has banned (spirv_warm.bad: ended two sessions, or ran past the time limit): the game doesn't
// translate them either (the draws that need them are skipped, once logged), since translating one is what hangs or
// takes the process down. Read from the file the first time it's asked, added to as the warm-up bans more.
std::mutex g_banned_mutex;
std::unordered_set<uint64_t> g_banned;
bool g_banned_loaded = false;
std::string banned_path();

// The warm-up's verdicts (bans, suspects, the count of sessions it ended) are about one translator: a new one (another
// NVN_TRADUCTOR_HUELLA or kKeyVersion, as spirv.bin goes by) may well get through what the old one couldn't (MH Rise: two
// tessellation control shaders aborted the process in Sirit until gl_InvocationID was defined for them, and the shaders
// in flight beside them were banned too). So they're cleared once when the translator changes; spirv_warm.translator
// says which one they're about. (shader_bad keeps its copies.)
void forget_verdicts_of_old_translator() {
    static std::once_flag once;
    std::call_once(once, [] {
        const std::string dir = spirv_cache_dir(), path = dir + "/spirv_warm.translator";
        char now[40];
        snprintf(now, sizeof now, "%016llx %u", static_cast<unsigned long long>(NVN_TRADUCTOR_HUELLA), kKeyVersion);
        char was[40] = {};
        if (FILE* f = fopen(path.c_str(), "r")) {
            if (!fgets(was, sizeof was, f)) was[0] = 0;
            fclose(f);
        }
        if (char* nl = strchr(was, '\n')) *nl = 0;
        if (!strcmp(was, now)) return;
        const bool had = access((dir + "/spirv_warm.bad").c_str(), F_OK) == 0 ||
                         access((dir + "/spirv_warm.suspect").c_str(), F_OK) == 0;
        for (const char* name : {"/spirv_warm.bad", "/spirv_warm.suspect", "/spirv_warm.kills"}) unlink((dir + name).c_str());
        const std::string temp = path + ".tmp";
        if (FILE* f = fopen(temp.c_str(), "w")) {
            fprintf(f, "%s\n", now);
            fclose(f);
            rename(temp.c_str(), path.c_str());
        }
        if (had) NVN_LOG("shader warm-up: a new shader translator, the old one's banned and suspect shaders are tried again\n");
    });
}

bool shader_banned(uint64_t print) {
    forget_verdicts_of_old_translator();
    std::lock_guard lock(g_banned_mutex);
    if (!g_banned_loaded) {
        g_banned_loaded = true;
        if (FILE* f = fopen(banned_path().c_str(), "rb")) {
            uint64_t p;
            while (fread(&p, 8, 1, f) == 1) g_banned.insert(p);
            fclose(f);
        }
    }
    return g_banned.count(print) != 0;
}

void ban_shader(uint64_t print) {
    std::lock_guard lock(g_banned_mutex);
    if (!g_banned.insert(print).second) return;
    if (FILE* out = fopen(banned_path().c_str(), "ab")) {
        fwrite(&print, 8, 1, out);
        fclose(out);
    }
}

// --- std::terminate in the log ---
// An exception nothing catches ends the process through std::terminate, and libc++abi's own line goes to stderr, which is
// the log's pipe: the process is gone before it reaches log.txt (a crash showed only "Aborted" in two ShaderWarmup
// threads). This writes the exception's type and what() through stdout, as the crash handler does, then aborts as before.
// libnnsdk has its own libc++abi (c++_static), so it's set here, when it's loaded.
[[noreturn]] void log_terminate() {
    char thread[32] = "?";
    pthread_getname_np(pthread_self(), thread, sizeof thread);
    const char* type = "no exception";
    char what[256] = "";
    int status = -1;
    char* demangled = nullptr;
    if (const std::type_info* t = abi::__cxa_current_exception_type()) {
        demangled = abi::__cxa_demangle(t->name(), nullptr, nullptr, &status);
        type = status == 0 && demangled ? demangled : t->name();
        try {
            throw;
        } catch (const std::exception& e) {
            snprintf(what, sizeof what, ": %s", e.what());
        } catch (...) {
        }
    }
    printf("\n=== std::terminate en '%s': %s%s\n", thread, type, what);
    fflush(stdout);
    abort();
}
}  // namespace (the libc++ hook below is in std)
// libc++ ends the process through __libcpp_verbose_abort for its own checks (an index past a vector's end, an empty
// optional read, a length past max_size, ...): the message goes to Android's abort message only (the tombstone), not
// to log.txt; the crash in the shader warm-up showed nothing but "Aborted". libc++ declares it weak to be replaced:
// this writes it to the log first. libnnsdk links libc++ statically, so it's this library's.
namespace std {
[[noreturn]] void __libcpp_verbose_abort(const char* format, ...) noexcept {
    char thread[32] = "?";
    pthread_getname_np(pthread_self(), thread, sizeof thread);
    char message[512];
    va_list args;
    va_start(args, format);
    vsnprintf(message, sizeof message, format, args);
    va_end(args);
    printf("\n=== libc++ abort en '%s': %s\n", thread, message);
    fflush(stdout);
    abort();
}
}  // namespace std
namespace {
const bool g_terminate_logged = [] {
    std::set_terminate(log_terminate);
    return true;
}();

// --- The warm-up's gate (after Asterwake's vka_psogate.h) ---
// How many warm-up threads translate at once, decided before each shader instead of by the thread count alone. A
// translation through spirv-opt takes hundreds of MB (the 100000-word skinning computes most), and the driver's compiler
// thousands of memory maps; six threads on the biggest computes at once (they come first: biggest first) is where the
// warm-up stalled for three minutes and then two ShaderWarmup threads aborted together, the moment the game was let go
// and began loading (Adreno 730, 12 GB). So:
//  - slots by the phone's RAM and free memory, as Peanuts Native's shader build counts them (gate_slots);
//  - slots by memory maps: none past 75 % of vm.max_map_count (only the one that's running finishes);
//  - a heavy shader (a compute of 64 KB of code or more) only while no other heavy one is running;
//  - once the game is let go (or never held), one at a time: the game's own loading comes first.
// <data>/no_warmup_gate (live): the thread count only, as before.
std::mutex g_gate_mutex;
std::condition_variable g_gate_cv;
unsigned g_gate_active = 0, g_gate_heavy = 0, g_gate_solo = 0;
unsigned g_gate_solo_waiting = 0;  // suspects waiting to run alone: nothing new starts meanwhile (or they'd never get their turn)
constexpr uint32_t kHeavyCode = 64 * 1024;

long map_count_limit() {
    static const long limit = [] {
        long v = 65530;
        if (FILE* f = fopen("/proc/sys/vm/max_map_count", "r")) {
            if (fscanf(f, "%ld", &v) != 1 || v <= 0) v = 65530;
            fclose(f);
        }
        return v;
    }();
    return limit;
}

// The process's memory maps (lines of /proc/self/maps), read at most every 2 s: 30 000 lines take ~20 ms to count
long map_count() {
    static std::mutex m;
    static int64_t at = 0;
    static long count = 0;
    std::lock_guard lock(m);
    const int64_t now = steady_ms();
    if (at && now - at < 2000) return count;
    at = now;
    long n = 0;
    if (FILE* f = fopen("/proc/self/maps", "r")) {
        char buf[1 << 15];
        size_t got;
        while ((got = fread(buf, 1, sizeof buf, f)) > 0) n += std::count(buf, buf + got, '\n');
        fclose(f);
    }
    count = n;
    return count;
}

// How many translate at once while the game is held: every warm-up thread (cores - 2, up to 6) while there's memory for
// them, about 400 MB each above 1 GB kept free (a translation takes tens of MB; the big computes up to a few hundred, and
// those run one at a time: kHeavyCode); 2 under 2.5 GB free, 1 under 1.5 GB. Peanuts' plan (4 at 14 GB, 3 at 10 GB) counts
// whole build processes, each with its pipelines and its Python: taken for single translations it left half of the
// phone idle and the preparation twice as long. Halved for each earlier session the warm-up didn't see to its end
// (g_warm_kills, up to 3 halvings), which a player closing the app mid-preparation also counts: so it goes back to full
// after 300 shaders built in this session, not only when a whole preparation finishes.
std::atomic<int> g_warm_kills{0};

long total_mb() {
    static const long total = [] {
        long kb = -1;
        if (FILE* f = fopen("/proc/meminfo", "r")) {
            char line[128];
            while (fgets(line, sizeof line, f))
                if (sscanf(line, "MemTotal: %ld kB", &kb) == 1) break;
            fclose(f);
        }
        return kb < 0 ? 0L : kb / 1024;
    }();
    return total;
}

unsigned gate_slots(unsigned threads, bool game_running) {
    if (game_running) return 1;
    const long mem = available_mb();
    unsigned slots = std::max(threads, 1u);
    if (mem > 0) slots = std::min<unsigned>(slots, static_cast<unsigned>(std::max(1L, (mem - 1000) / 400)));
    if (mem > 0 && mem < 1500) slots = 1;
    else if (mem > 0 && mem < 2500) slots = std::min(slots, 2u);
    for (int k = std::min(g_warm_kills.load(), 3); k > 0; k--) slots = std::max(1u, slots / 2);
    return std::clamp(slots, 1u, std::max(threads, 1u));
}

bool maps_ok() { return map_count() < map_count_limit() * 3 / 4; }

// Waits for a slot; false if stop was set meanwhile. Holds nothing on return false.
// solo: a suspect (one that was in flight when a session ended): it runs with nothing else, so if it brings the process
// down again the trace points at it alone. Solo is kept even with <data>/no_warmup_gate.
bool gate_enter(unsigned threads, bool heavy, bool solo, const std::atomic<bool>& stop, const std::function<bool()>& game_running) {
    const bool gate = !NVN_FLAG("no_warmup_gate");
    if (!gate && !solo) {
        std::unique_lock lock(g_gate_mutex);
        while ((g_gate_solo || g_gate_solo_waiting) && !stop.load()) g_gate_cv.wait_for(lock, std::chrono::milliseconds(500));
        if (stop.load()) return false;
        g_gate_active++;
        return true;
    }
    std::unique_lock lock(g_gate_mutex);
    if (solo) g_gate_solo_waiting++;
    for (;;) {
        if (stop.load()) {
            if (solo) g_gate_solo_waiting--;
            return false;
        }
        const bool room = solo ? g_gate_active == 0
                               : g_gate_solo == 0 && g_gate_solo_waiting == 0 &&
                                     g_gate_active < gate_slots(threads, game_running()) &&
                                     (!heavy || g_gate_heavy == 0) && (g_gate_active == 0 || maps_ok());
        if (room) break;
        g_gate_cv.wait_for(lock, std::chrono::milliseconds(500));  // (memory and maps change without a notify)
    }
    if (solo) g_gate_solo_waiting--;
    g_gate_active++;
    if (heavy) g_gate_heavy++;
    if (solo) g_gate_solo++;
    return true;
}

void gate_leave(bool heavy, bool solo) {
    {
        std::lock_guard lock(g_gate_mutex);
        if (g_gate_active) g_gate_active--;
        if (heavy && g_gate_heavy) g_gate_heavy--;
        if (solo && g_gate_solo) g_gate_solo--;
    }
    g_gate_cv.notify_all();
}

void warmup_loop(std::string dir, bool holding) {
    pthread_setname_np(pthread_self(), "ShaderWarmup");
    // Settings → Shader preparation: Complete (the default, what's left when none of the others is picked) is Fast and every
    // shader of both packs; it ends by itself when they're all in spirv.bin. Fast is the same without the game's whole pack,
    // Background is one slow thread (shader_warmup_background), Off pauses it.
    const bool complete = NVN_FLAG("shader_warmup_all") ||
                          (!NVN_FLAG("shader_warmup_fast") && !NVN_FLAG("shader_warmup_background"));
    const bool fast = complete || NVN_FLAG("shader_warmup_fast");
    struct Release {  // (every way out of here lets the game go)
        ~Release() { hold_release(); }
    } release_on_exit;
    if (!holding) {
        setpriority(PRIO_PROCESS, static_cast<id_t>(gettid()), 19);
        nvn::pin_background_thread();
    }
    t_prefetch = true;  // (failures are not counted or dumped)
    t_warm = true;      // (nor logged one by one, nor recorded)
    nvn::spirv_cache::fresh_only_here() = true;  // (the previous translator's output is what it redoes)
    // After the start, which loads plenty of its own (a held game has nothing else going on: straight away)
    if (!holding) std::this_thread::sleep_for(std::chrono::seconds(fast ? 5 : 60));
    else if (!nvn::vk()) return;  // (translations depend on the GPU: no device, nothing to prepare)
    // The player's pack first, then the game's whole one; each shader once
    const std::string paths[2] = {dir + kPackName, dir + kGamePackName};
    std::vector<PackShader> all;
    {
        for (uint32_t file = 0; file < 2; file++) {
            std::vector<PackShader> part;
            std::unique_lock lock(g_pack_file_mutex, std::defer_lock);  // (the writer appends to the first one)
            if (file == 0) lock.lock();
            FILE* pack = fopen(paths[file].c_str(), "rb");
            if (!pack) continue;
            const bool ok = read_pack(pack, part);
            fclose(pack);
            if (!ok) {
                NVN_LOG("shader warm-up: %s isn't a pack this runtime reads\n", paths[file].c_str());
                continue;
            }
            // (every entry: a pack has one per variant now, and a shader in both packs is a cache hit the second time)
            for (PackShader& p : part) {
                p.file = file;
                all.push_back(p);
            }
        }
        if (all.empty()) return;
    }
    // What earlier sessions did. An empty cache (first time, or another translator emptied it) starts the list over.
    const std::string done_path = spirv_cache_dir() + "/spirv_warm.done";
    std::unordered_set<uint64_t> done;
    nvn::spirv_cache::global().wait_loaded(std::chrono::seconds(120));  // (longer: a first start moves the old file here)
    // Its entries (PackShader::entry) after an 8-byte header; one without it is the old list of prints, of no use now
    static constexpr char kDoneMagic[8] = {'W', 'A', 'R', 'M', 'D', 'O', 'N', '2'};
    if (nvn::spirv_cache::global().stats().loaded == 0) {
        unlink(done_path.c_str());
    } else if (FILE* f = fopen(done_path.c_str(), "rb")) {
        char magic[8] = {};
        const bool current = fread(magic, 8, 1, f) == 1 && memcmp(magic, kDoneMagic, 8) == 0;
        uint64_t p;
        while (current && fread(&p, 8, 1, f) == 1) done.insert(p);
        fclose(f);
        if (!current) unlink(done_path.c_str());
    }
    // The shaders being translated when the last session died (a crash in the translator, not a stop from the player: those
    // leave the same trace, and at most `threads` shaders are lost to it, which the game then translates itself) go on a list
    // (spirv_warm.bad) the warm-up skips from then on, so one bad shader can't end every attempt at the preparation.
    // spirv_warm.inflight holds one 8-byte slot per thread: the print it's on, 0 between shaders.
    forget_verdicts_of_old_translator();
    const std::string bad_path = spirv_cache_dir() + "/spirv_warm.bad", flight_path = spirv_cache_dir() + "/spirv_warm.inflight";
    std::unordered_set<uint64_t> bad;
    if (FILE* f = fopen(bad_path.c_str(), "rb")) {
        uint64_t p;
        while (fread(&p, 8, 1, f) == 1) bad.insert(p);
        fclose(f);
    }
    // A shader in flight when the session ended is not proof against it: a player closing the app during the warm-up,
    // or the whole process running out of memory (six threads on the biggest computes), leaves the same trace, and the
    // old rule put every one of them on the bad list for good (the game then translated them mid-play). Now the first
    // time it's a suspect (spirv_warm.suspect): it goes first, alone (no other translation at the same time), at the
    // start, with all the memory free. Built: it's cleared. In flight again at the end of that session: then it's the
    // shader, it goes on the bad list, and its control section and code are copied to <data>/shader_bad/<print>.bin for a
    // look at the translator. <data>/no_warmup_suspects: the old rule (bad at once).
    const std::string suspect_path = spirv_cache_dir() + "/spirv_warm.suspect";
    std::unordered_set<uint64_t> suspects;
    if (FILE* f = fopen(suspect_path.c_str(), "rb")) {
        uint64_t p;
        while (fread(&p, 8, 1, f) == 1)
            if (!bad.count(p)) suspects.insert(p);
        fclose(f);
    }
    const std::string kills_path = spirv_cache_dir() + "/spirv_warm.kills";
    {
        int kills = 0;
        if (FILE* f = fopen(kills_path.c_str(), "r")) {
            if (fscanf(f, "%d", &kills) != 1) kills = 0;
            fclose(f);
        }
        g_warm_kills = std::clamp(kills, 0, 3);
    }
    auto save_kills = [&kills_path](int kills) {
        if (FILE* f = fopen(kills_path.c_str(), "w")) {
            fprintf(f, "%d\n", kills);
            fclose(f);
        }
    };
    // A banned shader's control section and code from the pack, to <data>/shader_bad/<print>.bin: what the translator
    // has to be fixed for (sent with a bug report)
    auto dump_bad = [&](uint64_t print) {
        const std::string bad_dir = dir + "/shader_bad";
        mkdir(bad_dir.c_str(), 0755);
        for (const PackShader& s : all) {
            if (s.print != print) continue;
            FILE* pack = fopen(paths[s.file].c_str(), "rb");
            if (!pack) return;
            std::vector<uint8_t> bytes(kPackControl + s.size);
            const bool read = fseeko(pack, static_cast<off_t>(s.offset), SEEK_SET) == 0 && fread(bytes.data(), bytes.size(), 1, pack) == 1;
            fclose(pack);
            char name[48];
            snprintf(name, sizeof name, "/%016llx.bin", static_cast<unsigned long long>(print));
            if (read)
                if (FILE* out = fopen((bad_dir + name).c_str(), "wb")) {
                    fwrite(bytes.data(), bytes.size(), 1, out);
                    fclose(out);
                }
            return;
        }
    };
    if (FILE* f = fopen(flight_path.c_str(), "rb")) {
        uint64_t p;
        std::vector<uint64_t> now_bad, now_suspect;
        while (fread(&p, 8, 1, f) == 1) {
            if (!p || bad.count(p)) continue;
            if (suspects.count(p) || NVN_FLAG("no_warmup_suspects")) {
                bad.insert(p);
                suspects.erase(p);
                now_bad.push_back(p);
            } else if (suspects.insert(p).second) {
                now_suspect.push_back(p);
            }
        }
        fclose(f);
        auto list = [](const std::vector<uint64_t>& v) {
            std::string out;
            char b[24];
            for (uint64_t p : v) {
                snprintf(b, sizeof b, " %016llx", static_cast<unsigned long long>(p));
                out += b;
            }
            return out;
        };
        if (!now_bad.empty()) {
            for (uint64_t print : now_bad) ban_shader(print);
            NVN_LOG("shader warm-up: %zu shaders ended a session twice while being translated, skipped from now on "
                    "(their code in <data>/shader_bad):%s\n", now_bad.size(), list(now_bad).c_str());
            for (uint64_t print : now_bad) dump_bad(print);
        }
        if (!now_suspect.empty())
            NVN_LOG("shader warm-up: %zu shaders were being translated when the last session ended: tried again first, "
                    "each alone:%s\n", now_suspect.size(), list(now_suspect).c_str());
        if (!now_bad.empty() || !now_suspect.empty()) {
            g_warm_kills = std::min(g_warm_kills.load() + 1, 3);
            save_kills(g_warm_kills.load());
            NVN_LOG("shader warm-up: the last session ended during it (%d time%s in a row): fewer translations at once\n",
                    g_warm_kills.load(), g_warm_kills.load() == 1 ? "" : "s");
        }
    }
    auto save_suspects = [&suspect_path](const std::unordered_set<uint64_t>& set) {
        const std::string temp = suspect_path + ".tmp";
        if (FILE* out = fopen(temp.c_str(), "wb")) {
            for (uint64_t p : set) fwrite(&p, 8, 1, out);
            fclose(out);
            rename(temp.c_str(), suspect_path.c_str());
        }
    };
    save_suspects(suspects);
    std::mutex suspects_mutex;
    const int flight_fd = open(flight_path.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    auto flight = [flight_fd](unsigned index, uint64_t print) {
        if (flight_fd >= 0 && index < 16) (void)!pwrite(flight_fd, &print, 8, static_cast<off_t>(index) * 8);
    };
    const bool everything = complete || NVN_FLAG("warmup_all");
    std::vector<PackShader> todo;
    for (const PackShader& s : all) {
        if (done.count(s.entry()) || bad.count(s.print)) continue;
        const bool wanted = s.stage == 5 ? (everything || s.size >= kWarmMin) : (everything || s.file == 0);
        if (wanted) todo.push_back(s);
    }
    // (a suspect is wanted whatever the mode: it was in the list before)
    for (const PackShader& s : all)
        if (suspects.count(s.print) && std::none_of(todo.begin(), todo.end(), [&](const PackShader& t) { return t.print == s.print; }))
            todo.push_back(s);
    if (todo.empty()) return;
    // The suspects first (each alone, see above); then the computes (the costly ones, spirv-opt), the biggest first; then
    // the graphics stages in the pack's order (the order the game first used them in)
    std::stable_sort(todo.begin(), todo.end(), [&suspects](const PackShader& a, const PackShader& b) {
        const bool sa = suspects.count(a.print), sb = suspects.count(b.print);
        if (sa != sb) return sa;
        if ((a.stage == 5) != (b.stage == 5)) return a.stage == 5;
        return a.stage == 5 && a.size > b.size;
    });
    const unsigned cores = std::max(1u, std::thread::hardware_concurrency());
    const unsigned threads = holding ? std::clamp(cores > 2 ? cores - 2 : 1u, 2u, 6u) : fast ? std::clamp(cores / 2, 2u, 4u) : 1u;
    NVN_LOG("shader warm-up (%s, %u thread%s): %zu shaders to build from the shader packs (%zu done before)\n",
            fast ? "fast" : "background", threads, threads == 1 ? "" : "s", todo.size(), done.size());
    FILE* done_file = fopen(done_path.c_str(), "ab");
    if (done_file && fseeko(done_file, 0, SEEK_END) == 0 && ftello(done_file) == 0) fwrite(kDoneMagic, 8, 1, done_file);
    write_prep(0, todo.size());
    const auto start = std::chrono::steady_clock::now();
    std::atomic<size_t> next{0}, finished{0}, failed{0};
    std::atomic<bool> stop{false};
    std::mutex done_mutex;
    // What each worker is translating and since when, for the watchdog below
    struct Running {
        std::atomic<const PackShader*> shader{nullptr};
        std::atomic<int64_t> since{0};
        std::atomic<bool> abandoned{false};
        bool heavy = false, solo = false;
        std::atomic<int64_t> said{0};  // (the watchdog's last "still translating" line, by time taken)
    };
    std::array<Running, 16> running;
    auto work = [&](unsigned index) {
        if (index) {
            pthread_setname_np(pthread_self(), "ShaderWarmup");
            t_prefetch = true;
            t_warm = true;
            nvn::spirv_cache::fresh_only_here() = true;
        }
        // Fast: low priority but not the lowest, and any core; background: the lowest, on the slow cores (set above).
        // Held: full priority until the game is let go
        bool lowered = false;
        // Jugando (no en la pantalla de espera): núcleos pequeños además de la prioridad baja, para no quitarle tiempo
        // a los hilos del juego (el ajuste `no_warmup_little` lo deja en cualquier núcleo, como antes).
        const bool little = !NVN_FLAG("no_warmup_little");
        if (fast && !holding) {
            setpriority(PRIO_PROCESS, static_cast<id_t>(gettid()), 10);
            if (little) nvn::pin_background_thread();
        } else if (!fast && index) nvn::pin_background_thread();
        // Tras un frame tarde, esperar (en trozos de 200 ms, 5 s como mucho por shader) a que el juego respire; nunca mientras
        // la pantalla de espera retiene al juego.
        auto yield_to_game = [&] {
            if (holding && !lowered) return;
            for (int i = 0; i < 25 && !stop.load() && !NVN_FLAG("no_warmup_throttle"); i++) {
                const int64_t late = nvn::g_drop_stats.last_late_ns.load(std::memory_order_relaxed);
                const int64_t t = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                      std::chrono::steady_clock::now().time_since_epoch()).count();
                if (!late || t - late > 1'500'000'000) return;
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
            }
        };
        FILE* packs[2] = {fopen(paths[0].c_str(), "rb"), fopen(paths[1].c_str(), "rb")};
        std::vector<uint8_t> control(kPackControl), code;
        for (;;) {
            const size_t k = next.fetch_add(1);
            if (k >= todo.size() || stop.load()) break;
            const PackShader& s = todo[k];
            if (holding && !lowered && (hold_released() || ((k & 31) == 0 && prep_skipped()))) {
                hold_release();  // skipped or finished elsewhere: on in the background, as Fast does
                setpriority(PRIO_PROCESS, static_cast<id_t>(gettid()), 10);
                if (fast && little) nvn::pin_background_thread();
                lowered = true;
            }
            yield_to_game();
            const long need = fast ? 1024 : (s.size > 128 * 1024 ? 2048 : 1536);
            while (NVN_FLAG("no_shader_warmup") || available_mb() < need) {
                std::this_thread::sleep_for(std::chrono::seconds(fast ? 2 : 5));
                if (holding && prep_skipped()) hold_release();
            }
            if (const auto stats = nvn::spirv_cache::global().stats(); stats.full) {
                if (!stop.exchange(true))
                    NVN_LOG("shader warm-up: spirv.bin can't take more at %llu MB (storage short of room), stopped "
                            "(%zu of %zu built)\n",
                            static_cast<unsigned long long>(stats.file_bytes >> 20), finished.load(), todo.size());
                break;
            }
            const bool heavy = s.stage == 5 && s.size >= kHeavyCode;
            bool solo;
            {
                std::lock_guard lock(suspects_mutex);
                solo = suspects.count(s.print) != 0;
            }
            if (!gate_enter(threads, heavy, solo, stop, [&] { return lowered || !holding || hold_released(); })) break;
            Running& me = running[index & 15];
            struct GateLeave {
                bool heavy, solo;
                std::atomic<bool>& abandoned;
                ~GateLeave() {
                    if (!abandoned.exchange(false)) gate_leave(heavy, solo);  // (the watchdog left the gate for it already)
                }
            } gate_leave_on_exit{heavy, solo, me.abandoned};
            me.heavy = heavy;
            me.solo = solo;
            me.said = 0;
            me.since = steady_ms();
            me.shader = &s;
            flight(index, s.print);
            // (and the 4 KB past the end a snapshot of the game's memory has). With no memory for it right now: wait for
            // memory and try the same shader again, up to 5 times over ~30 s. Only then is it left out of spirv_warm.done,
            // so the next start's warm-up does it, and the game translates it itself if it needs it first.
            bool have_code = false;
            for (int attempt = 0; attempt < 5 && !have_code && !stop.load(); attempt++) {
                try {
                    code.assign(s.size + 0x1000, 0);
                    have_code = true;
                } catch (...) {
                    code.clear();
                    code.shrink_to_fit();
                    std::this_thread::sleep_for(std::chrono::seconds(2 + 2 * attempt));
                }
            }
            if (!have_code) {
                NVN_LOG("shader warm-up: %016llx: no memory for it after 5 tries, left for the next start\n",
                        static_cast<unsigned long long>(s.print));
                flight(index, 0);
                finished.fetch_add(1);
                g_prep_last_ms = steady_ms();
                continue;
            }
            FILE* pack = packs[s.file];
            if (!pack || fseeko(pack, static_cast<off_t>(s.offset), SEEK_SET) != 0 ||
                fread(control.data(), kPackControl, 1, pack) != 1 || (s.size && fread(code.data(), s.size, 1, pack) != 1))
            {  // (a file changed under it: that shader is left for another time)
                flight(index, 0);
                failed++;
                finished.fetch_add(1);
                g_prep_last_ms = steady_ms();
                continue;
            }
            nvn::ProgramStage stage;
            stage.code = reinterpret_cast<uint64_t>(code.data());
            stage.control = control.data();
            set_stage_constants(stage);
            me.since = steady_ms();  // (the watchdog times the translation, not the waits for memory before it)
            bool ok = false, out_of_memory = false;
            // Out of memory partway (spirv-opt on a big compute takes hundreds of MB): not the shader's fault, so the same
            // one again once there's room, up to 3 times; and it isn't written to spirv_warm.done unless it was built, so a
            // later start does it. A shader that can't be translated (the translator threw anything else) is done with.
            for (int attempt = 0; attempt < 3; attempt++) {
                out_of_memory = false;
                try {
                    ok = translate_stage(stage, ~0ull, 0, code.size()) && stage.print == s.print;
                } catch (const std::bad_alloc&) {
                    out_of_memory = true;
                } catch (const std::exception& e) {
                    NVN_LOG("shader warm-up: %016llx (stage %d, %u bytes) threw: %s\n", static_cast<unsigned long long>(s.print),
                            static_cast<int>(s.stage), static_cast<unsigned>(s.size), e.what());
                } catch (...) {
                    NVN_LOG("shader warm-up: %016llx (stage %d, %u bytes) threw something\n",
                            static_cast<unsigned long long>(s.print), static_cast<int>(s.stage), static_cast<unsigned>(s.size));
                }
                if (!out_of_memory || stop.load()) break;
                if (const nvn::VkContext* c = nvn::vk()) {
                    if (stage.module) vkDestroyShaderModule(c->device, stage.module, nullptr);
                    if (stage.stripped_module) vkDestroyShaderModule(c->device, stage.stripped_module, nullptr);
                }
                stage.module = VK_NULL_HANDLE;
                stage.stripped_module = VK_NULL_HANDLE;
                std::this_thread::sleep_for(std::chrono::seconds(3 + 3 * attempt));
                while (available_mb() < 1024 && !stop.load()) std::this_thread::sleep_for(std::chrono::seconds(2));
                me.since = steady_ms();
                me.said = 0;
            }
            me.shader = nullptr;
            if (me.abandoned.load()) {  // past the time limit: the watchdog banned it and counted it; nothing more here
                if (const nvn::VkContext* c = nvn::vk()) {
                    if (stage.module) vkDestroyShaderModule(c->device, stage.module, nullptr);
                    if (stage.stripped_module) vkDestroyShaderModule(c->device, stage.stripped_module, nullptr);
                }
                flight(index, 0);
                continue;
            }
            if (out_of_memory) {
                if (const nvn::VkContext* c = nvn::vk()) {
                    if (stage.module) vkDestroyShaderModule(c->device, stage.module, nullptr);
                    if (stage.stripped_module) vkDestroyShaderModule(c->device, stage.stripped_module, nullptr);
                }
                NVN_LOG("shader warm-up: %016llx: out of memory 3 times, left for the next start\n",
                        static_cast<unsigned long long>(s.print));
                flight(index, 0);
                finished.fetch_add(1);
                g_prep_last_ms = steady_ms();
                continue;
            }
            flight(index, 0);
            if (const nvn::VkContext* c = nvn::vk()) {
                if (stage.module) vkDestroyShaderModule(c->device, stage.module, nullptr);
                if (stage.stripped_module) vkDestroyShaderModule(c->device, stage.stripped_module, nullptr);
            }
            if (!ok) failed++;
            if (solo) {  // (built, or refused by the translator in the ordinary way: not the shader that ended a session)
                std::lock_guard lock(suspects_mutex);
                suspects.erase(s.print);
                save_suspects(suspects);
                NVN_LOG("shader warm-up: %016llx, tried alone: %s, no longer a suspect\n", static_cast<unsigned long long>(s.print),
                        ok ? "built" : "refused by the translator");
            }
            const size_t n = finished.fetch_add(1) + 1;
            if (n == 300 && g_warm_kills.load()) {  // (300 built: whatever ended the last sessions isn't this)
                g_warm_kills = 0;
                save_kills(0);
                NVN_LOG("shader warm-up: 300 built without trouble, back to all its threads\n");
            }
            g_prep_last_ms = steady_ms();  // (the hold's three minutes count from the last shader done, not the last 25)
            {
                std::lock_guard lock(done_mutex);
                if (done_file) {
                    const uint64_t entry = s.entry();
                    fwrite(&entry, 8, 1, done_file);
                    if (n % 25 == 0 || n == todo.size()) fflush(done_file);  // el resto, al cerrar: se rehace lo que falte
                }
            }
            if (n % 25 == 0 || n == todo.size()) write_prep(n, todo.size());
            if (n % 200 == 0 || n == todo.size())
                NVN_LOG("shader warm-up: %zu/%zu (%zu failed), %.0f s, spirv.bin %llu MB\n", n, todo.size(), failed.load(),
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(),
                        static_cast<unsigned long long>(nvn::spirv_cache::global().stats().file_bytes >> 20));
            if (!fast) std::this_thread::sleep_for(std::chrono::milliseconds(s.stage == 5 ? 50 : 10));
        }
        flight(index, 0);
        for (FILE* f : packs)
            if (f) fclose(f);
    };
    // A worker that lets an exception out ends the process (std::terminate): it logs it and stops instead; the rest go on
    auto guarded = [&](unsigned index) {
        try {
            work(index);
        } catch (const std::exception& e) {
            NVN_LOG("shader warm-up: thread %u stopped: %s\n", index, e.what());
        } catch (...) {
            NVN_LOG("shader warm-up: thread %u stopped by an exception\n", index);
        }
    };
    // The watchdog: a shader still translating after 30 s is named in the log (every 30 s); after 90 s it's taken as
    // one the translator can't get through (MH Rise: 463f270f776cc95e ran past 3 minutes alone, and the process then
    // aborted, two sessions running): banned at once (the game won't translate it either), its code copied to
    // shader_bad, counted as done and its gate slot freed, so the warm-up and the game go on without it. The thread
    // stays with it (a thread can't be stopped from outside) and drops it when it returns. The usual: under 2 s.
    std::atomic<bool> watching{true};
    std::thread watchdog([&] {
        pthread_setname_np(pthread_self(), "WarmupWatch");
        while (watching.load()) {
            for (int i = 0; i < 20 && watching.load(); i++) std::this_thread::sleep_for(std::chrono::milliseconds(100));
            const int64_t now = steady_ms();
            for (Running& r : running) {
                const PackShader* sh = r.shader.load();
                if (!sh || r.abandoned.load()) continue;
                const int64_t took = now - r.since.load();
                if (took >= 90'000) {
                    if (r.abandoned.exchange(true)) continue;
                    ban_shader(sh->print);
                    dump_bad(sh->print);
                    gate_leave(r.heavy, r.solo);
                    if (r.solo) {
                        std::lock_guard lock(suspects_mutex);
                        suspects.erase(sh->print);
                        save_suspects(suspects);
                    }
                    failed++;
                    finished.fetch_add(1);
                    g_prep_last_ms = now;
                    NVN_LOG("shader warm-up: %016llx (stage %d, %u bytes) still translating after %lld s: banned (the game "
                            "skips its draws), its code in <data>/shader_bad\n", static_cast<unsigned long long>(sh->print),
                            static_cast<int>(sh->stage), static_cast<unsigned>(sh->size), static_cast<long long>(took / 1000));
                } else if (took >= 30'000 && took - r.said.load() >= 30'000) {
                    r.said = took;
                    NVN_LOG("shader warm-up: %016llx (stage %d, %u bytes) still translating, %lld s\n",
                            static_cast<unsigned long long>(sh->print), static_cast<int>(sh->stage),
                            static_cast<unsigned>(sh->size), static_cast<long long>(took / 1000));
                }
            }
        }
    });
    std::vector<std::thread> helpers;
    for (unsigned i = 1; i < threads; i++) {
        try {
            helpers.emplace_back(guarded, i);
        } catch (...) {  // (no thread to be had: fewer of them)
            break;
        }
    }
    guarded(0);
    for (std::thread& t : helpers) t.join();
    watching = false;
    watchdog.join();
    if (done_file) fclose(done_file);
    if (flight_fd >= 0) close(flight_fd);
    write_prep(finished.load(), todo.size());
    if (!stop.load() && finished.load() == todo.size() && g_warm_kills.load()) {
        g_warm_kills = 0;
        save_kills(0);
    }
    // Everything of both packs redone by this translator: the previous one's file isn't needed any more
    if (!stop.load() && complete && next.load() >= todo.size() && finished.load() == todo.size())
        nvn::spirv_cache::global().drop_previous();
    NVN_LOG("shader warm-up: finished, %zu of %zu in %.0f s\n", finished.load(), todo.size(),
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
}

void start_warmup() {
    if (NVN_FLAG("no_spirv_cache")) return;
    const std::string dir = data_dir();
    if (access((dir + kPackName).c_str(), R_OK) != 0 && access((dir + kGamePackName).c_str(), R_OK) != 0) return;
    unlink((dir + "/shader_prep_skip").c_str());  // (a skip is for one start)
    // A new translator with the previous one's spirv.bin kept (spirv.bin.prev, spirv_cache::Cache::load_previous): the
    // game has a working translation of nearly everything already, so it isn't held; the warm-up redoes them in the
    // background as the game plays, and the game translates on the spot only what neither has (new shaders, or the ones
    // the old translator failed on). (The cache is open: the caller, nvnProgramInitialize, opened it.)
    nvn::spirv_cache::global().wait_loaded(std::chrono::seconds(60));
    const size_t previous = nvn::spirv_cache::global().stats().previous;
    const bool upgrading = previous > 0 && nvn::spirv_cache::global().stats().loaded < previous;
    const bool holding = prep_holds() && !upgrading;
    if (upgrading && prep_holds())
        NVN_LOG("shader preparation: not held, the previous translator's %zu translations are used while this one "
                "redoes them in the background\n", previous);
    if (holding) {
        std::lock_guard lock(g_hold_mutex);
        g_hold_released = false;
    }
    write_prep(0, 0);
    std::thread(warmup_loop, dir, holding).detach();  // lives as long as the process
    if (!holding) return;
    // The game's thread waits here: until the list is done, the player skips, or nothing has finished for three minutes
    NVN_LOG("shader preparation: the game waits for it (Skip in the app starts it without)\n");
    std::unique_lock lock(g_hold_mutex);
    while (!g_hold_released) {
        g_hold_cv.wait_for(lock, std::chrono::seconds(1));
        if (g_hold_released) break;
        if (prep_skipped()) break;
        if (steady_ms() - g_prep_last_ms.load() > 180000) {
            NVN_LOG("shader preparation: no shader finished for 3 minutes, the game goes on\n");
            break;
        }
    }
    g_hold_released = true;
    lock.unlock();
    g_hold_cv.notify_all();  // (the game's other threads waiting in wait_for_hold)
}

// The game's other threads making a program while the first one is held: they wait with it, as the hold means
void wait_for_hold() {
    std::unique_lock lock(g_hold_mutex);
    while (!g_hold_released) g_hold_cv.wait_for(lock, std::chrono::seconds(1));
}

// --- Graphics shaders translated in the background ---
// A graphics stage not in the SPIR-V cache yet was translated in NvnSubmit, with the frame stopped: 2-4 ms each, and a
// monster or an area brings 15 at once (half a second of freeze on an A725). Now a thread translates a copy of it into
// the cache (as the preload does) and the draws that use it wait, a few frames at most: the effect shows a little late
// the first time instead of the game stopping. Compute shaders still translate here (a dispatch can't wait: its results
// would be missing). <data>/no_async_shaders (live): all in NvnSubmit, as before.
// The same thread runs the spirv-opt pass of new compute shaders (queue_optimized), by their plain translation's key.
struct AsyncShader {
    int state = 0;  // 1 queued or translating, 2 done (in the cache), 3 failed
};
struct AsyncJob {
    uint64_t id;
    uint64_t code;
    const void* control;
    bool optimize = false;  // a compute's spirv-opt
    nvn::spirv_cache::Key plain;  // (its plain translation's key, in g_optimized)
};
struct Optimized {
    nvn::spirv_cache::Key opt_key;
    int state = 1;  // as AsyncShader
};
std::mutex g_async_mutex;
std::condition_variable g_async_cv;
std::deque<AsyncJob> g_async_queue;
std::unordered_map<uint64_t, AsyncShader> g_async;
std::unordered_map<nvn::spirv_cache::Key, Optimized, nvn::spirv_cache::KeyHash> g_optimized;  // by the plain key
std::atomic<int> g_optimized_late{0};

void start_async_thread();  // (with g_async_mutex held)

void async_shader_loop() {
    pthread_setname_np(pthread_self(), "ShaderAsync");
    setpriority(PRIO_PROCESS, static_cast<id_t>(gettid()), 5);
    t_prefetch = true;  // (its failures aren't counted or dumped: the executor translates those itself)
    for (;;) {
        AsyncJob job;
        nvn::spirv_cache::Key opt_key;
        {
            std::unique_lock lock(g_async_mutex);
            g_async_cv.wait(lock, [] { return !g_async_queue.empty(); });
            job = g_async_queue.front();
            g_async_queue.pop_front();
            if (job.optimize) opt_key = g_optimized[job.plain].opt_key;
        }
        bool ok = false;
        Snapshot snap;
        if (take_snapshot(job.code, job.control, snap) && known_stage(snap) && compute_snapshot(snap) == job.optimize) {
            nvn::ProgramStage stage;
            stage.code = reinterpret_cast<uint64_t>(snap.code.data());
            stage.control = snap.control.data();
            set_stage_constants(stage);
            // (a compute comes back from the cache plain and goes through spirv-opt here, as on the executor before)
            ok = translate_stage(stage, ~0ull, 0, snap.code.size());
            if (job.optimize) {
                ok = ok && stage.cache_key == opt_key;
                if (ok) nvn::prefetch_compute_pipeline(stage);  // its pipeline too, if the warm-up thread is running
            }
            const VkDevice device = nvn::vk()->device;
            if (stage.module) vkDestroyShaderModule(device, stage.module, nullptr);
            if (stage.stripped_module) vkDestroyShaderModule(device, stage.stripped_module, nullptr);
        }
        std::lock_guard lock(g_async_mutex);
        if (!job.optimize) g_async[job.id].state = ok ? 2 : 3;
        else g_optimized[job.plain].state = ok ? 2 : 3;
    }
}

void start_async_thread() {
    static bool started = false;
    if (!started) {
        started = true;
        std::thread(async_shader_loop).detach();  // lives as long as the process
    }
}

void queue_optimized(const nvn::ProgramStage& stage, const nvn::spirv_cache::Key& opt_key) {
    {
        std::lock_guard lock(g_async_mutex);
        if (!g_optimized.emplace(stage.cache_key, Optimized{opt_key}).second) return;  // another program with it
        start_async_thread();
        g_async_queue.push_back({0, stage.code, stage.control, true, stage.cache_key});
    }
    g_async_cv.notify_one();
}

}  // namespace

int nvn::translate_or_queue(ProgramStage& stage) {
    if (stage.tried) return 0;
    uint32_t magic = 0, type = 0;
    if (stage.code) memcpy(&magic, reinterpret_cast<const void*>(stage.code), 4);
    if (stage.control) memcpy(&type, static_cast<const uint8_t*>(stage.control) + 0x714, 4);
    const bool compute = magic == nvnshader::kNvnComputeCodeMagic || (magic != nvnshader::kNvnCodeMagic && type == 5);
    if (compute || !stage.control || NVN_FLAG("no_async_shaders")) return ensure_translated(stage), 0;
    const uint64_t id = stage.code ^ (reinterpret_cast<uint64_t>(stage.control) * 0x9E3779B97F4A7C15ull);
    int state = 0;
    {
        std::lock_guard lock(g_async_mutex);
        if (auto it = g_async.find(id); it != g_async.end()) state = it->second.state;
    }
    if (state == 1) return 1;  // (still translating: no need to look in the cache again)
    // From the cache if it's there (a fraction of a ms): the usual case after the first time
    set_stage_constants(stage);
    t_cache_only = true;
    t_cache_missed = false;
    const bool ok = translate_stage(stage);
    t_cache_only = false;
    if (ok) {
        stage.tried = true;
        return 0;
    }
    // Not in the cache: to the thread, unless it already tried (failed, or done and still missing: the executor then
    // translates it itself, as before) or the cache is off
    if (!t_cache_missed || state != 0) return ensure_translated(stage), 0;
    {
        std::lock_guard lock(g_async_mutex);
        start_async_thread();
        g_async[id].state = 1;
        g_async_queue.push_back({id, stage.code, stage.control});
    }
    g_async_cv.notify_one();
    return 1;
}

bool nvn::ensure_translated(ProgramStage& stage) {
    if (!stage.tried) {
        stage.tried = true;
        set_stage_constants(stage);
        translate_stage(stage);
    }
    return stage.module != VK_NULL_HANDLE;
}

void nvn::take_optimized(ProgramStage& stage) {
    nvn::spirv_cache::Key opt_key;
    {
        std::lock_guard lock(g_async_mutex);
        const auto it = g_optimized.find(stage.cache_key);
        if (it != g_optimized.end() && it->second.state == 1) return;  // not yet
        stage.optimize_pending = false;
        if (it == g_optimized.end() || it->second.state != 2) return;  // failed: it keeps the plain one
        opt_key = it->second.opt_key;
    }
    nvnshader::Translated optimized;
    if (!nvn::spirv_cache::global().find(opt_key, optimized) || optimized.resources.size() != stage.shader.resources.size())
        return;
    VkShaderModule module = VK_NULL_HANDLE;
    nvn::VkContext* c = nvn::vk();
    if (nvn::create_shader_module(c->device, optimized.spirv, &module) != VK_SUCCESS) return;
    // (pipelines already made with the plain module don't need it; the new spirv_id gives this one its own)
    if (stage.module) vkDestroyShaderModule(c->device, stage.module, nullptr);
    stage.module = module;
    stage.shader = std::move(optimized);
    stage.cache_key = opt_key;
    stage.spirv_id = nvn::spirv_identity(stage.shader);
    if (g_optimized_late++ < 16)
        NVN_LOG("shader %016llx (compute): spirv-opt done in the background, swapped in\n",
                static_cast<unsigned long long>(stage.print));
}

bool nvn::use_stripped_module(const ProgramStage& stage) {
    if (!stage.stripped_module) return false;
    if (NVN_FLAG("no_uniform_barrier")) return true;
    switch (stage.uniform_barrier_entry) {  // el orden de kUniformBarrierShaders
        case 0: return NVN_FLAG("no_exposure_barrier");
        case 1: return NVN_FLAG("no_reduction_barrier");
        default: return false;
    }
}

nvn::ProgramStage::Variant nvn::geometry_variant(ProgramStage& stage, uint64_t previous_stores, int input_topology) {
    const uint64_t key = previous_stores << 3 ^ static_cast<uint64_t>(input_topology);
    if (auto it = stage.variants.find(key); it != stage.variants.end()) return it->second;
    ProgramStage variant;
    variant.code = stage.code;
    variant.control = stage.control;
    variant.constants = stage.constants;
    variant.constants_size = stage.constants_size;
    variant.count_check = stage.count_check;
    ProgramStage::Variant v;
    if (translate_stage(variant, previous_stores, input_topology)) {
        v.module = variant.module;
        v.spirv_id = variant.spirv_id;
        v.cache_key = variant.cache_key;
    }
    return stage.variants[key] = v;
}

int nvn::tess_domain(const ProgramStage& control) {
    // The highest outer and inner level the SPIR-V stores to: quads write four and two, triangles three and one,
    // isolines two and none (the levels are arrays indexed by constants: OpAccessChain, then OpStore)
    const std::vector<uint32_t>& w = control.shader.spirv;
    if (w.size() < 5) return 0;
    std::unordered_map<uint32_t, uint32_t> level, constant;  // variable -> 0 outer, 1 inner; id -> value
    std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> chain;  // pointer -> (outer/inner, index)
    int outer = -1, inner = -1;
    for (size_t i = 5; i < w.size();) {
        const uint32_t n = w[i] >> 16, op = w[i] & 0xffff;
        if (!n || i + n > w.size()) return 0;
        if (op == 71 && n == 4 && w[i + 2] == 11 && (w[i + 3] == 11 || w[i + 3] == 12))  // OpDecorate BuiltIn TessLevel*
            level[w[i + 1]] = w[i + 3] - 11;
        else if (op == 43 && n == 4) constant[w[i + 2]] = w[i + 3];  // OpConstant
        else if (op == 65 && n == 5 && level.count(w[i + 3]) && constant.count(w[i + 4]))  // OpAccessChain
            chain[w[i + 2]] = {level[w[i + 3]], constant[w[i + 4]]};
        else if (op == 62 && n >= 3 && chain.count(w[i + 1])) {  // OpStore
            auto [which, index] = chain[w[i + 1]];
            int& top = which ? inner : outer;
            top = std::max(top, static_cast<int>(index));
        }
        i += n;
    }
    if (outer >= 3 || inner >= 1) return 3;
    if (outer == 2 || inner == 0) return 2;
    return outer >= 0 ? 1 : 0;
}

nvn::ProgramStage::Variant nvn::vertex_variant(ProgramStage& stage, uint64_t input_types) {
    if (auto it = stage.variants.find(input_types); it != stage.variants.end()) return it->second;
    ProgramStage variant;
    variant.code = stage.code;
    variant.control = stage.control;
    variant.constants = stage.constants;
    variant.constants_size = stage.constants_size;
    variant.count_check = stage.count_check;
    ProgramStage::Variant v;
    // (los mismos recursos, o el layout no valdría; con otros tipos solo cambian las entradas)
    if (translate_stage(variant, ~0ull, 0, 0, 0, input_types)) {
        if (variant.shader.resources.size() == stage.shader.resources.size()) {
            v.module = variant.module;
            v.spirv_id = variant.spirv_id;
            v.cache_key = variant.cache_key;
        } else if (variant.module) {
            vkDestroyShaderModule(nvn::vk()->device, variant.module, nullptr);
        }
    }
    static int logged = 0;
    if (logged++ < 8)
        NVN_LOG("vertex %016llx with integer attributes (types 0x%llx): variant%s\n", static_cast<unsigned long long>(stage.print),
                static_cast<unsigned long long>(input_types), v.module ? "" : " (failed: using the plain one)");
    return stage.variants[input_types] = v;
}

nvn::ProgramStage::Variant nvn::safe_variant(ProgramStage& stage, uint64_t previous_stores, int level, uint64_t input_types) {
    const auto key = std::make_tuple(previous_stores, level, input_types);
    if (auto it = stage.safe_variants.find(key); it != stage.safe_variants.end()) return it->second;
    ProgramStage variant;
    variant.code = stage.code;
    variant.control = stage.control;
    variant.constants = stage.constants;
    variant.constants_size = stage.constants_size;
    variant.count_check = stage.count_check;
    ProgramStage::Variant v;
    // (los mismos recursos que la de siempre, o el layout no valdría: si no, sin variante)
    if (translate_stage(variant, previous_stores, 0, 0, level, input_types)) {
        if (variant.shader.resources.size() == stage.shader.resources.size()) {
            v.module = variant.module;
            v.spirv_id = variant.spirv_id;
            v.cache_key = variant.cache_key;
        } else if (variant.module) {
            vkDestroyShaderModule(nvn::vk()->device, variant.module, nullptr);
        }
    }
    return stage.safe_variants[key] = v;
}

// 8 bytes por paso y mezcla final (como hash_bytes del ejecutor): ~10 µs para el SPIR-V de un pixel shader de MH Rise.
// Funciones que nadie llama, fuera del módulo que va al driver. Eden declara la del bucle CAS de las escrituras de 8 y
// 16 bits en los storage buffers (un parámetro puntero a StorageBuffer, con VariablePointersStorageBuffer) en cuanto
// el shader escribe en uno, se use o no: en MH Rise está en ~110 pixel shaders y casi ninguno la llama. El driver propio
// de Qualcomm (512.863 en la Adreno 730/725) rechazaba con VK_ERROR_UNKNOWN todas las pipelines con esos pixel shaders
// (los de los personajes: el cazador se veía negro en la selección), con cualquier estado; Turnip no dice nada. Quitadas
// la función y, si ya no hay ningún puntero variable, la capacidad. La caché de SPIR-V no cambia (es solo al crear el
// módulo). <datos>/keep_dead_functions al arrancar: el SPIR-V de Eden tal cual.
static std::vector<uint32_t> without_dead_functions(const std::vector<uint32_t>& w) {
    if (w.size() < 5 || w[0] != 0x07230203u) return w;
    struct Fn {
        size_t begin, end;  // palabras [begin, end): de OpFunction a OpFunctionEnd incluido
        uint32_t id;
        std::vector<uint32_t> calls;
    };
    std::vector<Fn> fns;
    std::unordered_set<uint32_t> entries;
    std::unordered_map<uint32_t, uint32_t> pointer_class;  // OpTypePointer: id → storage class
    for (size_t i = 5; i < w.size();) {
        const uint32_t n = w[i] >> 16, op = w[i] & 0xFFFF;
        if (!n || i + n > w.size()) return w;
        if (op == 15 && n >= 3) entries.insert(w[i + 2]);  // OpEntryPoint
        else if (op == 32 && n >= 4) pointer_class[w[i + 1]] = w[i + 2];
        else if (op == 54 && n >= 5) fns.push_back({i, 0, w[i + 2], {}});  // OpFunction
        else if (op == 57 && n >= 4 && !fns.empty()) fns.back().calls.push_back(w[i + 3]);  // OpFunctionCall
        else if (op == 56 && !fns.empty()) fns.back().end = i + n;  // OpFunctionEnd
        i += n;
    }
    // Las vivas: las de entrada y lo que llaman
    std::unordered_set<uint32_t> live(entries.begin(), entries.end());
    for (bool grew = true; grew;) {
        grew = false;
        for (const Fn& f : fns)
            if (live.count(f.id))
                for (uint32_t c : f.calls) grew |= live.insert(c).second;
    }
    std::vector<std::pair<size_t, size_t>> dead;
    std::unordered_set<uint32_t> gone;  // los ids que define lo que se quita (para sus OpName y OpDecorate)
    for (const Fn& f : fns) {
        if (live.count(f.id) || !f.end) continue;
        dead.push_back({f.begin, f.end});
        // (las que no tienen resultado: stores, saltos, barreras…; el resto lo lleva en la tercera palabra)
        static const std::unordered_set<uint32_t> no_result = {8,   56,  62,  63,  99,  218, 219, 224, 225, 228, 246,
                                                               247, 249, 250, 251, 252, 253, 254, 255, 256, 257, 317,
                                                               4416, 5380};
        for (size_t i = f.begin; i < f.end;) {
            const uint32_t n = w[i] >> 16, op = w[i] & 0xFFFF;
            if (op == 248) gone.insert(w[i + 1]);  // OpLabel
            else if (n >= 3 && !no_result.count(op)) gone.insert(w[i + 2]);
            i += n;
        }
    }
    // ¿Queda algún puntero variable a StorageBuffer? (parámetros, OpPhi, OpSelect, resultados de llamadas, OpPtrAccessChain)
    bool variable_pointers = false;
    for (const Fn& f : fns) {
        if (!live.count(f.id) || !f.end) continue;
        for (size_t i = f.begin; i < f.end && !variable_pointers;) {
            const uint32_t n = w[i] >> 16, op = w[i] & 0xFFFF;
            if ((op == 55 || op == 245 || op == 169 || op == 57 || op == 67) && n >= 2) {
                auto it = pointer_class.find(w[i + 1]);
                variable_pointers = it != pointer_class.end() && it->second == 12;
            }
            i += n;
        }
    }
    if (dead.empty() && variable_pointers) return w;
    std::unordered_set<uint32_t> live_types;  // los OpTypeFunction de las que quedan (el de la quitada, fuera)
    for (const Fn& f : fns)
        if (live.count(f.id)) live_types.insert(w[f.begin + 4]);
    std::vector<uint32_t> out(w.begin(), w.begin() + 5);
    out.reserve(w.size());
    size_t next_dead = 0;
    for (size_t i = 5; i < w.size();) {
        if (next_dead < dead.size() && i == dead[next_dead].first) {
            i = dead[next_dead++].second;
            continue;
        }
        const uint32_t n = w[i] >> 16, op = w[i] & 0xFFFF;
        bool keep = true;
        if (op == 17 && !variable_pointers && (w[i + 1] == 4441 || w[i + 1] == 4442)) keep = false;  // OpCapability
        if (op == 10 && !variable_pointers) {  // OpExtension "SPV_KHR_variable_pointers"
            const char* name = reinterpret_cast<const char*>(&w[i + 1]);
            keep = strncmp(name, "SPV_KHR_variable_pointers", (n - 1) * 4) != 0;
        }
        if (op == 33 && !dead.empty() && !live_types.count(w[i + 1])) keep = false;  // OpTypeFunction sin función
        if ((op == 5 || op == 6 || op == 71 || op == 72 || op == 332 || op == 5632) && n >= 2 && gone.count(w[i + 1]))
            keep = false;  // OpName, OpMemberName, OpDecorate… de lo quitado
        if (keep) out.insert(out.end(), w.begin() + i, w.begin() + i + n);
        i += n;
    }
    return out;
}

VkResult nvn::create_shader_module(VkDevice device, const std::vector<uint32_t>& spirv, VkShaderModule* module) {
    static const bool keep = NVN_FLAG("keep_dead_functions");
    const std::vector<uint32_t> tidy = keep ? std::vector<uint32_t>() : without_dead_functions(spirv);
    const std::vector<uint32_t>& code = keep ? spirv : tidy;
    VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    info.codeSize = code.size() * sizeof(uint32_t);
    info.pCode = code.data();
    return vkCreateShaderModule(device, &info, nullptr, module);
}

uint64_t nvn::spirv_identity(const nvnshader::Translated& t) {
    uint64_t h = 0x84222325cbf29ce4ULL;
    auto mix = [&h](uint64_t w) {
        h = (h ^ w) * 0x9E3779B97F4A7C15ULL;
        h ^= h >> 29;
    };
    mix(static_cast<uint64_t>(t.stage) | uint64_t{t.has_bindless_set} << 8 | uint64_t{t.spirv.size()} << 16);
    const uint32_t* w = t.spirv.data();
    size_t k = 0;
    for (; k + 2 <= t.spirv.size(); k += 2) mix(uint64_t{w[k]} | uint64_t{w[k + 1]} << 32);
    if (k < t.spirv.size()) mix(w[k]);
    mix(t.input_generics);
    mix(t.output_generics);
    mix(t.resources.size());
    for (const nvnshader::Resource& r : t.resources)
        mix(uint64_t{static_cast<uint32_t>(r.kind)} | uint64_t{r.set} << 8 | uint64_t{r.binding} << 16 | uint64_t{r.count} << 40);
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    return h ? h : 1;  // 0 es "sin traducir"
}

bool nvn::shader_cache_ready(int timeout_ms) {
    if (NVN_FLAG("no_spirv_cache")) return false;
    open_spirv_cache();
    return nvn::spirv_cache::global().wait_loaded(std::chrono::milliseconds(timeout_ms));
}

bool nvn::cached_translation(const spirv_cache::Key& key, nvnshader::Translated& out) {
    return nvn::spirv_cache::global().find(key, out);
}

void nvn::dump_stage_code(const ProgramStage& stage, const std::string& name) {
    dump_code(stage.code, name);
    if (stage.control) dump_code(reinterpret_cast<uint64_t>(stage.control), name + "_ctrl");
}

extern "C" {

nvn::Boolean nvnProgramInitialize(void* program, void*) {
    open_spirv_cache();
    // The game's first program starts the shader warm-up (and waits here while it holds the game); the others made
    // meanwhile wait for the hold too
    static std::atomic<bool> warm_started{false};
    if (!warm_started.exchange(true)) start_warmup();
    else wait_for_hold();
    g_programs.create(program);
    return 1;
}
void nvnProgramFinalize(void* program) {
    if (nvn::Program* p = g_programs.get(program))
        for (nvn::ProgramStage& s : p->stages) {
            if (s.module) vkDestroyShaderModule(nvn::vk()->device, s.module, nullptr);
            if (s.stripped_module) vkDestroyShaderModule(nvn::vk()->device, s.stripped_module, nullptr);
        }
    g_programs.destroy(program);
}

nvn::Boolean nvnProgramSetShaders(void* program, int count, const ShaderData* stages) {
    nvn::Program* p = g_programs.get(program);
    if (!p) return 0;
    for (nvn::ProgramStage& s : p->stages) {
        if (s.module) vkDestroyShaderModule(nvn::vk()->device, s.module, nullptr);
        if (s.stripped_module) vkDestroyShaderModule(nvn::vk()->device, s.stripped_module, nullptr);
    }
    p->stages.clear();
    p->stages.resize(count);
    // Solo se apunta la dirección: el juego puede terminar de escribir el código después (NVN lo lee
    // al dibujar), así que la etapa es del executor la primera vez que se enlaza; la precarga la deja traducida antes.
    for (int k = 0; k < count; k++) p->stages[k].code = stages[k].code, p->stages[k].control = stages[k].control;
    for (int k = 0; k < count; k++) prefetch(stages[k].code, stages[k].control);  // traducidas antes del primer draw
    // Única en toda la ejecución: un Program nuevo puede reutilizar la memoria de otro ya finalizado, y las
    // cachés del ejecutor (pipelines, layouts, sets) van por (ProgramStage*, generación).
    static std::atomic<uint64_t> serial{0};
    p->generation = ++serial;
    return 1;
}
void nvnProgramSetDebugLabel(void*, const char*) {}

}  // extern "C"

NVN_PROC(nvnProgramInitialize);
NVN_PROC(nvnProgramFinalize);
NVN_PROC(nvnProgramSetDebugLabel);
NVN_PROC(nvnProgramSetShaders);
