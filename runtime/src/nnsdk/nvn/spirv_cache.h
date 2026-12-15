// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
// Caché de las traducciones Maxwell → SPIR-V, en la SD (<datos>/spirv.bin).
//
// El juego crea varios programas con el mismo código (MH Rise: 1200 traducciones de 246 huellas por partida, 1800 de
// 348 tras un cambio de shaders) y cada una costaba 2,2 ms en NvnSubmit, con el frame parado: 2,6-4,2 s de tirones por
// partida, sobre todo al empezar y la primera vez que sale algo. Con la caché cada código distinto se traduce una vez
// por versión del traductor: las repetidas salen de la memoria y las de partidas anteriores, del fichero.
//
// La clave (128 bits) la calcula program.cpp con todo lo que decide la traducción. El fichero lleva la huella del
// traductor (Eden ya parcheado + el puente nvn_shader + sirit, ver runtime/recompiler/CMakeLists.txt): si no coincide
// se vacía. Se añade al final, desde otro hilo y sin fsync: un registro a medias (el proceso murió escribiendo) se
// descarta al leer, con todo lo que vaya detrás.
//
// Only the index stays in memory (each record's key, place and size); a translation is read from the file when it's
// asked for, and checked then. Read whole into RAM it was capped at 128 MB, and MH Rise's compute shaders alone, built
// ahead by the warm-up (program.cpp), are some 200 MB of SPIR-V. What's added and not written yet is kept in memory
// until it is.
//
// Formato (little endian): cabecera de 32 bytes "NVSPIRV1", u32 formato, u32 0, u64 huella del traductor, u64 0;
// después registros: u32 'SPVR', u32 bytes, u64 clave.a, u64 clave.b, u64 FNV-1a de los bytes, y los bytes (serialize).

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "nvn_shader.h"

namespace nvn::spirv_cache {

struct Key {
    uint64_t a = 0, b = 0;
    bool operator==(const Key& o) const { return a == o.a && b == o.b; }
};

struct KeyHash {
    size_t operator()(const Key& k) const { return static_cast<size_t>(k.a ^ (k.b * 0x9E3779B97F4A7C15ULL)); }
};

// Dos hashes de 64 bits distintos (FNV-1a y uno de multiplicar y rotar): 128 bits de clave.
class Hasher {
public:
    void bytes(const void* data, size_t size);
    // Solo enteros (sin relleno).
    void u32(uint32_t v) { bytes(&v, sizeof v); }
    void u64(uint64_t v) { bytes(&v, sizeof v); }
    Key key() const { return {a_, b_}; }

private:
    uint64_t a_ = 0xcbf29ce484222325ULL, b_ = 0x6a09e667f3bcc909ULL;
};

// Translated ⇄ bytes (sin el texto de error: solo se guardan traducciones buenas).
void serialize(const nvnshader::Translated& t, std::vector<uint8_t>& out);
bool deserialize(const uint8_t* data, size_t size, nvnshader::Translated& out);

// spirv.bin has no size limit of its own: every shader translated is kept, so none is translated twice (a stutter). Its
// RAM is only the index (some 50 bytes a shader), so what it takes is storage, and it stops growing while the storage
// it's on has less than kMinFreeBytes free (looked at every 16 MB written; it carries on once there's room again).
// kMaxFileBytes is only a backstop, far past what the game's shaders come to (every one of them, both packs warmed,
// is around a couple of GB), against something writing new keys without end.
constexpr uint64_t kMinFreeBytes = 2ull << 30;
constexpr uint64_t kMaxFileBytes = 16ull << 30;

class Cache {
public:
    Cache() = default;
    ~Cache();
    Cache(const Cache&) = delete;
    Cache& operator=(const Cache&) = delete;

    // Empieza a leer el fichero en un hilo propio, que después escribe lo nuevo. Solo cuenta la primera llamada.
    // legacy: where an earlier build kept it (the shared data folder, a FUSE mount); if there is one there and none at `path`, it
    // is moved to `path` first (on the same thread, before the index is read) and the old one removed.
    // key_version: what the keys mean (program.cpp's kKeyVersion). A file from another build (translator) with the same
    // key_version is kept as <path>.prev and still answers find() until its shaders are translated again (drop_previous).
    void open(const std::string& path, uint64_t build, const std::string& legacy = {}, uint32_t key_version = 0);
    // La traducción con esa clave. Si el fichero aún se está leyendo, la primera vez espera como mucho 500 ms (una SD
    // atascada no para el frame más).
    bool find(const Key& key, nvnshader::Translated& out);
    // The warm-up has translated everything again with this translator: <path>.prev is let go
    void drop_previous();
    // A la memoria y, si hay fichero, a la cola para añadirla (si no estaba ya en él).
    void insert(const Key& key, const nvnshader::Translated& t);
    // Espera a que el fichero esté leído (el precalentado de pipelines lo necesita entero). false si la caché no se abrió
    // o no terminó a tiempo.
    bool wait_loaded(std::chrono::milliseconds timeout);

    struct Stats {
        size_t loaded = 0;     // registros leídos del fichero
        size_t hits = 0;       // find que encontró
        size_t inserted = 0;   // insert nuevos
        size_t written = 0;    // registros añadidos al fichero
        uint64_t file_bytes = 0;
        bool full = false;     // the last record wasn't written: the storage is short (kMinFreeBytes) or the backstop
        bool rebuilt = false;  // el fichero no valía (otro traductor, otro formato o roto): se vació
        bool cut = false;      // tenía un final roto: se cortó
        size_t previous = 0;       // translations in <path>.prev (the previous translator's), still used
        size_t previous_hits = 0;  // find that took one of them
    };
    Stats stats();
    // Pruebas: espera a que se haya leído el fichero y escrito todo lo pendiente.
    void wait_idle();

private:
    void migrate_legacy();
    void load();
    void write_loop();

    std::mutex mutex_;
    std::condition_variable cv_;
    void load_previous();
    bool read_record(int fd, uint64_t offset, uint32_t length, nvnshader::Translated& out);
    std::unordered_map<Key, std::pair<uint64_t, uint32_t>, KeyHash> index_;  // on disk: the payload's offset, size
    std::unordered_map<Key, std::pair<uint64_t, uint32_t>, KeyHash> previous_;  // the same, in <path>.prev
    int previous_fd_ = -1;
    uint32_t key_version_ = 0;
    std::unordered_map<Key, std::vector<uint8_t>, KeyHash> pending_;        // added, not written (yet, or ever)
    std::deque<Key> queue_;
    bool opened_ = false, loaded_ = false, gave_up_ = false, stop_ = false, writing_ = false;
    int fd_ = -1, read_fd_ = -1;  // (read_fd_ stays open while the writer may give up on fd_)
    uint64_t file_bytes_ = 0, build_ = 0;
    std::string path_, legacy_;
    std::thread thread_;
    Stats stats_;
};

// La del proceso (no se destruye nunca).
Cache& global();

// This thread wants only the current translator's output (the warm-up's workers, which redo the previous one's)
bool& fresh_only_here();


}  // namespace nvn::spirv_cache
