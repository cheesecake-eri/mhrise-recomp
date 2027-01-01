// SPDX-License-Identifier: GPL-3.0-or-later
// Caché de traducciones Maxwell → SPIR-V (ver spirv_cache.h).

#include "nnsdk/nvn/spirv_cache.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>

#include "nnsdk/nvn/nvn.h"

namespace nvn::spirv_cache {

namespace {

constexpr char kMagic[8] = {'N', 'V', 'S', 'P', 'I', 'R', 'V', '1'};
constexpr uint32_t kFormat = 1;
constexpr uint32_t kRecordMagic = 0x52565053;  // "SPVR"
constexpr size_t kHeaderSize = 32, kRecordHeader = 32;
constexpr uint32_t kResourceWords = 18;      // campos de un Resource (con uno de reserva)

uint64_t fnv(const uint8_t* p, size_t n) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t k = 0; k < n; k++) h = (h ^ p[k]) * 0x100000001b3ULL;
    return h;
}

struct Out {
    std::vector<uint8_t>& v;
    void put(const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        v.insert(v.end(), b, b + n);
    }
    void u32(uint32_t x) { put(&x, 4); }
    void u64(uint64_t x) { put(&x, 8); }
};

struct In {
    const uint8_t* p;
    size_t n;
    bool ok = true;
    bool get(void* dst, size_t size) {
        if (!ok || size > n) return ok = false;
        memcpy(dst, p, size);
        p += size;
        n -= size;
        return true;
    }
    uint32_t u32() {
        uint32_t x = 0;
        get(&x, 4);
        return x;
    }
    uint64_t u64() {
        uint64_t x = 0;
        get(&x, 8);
        return x;
    }
};

bool read_all(int fd, uint8_t* p, size_t n, off_t offset) {
    while (n) {
        const ssize_t r = pread(fd, p, n, offset);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        p += r, n -= static_cast<size_t>(r), offset += r;
    }
    return true;
}

bool write_all(int fd, const uint8_t* p, size_t n, off_t offset) {
    while (n) {
        const ssize_t w = pwrite(fd, p, n, offset);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) return false;
        p += w, n -= static_cast<size_t>(w), offset += w;
    }
    return true;
}

}  // namespace

void Hasher::bytes(const void* data, size_t size) {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t a = a_, b = b_;
    for (size_t k = 0; k < size; k++) {
        a = (a ^ p[k]) * 0x100000001b3ULL;
        b = (b ^ p[k]) * 0x9E3779B97F4A7C15ULL;
        b = (b << 27) | (b >> 37);
    }
    a_ = a, b_ = b;
}

void serialize(const nvnshader::Translated& t, std::vector<uint8_t>& out) {
    out.clear();
    out.reserve(t.spirv.size() * 4 + t.resources.size() * kResourceWords * 4 + 160);
    Out o{out};
    o.u32(static_cast<uint32_t>(t.stage));
    o.u32(static_cast<uint32_t>(t.spirv.size()));
    o.put(t.spirv.data(), t.spirv.size() * sizeof(uint32_t));
    o.u32(static_cast<uint32_t>(t.resources.size()));
    for (const nvnshader::Resource& r : t.resources) {
        const uint32_t w[kResourceWords] = {static_cast<uint32_t>(r.kind), r.binding, r.cbuf_index, r.cbuf_offset,
                                            r.texture_type, r.is_depth, r.is_written, r.has_secondary,
                                            r.secondary_cbuf_index, r.secondary_cbuf_offset, r.shift_left,
                                            r.secondary_shift_left, r.count, r.size_shift, r.handle_and_mask, r.handle_or,
                                            r.set, 0};
        o.put(w, sizeof w);
    }
    o.u32(t.constant_buffer_mask);
    o.put(t.constant_buffer_used, sizeof t.constant_buffer_used);
    o.u64(t.input_generics);
    o.u64(t.output_generics);
    o.u32(t.color_outputs);
    o.u32(t.has_brx);
    o.u32(t.has_bindless_set);
    o.u32(static_cast<uint32_t>(t.conditional_barriers));
}

bool deserialize(const uint8_t* data, size_t size, nvnshader::Translated& t) {
    t = {};
    In in{data, size};
    const uint32_t stage = in.u32();
    if (stage > static_cast<uint32_t>(nvnshader::Stage::Compute)) return false;
    t.stage = static_cast<nvnshader::Stage>(stage);
    const uint32_t words = in.u32();
    if (!in.ok || words > in.n / 4) return false;
    t.spirv.resize(words);
    in.get(t.spirv.data(), words * sizeof(uint32_t));
    const uint32_t count = in.u32();
    if (!in.ok || count > in.n / (kResourceWords * 4)) return false;
    t.resources.resize(count);
    for (nvnshader::Resource& r : t.resources) {
        uint32_t w[kResourceWords];
        in.get(w, sizeof w);
        if (w[0] > nvnshader::Resource::Image) return false;
        r.kind = static_cast<nvnshader::Resource::Kind>(w[0]);
        r.binding = w[1], r.cbuf_index = w[2], r.cbuf_offset = w[3], r.texture_type = w[4];
        r.is_depth = w[5] != 0, r.is_written = w[6] != 0, r.has_secondary = w[7] != 0;
        r.secondary_cbuf_index = w[8], r.secondary_cbuf_offset = w[9], r.shift_left = w[10], r.secondary_shift_left = w[11];
        r.count = w[12], r.size_shift = w[13], r.handle_and_mask = w[14], r.handle_or = w[15], r.set = w[16];
    }
    t.constant_buffer_mask = in.u32();
    in.get(t.constant_buffer_used, sizeof t.constant_buffer_used);
    t.input_generics = in.u64();
    t.output_generics = in.u64();
    t.color_outputs = in.u32();
    t.has_brx = in.u32() != 0;
    t.has_bindless_set = in.u32() != 0;
    t.conditional_barriers = static_cast<int>(in.u32());
    // SPIR-V de verdad (número mágico) y nada sobrante.
    return in.ok && in.n == 0 && t.spirv.size() >= 5 && t.spirv[0] == 0x07230203;
}

Cache::~Cache() {
    {
        std::lock_guard lock(mutex_);
        stop_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
    if (fd_ >= 0 && fd_ != read_fd_) close(fd_);
    if (read_fd_ >= 0) close(read_fd_);
    if (previous_fd_ >= 0) close(previous_fd_);
}

bool& fresh_only_here() {
    thread_local bool fresh = false;
    return fresh;
}

void Cache::open(const std::string& path, uint64_t build, const std::string& legacy, uint32_t key_version) {
    std::lock_guard lock(mutex_);
    if (opened_) return;
    opened_ = true;
    path_ = path;
    legacy_ = legacy;
    build_ = build;
    key_version_ = key_version;
    thread_ = std::thread([this] {
        migrate_legacy();
        load();
        write_loop();
    });
}

// The file an earlier build kept in the shared data folder, moved to the app's own storage (path_). Only when there is
// none yet at path_; only when it is this translator's (a file from another one would be emptied by load() anyway: removed,
// not copied); only with room for the copy (the free space it needs plus kMinFreeBytes, or it stays where it is and the
// cache starts over). Copied in 1 MB steps to path_.moving and renamed over only when all of it arrived (rename can't
// cross file systems), so a stop halfway leaves the old one whole and the next start tries again.
void Cache::migrate_legacy() {
    if (legacy_.empty() || legacy_ == path_ || access(path_.c_str(), F_OK) == 0) return;
    const int in = ::open(legacy_.c_str(), O_RDONLY | O_CLOEXEC);
    if (in < 0) return;
    struct stat st {};
    uint8_t header[kHeaderSize] = {};
    uint32_t format = 0;
    uint64_t build = 0;
    const bool readable = fstat(in, &st) == 0 && static_cast<uint64_t>(st.st_size) >= kHeaderSize &&
                          read_all(in, header, kHeaderSize, 0);
    if (readable) {
        memcpy(&format, header + 8, 4);
        memcpy(&build, header + 16, 8);
    }
    if (!readable || memcmp(header, kMagic, 8) != 0 || format != kFormat || build != build_) {
        close(in);
        unlink(legacy_.c_str());  // another translator's (or broken): the load would empty it
        NVN_LOG("caché de SPIR-V: la antigua %s era de otro traductor o estaba rota, borrada\n", legacy_.c_str());
        return;
    }
    const uint64_t size = static_cast<uint64_t>(st.st_size);
    struct statvfs fs {};
    const std::string dir = path_.substr(0, path_.rfind('/'));
    if (statvfs(dir.c_str(), &fs) == 0 &&
        static_cast<uint64_t>(fs.f_bavail) * fs.f_frsize < size + kMinFreeBytes) {
        close(in);
        NVN_LOG("caché de SPIR-V: no hay sitio en %s para mover la de %llu MB; empieza de cero allí\n", dir.c_str(),
                static_cast<unsigned long long>(size >> 20));
        return;
    }
    const auto start = std::chrono::steady_clock::now();
    const std::string tmp = path_ + ".moving";
    const int out = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0666);
    bool ok = out >= 0;
    std::vector<uint8_t> buf(1 << 20);
    for (uint64_t at = 0; ok && at < size;) {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(buf.size(), size - at));
        ok = read_all(in, buf.data(), n, static_cast<off_t>(at)) && write_all(out, buf.data(), n, static_cast<off_t>(at));
        at += n;
    }
    close(in);
    if (out >= 0) {
        ok = ok && fsync(out) == 0;
        close(out);
    }
    if (ok && rename(tmp.c_str(), path_.c_str()) == 0) {
        unlink(legacy_.c_str());
        NVN_LOG("caché de SPIR-V: movida de %s a %s (%llu MB, %lld ms)\n", legacy_.c_str(), path_.c_str(),
                static_cast<unsigned long long>(size >> 20),
                static_cast<long long>(
                    std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count()));
    } else {
        unlink(tmp.c_str());
        NVN_LOG("caché de SPIR-V: no se pudo mover la de %s (%s); empieza de cero en %s\n", legacy_.c_str(), strerror(errno),
                path_.c_str());
    }
}

// The index: each record's header in turn, skipping its payload (its sum is checked when it's read). A header that
// doesn't fit, or a payload past the end (the process died writing it), ends the file there.
void Cache::load() {
    const auto start = std::chrono::steady_clock::now();
    int fd = ::open(path_.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0666);
    struct stat st {};
    const uint64_t size = fd >= 0 && fstat(fd, &st) == 0 ? static_cast<uint64_t>(st.st_size) : 0;
    uint64_t valid = 0;
    bool rebuilt = false, cut = false;
    std::unordered_map<Key, std::pair<uint64_t, uint32_t>, KeyHash> found;
    uint8_t header[kHeaderSize] = {};
    if (size >= kHeaderSize && read_all(fd, header, kHeaderSize, 0)) {
        uint32_t format = 0;
        uint64_t build = 0;
        memcpy(&format, header + 8, 4);
        memcpy(&build, header + 16, 8);
        if (memcmp(header, kMagic, 8) == 0 && format == kFormat && build == build_) valid = kHeaderSize;
        // Another translator's file whose keys mean the same (kKeyVersion; 0: written before it was recorded): kept as
        // <path>.prev instead of emptied, unless the .prev there already is the bigger one (an upgrade cut short)
        uint32_t keys = 0;
        memcpy(&keys, header + 12, 4);
        if (valid && keys == 0 && key_version_)  // (written before the key version was recorded: recorded now)
            write_all(fd, reinterpret_cast<const uint8_t*>(&key_version_), 4, 12);
        if (!valid && memcmp(header, kMagic, 8) == 0 && format == kFormat && size > kHeaderSize &&
            (keys == key_version_ || keys == 0)) {
            const std::string prev = path_ + ".prev";
            struct stat ps {};
            if (stat(prev.c_str(), &ps) != 0 || static_cast<uint64_t>(ps.st_size) <= size) {
                close(fd);
                if (rename(path_.c_str(), prev.c_str()) == 0)
                    NVN_LOG("caché de SPIR-V: a new translator; the old one's %llu MB stay in use as %s until each "
                            "shader is translated again\n", static_cast<unsigned long long>(size >> 20), prev.c_str());
                fd = ::open(path_.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0666);
            }
        }
    }
    if (valid) {
        std::vector<uint8_t> buffer(1 << 20);  // headers read through a window, not one pread each
        uint64_t window = 0, window_size = 0;
        while (valid + kRecordHeader <= size) {
            if (valid < window || valid + kRecordHeader > window + window_size) {
                window = valid;
                window_size = std::min<uint64_t>(buffer.size(), size - valid);
                if (!read_all(fd, buffer.data(), static_cast<size_t>(window_size), static_cast<off_t>(window))) break;
            }
            const uint8_t* h = buffer.data() + (valid - window);
            uint32_t magic, length;
            Key key;
            memcpy(&magic, h, 4);
            memcpy(&length, h + 4, 4);
            memcpy(&key.a, h + 8, 8);
            memcpy(&key.b, h + 16, 8);
            if (magic != kRecordMagic || length > size - valid - kRecordHeader) break;
            found[key] = {valid + kRecordHeader, length};  // (a later record of the same key wins)
            valid += kRecordHeader + length;
        }
        cut = valid < size;
        if (cut && ftruncate(fd, static_cast<off_t>(valid)) != 0) valid = 0;  // couldn't: from scratch
    }
    if (!valid && fd >= 0) {  // empty, from another translator or broken: from scratch
        rebuilt = size > 0;
        found.clear();
        memset(header, 0, sizeof header);
        memcpy(header, kMagic, 8);
        memcpy(header + 8, &kFormat, 4);
        memcpy(header + 12, &key_version_, 4);
        memcpy(header + 16, &build_, 8);
        if (ftruncate(fd, 0) == 0 && write_all(fd, header, sizeof header, 0)) valid = kHeaderSize;
    }
    if (!valid && fd >= 0) close(fd), fd = -1;
    const size_t loaded = found.size();
    {
        std::lock_guard lock(mutex_);
        for (auto& [key, place] : found) index_.try_emplace(key, place);
        fd_ = read_fd_ = fd;
        file_bytes_ = valid;
        stats_.loaded = loaded;
        stats_.rebuilt = rebuilt;
        stats_.cut = cut;
        stats_.file_bytes = valid;
        loaded_ = true;
    }
    load_previous();
    cv_.notify_all();
    NVN_LOG("caché de SPIR-V: %zu traducciones en %s (%llu MB%s%s), índice en %lld ms\n", loaded, path_.c_str(),
            static_cast<unsigned long long>(valid >> 20), rebuilt ? ", rehecha: otro traductor o rota" : "",
            cut ? ", final roto cortado" : "",
            static_cast<long long>(
                std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count()));
}

void Cache::write_loop() {
    std::vector<uint8_t> record;
    bool full_logged = false;
    // The storage's free space, looked at again every 16 MB of records (statvfs: a few µs)
    uint64_t since_check = 0;
    bool short_of_room = false, checked = false;
    auto room = [&](uint64_t size) {
        since_check += size;
        if (!checked || since_check >= (16ull << 20)) {
            struct statvfs fs {};
            const bool was = short_of_room;
            short_of_room = statvfs(path_.c_str(), &fs) == 0 &&
                            static_cast<uint64_t>(fs.f_bavail) * fs.f_frsize < kMinFreeBytes;
            if (was && !short_of_room) full_logged = false;  // (room again: said again if it runs short again)
            checked = true, since_check = 0;
        }
        return !short_of_room;
    };
    std::unique_lock lock(mutex_);
    for (;; cv_.notify_all()) {  // wait_idle mira la cola
        cv_.wait(lock, [this] { return stop_ || !queue_.empty(); });
        if (queue_.empty()) return;  // stop_
        const Key key = queue_.front();
        queue_.pop_front();
        const auto it = pending_.find(key);
        if (fd_ < 0 || it == pending_.end() || index_.count(key)) continue;
        const uint64_t size = kRecordHeader + it->second.size();
        if (file_bytes_ + size > kMaxFileBytes || !room(size)) {
            if (!full_logged)
                NVN_LOG("caché de SPIR-V: %s at %llu MB, %s: what's new stays in memory only\n", path_.c_str(),
                        static_cast<unsigned long long>(file_bytes_ >> 20),
                        short_of_room ? "the storage has less than 2 GB free" : "its backstop size");
            full_logged = true;
            stats_.full = true;
            continue;
        }
        writing_ = true;
        const uint64_t offset = file_bytes_;
        const int fd = fd_;
        const uint32_t magic = kRecordMagic, length = static_cast<uint32_t>(it->second.size());
        const uint64_t sum = fnv(it->second.data(), it->second.size());
        record.resize(static_cast<size_t>(size));
        memcpy(record.data(), &magic, 4);
        memcpy(record.data() + 4, &length, 4);
        memcpy(record.data() + 8, &key.a, 8);
        memcpy(record.data() + 16, &key.b, 8);
        memcpy(record.data() + 24, &sum, 8);
        memcpy(record.data() + kRecordHeader, it->second.data(), it->second.size());  // (only this thread erases it)
        lock.unlock();
        const bool ok = write_all(fd, record.data(), record.size(), static_cast<off_t>(offset));
        lock.lock();
        writing_ = false;
        if (ok) {
            file_bytes_ = offset + size;
            stats_.file_bytes = file_bytes_;
            stats_.full = false;
            stats_.written++;
            index_[key] = {offset + kRecordHeader, length};
            pending_.erase(key);
        } else {
            // A medias: lo que haya quedado se descarta al leer (cabecera que no cabe o suma que no cuadra); no se
            // escribe detrás, y lo que no se escribió sigue en memoria.
            NVN_LOG("caché de SPIR-V: no se pudo escribir en %s (%s); sigue solo en memoria\n", path_.c_str(),
                    strerror(errno));
            fd_ = -1;
        }
    }
}

bool Cache::find(const Key& key, nvnshader::Translated& out) {
    std::unique_lock lock(mutex_);
    if (opened_ && !loaded_ && !gave_up_ &&
        !cv_.wait_for(lock, std::chrono::milliseconds(500), [this] { return loaded_; }))
        gave_up_ = true;
    if (const auto it = pending_.find(key); it != pending_.end()) {
        if (!deserialize(it->second.data(), it->second.size(), out)) return false;
        stats_.hits++;
        return true;
    }
    const auto it = index_.find(key);
    if (it == index_.end() || read_fd_ < 0) {
        // Not this translator's yet: the previous one's, if it has it (not for the warm-up, which is redoing them)
        if (fresh_only_here() || previous_fd_ < 0) return false;
        const auto old = previous_.find(key);
        if (old == previous_.end()) return false;
        const auto [offset, length] = old->second;
        const int fd = previous_fd_;  // (closed only by drop_previous, once the warm-up is through)
        lock.unlock();
        const bool ok = read_record(fd, offset, length, out);
        lock.lock();
        if (!ok) {
            previous_.erase(key);
            return false;
        }
        stats_.hits++;
        stats_.previous_hits++;
        return true;
    }
    const uint64_t offset = it->second.first;
    const uint32_t length = it->second.second;
    const int fd = read_fd_;
    lock.unlock();
    const bool ok = read_record(fd, offset, length, out);
    lock.lock();
    if (!ok) {  // a broken record: forgotten, so a new translation of it is written again
        if (const auto again = index_.find(key); again != index_.end() && again->second.first == offset) index_.erase(again);
        return false;
    }
    stats_.hits++;
    return true;
}

bool Cache::read_record(int fd, uint64_t offset, uint32_t length, nvnshader::Translated& out) {
    // Una sola lectura (suma de 8 bytes + datos, contiguos): en el almacenamiento compartido (FUSE) cada llamada cuesta.
    std::vector<uint8_t> bytes(static_cast<size_t>(length) + 8);
    uint64_t sum = 0;
    return read_all(fd, bytes.data(), bytes.size(), static_cast<off_t>(offset - 8)) &&
           (memcpy(&sum, bytes.data(), 8), fnv(bytes.data() + 8, length) == sum) &&
           deserialize(bytes.data() + 8, length, out);
}

// <path>.prev: the index of the previous translator's file (left there by load() on an upgrade), read-only. Its records
// answer find() for shaders this translator hasn't redone yet, so a translator change costs no new preparation before
// playing: the warm-up redoes them in the background and lets the file go at the end (drop_previous), as Peanuts'
// in-place shader upgrade does. A kKeyVersion change still starts over (its keys mean something else).
void Cache::load_previous() {
    const std::string prev = path_ + ".prev";
    const int fd = ::open(prev.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return;
    struct stat st {};
    uint8_t header[kHeaderSize] = {};
    uint32_t format = 0, keys = 0;
    const uint64_t size = fstat(fd, &st) == 0 ? static_cast<uint64_t>(st.st_size) : 0;
    const bool readable = size >= kHeaderSize && read_all(fd, header, kHeaderSize, 0);
    if (readable) {
        memcpy(&format, header + 8, 4);
        memcpy(&keys, header + 12, 4);
    }
    if (!readable || memcmp(header, kMagic, 8) != 0 || format != kFormat || (keys != key_version_ && keys != 0)) {
        close(fd);
        unlink(prev.c_str());  // broken, or keys that mean something else now: of no use
        NVN_LOG("caché de SPIR-V: %s was broken or had keys of another kind, deleted\n", prev.c_str());
        return;
    }
    std::unordered_map<Key, std::pair<uint64_t, uint32_t>, KeyHash> found;
    std::vector<uint8_t> buffer(1 << 20);
    uint64_t at = kHeaderSize, window = 0, window_size = 0;
    while (at + kRecordHeader <= size) {
        if (at < window || at + kRecordHeader > window + window_size) {
            window = at;
            window_size = std::min<uint64_t>(buffer.size(), size - at);
            if (!read_all(fd, buffer.data(), static_cast<size_t>(window_size), static_cast<off_t>(window))) break;
        }
        const uint8_t* h = buffer.data() + (at - window);
        uint32_t magic, length;
        Key key;
        memcpy(&magic, h, 4);
        memcpy(&length, h + 4, 4);
        memcpy(&key.a, h + 8, 8);
        memcpy(&key.b, h + 16, 8);
        if (magic != kRecordMagic || length > size - at - kRecordHeader) break;
        found[key] = {at + kRecordHeader, length};
        at += kRecordHeader + length;
    }
    NVN_LOG("caché de SPIR-V: %zu translations of the previous translator in %s, used until redone\n", found.size(),
            prev.c_str());
    std::lock_guard lock(mutex_);
    previous_ = std::move(found);
    previous_fd_ = fd;
    stats_.previous = previous_.size();
}

void Cache::drop_previous() {
    {
        std::lock_guard lock(mutex_);
        if (previous_fd_ < 0) return;
        close(previous_fd_);
        previous_fd_ = -1;
        previous_.clear();
        stats_.previous = 0;
    }
    unlink((path_ + ".prev").c_str());
    NVN_LOG("caché de SPIR-V: every shader translated again by this translator, the previous one's file deleted\n");
}

void Cache::insert(const Key& key, const nvnshader::Translated& t) {
    std::vector<uint8_t> bytes;
    serialize(t, bytes);
    {
        std::lock_guard lock(mutex_);
        if (index_.count(key) || pending_.count(key)) return;
        stats_.inserted++;
        pending_.emplace(key, std::move(bytes));
        if (opened_) queue_.push_back(key);
    }
    cv_.notify_all();
}

bool Cache::wait_loaded(std::chrono::milliseconds timeout) {
    std::unique_lock lock(mutex_);
    return opened_ && cv_.wait_for(lock, timeout, [this] { return loaded_; });
}

Cache::Stats Cache::stats() {
    std::lock_guard lock(mutex_);
    return stats_;
}

void Cache::wait_idle() {
    std::unique_lock lock(mutex_);
    cv_.wait(lock, [this] { return !opened_ || (loaded_ && queue_.empty() && !writing_); });
}

Cache& global() {
    static Cache* cache = new Cache;
    return *cache;
}

}  // namespace nvn::spirv_cache
