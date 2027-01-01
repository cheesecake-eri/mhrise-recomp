#include "linux/ndk_media.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <variant>
#include <vector>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/channel_layout.h>
#include <libavutil/mem.h>
#include <libswresample/swresample.h>
}

// ---- AMediaFormat ----

struct AMediaFormat {
    std::map<std::string, std::variant<int32_t, int64_t, std::string, std::vector<uint8_t>>> values;
    std::string text;  // what toString returned
};

namespace {

template <typename T>
T* find(AMediaFormat* f, const char* key) {
    const auto it = f->values.find(key);
    return it == f->values.end() ? nullptr : std::get_if<T>(&it->second);
}

}  // namespace

AMediaFormat* AMediaFormat_new() { return new AMediaFormat; }
void AMediaFormat_delete(AMediaFormat* f) { delete f; }
media_status_t AMediaFormat_copy(AMediaFormat* to, AMediaFormat* from) {
    to->values = from->values;
    return AMEDIA_OK;
}
const char* AMediaFormat_toString(AMediaFormat* f) {
    f->text.clear();
    for (const auto& [key, value] : f->values) f->text += key + " ";
    return f->text.c_str();
}
bool AMediaFormat_getInt32(AMediaFormat* f, const char* key, int32_t* out) {
    const auto* v = find<int32_t>(f, key);
    if (v) *out = *v;
    return v != nullptr;
}
bool AMediaFormat_getInt64(AMediaFormat* f, const char* key, int64_t* out) {
    const auto* v = find<int64_t>(f, key);
    if (v) *out = *v;
    return v != nullptr;
}
bool AMediaFormat_getString(AMediaFormat* f, const char* key, const char** out) {
    const auto* v = find<std::string>(f, key);
    if (v) *out = v->c_str();
    return v != nullptr;
}
bool AMediaFormat_getBuffer(AMediaFormat* f, const char* key, void** data, size_t* size) {
    auto* v = find<std::vector<uint8_t>>(f, key);
    if (v) *data = v->data(), *size = v->size();
    return v != nullptr;
}
bool AMediaFormat_getRect(AMediaFormat*, const char*, int32_t*, int32_t*, int32_t*, int32_t*) { return false; }
void AMediaFormat_setInt32(AMediaFormat* f, const char* key, int32_t v) { f->values[key] = v; }
void AMediaFormat_setInt64(AMediaFormat* f, const char* key, int64_t v) { f->values[key] = v; }
void AMediaFormat_setString(AMediaFormat* f, const char* key, const char* v) { f->values[key] = std::string(v); }
void AMediaFormat_setBuffer(AMediaFormat* f, const char* key, const void* data, size_t size) {
    const auto* p = static_cast<const uint8_t*>(data);
    f->values[key] = std::vector<uint8_t>(p, p + size);
}

// ---- AMediaDataSource, AMediaExtractor ----

struct AMediaDataSource {
    void* user = nullptr;
    void (*close)(void*) = nullptr;
};
struct AMediaExtractor {};

AMediaDataSource* AMediaDataSource_new() { return new AMediaDataSource; }
void AMediaDataSource_delete(AMediaDataSource* s) {
    if (s->close) s->close(s->user);
    delete s;
}
void AMediaDataSource_setUserdata(AMediaDataSource* s, void* user) { s->user = user; }
void AMediaDataSource_setReadAt(AMediaDataSource*, ssize_t (*)(void*, off64_t, void*, size_t)) {}
void AMediaDataSource_setGetSize(AMediaDataSource*, ssize_t (*)(void*)) {}
void AMediaDataSource_setClose(AMediaDataSource* s, void (*close)(void*)) { s->close = close; }

AMediaExtractor* AMediaExtractor_new() { return new AMediaExtractor; }
media_status_t AMediaExtractor_delete(AMediaExtractor* ex) {
    delete ex;
    return AMEDIA_OK;
}
media_status_t AMediaExtractor_setDataSource(AMediaExtractor*, const char*) { return AMEDIA_ERROR_UNSUPPORTED; }
media_status_t AMediaExtractor_setDataSourceCustom(AMediaExtractor*, AMediaDataSource*) { return AMEDIA_ERROR_UNSUPPORTED; }
size_t AMediaExtractor_getTrackCount(AMediaExtractor*) { return 0; }
AMediaFormat* AMediaExtractor_getTrackFormat(AMediaExtractor*, size_t) { return new AMediaFormat; }
media_status_t AMediaExtractor_selectTrack(AMediaExtractor*, size_t) { return AMEDIA_ERROR_UNSUPPORTED; }
media_status_t AMediaExtractor_unselectTrack(AMediaExtractor*, size_t) { return AMEDIA_ERROR_UNSUPPORTED; }
ssize_t AMediaExtractor_readSampleData(AMediaExtractor*, uint8_t*, size_t) { return -1; }
ssize_t AMediaExtractor_getSampleSize(AMediaExtractor*) { return -1; }
int AMediaExtractor_getSampleTrackIndex(AMediaExtractor*) { return -1; }
int64_t AMediaExtractor_getSampleTime(AMediaExtractor*) { return -1; }
media_status_t AMediaExtractor_getSampleFormat(AMediaExtractor*, AMediaFormat*) { return AMEDIA_ERROR_UNSUPPORTED; }
bool AMediaExtractor_advance(AMediaExtractor*) { return false; }
media_status_t AMediaExtractor_seekTo(AMediaExtractor*, int64_t, SeekMode) { return AMEDIA_ERROR_UNSUPPORTED; }

// ---- AMediaCodec: AAC to interleaved 16-bit PCM ----

namespace {

constexpr int kInputs = 4, kOutputs = 16;
constexpr size_t kInputCapacity = 256 << 10;  // the max-input-size that movie_ff.cpp gives the AAC tracks
constexpr uint32_t kEndOfStream = 4;          // AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM

struct Pcm {
    std::vector<uint8_t> bytes;
    int64_t time_us = 0;
    uint32_t flags = 0;
};

}  // namespace

struct AMediaCodec {
    std::mutex m;
    AMediaFormat format;
    AVCodecContext* ctx = nullptr;
    SwrContext* swr = nullptr;
    AVPacket* packet = av_packet_alloc();
    AVFrame* frame = av_frame_alloc();
    AMediaCodecOnAsyncNotifyCallback callback{};
    void* user = nullptr;
    std::vector<uint8_t> inputs[kInputs];
    Pcm outputs[kOutputs];
    bool busy[kOutputs] = {};
    std::deque<Pcm> pending;  // decoded with every output buffer taken

    ~AMediaCodec() {
        swr_free(&swr);
        av_frame_free(&frame);
        av_packet_free(&packet);
        avcodec_free_context(&ctx);
    }
};

namespace {

void decode(AMediaCodec& c, const uint8_t* data, size_t size, int64_t time_us) {
    c.packet->data = const_cast<uint8_t*>(data);
    c.packet->size = static_cast<int>(size);
    c.packet->pts = time_us;
    const int sent = avcodec_send_packet(c.ctx, data ? c.packet : nullptr);
    c.packet->data = nullptr;
    c.packet->size = 0;
    if (sent < 0 && sent != AVERROR_EOF) printf("[movie] AAC packet: error %d\n", sent);
    while (avcodec_receive_frame(c.ctx, c.frame) >= 0) {
        AVFrame* f = c.frame;
        if (!c.swr) {
            if (swr_alloc_set_opts2(&c.swr, &f->ch_layout, AV_SAMPLE_FMT_S16, f->sample_rate, &f->ch_layout,
                                    static_cast<AVSampleFormat>(f->format), f->sample_rate, 0, nullptr) < 0 ||
                swr_init(c.swr) < 0) {
                printf("[movie] AAC: no conversion to 16-bit PCM\n");
                swr_free(&c.swr);
                av_frame_unref(f);
                return;
            }
        }
        Pcm pcm;
        pcm.time_us = f->pts;
        pcm.bytes.resize(static_cast<size_t>(f->nb_samples) * f->ch_layout.nb_channels * sizeof(int16_t));
        uint8_t* out = pcm.bytes.data();
        swr_convert(c.swr, &out, f->nb_samples, const_cast<const uint8_t**>(f->extended_data), f->nb_samples);
        c.pending.push_back(std::move(pcm));
        av_frame_unref(f);
    }
}

// The callbacks go out without the lock: movie.cpp takes its own in them.
void deliver(AMediaCodec* c) {
    for (;;) {
        int slot = 0;
        AMediaCodecBufferInfo info{};
        {
            std::lock_guard lock(c->m);
            while (slot < kOutputs && c->busy[slot]) slot++;
            if (slot == kOutputs || c->pending.empty()) return;
            c->busy[slot] = true;
            c->outputs[slot] = std::move(c->pending.front());
            c->pending.pop_front();
            info = {0, static_cast<int32_t>(c->outputs[slot].bytes.size()), c->outputs[slot].time_us, c->outputs[slot].flags};
        }
        c->callback.onAsyncOutputAvailable(c, c->user, slot, &info);
    }
}

}  // namespace

AMediaCodec* AMediaCodec_createDecoderByType(const char* mime) {
    return strcmp(mime, "audio/mp4a-latm") == 0 ? new AMediaCodec : nullptr;
}
media_status_t AMediaCodec_delete(AMediaCodec* c) {
    delete c;
    return AMEDIA_OK;
}
media_status_t AMediaCodec_configure(AMediaCodec* c, const AMediaFormat* f, void*, void*, uint32_t) {
    c->format.values = f->values;
    const AVCodec* codec = avcodec_find_decoder(AV_CODEC_ID_AAC);
    c->ctx = codec ? avcodec_alloc_context3(codec) : nullptr;
    if (!c->ctx) return AMEDIA_ERROR_UNSUPPORTED;
    int32_t rate = 0, channels = 0;
    AMediaFormat_getInt32(&c->format, AMEDIAFORMAT_KEY_SAMPLE_RATE, &rate);
    AMediaFormat_getInt32(&c->format, AMEDIAFORMAT_KEY_CHANNEL_COUNT, &channels);
    c->ctx->sample_rate = rate;
    av_channel_layout_default(&c->ctx->ch_layout, channels);
    c->ctx->pkt_timebase = AVRational{1, 1'000'000};
    void* config = nullptr;
    size_t size = 0;
    if (AMediaFormat_getBuffer(&c->format, "csd-0", &config, &size)) {
        c->ctx->extradata = static_cast<uint8_t*>(av_mallocz(size + AV_INPUT_BUFFER_PADDING_SIZE));
        memcpy(c->ctx->extradata, config, size);
        c->ctx->extradata_size = static_cast<int>(size);
    }
    return avcodec_open2(c->ctx, codec, nullptr) < 0 ? AMEDIA_ERROR_UNSUPPORTED : AMEDIA_OK;
}
media_status_t AMediaCodec_setAsyncNotifyCallback(AMediaCodec* c, AMediaCodecOnAsyncNotifyCallback callback, void* user) {
    c->callback = callback;
    c->user = user;
    return AMEDIA_OK;
}
media_status_t AMediaCodec_start(AMediaCodec* c) {
    for (auto& input : c->inputs) input.resize(kInputCapacity);
    c->callback.onAsyncFormatChanged(c, c->user, &c->format);
    for (int i = 0; i < kInputs; i++) c->callback.onAsyncInputAvailable(c, c->user, i);
    return AMEDIA_OK;
}
media_status_t AMediaCodec_flush(AMediaCodec* c) {
    std::lock_guard lock(c->m);
    if (c->ctx) avcodec_flush_buffers(c->ctx);
    c->pending.clear();
    for (bool& b : c->busy) b = false;
    return AMEDIA_OK;
}
media_status_t AMediaCodec_stop(AMediaCodec* c) { return AMediaCodec_flush(c); }
uint8_t* AMediaCodec_getInputBuffer(AMediaCodec* c, size_t index, size_t* capacity) {
    if (index >= kInputs) return nullptr;
    *capacity = c->inputs[index].size();
    return c->inputs[index].data();
}
uint8_t* AMediaCodec_getOutputBuffer(AMediaCodec* c, size_t index, size_t* capacity) {
    if (index >= kOutputs) return nullptr;
    *capacity = c->outputs[index].bytes.size();
    return c->outputs[index].bytes.data();
}
media_status_t AMediaCodec_queueInputBuffer(AMediaCodec* c, size_t index, off_t offset, size_t size, uint64_t time_us,
                                            uint32_t flags) {
    if (index >= kInputs || static_cast<size_t>(offset) + size > c->inputs[index].size()) return AMEDIA_ERROR_UNKNOWN;
    {
        std::lock_guard lock(c->m);
        if (size) decode(*c, c->inputs[index].data() + offset, size, static_cast<int64_t>(time_us));
        if (flags & kEndOfStream) {
            decode(*c, nullptr, 0, 0);
            c->pending.push_back({{}, static_cast<int64_t>(time_us), kEndOfStream});
        }
    }
    deliver(c);
    c->callback.onAsyncInputAvailable(c, c->user, static_cast<int32_t>(index));
    return AMEDIA_OK;
}
media_status_t AMediaCodec_releaseOutputBuffer(AMediaCodec* c, size_t index, bool) {
    if (index >= kOutputs) return AMEDIA_ERROR_UNKNOWN;
    {
        std::lock_guard lock(c->m);
        c->busy[index] = false;
    }
    deliver(c);
    return AMEDIA_OK;
}
AMediaFormat* AMediaCodec_getOutputFormat(AMediaCodec* c) { return new AMediaFormat(c->format); }
media_status_t AMediaCodec_getName(AMediaCodec*, char** name) {
    *name = strdup("FFmpeg AAC");
    return AMEDIA_OK;
}
void AMediaCodec_releaseName(AMediaCodec*, char* name) { free(name); }
