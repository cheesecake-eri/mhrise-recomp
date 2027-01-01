#pragma once
// The part of Android's media NDK that nnsdk/movie.cpp and movie_ff.cpp use. The extractor opens nothing, so movie.cpp
// takes its FFmpeg demuxer and its FFmpeg H.264 decoder, and the codec here only decodes the AAC tracks (ndk_media.cpp).

#include <cstddef>
#include <cstdint>
#include <sys/types.h>

enum media_status_t {
    AMEDIA_OK = 0,
    AMEDIA_ERROR_UNKNOWN = -10000,
    AMEDIA_ERROR_MALFORMED = -10001,
    AMEDIA_ERROR_UNSUPPORTED = -10002,
    AMEDIA_ERROR_IO = -10009,
    AMEDIA_ERROR_WOULD_BLOCK = -10010,
    AMEDIA_ERROR_END_OF_STREAM = -10011,
};

struct AMediaFormat;
AMediaFormat* AMediaFormat_new();
void AMediaFormat_delete(AMediaFormat* f);
media_status_t AMediaFormat_copy(AMediaFormat* to, AMediaFormat* from);
const char* AMediaFormat_toString(AMediaFormat* f);
bool AMediaFormat_getInt32(AMediaFormat* f, const char* key, int32_t* out);
bool AMediaFormat_getInt64(AMediaFormat* f, const char* key, int64_t* out);
bool AMediaFormat_getString(AMediaFormat* f, const char* key, const char** out);
bool AMediaFormat_getBuffer(AMediaFormat* f, const char* key, void** data, size_t* size);
bool AMediaFormat_getRect(AMediaFormat* f, const char* key, int32_t* left, int32_t* top, int32_t* right, int32_t* bottom);
void AMediaFormat_setInt32(AMediaFormat* f, const char* key, int32_t v);
void AMediaFormat_setInt64(AMediaFormat* f, const char* key, int64_t v);
void AMediaFormat_setString(AMediaFormat* f, const char* key, const char* v);
void AMediaFormat_setBuffer(AMediaFormat* f, const char* key, const void* data, size_t size);
#define AMEDIAFORMAT_KEY_CHANNEL_COUNT "channel-count"
#define AMEDIAFORMAT_KEY_DURATION "durationUs"
#define AMEDIAFORMAT_KEY_FRAME_RATE "frame-rate"
#define AMEDIAFORMAT_KEY_HEIGHT "height"
#define AMEDIAFORMAT_KEY_MAX_INPUT_SIZE "max-input-size"
#define AMEDIAFORMAT_KEY_MIME "mime"
#define AMEDIAFORMAT_KEY_SAMPLE_RATE "sample-rate"
#define AMEDIAFORMAT_KEY_STRIDE "stride"
#define AMEDIAFORMAT_KEY_WIDTH "width"

struct AMediaDataSource;
AMediaDataSource* AMediaDataSource_new();
void AMediaDataSource_delete(AMediaDataSource* s);
void AMediaDataSource_setUserdata(AMediaDataSource* s, void* user);
void AMediaDataSource_setReadAt(AMediaDataSource* s, ssize_t (*read_at)(void*, off64_t, void*, size_t));
void AMediaDataSource_setGetSize(AMediaDataSource* s, ssize_t (*get_size)(void*));
void AMediaDataSource_setClose(AMediaDataSource* s, void (*close)(void*));

struct AMediaExtractor;
enum SeekMode { AMEDIAEXTRACTOR_SEEK_PREVIOUS_SYNC, AMEDIAEXTRACTOR_SEEK_NEXT_SYNC };
AMediaExtractor* AMediaExtractor_new();
media_status_t AMediaExtractor_delete(AMediaExtractor* ex);
media_status_t AMediaExtractor_setDataSource(AMediaExtractor* ex, const char* path);
media_status_t AMediaExtractor_setDataSourceCustom(AMediaExtractor* ex, AMediaDataSource* source);
size_t AMediaExtractor_getTrackCount(AMediaExtractor* ex);
AMediaFormat* AMediaExtractor_getTrackFormat(AMediaExtractor* ex, size_t track);
media_status_t AMediaExtractor_selectTrack(AMediaExtractor* ex, size_t track);
media_status_t AMediaExtractor_unselectTrack(AMediaExtractor* ex, size_t track);
ssize_t AMediaExtractor_readSampleData(AMediaExtractor* ex, uint8_t* out, size_t capacity);
ssize_t AMediaExtractor_getSampleSize(AMediaExtractor* ex);
int AMediaExtractor_getSampleTrackIndex(AMediaExtractor* ex);
int64_t AMediaExtractor_getSampleTime(AMediaExtractor* ex);
media_status_t AMediaExtractor_getSampleFormat(AMediaExtractor* ex, AMediaFormat* out);
bool AMediaExtractor_advance(AMediaExtractor* ex);
media_status_t AMediaExtractor_seekTo(AMediaExtractor* ex, int64_t time_us, SeekMode mode);

struct AMediaCodec;
struct AMediaCodecBufferInfo {
    int32_t offset, size;
    int64_t presentationTimeUs;
    uint32_t flags;
};
struct AMediaCodecOnAsyncNotifyCallback {
    void (*onAsyncInputAvailable)(AMediaCodec*, void* user, int32_t index);
    void (*onAsyncOutputAvailable)(AMediaCodec*, void* user, int32_t index, AMediaCodecBufferInfo* info);
    void (*onAsyncFormatChanged)(AMediaCodec*, void* user, AMediaFormat* format);
    void (*onAsyncError)(AMediaCodec*, void* user, media_status_t error, int32_t action, const char* detail);
};
AMediaCodec* AMediaCodec_createDecoderByType(const char* mime);
media_status_t AMediaCodec_delete(AMediaCodec* c);
media_status_t AMediaCodec_configure(AMediaCodec* c, const AMediaFormat* f, void* surface, void* crypto, uint32_t flags);
media_status_t AMediaCodec_setAsyncNotifyCallback(AMediaCodec* c, AMediaCodecOnAsyncNotifyCallback callback, void* user);
media_status_t AMediaCodec_start(AMediaCodec* c);
media_status_t AMediaCodec_stop(AMediaCodec* c);
media_status_t AMediaCodec_flush(AMediaCodec* c);
uint8_t* AMediaCodec_getInputBuffer(AMediaCodec* c, size_t index, size_t* capacity);
uint8_t* AMediaCodec_getOutputBuffer(AMediaCodec* c, size_t index, size_t* capacity);
media_status_t AMediaCodec_queueInputBuffer(AMediaCodec* c, size_t index, off_t offset, size_t size, uint64_t time_us,
                                            uint32_t flags);
media_status_t AMediaCodec_releaseOutputBuffer(AMediaCodec* c, size_t index, bool render);
AMediaFormat* AMediaCodec_getOutputFormat(AMediaCodec* c);
media_status_t AMediaCodec_getName(AMediaCodec* c, char** name);
void AMediaCodec_releaseName(AMediaCodec* c, char* name);
