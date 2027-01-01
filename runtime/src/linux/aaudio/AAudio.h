#pragma once
// The part of AAudio that nnsdk/audio.cpp uses, on SDL3 (aaudio.cpp).

#include <cstdint>

using aaudio_result_t = int32_t;
using aaudio_data_callback_result_t = int32_t;
constexpr aaudio_result_t AAUDIO_OK = 0, AAUDIO_ERROR_UNAVAILABLE = -889;
constexpr aaudio_data_callback_result_t AAUDIO_CALLBACK_RESULT_CONTINUE = 0;
constexpr int32_t AAUDIO_FORMAT_PCM_I16 = 1, AAUDIO_PERFORMANCE_MODE_LOW_LATENCY = 12;

struct AAudioStream;
struct AAudioStreamBuilder;
using AAudioStream_dataCallback = aaudio_data_callback_result_t (*)(AAudioStream*, void* user, void* audio, int32_t frames);
using AAudioStream_errorCallback = void (*)(AAudioStream*, void* user, aaudio_result_t error);

aaudio_result_t AAudio_createStreamBuilder(AAudioStreamBuilder** builder);
void AAudioStreamBuilder_setFormat(AAudioStreamBuilder* b, int32_t format);
void AAudioStreamBuilder_setChannelCount(AAudioStreamBuilder* b, int32_t channels);
void AAudioStreamBuilder_setSampleRate(AAudioStreamBuilder* b, int32_t rate);
void AAudioStreamBuilder_setPerformanceMode(AAudioStreamBuilder* b, int32_t mode);
void AAudioStreamBuilder_setDataCallback(AAudioStreamBuilder* b, AAudioStream_dataCallback callback, void* user);
void AAudioStreamBuilder_setErrorCallback(AAudioStreamBuilder* b, AAudioStream_errorCallback callback, void* user);
aaudio_result_t AAudioStreamBuilder_openStream(AAudioStreamBuilder* b, AAudioStream** stream);
void AAudioStreamBuilder_delete(AAudioStreamBuilder* b);

aaudio_result_t AAudioStream_requestStart(AAudioStream* s);
aaudio_result_t AAudioStream_requestPause(AAudioStream* s);
aaudio_result_t AAudioStream_requestStop(AAudioStream* s);
aaudio_result_t AAudioStream_close(AAudioStream* s);
int32_t AAudioStream_getFramesPerBurst(AAudioStream* s);
int32_t AAudioStream_getBufferSizeInFrames(AAudioStream* s);
int32_t AAudioStream_getSampleRate(AAudioStream* s);
int32_t AAudioStream_getChannelCount(AAudioStream* s);
int32_t AAudioStream_getState(AAudioStream* s);
int32_t AAudioStream_getXRunCount(AAudioStream* s);
const char* AAudio_convertResultToText(aaudio_result_t r);
const char* AAudio_convertStreamStateToText(int32_t state);
