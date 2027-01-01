#include <aaudio/AAudio.h>

#include <SDL3/SDL_audio.h>
#include <SDL3/SDL_error.h>
#include <SDL3/SDL_hints.h>

#include <atomic>
#include <cstdio>
#include <vector>

struct AAudioStreamBuilder {
    int32_t channels = 2, rate = 48000;
    AAudioStream_dataCallback data = nullptr;
    void* data_user = nullptr;
};

struct AAudioStream {
    AAudioStreamBuilder config;
    SDL_AudioStream* sdl = nullptr;
    int32_t burst = 0;
    // SDL's own answer needs the stream's lock, which it holds during the callback (deadlock with the caller's mutex)
    std::atomic<bool> started{false};
    std::vector<int16_t> pcm;
};

namespace {

void SDLCALL feed(void* user, SDL_AudioStream* sdl, int additional, int) {
    auto* s = static_cast<AAudioStream*>(user);
    const int32_t frame_bytes = s->config.channels * static_cast<int32_t>(sizeof(int16_t));
    const int32_t frames = additional / frame_bytes;
    if (frames <= 0) return;
    s->pcm.resize(static_cast<size_t>(frames) * s->config.channels);
    s->config.data(s, s->config.data_user, s->pcm.data(), frames);
    SDL_PutAudioStreamData(sdl, s->pcm.data(), frames * frame_bytes);
}

}  // namespace

aaudio_result_t AAudio_createStreamBuilder(AAudioStreamBuilder** builder) {
    *builder = new AAudioStreamBuilder;
    return AAUDIO_OK;
}
void AAudioStreamBuilder_setFormat(AAudioStreamBuilder*, int32_t) {}
void AAudioStreamBuilder_setChannelCount(AAudioStreamBuilder* b, int32_t channels) { b->channels = channels; }
void AAudioStreamBuilder_setSampleRate(AAudioStreamBuilder* b, int32_t rate) { b->rate = rate; }
void AAudioStreamBuilder_setPerformanceMode(AAudioStreamBuilder*, int32_t) {}
void AAudioStreamBuilder_setDataCallback(AAudioStreamBuilder* b, AAudioStream_dataCallback callback, void* user) {
    b->data = callback;
    b->data_user = user;
}
// SDL moves the stream to the new default device by itself: there's no disconnection to report.
void AAudioStreamBuilder_setErrorCallback(AAudioStreamBuilder*, AAudioStream_errorCallback, void*) {}
void AAudioStreamBuilder_delete(AAudioStreamBuilder* b) { delete b; }

aaudio_result_t AAudioStreamBuilder_openStream(AAudioStreamBuilder* b, AAudioStream** stream) {
    SDL_SetHint(SDL_HINT_AUDIO_DEVICE_SAMPLE_FRAMES, "256");
    auto* s = new AAudioStream{.config = *b};
    const SDL_AudioSpec spec{SDL_AUDIO_S16, b->channels, b->rate};
    s->sdl = SDL_OpenAudioDeviceStream(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &spec, feed, s);
    if (!s->sdl) {
        printf("[audio] SDL_OpenAudioDeviceStream: %s\n", SDL_GetError());
        delete s;
        return AAUDIO_ERROR_UNAVAILABLE;
    }
    SDL_AudioSpec device{};
    SDL_GetAudioDeviceFormat(SDL_GetAudioStreamDevice(s->sdl), &device, &s->burst);
    *stream = s;
    return AAUDIO_OK;
}

aaudio_result_t AAudioStream_requestStart(AAudioStream* s) {
    if (!SDL_ResumeAudioStreamDevice(s->sdl)) return AAUDIO_ERROR_UNAVAILABLE;
    s->started = true;
    return AAUDIO_OK;
}
aaudio_result_t AAudioStream_requestPause(AAudioStream* s) {
    if (!SDL_PauseAudioStreamDevice(s->sdl)) return AAUDIO_ERROR_UNAVAILABLE;
    s->started = false;
    return AAUDIO_OK;
}
aaudio_result_t AAudioStream_requestStop(AAudioStream* s) { return AAudioStream_requestPause(s); }
aaudio_result_t AAudioStream_close(AAudioStream* s) {
    SDL_DestroyAudioStream(s->sdl);
    delete s;
    return AAUDIO_OK;
}
int32_t AAudioStream_getFramesPerBurst(AAudioStream* s) { return s->burst; }
int32_t AAudioStream_getBufferSizeInFrames(AAudioStream* s) { return s->burst; }
int32_t AAudioStream_getSampleRate(AAudioStream* s) { return s->config.rate; }
int32_t AAudioStream_getChannelCount(AAudioStream* s) { return s->config.channels; }
int32_t AAudioStream_getState(AAudioStream* s) { return s->started ? 1 : 0; }
int32_t AAudioStream_getXRunCount(AAudioStream*) { return 0; }
const char* AAudio_convertResultToText(aaudio_result_t r) { return r == AAUDIO_OK ? "OK" : SDL_GetError(); }
const char* AAudio_convertStreamStateToText(int32_t state) { return state ? "started" : "paused"; }
