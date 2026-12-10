#include "audio/AudioEngine.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <format>
#include <functional>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include <miniaudio.h>

#include "assets/AssetManager.h"  // resolve_game_path, normalize_game_path
#include "core/JobSystem.h"
#include "core/Log.h"
#include "core/Profiler.h"

namespace engine::audio {
namespace {

constexpr std::uint32_t kStreamSlots = 4;
constexpr float kStreamBufferSeconds = 0.75f;  // ring buffer of a stream slot
constexpr float kStreamRefillSeconds = 0.5f;   // refill when less than this much is decoded
constexpr std::uint32_t kStopFadeMs = 5;
constexpr float kInaudibleGain = 1.0e-3f;      // -60 dB: spatial one-shots quieter than this are not started
constexpr std::uint32_t kScratchFrames = 2048; // null backend: mix in chunks of this many frames

// Decoded samples of a clip at the mixer's sample rate, interleaved, 1 or 2 channels.
struct ClipData {
    std::vector<float> samples;
    std::uint32_t channels = 1;
    std::uint64_t frames = 0;
};

// One load (or, for streamed clips, one probe) of a clip file, shared between the main thread
// and the worker running it.
struct LoadTask {
    std::filesystem::path absolute;
    bool stream = false;
    std::uint32_t sample_rate = 48000;
    std::atomic<bool> done{false};
    std::shared_ptr<ClipData> data;  // decoded clips
    std::uint32_t channels = 0;
    std::uint64_t frames = 0;        // 0 = unknown length
    std::string error;
};

std::string result_text(ma_result r) { return ma_result_description(r); }

void run_load(LoadTask& t) {
    ENGINE_PROFILE_SCOPE("Audio clip decode");
    const std::string path = t.absolute.string();
    ma_decoder_config cfg = ma_decoder_config_init(ma_format_f32, 0, t.sample_rate);
    ma_decoder dec;
    ma_result r = ma_decoder_init_file(path.c_str(), &cfg, &dec);
    if (r == MA_SUCCESS && dec.outputChannels > 2) {
        ma_decoder_uninit(&dec);
        cfg.channels = 2;  // surround files are mixed down to stereo
        r = ma_decoder_init_file(path.c_str(), &cfg, &dec);
    }
    if (r != MA_SUCCESS) {
        t.error = std::format("cannot decode the file ({}); supported formats are WAV, FLAC, MP3 and Ogg Vorbis",
                              result_text(r));
        t.done.store(true, std::memory_order_release);
        return;
    }
    t.channels = dec.outputChannels;
    ma_uint64 length = 0;
    if (ma_decoder_get_length_in_pcm_frames(&dec, &length) != MA_SUCCESS) length = 0;
    if (t.stream) {
        t.frames = length;
        ma_decoder_uninit(&dec);
        t.done.store(true, std::memory_order_release);
        return;
    }
    auto data = std::make_shared<ClipData>();
    data->channels = t.channels;
    std::uint64_t frames = 0;
    std::uint64_t capacity = length > 0 ? length : t.sample_rate;
    data->samples.resize(capacity * t.channels);
    for (;;) {
        if (frames == capacity) {
            capacity = capacity * 2;
            data->samples.resize(capacity * t.channels);
        }
        ma_uint64 got = 0;
        r = ma_decoder_read_pcm_frames(&dec, data->samples.data() + frames * t.channels, capacity - frames, &got);
        frames += got;
        if (r != MA_SUCCESS || got == 0) break;
    }
    ma_decoder_uninit(&dec);
    if (frames == 0) {
        t.error = "the file holds no audio";
        t.done.store(true, std::memory_order_release);
        return;
    }
    data->samples.resize(frames * t.channels);
    data->samples.shrink_to_fit();
    data->frames = frames;
    t.frames = frames;
    t.data = std::move(data);
    t.done.store(true, std::memory_order_release);
}

// A stream slot: a decoder reading the file and a ring buffer between it and the audio thread.
// Single producer (the slot's job, one at a time: `busy`), single consumer (the voice on the
// audio thread). Always stereo at the mixer's rate.
struct StreamSlot {
    enum class State : std::uint8_t { Free, Opening, Active, Closing };
    State state = State::Free;  // main thread
    ma_decoder decoder{};
    bool decoder_open = false;  // written by jobs, read by the main thread after `busy` is false
    ma_pcm_rb ring{};
    std::vector<float> ring_memory;
    std::shared_ptr<const std::filesystem::path> absolute;
    std::uint32_t sample_rate = 48000;
    bool loop = false;
    std::atomic<bool> busy{false};
    std::atomic<bool> ready{false};   // opened and prefilled
    std::atomic<bool> failed{false};
    std::atomic<bool> eof{false};
    std::atomic<std::uint64_t> underruns{0};
    std::string error;  // written by the open job when it fails
};

void stream_refill(StreamSlot& s) {
    bool rewound_without_data = false;
    for (;;) {
        ma_uint32 frames = ma_pcm_rb_available_write(&s.ring);
        if (frames == 0) break;
        void* dst = nullptr;
        if (ma_pcm_rb_acquire_write(&s.ring, &frames, &dst) != MA_SUCCESS || frames == 0) break;
        ma_uint64 got = 0;
        const ma_result r = ma_decoder_read_pcm_frames(&s.decoder, dst, frames, &got);
        ma_pcm_rb_commit_write(&s.ring, static_cast<ma_uint32>(got));
        if (got > 0) rewound_without_data = false;
        if (got < frames || r != MA_SUCCESS) {
            if (!s.loop || rewound_without_data) {
                s.eof.store(true, std::memory_order_release);
                break;
            }
            ma_decoder_seek_to_pcm_frame(&s.decoder, 0);
            rewound_without_data = got == 0;
        }
    }
}

void stream_open(StreamSlot& s) {
    ENGINE_PROFILE_SCOPE("Audio stream open");
    ma_decoder_config cfg = ma_decoder_config_init(ma_format_f32, 2, s.sample_rate);
    const std::string path = s.absolute->string();
    const ma_result r = ma_decoder_init_file(path.c_str(), &cfg, &s.decoder);
    if (r != MA_SUCCESS) {
        s.error = std::format("cannot decode the file ({})", result_text(r));
        s.failed.store(true, std::memory_order_release);
        return;
    }
    s.decoder_open = true;
    stream_refill(s);
    s.ready.store(true, std::memory_order_release);
}

void stream_close(StreamSlot& s) {
    if (s.decoder_open) ma_decoder_uninit(&s.decoder);
    s.decoder_open = false;
}

// The data source of a voice: reads a decoded clip or a stream slot, converting to the voice's
// channel count (mono voices average stereo, stereo voices duplicate mono). Runs on the audio
// thread; the main thread only swaps what it reads while the voice is not playing.
struct VoiceSource {
    ma_data_source_base base{};  // first: miniaudio casts the data source pointer to it
    std::uint32_t channels = 1;
    std::uint32_t sample_rate = 48000;
    std::atomic<const ClipData*> clip{nullptr};
    std::atomic<StreamSlot*> stream{nullptr};
    std::atomic<std::uint64_t> cursor{0};
    std::atomic<bool> loop{false};
};

void convert_frames(const float* src, std::uint32_t src_channels, float* dst, std::uint32_t dst_channels,
                    std::uint64_t frames) {
    if (src_channels == dst_channels) {
        std::memcpy(dst, src, frames * src_channels * sizeof(float));
    } else if (src_channels == 1) {
        for (std::uint64_t i = 0; i < frames; ++i) dst[2 * i] = dst[2 * i + 1] = src[i];
    } else {
        for (std::uint64_t i = 0; i < frames; ++i) dst[i] = 0.5f * (src[2 * i] + src[2 * i + 1]);
    }
}

ma_result voice_read(ma_data_source* ds, void* out, ma_uint64 frame_count, ma_uint64* frames_read) {
    VoiceSource& s = *static_cast<VoiceSource*>(ds);
    float* dst = static_cast<float*>(out);
    ma_uint64 total = 0;
    if (StreamSlot* st = s.stream.load(std::memory_order_acquire)) {
        while (total < frame_count) {
            ma_uint32 avail = static_cast<ma_uint32>(std::min<ma_uint64>(frame_count - total, 0xFFFFFFFFu));
            void* src = nullptr;
            if (ma_pcm_rb_acquire_read(&st->ring, &avail, &src) != MA_SUCCESS || avail == 0) break;
            if (dst != nullptr) convert_frames(static_cast<const float*>(src), 2, dst + total * s.channels, s.channels, avail);
            ma_pcm_rb_commit_read(&st->ring, avail);
            total += avail;
        }
        if (total < frame_count) {
            if (st->eof.load(std::memory_order_acquire)) {
                *frames_read = total;
                return total == 0 ? MA_AT_END : MA_SUCCESS;
            }
            // Not decoded in time: silence rather than an end.
            if (dst != nullptr) std::memset(dst + total * s.channels, 0, (frame_count - total) * s.channels * sizeof(float));
            st->underruns.fetch_add(1, std::memory_order_relaxed);
            total = frame_count;
        }
        *frames_read = total;
        return MA_SUCCESS;
    }
    const ClipData* c = s.clip.load(std::memory_order_acquire);
    if (c == nullptr || c->frames == 0) {
        *frames_read = 0;
        return MA_AT_END;
    }
    const bool loop = s.loop.load(std::memory_order_relaxed);
    std::uint64_t cur = s.cursor.load(std::memory_order_relaxed);
    while (total < frame_count) {
        if (cur >= c->frames) {
            if (!loop) break;
            cur = 0;
        }
        const std::uint64_t n = std::min<std::uint64_t>(frame_count - total, c->frames - cur);
        if (dst != nullptr) convert_frames(c->samples.data() + cur * c->channels, c->channels, dst + total * s.channels, s.channels, n);
        cur += n;
        total += n;
    }
    s.cursor.store(cur, std::memory_order_relaxed);
    *frames_read = total;
    return total == 0 ? MA_AT_END : MA_SUCCESS;
}

ma_result voice_seek(ma_data_source* ds, ma_uint64 frame) {
    VoiceSource& s = *static_cast<VoiceSource*>(ds);
    s.cursor.store(frame, std::memory_order_relaxed);  // streams ignore it (always played from the start)
    return MA_SUCCESS;
}

ma_result voice_format(ma_data_source* ds, ma_format* format, ma_uint32* channels, ma_uint32* sample_rate,
                       ma_channel* map, size_t map_capacity) {
    const VoiceSource& s = *static_cast<const VoiceSource*>(ds);
    *format = ma_format_f32;
    *channels = s.channels;
    *sample_rate = s.sample_rate;
    if (map != nullptr) ma_channel_map_init_standard(ma_standard_channel_map_default, map, map_capacity, s.channels);
    return MA_SUCCESS;
}

ma_result voice_cursor(ma_data_source* ds, ma_uint64* cursor) {
    *cursor = static_cast<VoiceSource*>(ds)->cursor.load(std::memory_order_relaxed);
    return MA_SUCCESS;
}

ma_result voice_length(ma_data_source* ds, ma_uint64* length) {
    const VoiceSource& s = *static_cast<VoiceSource*>(ds);
    const ClipData* c = s.clip.load(std::memory_order_acquire);
    if (c == nullptr) return MA_NOT_IMPLEMENTED;
    *length = c->frames;
    return MA_SUCCESS;
}

const ma_data_source_vtable kVoiceSourceVtable = {voice_read, voice_seek, voice_format, voice_cursor, voice_length,
                                                  nullptr, 0};

struct Voice {
    enum class State : std::uint8_t {
        Free,       // in the pool
        Waiting,    // started, its clip (or stream) is not ready yet
        Playing,
        Stopping,   // fading out
        Releasing,  // done; waits for the audio thread to finish its mix pass
    };
    ma_sound sound{};
    bool sound_ready = false;
    VoiceSource source;
    std::uint32_t channels = 1;
    std::uint32_t generation = 1;
    State state = State::Free;
    ClipHandle clip;
    std::shared_ptr<const ClipData> data;  // keeps the samples alive while the audio thread may read them
    int stream = -1;
    PlayParams params;
    std::uint64_t release_tick = 0;
    bool paused = false;
};

struct ClipSlot {
    std::string path;  // normalized, game-relative
    std::shared_ptr<const std::filesystem::path> absolute;
    bool stream = false;
    bool in_use = false;
    std::uint32_t refs = 0;
    ClipState state = ClipState::Loading;
    std::shared_ptr<const ClipData> data;
    std::shared_ptr<LoadTask> task;  // load or reload in flight
    std::uint32_t version = 0;
    std::uint32_t channels = 0;      // 0 until loaded
    float duration = 0.0f;
    std::string error;
};

struct StringHash {
    using is_transparent = void;
    std::size_t operator()(std::string_view s) const { return std::hash<std::string_view>{}(s); }
};

const std::string kEmpty;

}  // namespace

struct AudioEngine::Impl {
    AudioEngineDesc desc;
    ma_engine engine{};
    bool engine_ready = false;
    bool device = false;
    std::uint32_t sample_rate = 48000;
    std::array<ma_sound_group, kBusCount> groups{};  // [Master] unused: the engine's endpoint
    std::array<bool, kBusCount> group_ready{};
    BusVolumes volumes;

    std::unique_ptr<Voice[]> voices;
    std::uint32_t voice_count = 0;
    std::uint32_t mono_count = 0;  // voices [0, mono_count) are mono, the rest stereo
    std::unique_ptr<StreamSlot[]> streams;

    std::vector<ClipSlot> clips;
    std::vector<std::uint32_t> free_clips;
    std::array<std::unordered_map<std::string, std::uint32_t, StringHash, std::equal_to<>>, 2> clip_index;  // [stream]

    std::atomic<std::uint64_t> tick{0};  // mix passes finished (the audio thread's onProcess)
    std::vector<float> scratch;
    double mix_remainder = 0.0;
    bool paused = false;
    bool warned_full = false;
    std::uint64_t played = 0, dropped = 0, culled = 0;
    glm::vec3 listener{0.0f};
    JobCounter jobs_pending;

    std::atomic<std::uint64_t> mixer_allocations{0};  // miniaudio heap allocations (engine, voices, buses)

    static void on_process(void* user, float*, ma_uint64) {
        static_cast<Impl*>(user)->tick.fetch_add(1, std::memory_order_release);
    }
    static void* ma_alloc(size_t size, void* user) {
        static_cast<Impl*>(user)->mixer_allocations.fetch_add(1, std::memory_order_relaxed);
        return std::malloc(size);
    }
    static void* ma_realloc(void* p, size_t size, void* user) {
        static_cast<Impl*>(user)->mixer_allocations.fetch_add(1, std::memory_order_relaxed);
        return std::realloc(p, size);
    }
    static void ma_dealloc(void* p, void*) { std::free(p); }

    void submit(JobFunction fn, JobPriority priority) {
        if (desc.jobs != nullptr && desc.jobs->running()) {
            desc.jobs->submit(std::move(fn), priority, &jobs_pending);
        } else {
            fn();
        }
    }

    Voice* voice_of(VoiceHandle h) {
        if (!h.valid() || h.index >= voice_count) return nullptr;
        Voice& v = voices[h.index];
        return v.generation == h.generation && v.state != Voice::State::Free ? &v : nullptr;
    }
    const Voice* voice_of(VoiceHandle h) const { return const_cast<Impl*>(this)->voice_of(h); }

    ClipSlot* slot_of(ClipHandle h) {
        if (!h.valid() || h.index >= clips.size() || !clips[h.index].in_use) return nullptr;
        return &clips[h.index];
    }
    const ClipSlot* slot_of(ClipHandle h) const { return const_cast<Impl*>(this)->slot_of(h); }

    void start_load(ClipSlot& slot) {
        auto task = std::make_shared<LoadTask>();
        task->absolute = *slot.absolute;
        task->stream = slot.stream;
        task->sample_rate = sample_rate;
        slot.task = task;
        submit([task] { run_load(*task); }, JobPriority::Background);
    }

    void finish_loads() {
        for (std::uint32_t i = 0; i < clips.size(); ++i) {
            ClipSlot& s = clips[i];
            if (!s.in_use || !s.task || !s.task->done.load(std::memory_order_acquire)) continue;
            LoadTask& t = *s.task;
            const bool reload = s.version > 0;
            if (!t.error.empty()) {
                if (reload && s.state == ClipState::Ready) {
                    ENGINE_LOG_ERROR("Audio: {}: {}; keeping the previous version", s.path, t.error);
                } else {
                    s.state = ClipState::Failed;
                    s.error = std::format("{}: {}", s.path, t.error);
                    ENGINE_LOG_ERROR("Audio: {}", s.error);
                }
            } else {
                s.state = ClipState::Ready;
                s.error.clear();
                s.channels = t.channels;
                s.duration = t.frames > 0 ? static_cast<float>(static_cast<double>(t.frames) / sample_rate) : 0.0f;
                s.data = std::move(t.data);
                ++s.version;
                if (!s.stream && s.duration > 30.0f) {
                    ENGINE_LOG_WARN("Audio: {} is {:.0f} s long and decoded whole into memory ({:.1f} MB); give its "
                                    "audio_source \"stream\": true (or audio.play option stream = true) to stream it",
                                    s.path, s.duration,
                                    static_cast<double>(s.data->samples.size() * sizeof(float)) / (1024.0 * 1024.0));
                }
                if (reload) ENGINE_LOG_INFO("Audio: reloaded {}", s.path);
            }
            s.task.reset();
        }
    }

    void apply_params(Voice& v) {
        const PlayParams& p = v.params;
        ma_sound_set_volume(&v.sound, p.volume);
        ma_sound_set_pitch(&v.sound, p.pitch);
        ma_sound_set_spatialization_enabled(&v.sound, p.spatial ? MA_TRUE : MA_FALSE);
        if (p.spatial) {
            ma_attenuation_model model = ma_attenuation_model_inverse;
            switch (p.attenuation.model) {
                case Attenuation::None: model = ma_attenuation_model_none; break;
                case Attenuation::Inverse: model = ma_attenuation_model_inverse; break;
                case Attenuation::Linear: model = ma_attenuation_model_linear; break;
                case Attenuation::Exponential: model = ma_attenuation_model_exponential; break;
            }
            ma_sound_set_attenuation_model(&v.sound, model);
            ma_sound_set_min_distance(&v.sound, p.attenuation.min_distance);
            ma_sound_set_max_distance(&v.sound, p.attenuation.max_distance);
            ma_sound_set_rolloff(&v.sound, p.attenuation.rolloff);
            ma_sound_set_doppler_factor(&v.sound, p.doppler);
            ma_sound_set_position(&v.sound, p.position.x, p.position.y, p.position.z);
            ma_sound_set_velocity(&v.sound, p.velocity.x, p.velocity.y, p.velocity.z);
            ma_sound_set_pan(&v.sound, 0.0f);
        } else {
            ma_sound_set_pan(&v.sound, p.pan);
        }
        ma_node_attach_output_bus(&v.sound, 0, &groups[static_cast<std::size_t>(p.bus)], 0);
    }

    void start_voice(Voice& v) {
        if (v.stream >= 0) {
            v.source.clip.store(nullptr, std::memory_order_release);
            v.source.stream.store(&streams[v.stream], std::memory_order_release);
        } else {
            v.source.stream.store(nullptr, std::memory_order_release);
            v.source.clip.store(v.data.get(), std::memory_order_release);
        }
        v.source.cursor.store(0, std::memory_order_relaxed);
        v.source.loop.store(v.params.loop, std::memory_order_relaxed);
        v.state = Voice::State::Playing;
        if (!v.paused) ma_sound_start(&v.sound);
    }

    void release_voice(Voice& v) {
        v.state = Voice::State::Releasing;
        v.release_tick = tick.load(std::memory_order_acquire);
    }

    // The audio thread no longer reads the voice: back to the pool.
    void free_voice(Voice& v) {
        v.source.clip.store(nullptr, std::memory_order_release);
        v.source.stream.store(nullptr, std::memory_order_release);
        v.data.reset();
        if (v.stream >= 0) {
            streams[v.stream].state = StreamSlot::State::Closing;
            v.stream = -1;
        }
        ClipHandle clip = v.clip;
        v.clip = {};
        v.paused = false;
        v.state = Voice::State::Free;
        ++v.generation;
        release_clip(clip);
    }

    void release_clip(ClipHandle h) {
        ClipSlot* s = slot_of(h);
        if (s == nullptr || s->refs == 0) return;
        if (--s->refs > 0) return;
        // Unused: forget it (a running load finishes into its own task and is dropped). Voices
        // that still play it hold a reference, so none does now.
        clip_index[s->stream ? 1 : 0].erase(s->path);
        *s = ClipSlot{};
        free_clips.push_back(h.index);
    }

    void stop_voice(Voice& v) {
        switch (v.state) {
            case Voice::State::Waiting: release_voice(v); break;
            case Voice::State::Playing:
                if (v.paused) {
                    release_voice(v);
                } else {
                    ma_sound_stop_with_fade_in_milliseconds(&v.sound, kStopFadeMs);
                    v.state = Voice::State::Stopping;
                }
                break;
            default: break;
        }
    }

    void update_streams() {
        const auto refill_below = static_cast<ma_uint32>(kStreamRefillSeconds * static_cast<float>(sample_rate));
        for (std::uint32_t i = 0; i < kStreamSlots; ++i) {
            StreamSlot& s = streams[i];
            if (s.busy.load(std::memory_order_acquire)) continue;
            if (s.state == StreamSlot::State::Active) {
                if (!s.eof.load(std::memory_order_acquire) && ma_pcm_rb_available_read(&s.ring) < refill_below) {
                    s.busy.store(true, std::memory_order_relaxed);
                    StreamSlot* sp = &s;
                    submit([sp] {
                        stream_refill(*sp);
                        sp->busy.store(false, std::memory_order_release);
                    },
                           JobPriority::Normal);
                }
            } else if (s.state == StreamSlot::State::Closing) {
                if (s.decoder_open) {
                    s.busy.store(true, std::memory_order_relaxed);
                    StreamSlot* sp = &s;
                    submit([sp] {
                        stream_close(*sp);
                        sp->busy.store(false, std::memory_order_release);
                    },
                           JobPriority::Background);
                } else {
                    s.state = StreamSlot::State::Free;
                    s.absolute.reset();
                    s.error.clear();
                }
            }
        }
    }

    void update_voices() {
        const std::uint64_t now = tick.load(std::memory_order_acquire);
        for (std::uint32_t i = 0; i < voice_count; ++i) {
            Voice& v = voices[i];
            switch (v.state) {
                case Voice::State::Free: break;
                case Voice::State::Waiting: {
                    if (v.stream >= 0) {
                        StreamSlot& s = streams[v.stream];
                        if (s.busy.load(std::memory_order_acquire)) break;
                        if (s.failed.load(std::memory_order_acquire)) {
                            ENGINE_LOG_ERROR("Audio: {}: {}", clip_path(v.clip), s.error);
                            release_voice(v);
                        } else if (s.ready.load(std::memory_order_acquire)) {
                            s.state = StreamSlot::State::Active;
                            start_voice(v);
                        }
                        break;
                    }
                    const ClipSlot* s = slot_of(v.clip);
                    if (s == nullptr || s->state == ClipState::Failed) {
                        release_voice(v);
                    } else if (s->state == ClipState::Ready) {
                        v.data = s->data;
                        start_voice(v);
                    }
                    break;
                }
                case Voice::State::Playing:
                    if (!v.paused && !ma_sound_is_playing(&v.sound)) release_voice(v);  // it ended
                    break;
                case Voice::State::Stopping:
                    if (!ma_sound_is_playing(&v.sound)) release_voice(v);
                    break;
                case Voice::State::Releasing:
                    // Mixing happens on our own thread without a device; with one, wait until the
                    // audio thread has finished the mix pass that may have been reading this voice.
                    if (!device || now >= v.release_tick + 2) free_voice(v);
                    break;
            }
        }
    }

    const std::string& clip_path(ClipHandle h) const {
        const ClipSlot* s = slot_of(h);
        return s != nullptr ? s->path : kEmpty;
    }

    void prepare_reuse(Voice& v) {
        // A reused voice must not play leftovers of its previous sound: the audio thread no
        // longer touches it (Releasing waited for that), so its state can be reset directly.
        ma_sound_stop(&v.sound);
        ma_sound_reset_stop_time_and_fade(&v.sound);
        v.sound.processingCacheFramesRemaining = 0;  // (an ended sound's end flag is cleared by ma_sound_start)
        v.source.cursor.store(0, std::memory_order_relaxed);
    }

    Voice* take_voice(bool mono) {
        const std::uint32_t begin = mono ? 0 : mono_count;
        const std::uint32_t end = mono ? mono_count : voice_count;
        for (std::uint32_t i = begin; i < end; ++i) {
            if (voices[i].state == Voice::State::Free) return &voices[i];
        }
        return nullptr;
    }
};

AudioEngine::AudioEngine() = default;
AudioEngine::~AudioEngine() { shutdown(); }

bool AudioEngine::init(const AudioEngineDesc& desc) {
    if (impl_) return true;
    impl_ = std::make_unique<Impl>();
    Impl& m = *impl_;
    m.desc = desc;

    auto start_engine = [&](bool device) {
        ma_engine_config cfg = ma_engine_config_init();
        cfg.listenerCount = 1;
        cfg.channels = 2;
        cfg.onProcess = &Impl::on_process;
        cfg.pProcessUserData = &m;
        cfg.allocationCallbacks.pUserData = &m;  // counted: steady-state playback must not allocate
        cfg.allocationCallbacks.onMalloc = &Impl::ma_alloc;
        cfg.allocationCallbacks.onRealloc = &Impl::ma_realloc;
        cfg.allocationCallbacks.onFree = &Impl::ma_dealloc;
        cfg.noDevice = device ? MA_FALSE : MA_TRUE;
        cfg.sampleRate = device ? 0 : std::clamp<std::uint32_t>(desc.sample_rate, 8000, 192000);
        return ma_engine_init(&cfg, &m.engine);
    };
    ma_result r = MA_ERROR;
    if (desc.device) {
        r = start_engine(true);
        if (r == MA_SUCCESS) {
            m.device = true;
        } else {
            ENGINE_LOG_WARN("Audio: no output device ({}); running without sound", result_text(r));
        }
    }
    if (!m.device) r = start_engine(false);
    if (r != MA_SUCCESS) {
        ENGINE_LOG_ERROR("Audio: the mixer did not start ({})", result_text(r));
        impl_.reset();
        return false;
    }
    m.engine_ready = true;
    m.sample_rate = ma_engine_get_sample_rate(&m.engine);

    for (std::size_t b = 1; b < kBusCount; ++b) {
        if (ma_sound_group_init(&m.engine, 0, nullptr, &m.groups[b]) != MA_SUCCESS) {
            ENGINE_LOG_ERROR("Audio: bus {} could not be created", kBusNames[b]);
            shutdown();
            return false;
        }
        m.group_ready[b] = true;
    }

    // The voice pool: 3/4 mono (spatial sounds and mono clips), 1/4 stereo.
    const std::uint32_t total = std::clamp(desc.settings.voices, AudioSettings::kMinVoices, AudioSettings::kMaxVoices);
    m.voice_count = total;
    m.mono_count = total - std::max<std::uint32_t>(total / 4, 2);
    m.voices = std::make_unique<Voice[]>(total);
    for (std::uint32_t i = 0; i < total; ++i) {
        Voice& v = m.voices[i];
        v.channels = i < m.mono_count ? 1 : 2;
        v.source.channels = v.channels;
        v.source.sample_rate = m.sample_rate;
        ma_data_source_config dsc = ma_data_source_config_init();
        dsc.vtable = &kVoiceSourceVtable;
        ma_data_source_init(&dsc, &v.source.base);
        ma_sound_config sc = ma_sound_config_init_2(&m.engine);
        sc.pDataSource = &v.source;
        sc.pInitialAttachment = &m.groups[static_cast<std::size_t>(Bus::Sfx)];
        if (ma_sound_init_ex(&m.engine, &sc, &v.sound) != MA_SUCCESS) {
            ENGINE_LOG_ERROR("Audio: voice {} could not be created", i);
            shutdown();
            return false;
        }
        v.sound_ready = true;
    }
    m.streams = std::make_unique<StreamSlot[]>(kStreamSlots);
    const auto ring_frames = static_cast<ma_uint32>(kStreamBufferSeconds * static_cast<float>(m.sample_rate));
    for (std::uint32_t i = 0; i < kStreamSlots; ++i) {
        StreamSlot& s = m.streams[i];
        s.sample_rate = m.sample_rate;
        s.ring_memory.resize(static_cast<std::size_t>(ring_frames) * 2);
        ma_pcm_rb_init(ma_format_f32, 2, ring_frames, s.ring_memory.data(), nullptr, &s.ring);
    }
    m.clips.reserve(256);
    m.scratch.resize(static_cast<std::size_t>(kScratchFrames) * 2);
    for (std::size_t b = 0; b < kBusCount; ++b) set_bus_volume(static_cast<Bus>(b), desc.settings.volumes.gain[b]);
    ENGINE_LOG_INFO("Audio: {} at {} Hz, {} voices ({} mono, {} stereo), {} stream slots", m.device ? "output device" : "no device (silent)",
                    m.sample_rate, m.voice_count, m.mono_count, m.voice_count - m.mono_count, kStreamSlots);
    return true;
}

void AudioEngine::shutdown() {
    if (!impl_) return;
    Impl& m = *impl_;
    if (m.desc.jobs != nullptr) m.desc.jobs->wait(m.jobs_pending);
    const AudioStats st = stats();
    ENGINE_LOG_INFO("Audio: shut down after {} sounds played, {} dropped (no free voice), {} culled (inaudible), {} stream underruns",
                    st.played, st.dropped, st.culled, st.stream_underruns);
    if (m.engine_ready && m.device) ma_engine_stop(&m.engine);  // no more mix passes
    for (std::uint32_t i = 0; i < m.voice_count; ++i) {
        Voice& v = m.voices[i];
        if (v.sound_ready) ma_sound_uninit(&v.sound);
        ma_data_source_uninit(&v.source.base);
    }
    if (m.streams) {
        for (std::uint32_t i = 0; i < kStreamSlots; ++i) {
            stream_close(m.streams[i]);
            ma_pcm_rb_uninit(&m.streams[i].ring);
        }
    }
    for (std::size_t b = 1; b < kBusCount; ++b) {
        if (m.group_ready[b]) ma_sound_group_uninit(&m.groups[b]);
    }
    if (m.engine_ready) ma_engine_uninit(&m.engine);
    impl_.reset();
}

bool AudioEngine::initialized() const { return impl_ != nullptr; }
bool AudioEngine::has_device() const { return impl_ && impl_->device; }
std::uint32_t AudioEngine::sample_rate() const { return impl_ ? impl_->sample_rate : 0; }

ClipHandle AudioEngine::acquire_clip(std::string_view path, bool stream, std::string& error) {
    if (!impl_) {
        error = "the audio engine is not running";
        return {};
    }
    Impl& m = *impl_;
    const std::string rel = normalize_game_path(path);
    auto& index = m.clip_index[stream ? 1 : 0];
    if (const auto it = index.find(rel); it != index.end()) {
        ++m.clips[it->second].refs;
        return ClipHandle{it->second};
    }
    std::filesystem::path absolute;
    if (!resolve_game_path(m.desc.game_folder, rel, absolute, error, /*must_exist=*/true)) return {};
    std::uint32_t idx = 0;
    if (!m.free_clips.empty()) {
        idx = m.free_clips.back();
        m.free_clips.pop_back();
    } else {
        idx = static_cast<std::uint32_t>(m.clips.size());
        m.clips.emplace_back();
    }
    ClipSlot& s = m.clips[idx];
    s = ClipSlot{};
    s.path = rel;
    s.absolute = std::make_shared<const std::filesystem::path>(std::move(absolute));
    s.stream = stream;
    s.in_use = true;
    s.refs = 1;
    s.state = ClipState::Loading;
    index.emplace(rel, idx);
    m.start_load(s);
    m.finish_loads();  // inline loads (no job system) are done already
    return ClipHandle{idx};
}

ClipHandle AudioEngine::find_clip(std::string_view path, bool stream) const {
    if (!impl_) return {};
    const auto& index = impl_->clip_index[stream ? 1 : 0];
    if (const auto it = index.find(path); it != index.end()) return ClipHandle{it->second};
    return {};
}

void AudioEngine::add_reference(ClipHandle clip) {
    if (!impl_) return;
    if (ClipSlot* s = impl_->slot_of(clip)) ++s->refs;
}

void AudioEngine::release_clip(ClipHandle clip) {
    if (impl_) impl_->release_clip(clip);
}

ClipState AudioEngine::clip_state(ClipHandle clip) const {
    const ClipSlot* s = impl_ ? impl_->slot_of(clip) : nullptr;
    return s != nullptr ? s->state : ClipState::Failed;
}

const std::string& AudioEngine::clip_error(ClipHandle clip) const {
    const ClipSlot* s = impl_ ? impl_->slot_of(clip) : nullptr;
    return s != nullptr ? s->error : kEmpty;
}

const std::string& AudioEngine::clip_path(ClipHandle clip) const { return impl_ ? impl_->clip_path(clip) : kEmpty; }

float AudioEngine::clip_duration(ClipHandle clip) const {
    const ClipSlot* s = impl_ ? impl_->slot_of(clip) : nullptr;
    return s != nullptr ? s->duration : 0.0f;
}

std::uint32_t AudioEngine::clip_version(ClipHandle clip) const {
    const ClipSlot* s = impl_ ? impl_->slot_of(clip) : nullptr;
    return s != nullptr ? s->version : 0;
}

bool AudioEngine::settled(std::span<const ClipHandle> clips) const {
    if (!impl_) return true;
    impl_->finish_loads();
    for (ClipHandle h : clips) {
        const ClipSlot* s = impl_->slot_of(h);
        if (s != nullptr && s->state == ClipState::Loading) return false;
    }
    return true;
}

void AudioEngine::wait_for_loads() {
    if (!impl_) return;
    if (impl_->desc.jobs != nullptr) impl_->desc.jobs->wait(impl_->jobs_pending);
    impl_->finish_loads();
}

bool AudioEngine::reload(std::string_view path) {
    if (!impl_) return false;
    Impl& m = *impl_;
    const std::string rel = normalize_game_path(path);
    bool any = false;
    for (int stream = 0; stream < 2; ++stream) {
        const auto it = m.clip_index[stream].find(rel);
        if (it == m.clip_index[stream].end()) continue;
        ClipSlot& s = m.clips[it->second];
        if (s.version == 0 && s.state == ClipState::Loading) {
            any = true;  // still loading the first time: it reads the new file anyway
            continue;
        }
        if (s.state == ClipState::Failed) {
            s.state = ClipState::Loading;  // fixed file: try again
            s.version = 0;
        }
        m.start_load(s);
        any = true;
    }
    if (any) m.finish_loads();
    return any;
}

VoiceHandle AudioEngine::play(ClipHandle clip, const PlayParams& in) {
    if (!impl_) return {};
    Impl& m = *impl_;
    ClipSlot* s = m.slot_of(clip);
    if (s == nullptr || s->state == ClipState::Failed) return {};
    PlayParams p = in;
    p.volume = std::clamp(std::isfinite(p.volume) ? p.volume : 1.0f, 0.0f, 4.0f);
    p.pitch = std::clamp(std::isfinite(p.pitch) ? p.pitch : 1.0f, 0.05f, 8.0f);
    p.pan = std::clamp(std::isfinite(p.pan) ? p.pan : 0.0f, -1.0f, 1.0f);
    if (p.bus == Bus::Master) p.bus = Bus::Sfx;  // voices play into a group bus
    if (p.spatial && !p.loop) {
        const float gain = attenuation_gain(p.attenuation, glm::distance(m.listener, p.position)) * p.volume;
        if (gain < kInaudibleGain) {
            ++m.culled;
            return {};
        }
    }
    // Spatial sounds and mono clips on mono voices, the rest on stereo voices; the other kind
    // when one kind is full.
    const bool mono = p.spatial || (!s->stream && s->channels == 1);
    Voice* v = m.take_voice(mono);
    if (v == nullptr) v = m.take_voice(!mono);
    int stream = -1;
    if (v != nullptr && s->stream) {
        for (std::uint32_t i = 0; i < kStreamSlots; ++i) {
            if (m.streams[i].state == StreamSlot::State::Free && !m.streams[i].busy.load(std::memory_order_acquire)) {
                stream = static_cast<int>(i);
                break;
            }
        }
        if (stream < 0) v = nullptr;
    }
    if (v == nullptr) {
        ++m.dropped;
        if (!m.warned_full) {
            m.warned_full = true;
            ENGINE_LOG_WARN("Audio: {} not played: all {} {} busy (raise game.json \"audio\": {{ \"voices\": N }}, or play "
                            "fewer sounds at once); further drops are counted, not logged",
                            s->path, s->stream ? kStreamSlots : m.voice_count, s->stream ? "stream slots are" : "voices are");
        }
        return {};
    }
    m.prepare_reuse(*v);
    v->state = Voice::State::Waiting;
    v->params = p;
    v->paused = false;
    v->clip = clip;
    ++s->refs;
    m.apply_params(*v);
    ++m.played;
    if (stream >= 0) {
        StreamSlot& st = m.streams[stream];
        st.state = StreamSlot::State::Opening;
        st.absolute = s->absolute;
        st.loop = p.loop;
        st.ready.store(false, std::memory_order_relaxed);
        st.failed.store(false, std::memory_order_relaxed);
        st.eof.store(false, std::memory_order_relaxed);
        ma_pcm_rb_reset(&st.ring);
        st.busy.store(true, std::memory_order_release);
        v->stream = stream;
        StreamSlot* sp = &st;
        m.submit([sp] {
            stream_open(*sp);
            sp->busy.store(false, std::memory_order_release);
        },
                 JobPriority::Normal);
        if (!st.busy.load(std::memory_order_acquire) && st.ready.load(std::memory_order_acquire)) {
            st.state = StreamSlot::State::Active;  // opened inline (no job system)
            m.start_voice(*v);
        }
    } else if (s->state == ClipState::Ready) {
        v->data = s->data;
        m.start_voice(*v);
    }
    return VoiceHandle{static_cast<std::uint32_t>(v - m.voices.get()), v->generation};
}

void AudioEngine::stop(VoiceHandle voice) {
    if (!impl_) return;
    if (Voice* v = impl_->voice_of(voice)) impl_->stop_voice(*v);
}

void AudioEngine::stop_all() {
    if (!impl_) return;
    for (std::uint32_t i = 0; i < impl_->voice_count; ++i) impl_->stop_voice(impl_->voices[i]);
}

bool AudioEngine::is_playing(VoiceHandle voice) const {
    if (!impl_) return false;
    const Voice* v = impl_->voice_of(voice);
    return v != nullptr && (v->state == Voice::State::Waiting || v->state == Voice::State::Playing);
}

void AudioEngine::set_volume(VoiceHandle voice, float volume) {
    if (!impl_) return;
    if (Voice* v = impl_->voice_of(voice)) {
        v->params.volume = std::clamp(std::isfinite(volume) ? volume : 1.0f, 0.0f, 4.0f);
        ma_sound_set_volume(&v->sound, v->params.volume);
    }
}

void AudioEngine::set_pitch(VoiceHandle voice, float pitch) {
    if (!impl_) return;
    if (Voice* v = impl_->voice_of(voice)) {
        v->params.pitch = std::clamp(std::isfinite(pitch) ? pitch : 1.0f, 0.05f, 8.0f);
        ma_sound_set_pitch(&v->sound, v->params.pitch);
    }
}

void AudioEngine::set_position(VoiceHandle voice, const glm::vec3& position, const glm::vec3& velocity) {
    if (!impl_) return;
    if (Voice* v = impl_->voice_of(voice)) {
        v->params.position = position;
        v->params.velocity = velocity;
        ma_sound_set_position(&v->sound, position.x, position.y, position.z);
        ma_sound_set_velocity(&v->sound, velocity.x, velocity.y, velocity.z);
    }
}

PlayParams AudioEngine::params(VoiceHandle voice) const {
    const Voice* v = impl_ ? impl_->voice_of(voice) : nullptr;
    return v != nullptr ? v->params : PlayParams{};
}

void AudioEngine::set_listener(const glm::vec3& position, const glm::vec3& forward, const glm::vec3& up,
                               const glm::vec3& velocity) {
    if (!impl_) return;
    Impl& m = *impl_;
    m.listener = position;
    ma_engine_listener_set_position(&m.engine, 0, position.x, position.y, position.z);
    if (glm::dot(forward, forward) > 1e-12f) ma_engine_listener_set_direction(&m.engine, 0, forward.x, forward.y, forward.z);
    if (glm::dot(up, up) > 1e-12f) ma_engine_listener_set_world_up(&m.engine, 0, up.x, up.y, up.z);
    ma_engine_listener_set_velocity(&m.engine, 0, velocity.x, velocity.y, velocity.z);
}

glm::vec3 AudioEngine::listener_position() const { return impl_ ? impl_->listener : glm::vec3(0.0f); }

void AudioEngine::set_bus_volume(Bus bus, float volume) {
    if (!impl_) return;
    Impl& m = *impl_;
    const float v = std::clamp(std::isfinite(volume) ? volume : 1.0f, 0.0f, 4.0f);
    m.volumes[bus] = v;
    if (bus == Bus::Master) {
        ma_engine_set_volume(&m.engine, v);
    } else {
        ma_sound_group_set_volume(&m.groups[static_cast<std::size_t>(bus)], v);
    }
}

float AudioEngine::bus_volume(Bus bus) const { return impl_ ? impl_->volumes[bus] : 1.0f; }

void AudioEngine::pause_all() {
    if (!impl_ || impl_->paused) return;
    Impl& m = *impl_;
    m.paused = true;
    for (std::uint32_t i = 0; i < m.voice_count; ++i) {
        Voice& v = m.voices[i];
        if (v.state == Voice::State::Playing) {
            ma_sound_stop(&v.sound);  // keeps its position
            v.paused = true;
        } else if (v.state == Voice::State::Waiting) {
            v.paused = true;  // starts paused once its clip is ready
        }
    }
}

void AudioEngine::resume_all() {
    if (!impl_ || !impl_->paused) return;
    Impl& m = *impl_;
    m.paused = false;
    for (std::uint32_t i = 0; i < m.voice_count; ++i) {
        Voice& v = m.voices[i];
        if (!v.paused) continue;
        v.paused = false;
        if (v.state == Voice::State::Playing) ma_sound_start(&v.sound);
    }
}

bool AudioEngine::paused() const { return impl_ && impl_->paused; }

void AudioEngine::update(double dt_seconds) {
    if (!impl_) return;
    ENGINE_PROFILE_SCOPE("Audio update");
    Impl& m = *impl_;
    m.finish_loads();
    m.update_voices();
    m.update_streams();
    if (!m.device && dt_seconds > 0.0) {
        // No output: mix the frame's worth of audio anyway, so sounds end and streams advance
        // as they would with a device.
        const double want = dt_seconds * m.sample_rate + m.mix_remainder;
        auto frames = static_cast<std::uint64_t>(want);
        m.mix_remainder = want - static_cast<double>(frames);
        frames = std::min<std::uint64_t>(frames, m.sample_rate);  // at most one second per update
        while (frames > 0) {
            const auto n = static_cast<std::uint32_t>(std::min<std::uint64_t>(frames, kScratchFrames));
            ma_engine_read_pcm_frames(&m.engine, m.scratch.data(), n, nullptr);
            frames -= n;
        }
    }
}

std::uint64_t AudioEngine::mix(float* out, std::uint32_t frames) {
    if (!impl_ || impl_->device || frames == 0) return 0;
    ma_uint64 read = 0;
    ma_engine_read_pcm_frames(&impl_->engine, out, frames, &read);
    return read;
}

AudioStats AudioEngine::stats() const {
    AudioStats s;
    if (!impl_) return s;
    const Impl& m = *impl_;
    s.device = m.device;
    s.sample_rate = m.sample_rate;
    s.voices = m.voice_count;
    for (std::uint32_t i = 0; i < m.voice_count; ++i) {
        const Voice& v = m.voices[i];
        if (v.state != Voice::State::Free && v.state != Voice::State::Releasing) {
            ++s.voices_playing;
            if (v.stream >= 0) ++s.streams_playing;
        }
    }
    for (const ClipSlot& c : m.clips) {
        if (!c.in_use) continue;
        ++s.clips;
        if (c.state == ClipState::Loading) ++s.clips_loading;
        if (c.data) s.clip_bytes += c.data->samples.size() * sizeof(float);
    }
    for (std::uint32_t i = 0; i < kStreamSlots; ++i) s.stream_underruns += m.streams[i].underruns.load(std::memory_order_relaxed);
    s.played = m.played;
    s.dropped = m.dropped;
    s.culled = m.culled;
    s.mixer_allocations = m.mixer_allocations.load(std::memory_order_relaxed);
    return s;
}

}  // namespace engine::audio
