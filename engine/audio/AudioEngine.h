#pragma once

// The audio engine (plan 3.9): the output device, the mixer with its buses, a clip cache shared
// across scenes, streaming from disk, and a fixed pool of voices. miniaudio does the mixing,
// resampling (pitch, doppler) and spatialization behind a pimpl; no miniaudio type leaves
// engine/audio/*.cpp.
//
// Threads. Every member function is for the main thread. Decoding and stream refills run on
// the job system's workers; mixing runs on the device's audio thread (or, without a device,
// inside update()).
//
// Clips. acquire_clip() returns a reference-counted handle and starts loading the file on a
// worker (Background priority): short sounds are decoded whole into memory at the mixer's
// sample rate (mono or stereo); with `stream` the file is only probed, and each voice that plays
// it decodes from disk as it goes (a stream slot: a 0.75 s ring buffer refilled by Normal-priority
// jobs). The same file may be cached both ways. A clip whose last reference is released is freed
// (voices that still play it keep its samples alive until they end). reload() decodes a changed
// file again (hot reload); voices already playing finish with the old samples.
//
// Voices. A fixed pool allocated at init: 3/4 mono voices (spatial sounds, mono clips) and 1/4
// stereo voices (non-spatial stereo clips, music), plus 4 stream slots. play() takes a free voice
// and never allocates; when none is free the sound is dropped and counted (stats().dropped), with
// one warning. A voice released by its sound waits until the audio thread has finished a mix pass
// before it is reused, so it never plays a tail of the previous sound. play() on a clip that is
// still loading returns a voice that starts as soon as the clip is ready.
//
// No device (AudioEngineDesc::device = false: --headless, quiet --frames runs, --mute, tests): the same
// mixer runs without output. update(dt) mixes dt seconds into a scratch buffer, so sounds end,
// streams advance and is_playing() behaves as with a device; mix() renders samples for tests.

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>

#include <glm/glm.hpp>

#include "audio/AudioTypes.h"

namespace engine {
class JobSystem;
}

namespace engine::audio {

struct AudioEngineDesc {
    bool device = false;                  // open the default output device
    std::uint32_t sample_rate = 48000;    // mixer rate without a device (with one: the device's)
    AudioSettings settings;               // bus volumes, voice count
    JobSystem* jobs = nullptr;            // decoding and streaming; null = inline on the caller (tests)
    std::filesystem::path game_folder;    // clip paths are relative to it
};

// One sound to start (play()).
struct PlayParams {
    float volume = 1.0f;     // linear gain, [0, 4]
    float pitch = 1.0f;      // [0.05, 8]
    bool loop = false;
    Bus bus = Bus::Sfx;
    bool spatial = false;    // positioned, attenuated, panned
    glm::vec3 position{0.0f};
    glm::vec3 velocity{0.0f};  // m/s, for doppler
    AttenuationDesc attenuation;
    float doppler = 0.0f;    // doppler factor (0 = off)
    float pan = 0.0f;        // non-spatial: -1 left .. 1 right
};

enum class ClipState : std::uint8_t { Loading, Ready, Failed };

struct AudioStats {
    bool device = false;
    std::uint32_t sample_rate = 0;
    std::uint32_t voices = 0;          // pool size (mono + stereo)
    std::uint32_t voices_playing = 0;  // playing, starting or fading out
    std::uint32_t streams_playing = 0;
    std::uint32_t clips = 0;           // cached (loaded or loading)
    std::uint32_t clips_loading = 0;
    std::size_t clip_bytes = 0;        // decoded samples in memory
    std::uint64_t played = 0;          // sounds started since init
    std::uint64_t dropped = 0;         // sounds not started: no free voice
    std::uint64_t culled = 0;          // spatial one-shots not started: inaudible at the listener
    std::uint64_t stream_underruns = 0;  // mix passes a stream had too little decoded audio for
    std::uint64_t mixer_allocations = 0; // heap allocations by the mixer (miniaudio) since init
};

class AudioEngine {
public:
    AudioEngine();
    ~AudioEngine();
    AudioEngine(const AudioEngine&) = delete;
    AudioEngine& operator=(const AudioEngine&) = delete;

    // Opens the device (when asked) and allocates the voice pool. Without a working device the
    // engine falls back to running without output (logged) and still returns true; false only if
    // the mixer itself cannot start.
    bool init(const AudioEngineDesc& desc);
    // Waits for the decoding and streaming jobs, stops the device, frees everything.
    void shutdown();
    bool initialized() const;
    bool has_device() const;
    std::uint32_t sample_rate() const;

    // ---- Clips --------------------------------------------------------------------------
    // A reference to the clip at `path` (game-relative), loading it if it is not cached. Invalid
    // handle (and `error`) if the path is not a usable game path; a file that fails to decode
    // becomes Failed later (clip_error()).
    ClipHandle acquire_clip(std::string_view path, bool stream, std::string& error);
    // The cached clip, without taking a reference; invalid if it is not cached. Does not allocate.
    ClipHandle find_clip(std::string_view path, bool stream) const;
    void add_reference(ClipHandle clip);
    void release_clip(ClipHandle clip);
    ClipState clip_state(ClipHandle clip) const;  // Failed for an invalid handle
    const std::string& clip_error(ClipHandle clip) const;
    const std::string& clip_path(ClipHandle clip) const;
    float clip_duration(ClipHandle clip) const;   // seconds; 0 while loading or unknown
    std::uint32_t clip_version(ClipHandle clip) const;  // changes when a reload finishes
    // Every clip in `clips` has loaded or failed.
    bool settled(std::span<const ClipHandle> clips) const;
    // Blocks until no clip is loading (tests, tools, blocking scene loads).
    void wait_for_loads();
    // Hot reload: decodes the cached clips of `path` again. False if no cached clip uses it.
    bool reload(std::string_view path);

    // ---- Voices -------------------------------------------------------------------------
    // Starts `clip`. Invalid handle if it could not start (failed clip, no free voice, inaudible
    // spatial one-shot). Does not allocate.
    VoiceHandle play(ClipHandle clip, const PlayParams& params);
    // Stops with a short fade (5 ms, no click). Nothing happens for an ended sound.
    void stop(VoiceHandle voice);
    void stop_all();
    // Playing, waiting for its clip, or paused; false once it ended or was stopped.
    bool is_playing(VoiceHandle voice) const;
    void set_volume(VoiceHandle voice, float volume);
    void set_pitch(VoiceHandle voice, float pitch);
    void set_position(VoiceHandle voice, const glm::vec3& position, const glm::vec3& velocity);
    // The sound's parameters as last set (default PlayParams for an ended sound).
    PlayParams params(VoiceHandle voice) const;

    // Listener (spatial sounds are heard from here). `forward` and `up` need not be normalized.
    void set_listener(const glm::vec3& position, const glm::vec3& forward, const glm::vec3& up,
                      const glm::vec3& velocity);
    glm::vec3 listener_position() const;

    void set_bus_volume(Bus bus, float volume);  // [0, 4]
    float bus_volume(Bus bus) const;

    // Pauses every sound playing now (they resume where they were); sounds started while paused
    // play normally.
    void pause_all();
    void resume_all();
    bool paused() const;

    // Once per frame: finished loads, ended voices, stream refills; without a device also mixes
    // `dt_seconds` of audio.
    void update(double dt_seconds);

    // Without a device only: mixes `frames` interleaved stereo frames into `out` (tests). Returns
    // the number of frames mixed (0 with a device).
    std::uint64_t mix(float* out, std::uint32_t frames);

    AudioStats stats() const;

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine::audio
