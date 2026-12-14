#pragma once

// Audio (plan 3.9): plain data shared by the scene format (the `audio_source` and
// `audio_listener` components), main.json ("audio"), the audio engine (audio/AudioEngine.h),
// the session (audio/SceneAudio.h) and the Lua bindings (audio.*). No miniaudio, Lua or JSON
// types: miniaudio stays inside engine/audio/*.cpp.

#include <array>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>

namespace engine::audio {

// Mixer buses. Every voice plays into one of Music, Sfx or Ambient; those mix into Master.
enum class Bus : std::uint8_t { Master, Music, Sfx, Ambient };
inline constexpr std::size_t kBusCount = 4;
inline constexpr std::array<std::string_view, kBusCount> kBusNames = {"master", "music", "sfx", "ambient"};

// "master" -> Bus::Master; false for an unknown name.
bool bus_from_name(std::string_view name, Bus& out);
inline std::string_view bus_name(Bus b) { return kBusNames[static_cast<std::size_t>(b)]; }

// Linear gains of the buses (0 = silent, 1 = unchanged; up to 4 allowed). main.json "audio".
struct BusVolumes {
    std::array<float, kBusCount> gain = {1.0f, 1.0f, 1.0f, 1.0f};
    float& operator[](Bus b) { return gain[static_cast<std::size_t>(b)]; }
    float operator[](Bus b) const { return gain[static_cast<std::size_t>(b)]; }
    bool operator==(const BusVolumes&) const = default;
};

// main.json "audio": { "master": 1, "music": 0.8, "sfx": 1, "ambient": 1, "voices": 64 }.
struct AudioSettings {
    static constexpr std::uint32_t kMinVoices = 8;
    static constexpr std::uint32_t kMaxVoices = 256;
    BusVolumes volumes;
    std::uint32_t voices = 64;  // simultaneous sounds (fixed pool, allocated at startup)
    bool operator==(const AudioSettings&) const = default;
};

// How a spatial sound gets quieter with distance d (clamped to [min_distance, max_distance]):
//   Inverse:     min / (min + rolloff * (d - min))        (the physical 1/d law for rolloff 1)
//   Linear:      1 - rolloff * (d - min) / (max - min)     (silent at max_distance for rolloff 1)
//   Exponential: (d / min) ^ -rolloff
//   None:        1
enum class Attenuation : std::uint8_t { None, Inverse, Linear, Exponential };
inline constexpr std::array<std::string_view, 4> kAttenuationNames = {"none", "inverse", "linear", "exponential"};
bool attenuation_from_name(std::string_view name, Attenuation& out);
inline std::string_view attenuation_name(Attenuation a) { return kAttenuationNames[static_cast<std::size_t>(a)]; }

struct AttenuationDesc {
    Attenuation model = Attenuation::Inverse;
    float min_distance = 1.0f;   // m: full volume up to here
    float max_distance = 100.0f; // m: no further attenuation beyond here
    float rolloff = 1.0f;        // steepness
    bool operator==(const AttenuationDesc&) const = default;
};

// Gain of a spatial sound at `distance` metres from the listener (see Attenuation). In [0, 1].
float attenuation_gain(const AttenuationDesc& a, float distance);

// The `audio_source` component's scene-file data (docs/scene-format.md "audio_source").
struct AudioSourceDesc {
    std::string clip;            // sound file relative to the game folder (.wav, .ogg, .mp3, .flac)
    float volume = 1.0f;         // linear gain, [0, 4]
    float pitch = 1.0f;          // playback speed and pitch, [0.05, 8]
    bool loop = false;
    bool autoplay = false;       // starts when the scene starts (or the entity is spawned)
    bool spatial = true;         // 3D: positioned at the entity, attenuated and panned
    AttenuationDesc attenuation;
    float doppler = 0.0f;        // doppler factor (0 = off, 1 = physical)
    bool stream = false;         // decode from disk while playing (music, long ambience)
    Bus bus = Bus::Sfx;
    bool operator==(const AudioSourceDesc&) const = default;
};

// A loaded (or loading) sound file in the audio engine's clip cache.
struct ClipHandle {
    std::uint32_t index = std::numeric_limits<std::uint32_t>::max();
    bool valid() const { return index != std::numeric_limits<std::uint32_t>::max(); }
    bool operator==(const ClipHandle&) const = default;
};

// A playing sound. Stays safe after the sound ended (the generation no longer matches).
struct VoiceHandle {
    std::uint32_t index = std::numeric_limits<std::uint32_t>::max();
    std::uint32_t generation = 0;
    bool valid() const { return index != std::numeric_limits<std::uint32_t>::max(); }
    bool operator==(const VoiceHandle&) const = default;
};

}  // namespace engine::audio
