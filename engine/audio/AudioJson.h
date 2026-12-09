#pragma once

// Internal (include from .cpp files only): the scene-file form of the audio components
// (docs/scene-format.md "audio_source", "audio_listener", "preload_sounds"), used by the scene
// loader and saver (scene/SceneJson.cpp, scene/SceneSerializer.cpp).

#include <string>
#include <string_view>

#include "core/JsonUtil.h"
#include "scene/Scene.h"

namespace engine::audio_json {

// Known keys of "audio_source", for messages and documentation.
inline constexpr std::initializer_list<std::string_view> kAudioSourceKeys = {
    "clip", "volume", "pitch", "loop", "autoplay", "spatial", "min_distance", "max_distance",
    "rolloff", "attenuation", "doppler", "stream", "bus"};

void read_audio_source(const json::Value& v, std::string_view path, json::Diagnostics& diag, Scene& scene, entt::entity e);
void read_audio_listener(const json::Value& v, std::string_view path, json::Diagnostics& diag, Scene& scene,
                         entt::entity e);
// "audio_source" / "audio_listener" of the entity into `out` (default values omitted).
void write_audio(const entt::registry& reg, entt::entity e, json::Value& out);

// A sound file reference (game-relative path, '/' separators). Reports a bad value in `diag`.
bool read_sound_path(const json::Value& v, std::string_view path, json::Diagnostics& diag, std::string& out);

}  // namespace engine::audio_json
