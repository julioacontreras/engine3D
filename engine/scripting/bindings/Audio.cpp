// Audio (plan 3.9; docs/making-a-simulation.md "Sound", docs/scene-format.md "audio_source"). Sound files
// are paths relative to the game folder (.wav, .ogg, .mp3, .flac). Without the audio engine (a
// session that has none) audio.available() is false and the other functions raise an error. In
// headless runs, --frames runs without --foreground, and with --mute, everything works but nothing is heard.
//
// audio.*:
//   audio.available() -> bool
//   audio.play(clip, [opts]) -> sound | nil
//       Plays `clip` once (or looping). A clip the scene did not load (an audio_source or the scene
//       file's "preload_sounds") loads now and starts a few milliseconds late the first time.
//       opts, all optional:
//         position = vec3        world position: the sound is spatial (attenuated, panned). Without
//                                it the sound is not positioned (music, interface sounds).
//         volume = number        linear gain in [0, 4]. Default 1.
//         pitch = number         speed and pitch in [0.05, 8]. Default 1.
//         loop = boolean         Default false (a looping sound plays until sound:stop()).
//         bus = string           "sfx" (default), "music" or "ambient".
//         stream = boolean       decode from disk while playing (long music). Default false.
//         pan = number           not spatial: -1 left .. 1 right. Default 0.
//         min_distance, max_distance, rolloff, attenuation = "inverse" | "linear" | "exponential" |
//         "none", doppler, velocity = vec3   spatial settings as in audio_source.
//       Returns nil when the sound did not start: too far away to be heard (one-shots only) or every
//       voice busy. A path that is not a file, or a bad option, is an error.
//   audio.stop_all()                      every sound of the scene, audio_source components included
//   audio.set_bus_volume(bus, v)          bus: "master", "music", "sfx" or "ambient"; v in [0, 4]
//   audio.bus_volume(bus) -> number
//   audio.pause_all() / audio.resume_all() / audio.paused() -> bool
//       Pauses what is playing now (a pause menu); sounds started while paused play normally.
//   audio.has_device() -> bool            false (silent) in headless, quiet --frames and --mute runs
// sound (the value audio.play returns; safe to keep after the sound ended):
//   s:stop()  s:is_playing() -> bool  s:set_volume(v)  s:set_pitch(p)  s:set_position(vec3)
// Entity methods (the entity's `audio_source` component):
//   e:has_audio_source() -> bool          (also e:has_component("audio_source"))
//   e:play_sound() -> bool                (re)starts it from the beginning; false if its clip failed
//   e:stop_sound()
//   e:sound_playing() -> bool
//   e:audio_source() -> table             { clip, volume, pitch, loop, autoplay, spatial, stream, bus,
//                                           min_distance, max_distance, rolloff, attenuation, doppler }
//   e:set_audio_source(table)             changes the given fields (same names and ranges as the
//                                         scene file). On an entity without the component it adds
//                                         one (then `clip` is required). Volume and pitch apply to the
//                                         playing sound at once; clip, stream, bus, spatial and loop
//                                         restart it; the rest applies from the next start.
// The entity methods are errors on an entity without an audio_source (except set_audio_source).

#include <cmath>
#include <format>
#include <string>

#include "audio/SceneAudio.h"
#include "scripting/bindings/Bindings.h"

namespace engine::bindings {
namespace {

struct LuaSound {
    ScriptHost::Impl* host = nullptr;
    audio::VoiceHandle voice;
};

audio::SceneAudio& scene_audio(ScriptHost::Impl* h, const char* fn) {
    if (h->context.audio == nullptr || h->context.audio->engine() == nullptr) {
        throw sol::error(std::format("{}: audio is not available", fn));
    }
    return *h->context.audio;
}

audio::AudioEngine* engine_of(const LuaSound& s) {
    if (s.host == nullptr || s.host->context.audio == nullptr) return nullptr;
    return s.host->context.audio->engine();
}

float number_in(const sol::object& o, const char* fn, const char* key, double lo, double hi) {
    if (o.get_type() != sol::type::number) {
        throw sol::error(std::format("{}: {} must be a number in [{}, {}]", fn, key, lo, hi));
    }
    const double v = o.as<double>();
    if (!std::isfinite(v) || v < lo || v > hi) {
        throw sol::error(std::format("{}: {} must be a number in [{}, {}], got {}", fn, key, lo, hi, v));
    }
    return static_cast<float>(v);
}

bool boolean(const sol::object& o, const char* fn, const char* key) {
    if (o.get_type() != sol::type::boolean) throw sol::error(std::format("{}: {} must be true or false", fn, key));
    return o.as<bool>();
}

glm::vec3 vector(const sol::object& o, const char* fn, const char* key) {
    if (!o.is<glm::vec3>()) throw sol::error(std::format("{}: {} must be a vec3", fn, key));
    const glm::vec3 v = o.as<glm::vec3>();
    if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) {
        throw sol::error(std::format("{}: {} must be a vec3 of finite numbers", fn, key));
    }
    return v;
}

std::string text(const sol::object& o, const char* fn, const char* key) {
    if (o.get_type() != sol::type::string) throw sol::error(std::format("{}: {} must be a string", fn, key));
    return o.as<std::string>();
}

audio::Bus bus_of(const std::string& name, const char* fn, bool allow_master) {
    audio::Bus b = audio::Bus::Sfx;
    if (!audio::bus_from_name(name, b) || (!allow_master && b == audio::Bus::Master)) {
        throw sol::error(std::format("{}: unknown bus \"{}\"; expected {}\"music\", \"sfx\" or \"ambient\"", fn, name,
                                     allow_master ? "\"master\", " : ""));
    }
    return b;
}

audio::Attenuation attenuation_of(const std::string& name, const char* fn) {
    audio::Attenuation a = audio::Attenuation::Inverse;
    if (!audio::attenuation_from_name(name, a)) {
        throw sol::error(std::format("{}: attenuation must be \"inverse\", \"linear\", \"exponential\" or \"none\", got "
                                     "\"{}\"",
                                     fn, name));
    }
    return a;
}

// Applies one audio_source field from Lua (the scene-file names and ranges). False for an
// unknown key.
bool set_source_field(audio::AudioSourceDesc& d, const std::string& key, const sol::object& v, const char* fn) {
    if (key == "clip") {
        const std::string clip = text(v, fn, "clip");
        if (clip.empty() || clip.front() == '/' || clip.find('\\') != std::string::npos) {
            throw sol::error(std::format("{}: clip must be a path relative to the game folder with '/' separators, "
                                         "such as \"assets/sounds/fire.ogg\"",
                                         fn));
        }
        d.clip = clip;
    } else if (key == "volume") {
        d.volume = number_in(v, fn, "volume", 0.0, 4.0);
    } else if (key == "pitch") {
        d.pitch = number_in(v, fn, "pitch", 0.05, 8.0);
    } else if (key == "loop") {
        d.loop = boolean(v, fn, "loop");
    } else if (key == "autoplay") {
        d.autoplay = boolean(v, fn, "autoplay");
    } else if (key == "spatial") {
        d.spatial = boolean(v, fn, "spatial");
    } else if (key == "stream") {
        d.stream = boolean(v, fn, "stream");
    } else if (key == "bus") {
        d.bus = bus_of(text(v, fn, "bus"), fn, false);
    } else if (key == "min_distance") {
        d.attenuation.min_distance = number_in(v, fn, "min_distance", 0.01, 1.0e5);
    } else if (key == "max_distance") {
        d.attenuation.max_distance = number_in(v, fn, "max_distance", 0.01, 1.0e6);
    } else if (key == "rolloff") {
        d.attenuation.rolloff = number_in(v, fn, "rolloff", 0.0, 100.0);
    } else if (key == "attenuation") {
        d.attenuation.model = attenuation_of(text(v, fn, "attenuation"), fn);
    } else if (key == "doppler") {
        d.doppler = number_in(v, fn, "doppler", 0.0, 10.0);
    } else {
        return false;
    }
    return true;
}

AudioSource& source(const LuaEntity& e, const char* method) {
    e.require_alive(method);
    AudioSource* s = e.scene->registry().try_get<AudioSource>(e.e);
    if (s == nullptr) {
        throw sol::error(std::format("entity:{}(): entity \"{}\" has no audio_source component (add one in the scene "
                                     "file or with e:set_audio_source{{ clip = ... }})",
                                     method, e.scene->id_of(e.e)));
    }
    return *s;
}

}  // namespace

void bind_audio(ScriptHost::Impl& host) {
    ScriptHost::Impl* h = &host;
    host.lua.new_usertype<LuaSound>(
        "sound", sol::no_constructor,
        "stop",
        [](const LuaSound& s) {
            if (audio::AudioEngine* a = engine_of(s)) a->stop(s.voice);
        },
        "is_playing",
        [](const LuaSound& s) {
            audio::AudioEngine* a = engine_of(s);
            return a != nullptr && a->is_playing(s.voice);
        },
        "set_volume",
        [](const LuaSound& s, const sol::object& v) {
            const float f = number_in(v, "sound:set_volume(v)", "v", 0.0, 4.0);
            if (audio::AudioEngine* a = engine_of(s)) a->set_volume(s.voice, f);
        },
        "set_pitch",
        [](const LuaSound& s, const sol::object& v) {
            const float f = number_in(v, "sound:set_pitch(p)", "p", 0.05, 8.0);
            if (audio::AudioEngine* a = engine_of(s)) a->set_pitch(s.voice, f);
        },
        "set_position", [](const LuaSound& s, const sol::object& v) {
            const glm::vec3 p = vector(v, "sound:set_position(position)", "position");
            if (audio::AudioEngine* a = engine_of(s)) a->set_position(s.voice, p, a->params(s.voice).velocity);
        });

    sol::table t = host.lua.create_named_table("audio");
    t["available"] = [h]() { return h->context.audio != nullptr && h->context.audio->engine() != nullptr; };
    t["has_device"] = [h]() {
        return h->context.audio != nullptr && h->context.audio->engine() != nullptr &&
               h->context.audio->engine()->has_device();
    };
    t["play"] = [h](const std::string& clip, sol::optional<sol::table> opts) -> sol::optional<LuaSound> {
        constexpr const char* fn = "audio.play(clip[, opts])";
        audio::SceneAudio& sa = scene_audio(h, fn);
        audio::PlayParams p;
        bool stream = false;
        if (opts) {
            for (const auto& [k, v] : *opts) {
                if (k.get_type() != sol::type::string) throw sol::error(std::format("{}: option keys are names", fn));
                const std::string key = k.as<std::string>();
                if (key == "position") {
                    p.position = vector(v, fn, "position");
                    p.spatial = true;
                } else if (key == "velocity") {
                    p.velocity = vector(v, fn, "velocity");
                } else if (key == "volume") {
                    p.volume = number_in(v, fn, "volume", 0.0, 4.0);
                } else if (key == "pitch") {
                    p.pitch = number_in(v, fn, "pitch", 0.05, 8.0);
                } else if (key == "loop") {
                    p.loop = boolean(v, fn, "loop");
                } else if (key == "stream") {
                    stream = boolean(v, fn, "stream");
                } else if (key == "bus") {
                    p.bus = bus_of(text(v, fn, "bus"), fn, false);
                } else if (key == "pan") {
                    p.pan = number_in(v, fn, "pan", -1.0, 1.0);
                } else if (key == "min_distance") {
                    p.attenuation.min_distance = number_in(v, fn, "min_distance", 0.01, 1.0e5);
                } else if (key == "max_distance") {
                    p.attenuation.max_distance = number_in(v, fn, "max_distance", 0.01, 1.0e6);
                } else if (key == "rolloff") {
                    p.attenuation.rolloff = number_in(v, fn, "rolloff", 0.0, 100.0);
                } else if (key == "attenuation") {
                    p.attenuation.model = attenuation_of(text(v, fn, "attenuation"), fn);
                } else if (key == "doppler") {
                    p.doppler = number_in(v, fn, "doppler", 0.0, 10.0);
                } else {
                    throw sol::error(std::format("{}: unknown option \"{}\" (position, volume, pitch, loop, bus, stream, "
                                                 "pan, min_distance, max_distance, rolloff, attenuation, doppler, velocity)",
                                                 fn, key));
                }
            }
        }
        if (p.attenuation.max_distance <= p.attenuation.min_distance) {
            throw sol::error(std::format("{}: max_distance must be greater than min_distance", fn));
        }
        std::string error;
        const audio::VoiceHandle v = sa.play(clip, stream, p, error);
        if (!v.valid()) {
            if (!error.empty()) throw sol::error(std::format("{}: {}", fn, error));
            return sol::nullopt;
        }
        return LuaSound{h, v};
    };
    t["stop_all"] = [h]() { scene_audio(h, "audio.stop_all()").engine()->stop_all(); };
    t["set_bus_volume"] = [h](const std::string& bus, const sol::object& v) {
        constexpr const char* fn = "audio.set_bus_volume(bus, v)";
        audio::SceneAudio& sa = scene_audio(h, fn);
        sa.engine()->set_bus_volume(bus_of(bus, fn, true), number_in(v, fn, "v", 0.0, 4.0));
    };
    t["bus_volume"] = [h](const std::string& bus) {
        constexpr const char* fn = "audio.bus_volume(bus)";
        return scene_audio(h, fn).engine()->bus_volume(bus_of(bus, fn, true));
    };
    t["pause_all"] = [h]() { scene_audio(h, "audio.pause_all()").engine()->pause_all(); };
    t["resume_all"] = [h]() { scene_audio(h, "audio.resume_all()").engine()->resume_all(); };
    t["paused"] = [h]() { return scene_audio(h, "audio.paused()").engine()->paused(); };

    sol::table entity = host.lua["entity"];
    entity["has_audio_source"] = [](const LuaEntity& e) {
        e.require_alive("has_audio_source");
        return e.scene->registry().all_of<AudioSource>(e.e);
    };
    entity["play_sound"] = [h](const LuaEntity& e) {
        source(e, "play_sound");
        return scene_audio(h, "entity:play_sound()").play_source(*e.scene, e.e);
    };
    entity["stop_sound"] = [h](const LuaEntity& e) {
        source(e, "stop_sound");
        scene_audio(h, "entity:stop_sound()").stop_source(*e.scene, e.e);
    };
    entity["sound_playing"] = [h](const LuaEntity& e) {
        source(e, "sound_playing");
        return scene_audio(h, "entity:sound_playing()").source_playing(*e.scene, e.e);
    };
    entity["audio_source"] = [](const LuaEntity& e, sol::this_state ts) {
        const audio::AudioSourceDesc& d = source(e, "audio_source").desc;
        sol::table out = sol::state_view(ts).create_table();
        out["clip"] = d.clip;
        out["volume"] = d.volume;
        out["pitch"] = d.pitch;
        out["loop"] = d.loop;
        out["autoplay"] = d.autoplay;
        out["spatial"] = d.spatial;
        out["stream"] = d.stream;
        out["bus"] = std::string(audio::bus_name(d.bus));
        out["min_distance"] = d.attenuation.min_distance;
        out["max_distance"] = d.attenuation.max_distance;
        out["rolloff"] = d.attenuation.rolloff;
        out["attenuation"] = std::string(audio::attenuation_name(d.attenuation.model));
        out["doppler"] = d.doppler;
        return out;
    };
    entity["set_audio_source"] = [h](const LuaEntity& e, const sol::table& fields) {
        constexpr const char* fn = "entity:set_audio_source(fields)";
        e.require_alive("set_audio_source");
        audio::SceneAudio& sa = scene_audio(h, fn);
        auto& reg = e.scene->registry();
        AudioSource* existing = reg.try_get<AudioSource>(e.e);
        audio::AudioSourceDesc d = existing != nullptr ? existing->desc : audio::AudioSourceDesc{};
        for (const auto& [k, v] : fields) {
            if (k.get_type() != sol::type::string || !set_source_field(d, k.as<std::string>(), v, fn)) {
                throw sol::error(std::format("{}: unknown field {}; expected clip, volume, pitch, loop, autoplay, "
                                             "spatial, stream, bus, min_distance, max_distance, rolloff, attenuation "
                                             "or doppler",
                                             fn, k.get_type() == sol::type::string ? "\"" + k.as<std::string>() + "\"" : "(not a name)"));
            }
        }
        if (d.attenuation.max_distance <= d.attenuation.min_distance) {
            throw sol::error(std::format("{}: max_distance must be greater than min_distance", fn));
        }
        if (existing == nullptr) {
            if (d.clip.empty()) throw sol::error(std::format("{}: a new audio_source needs a clip", fn));
            AudioSource& s = reg.emplace<AudioSource>(e.e);
            s.desc = d;
            sa.add_entity(*e.scene, e.e);  // loads the clip; autoplay starts at the next update
            return;
        }
        const audio::AudioSourceDesc before = existing->desc;
        existing->desc = d;
        sa.source_changed(*e.scene, e.e, before);
    };
}

}  // namespace engine::bindings
