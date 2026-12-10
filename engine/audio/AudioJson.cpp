#include "audio/AudioJson.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <format>

namespace engine::audio_json {
namespace {

using json::Diagnostics;
using json::Value;

std::string got(const Value& v) {
    if (v.is_number() || v.is_boolean()) return v.dump();
    if (v.is_string()) return std::format("the string {}", v.dump());
    return std::string(json::describe(v));
}

bool read_number(const Value& v, std::string_view path, Diagnostics& diag, float& out, float min, float max,
                 std::string_view unit = {}) {
    if (!v.is_number() || !std::isfinite(v.get<double>()) || v.get<double>() < min || v.get<double>() > max) {
        diag.error(path, std::format("expected a number in [{}, {}]{}, got {}; using the default {}", min, max, unit,
                                     got(v), json::tidy(out)));
        return false;
    }
    out = v.get<float>();
    return true;
}

bool read_bool(const Value& v, std::string_view path, Diagnostics& diag, bool& out) {
    if (!v.is_boolean()) {
        diag.error(path, std::format("expected true or false, got {}; using the default {}", got(v), out));
        return false;
    }
    out = v.get<bool>();
    return true;
}

std::string bus_list() { return "\"music\", \"sfx\" or \"ambient\""; }

}  // namespace

bool read_sound_path(const Value& v, std::string_view path, Diagnostics& diag, std::string& out) {
    if (!v.is_string() || v.get_ref<const std::string&>().empty()) {
        diag.error(path, std::format("expected a sound file path such as \"assets/sounds/pickup.wav\", got {}", got(v)));
        return false;
    }
    const std::string& s = v.get_ref<const std::string&>();
    if (s.front() == '/' || s.front() == '\\' || (s.size() > 1 && s[1] == ':')) {
        diag.error(path, std::format("\"{}\" is an absolute path; use a path relative to the game folder such as "
                                     "\"assets/sounds/pickup.wav\"",
                                     s));
        return false;
    }
    if (s.find('\\') != std::string::npos) {
        diag.error(path, std::format("\"{}\" uses '\\'; use '/' as the separator", s));
        return false;
    }
    std::string ext = std::filesystem::path(s).extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (ext != ".wav" && ext != ".ogg" && ext != ".mp3" && ext != ".flac") {
        diag.warn(path, std::format("\"{}\" is not a .wav, .ogg, .mp3 or .flac file; it is decoded by content if it "
                                    "can be",
                                    s));
    }
    out = s;
    return true;
}

void read_audio_source(const Value& v, std::string_view path, Diagnostics& diag, Scene& scene, entt::entity e) {
    if (!v.is_object()) {
        diag.error(path, std::format("expected an object {{ \"clip\": \"assets/sounds/fire.ogg\", ... }}, got {}; "
                                     "component skipped",
                                     got(v)));
        return;
    }
    json::warn_unknown_keys(v, path, kAudioSourceKeys, diag);
    AudioSource c;
    audio::AudioSourceDesc& d = c.desc;
    bool has_clip = false;
    for (auto it = v.begin(); it != v.end(); ++it) {
        const std::string& key = it.key();
        const Value& f = it.value();
        const std::string p = json::join(path, key);
        if (key == "clip") has_clip = read_sound_path(f, p, diag, d.clip);
        if (key == "volume") read_number(f, p, diag, d.volume, 0.0f, 4.0f, " (linear gain)");
        if (key == "pitch") read_number(f, p, diag, d.pitch, 0.05f, 8.0f);
        if (key == "loop") read_bool(f, p, diag, d.loop);
        if (key == "autoplay") read_bool(f, p, diag, d.autoplay);
        if (key == "spatial") read_bool(f, p, diag, d.spatial);
        if (key == "stream") read_bool(f, p, diag, d.stream);
        if (key == "min_distance") read_number(f, p, diag, d.attenuation.min_distance, 0.01f, 1.0e5f, " of metres");
        if (key == "max_distance") read_number(f, p, diag, d.attenuation.max_distance, 0.01f, 1.0e6f, " of metres");
        if (key == "rolloff") read_number(f, p, diag, d.attenuation.rolloff, 0.0f, 100.0f);
        if (key == "doppler") read_number(f, p, diag, d.doppler, 0.0f, 10.0f, " (0 = off, 1 = physical)");
        if (key == "attenuation") {
            if (!f.is_string() || !audio::attenuation_from_name(f.get_ref<const std::string&>(), d.attenuation.model)) {
                diag.error(p, std::format("expected \"inverse\", \"linear\", \"exponential\" or \"none\", got {}; using "
                                          "\"inverse\"",
                                          got(f)));
            }
        }
        if (key == "bus") {
            audio::Bus bus = audio::Bus::Sfx;
            if (!f.is_string() || !audio::bus_from_name(f.get_ref<const std::string&>(), bus) || bus == audio::Bus::Master) {
                diag.error(p, std::format("expected {}, got {}; using \"sfx\"", bus_list(), got(f)));
            } else {
                d.bus = bus;
            }
        }
    }
    if (d.attenuation.max_distance <= d.attenuation.min_distance) {
        diag.error(json::join(path, "max_distance"),
                   std::format("must be greater than min_distance ({}), got {}; using {}",
                               json::tidy(d.attenuation.min_distance), json::tidy(d.attenuation.max_distance),
                               json::tidy(d.attenuation.min_distance * 100.0f)));
        d.attenuation.max_distance = d.attenuation.min_distance * 100.0f;
    }
    if (!has_clip) {
        if (!v.contains("clip")) {
            diag.error(path, "missing \"clip\": a sound file such as \"assets/sounds/fire.ogg\"; component skipped");
        } else {
            diag.error(json::join(path, "clip"), "component skipped");
        }
        return;
    }
    scene.registry().emplace_or_replace<AudioSource>(e, std::move(c));
}

void read_audio_listener(const Value& v, std::string_view path, Diagnostics& diag, Scene& scene, entt::entity e) {
    AudioListener l;
    if (v.is_boolean()) {
        if (!v.get<bool>()) return;  // false: no listener
    } else if (v.is_object()) {
        json::warn_unknown_keys(v, path, {"active"}, diag);
        if (const auto it = v.find("active"); it != v.end()) read_bool(*it, json::join(path, "active"), diag, l.active);
    } else {
        diag.error(path, std::format("expected true or an object {{ \"active\": true }}, got {}; component skipped",
                                     got(v)));
        return;
    }
    scene.registry().emplace_or_replace<AudioListener>(e, l);
}

void write_audio(const entt::registry& reg, entt::entity e, Value& out) {
    if (const AudioSource* s = reg.try_get<AudioSource>(e)) {
        const audio::AudioSourceDesc& d = s->desc;
        const audio::AudioSourceDesc def;
        Value j = Value::object();
        j["clip"] = d.clip;
        if (d.volume != def.volume) j["volume"] = json::tidy(d.volume);
        if (d.pitch != def.pitch) j["pitch"] = json::tidy(d.pitch);
        if (d.loop != def.loop) j["loop"] = d.loop;
        if (d.autoplay != def.autoplay) j["autoplay"] = d.autoplay;
        if (d.spatial != def.spatial) j["spatial"] = d.spatial;
        if (d.attenuation.min_distance != def.attenuation.min_distance) j["min_distance"] = json::tidy(d.attenuation.min_distance);
        if (d.attenuation.max_distance != def.attenuation.max_distance) j["max_distance"] = json::tidy(d.attenuation.max_distance);
        if (d.attenuation.rolloff != def.attenuation.rolloff) j["rolloff"] = json::tidy(d.attenuation.rolloff);
        if (d.attenuation.model != def.attenuation.model) j["attenuation"] = std::string(audio::attenuation_name(d.attenuation.model));
        if (d.doppler != def.doppler) j["doppler"] = json::tidy(d.doppler);
        if (d.stream != def.stream) j["stream"] = d.stream;
        if (d.bus != def.bus) j["bus"] = std::string(audio::bus_name(d.bus));
        out["audio_source"] = std::move(j);
    }
    if (const AudioListener* l = reg.try_get<AudioListener>(e)) {
        if (l->active) {
            out["audio_listener"] = true;
        } else {
            Value j = Value::object();
            j["active"] = false;
            out["audio_listener"] = std::move(j);
        }
    }
}

}  // namespace engine::audio_json
