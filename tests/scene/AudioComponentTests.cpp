// The audio scene components (`audio_source`, `audio_listener`) and "preload_sounds": parsing,
// defaults, errors and the save round trip; game.json "audio".

#include <catch2/catch_test_macros.hpp>

#include <algorithm>

#include "core/GameConfig.h"
#include "scene/SceneSerializer.h"

using namespace engine;

namespace {

bool has_message(const std::vector<std::string>& messages, std::string_view needle) {
    return std::any_of(messages.begin(), messages.end(),
                       [&](const std::string& m) { return m.find(needle) != std::string::npos; });
}

}  // namespace

TEST_CASE("audio_source: every key is read and saved back", "[scene][audio]") {
    const SceneLoadResult r = parse_scene(R"({ "format_version": 1, "preload_sounds": ["assets/sounds/hit.wav"],
      "entities": [
        { "id": "fire", "audio_source": { "clip": "assets/sounds/fire.ogg", "volume": 0.8, "pitch": 1.25, "loop": true,
            "autoplay": true, "spatial": true, "min_distance": 2, "max_distance": 40, "rolloff": 1.5,
            "attenuation": "exponential", "doppler": 1, "stream": true, "bus": "ambient" } },
        { "id": "music", "audio_source": { "clip": "assets/sounds/music.mp3", "spatial": false, "bus": "music" } },
        { "id": "ears", "audio_listener": true },
        { "id": "spare", "audio_listener": { "active": false } }
    ] })",
                                          "scenes/a.json");
    INFO((r.errors.empty() ? std::string() : r.errors.front()));
    REQUIRE(r.clean());
    REQUIRE(r.warnings.empty());
    const auto& reg = r.scene->registry();
    const AudioSource* fire = reg.try_get<AudioSource>(r.scene->find("fire"));
    REQUIRE(fire != nullptr);
    const audio::AudioSourceDesc& d = fire->desc;
    CHECK(d.clip == "assets/sounds/fire.ogg");
    CHECK(d.volume == 0.8f);
    CHECK(d.pitch == 1.25f);
    CHECK(d.loop);
    CHECK(d.autoplay);
    CHECK(d.spatial);
    CHECK(d.attenuation.min_distance == 2.0f);
    CHECK(d.attenuation.max_distance == 40.0f);
    CHECK(d.attenuation.rolloff == 1.5f);
    CHECK(d.attenuation.model == audio::Attenuation::Exponential);
    CHECK(d.doppler == 1.0f);
    CHECK(d.stream);
    CHECK(d.bus == audio::Bus::Ambient);
    const AudioSource* music = reg.try_get<AudioSource>(r.scene->find("music"));
    REQUIRE(music != nullptr);
    CHECK_FALSE(music->desc.spatial);
    CHECK(music->desc.bus == audio::Bus::Music);
    CHECK(music->desc.volume == 1.0f);  // defaults
    CHECK_FALSE(music->desc.autoplay);
    REQUIRE(reg.all_of<AudioListener>(r.scene->find("ears")));
    CHECK(reg.get<AudioListener>(r.scene->find("ears")).active);
    CHECK_FALSE(reg.get<AudioListener>(r.scene->find("spare")).active);
    CHECK(r.scene->preload_sounds == std::vector<std::string>{"assets/sounds/hit.wav"});

    const std::string saved = serialize_scene(*r.scene);
    CHECK(saved.find("\"bus\": \"ambient\"") != std::string::npos);
    CHECK(saved.find("\"volume\"", saved.find("music.mp3")) == std::string::npos);  // defaults omitted
    const SceneLoadResult again = parse_scene(saved, "saved.json");
    REQUIRE(again.clean());
    const auto& reg2 = again.scene->registry();
    CHECK(reg2.get<AudioSource>(again.scene->find("fire")).desc == d);
    CHECK(reg2.get<AudioSource>(again.scene->find("music")).desc == music->desc);
    CHECK(reg2.get<AudioListener>(again.scene->find("ears")).active);
    CHECK_FALSE(reg2.get<AudioListener>(again.scene->find("spare")).active);
    CHECK(again.scene->preload_sounds == r.scene->preload_sounds);
    CHECK(serialize_scene(*again.scene) == saved);
}

TEST_CASE("audio_source: bad values are reported with their key path", "[scene][audio]") {
    const SceneLoadResult r = parse_scene(R"({ "format_version": 1, "entities": [
        { "id": "a", "audio_source": { "clip": "assets/a.wav", "bus": "master", "volume": 9, "attenuation": "loud",
                                       "min_distance": 10, "max_distance": 5, "colour": 1 } },
        { "id": "b", "audio_source": { "volume": 1 } },
        { "id": "c", "audio_source": { "clip": "/abs/c.wav" } },
        { "id": "d", "audio_source": { "clip": "assets/d.txt" } },
        { "id": "e", "audio_listener": 3 }
    ], "preload_sounds": "assets/x.wav" })",
                                          "scenes/b.json");
    REQUIRE(r.ok());
    CHECK(has_message(r.errors, "audio_source.bus: expected \"music\", \"sfx\" or \"ambient\""));
    CHECK(has_message(r.errors, "audio_source.volume"));
    CHECK(has_message(r.errors, "audio_source.attenuation"));
    CHECK(has_message(r.errors, "audio_source.max_distance: must be greater than min_distance"));
    CHECK(has_message(r.warnings, "colour"));
    CHECK(has_message(r.errors, "missing \"clip\""));
    CHECK(has_message(r.errors, "absolute path"));
    CHECK(has_message(r.warnings, "not a .wav, .ogg, .mp3 or .flac"));
    CHECK(has_message(r.errors, "audio_listener"));
    CHECK(has_message(r.errors, "preload_sounds"));
    const auto& reg = r.scene->registry();
    const AudioSource& a = reg.get<AudioSource>(r.scene->find("a"));  // kept, with defaults for the bad fields
    CHECK(a.desc.bus == audio::Bus::Sfx);
    CHECK(a.desc.volume == 1.0f);
    CHECK(a.desc.attenuation.max_distance > a.desc.attenuation.min_distance);
    CHECK_FALSE(reg.all_of<AudioSource>(r.scene->find("b")));
    CHECK_FALSE(reg.all_of<AudioSource>(r.scene->find("c")));
    CHECK(reg.all_of<AudioSource>(r.scene->find("d")));
    CHECK_FALSE(reg.all_of<AudioListener>(r.scene->find("e")));
}

TEST_CASE("game.json audio: bus volumes and voices", "[core][audio]") {
    const GameConfigResult r =
        parse_game_config(R"({ "audio": { "master": 0.5, "music": 0.25, "ambient": 2, "voices": 32 } })");
    REQUIRE(r.ok());
    CHECK(r.warnings.empty());
    CHECK(r.config.audio.volumes[audio::Bus::Master] == 0.5f);
    CHECK(r.config.audio.volumes[audio::Bus::Music] == 0.25f);
    CHECK(r.config.audio.volumes[audio::Bus::Sfx] == 1.0f);
    CHECK(r.config.audio.volumes[audio::Bus::Ambient] == 2.0f);
    CHECK(r.config.audio.voices == 32u);
    const GameConfigResult bad = parse_game_config(R"({ "audio": { "music": -1, "voices": 3, "reverb": true } })");
    REQUIRE(bad.ok());
    CHECK(has_message(bad.warnings, "audio.music"));
    CHECK(has_message(bad.warnings, "audio.voices"));
    CHECK(has_message(bad.warnings, "reverb"));
    CHECK(bad.config.audio == audio::AudioSettings{});
}
