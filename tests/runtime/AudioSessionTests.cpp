// Audio in the running game (audio/SceneAudio.h through the GameSession) and the Lua audio API
// (engine/scripting/bindings/Audio.cpp). Null backend: silent.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "TempGameFolder.h"
#include "audio/WavWriter.h"
#include "runtime/GameSession.h"

using namespace engine;
using Catch::Matchers::ContainsSubstring;

namespace {

struct Fixture {
    test::TempGameFolder game;
    GameSession session;
    Fixture() {
        test::write_constant_wav(game, "assets/loop.wav", 0.5f, 0.3f);
        test::write_constant_wav(game, "assets/shot.wav", 0.1f, 0.3f);
        test::write_constant_wav(game, "assets/other.wav", 0.2f, 0.3f);
        game.write("scenes/a.json", R"({ "format_version": 1, "preload_sounds": ["assets/shot.wav"], "entities": [
            { "id": "cam", "camera": {}, "transform": { "position": [0, 1, 5] } },
            { "id": "ears", "audio_listener": true, "transform": { "position": [0, 0, 0] } },
            { "id": "fire", "transform": { "position": [3, 0, 0] },
              "audio_source": { "clip": "assets/loop.wav", "loop": true, "autoplay": true, "bus": "ambient" } },
            { "id": "bell", "audio_source": { "clip": "assets/shot.wav" } }
        ] })");
        game.write("scenes/b.json", R"({ "format_version": 1, "entities": [ { "id": "x" } ] })");
        GameSessionDesc desc;
        desc.game_folder = game.path();
        desc.start_scene = "scenes/a.json";
        desc.hot_reload = false;
        REQUIRE(session.init(desc));
        REQUIRE(session.has_started());
    }
    void frames(int n) {
        for (int i = 0; i < n; ++i) session.update(1.0 / 60.0);
    }
    bool lua(const std::string& code, std::string* error = nullptr) {
        std::string e;
        const bool ok = session.scripts().run_string(code, "=test", &e);
        if (error != nullptr) *error = e;
        INFO(e);
        return ok;
    }
};

}  // namespace

TEST_CASE("Scene audio: autoplay, the listener, scene switches", "[session][audio]") {
    Fixture f;
    f.frames(1);
    auto& reg = f.session.scene().registry();
    const AudioSource& fire = reg.get<AudioSource>(f.session.scene().find("fire"));
    CHECK(f.session.audio().is_playing(fire.voice));
    CHECK(f.session.audio().params(fire.voice).bus == audio::Bus::Ambient);
    CHECK(f.session.audio().params(fire.voice).position == glm::vec3(3, 0, 0));
    CHECK(f.session.audio().listener_position() == glm::vec3(0.0f));  // the audio_listener, not the camera
    const AudioSource& bell = reg.get<AudioSource>(f.session.scene().find("bell"));
    CHECK_FALSE(bell.voice.valid());  // no autoplay
    // The source follows its entity.
    reg.get<Transform>(f.session.scene().find("fire")).set_position({4, 0, 0});
    f.frames(1);
    CHECK(f.session.audio().params(fire.voice).position == glm::vec3(4, 0, 0));
    f.frames(120);
    CHECK(f.session.audio().is_playing(fire.voice));  // looping
    const audio::AudioStats before = f.session.audio().stats();
    CHECK(before.clips == 2);

    REQUIRE(f.session.load_scene("scenes/b.json"));
    f.frames(4);  // fade out (5 ms), then the voices return to the pool
    CHECK(f.session.audio().stats().voices_playing == 0);  // the old scene's sounds stopped
    CHECK(f.session.audio().stats().clips == 0);            // and its clips released
    CHECK(f.session.audio().listener_position() == glm::vec3(0.0f));
}

TEST_CASE("Scene audio: without a listener the camera listens", "[session][audio]") {
    Fixture f;
    f.session.scene().registry().get<AudioListener>(f.session.scene().find("ears")).active = false;
    f.frames(1);
    CHECK(f.session.audio().listener_position() == glm::vec3(0, 1, 5));
}

TEST_CASE("Lua: audio.play, sound handles, buses, pause", "[session][audio][scripting]") {
    Fixture f;
    f.frames(1);
    REQUIRE(f.lua(R"(
        assert(audio.available())
        assert(not audio.has_device())
        local s = audio.play("assets/shot.wav", { position = vec3(1, 0, 0), volume = 0.5, pitch = 1.2 })
        assert(s and s:is_playing())
        s:set_volume(0.25)
        s:set_pitch(0.8)
        s:set_position(vec3(2, 0, 0))
        _G.shot = s
        local m = audio.play("assets/other.wav", { bus = "music", loop = true })
        assert(m:is_playing())
        _G.music = m
        audio.set_bus_volume("music", 0.5)
        assert(audio.bus_volume("music") == 0.5)
    )"));
    f.frames(30);
    REQUIRE(f.lua("assert(not shot:is_playing()); assert(music:is_playing())"));
    REQUIRE(f.lua("audio.pause_all(); assert(audio.paused())"));
    f.frames(60);
    REQUIRE(f.lua("assert(music:is_playing()); audio.resume_all(); music:stop(); assert(not music:is_playing())"));
    REQUIRE(f.lua("shot:stop()"));  // an ended sound: harmless

    std::string error;
    CHECK_FALSE(f.lua("audio.play('assets/nope.wav')", &error));
    CHECK_THAT(error, ContainsSubstring("audio.play"));
    CHECK_FALSE(f.lua("audio.play('assets/shot.wav', { volum = 1 })", &error));
    CHECK_THAT(error, ContainsSubstring("unknown option \"volum\""));
    CHECK_FALSE(f.lua("audio.play('assets/shot.wav', { bus = 'master' })", &error));
    CHECK_THAT(error, ContainsSubstring("unknown bus"));
    CHECK_FALSE(f.lua("audio.set_bus_volume('sfx', 9)", &error));
    CHECK_THAT(error, ContainsSubstring("[0, 4]"));
}

TEST_CASE("Lua: entity sound methods", "[session][audio][scripting]") {
    Fixture f;
    f.frames(1);
    REQUIRE(f.lua(R"(
        local bell = scene.find("bell")
        assert(bell:has_audio_source() and bell:has_component("audio_source"))
        assert(not bell:sound_playing())
        assert(bell:play_sound())
        assert(bell:sound_playing())
        local t = bell:audio_source()
        assert(t.clip == "assets/shot.wav" and t.bus == "sfx" and t.spatial == true and t.attenuation == "inverse")
        bell:set_audio_source({ volume = 0.5, clip = "assets/other.wav" })
        assert(bell:audio_source().clip == "assets/other.wav")
        assert(bell:sound_playing())   -- a new clip restarts it
        bell:stop_sound()
        assert(not bell:sound_playing())
        local fire = scene.find("fire")
        assert(fire:sound_playing())
        local cam = scene.find("cam")
        assert(not cam:has_audio_source())
        cam:set_audio_source({ clip = "assets/shot.wav", autoplay = true, spatial = false })
        assert(cam:has_audio_source())
    )"));
    const auto& reg = f.session.scene().registry();
    CHECK(reg.get<AudioSource>(f.session.scene().find("bell")).desc.volume == 0.5f);
    f.frames(1);
    CHECK(f.session.audio().is_playing(reg.get<AudioSource>(f.session.scene().find("cam")).voice));  // autoplay
    std::string error;
    CHECK_FALSE(f.lua("scene.find('ears'):play_sound()", &error));
    CHECK_THAT(error, ContainsSubstring("has no audio_source"));
    CHECK_FALSE(f.lua("scene.find('bell'):set_audio_source({ loudness = 1 })", &error));
    CHECK_THAT(error, ContainsSubstring("unknown field \"loudness\""));
    CHECK_FALSE(f.lua("scene.find('ears'):set_audio_source({ volume = 1 })", &error));
    CHECK_THAT(error, ContainsSubstring("needs a clip"));
    // Destroying an entity stops its sound.
    REQUIRE(f.lua("scene.find('fire'):destroy()"));
    f.frames(2);
    CHECK(f.session.audio().stats().voices_playing <= 1);  // only cam's one-shot, if still playing
}

TEST_CASE("Lua: scene.spawn with an audio_source", "[session][audio][scripting]") {
    Fixture f;
    f.frames(1);
    REQUIRE(f.lua(R"(
        _G.e = scene.spawn({ transform = { position = {1, 2, 3} },
                             audio_source = { clip = "assets/loop.wav", loop = true, autoplay = true } })
    )"));
    f.frames(1);
    REQUIRE(f.lua("assert(e:sound_playing())"));
}

TEST_CASE("Weather: thunder after a flash, delayed by the distance", "[session][audio][weather]") {
    test::TempGameFolder game;
    test::write_constant_wav(game, "assets/thunder.wav", 1.0f, 0.3f);
    game.write("scenes/storm.json", R"({ "format_version": 1, "entities": [
        { "id": "cam", "camera": {}, "transform": { "position": [0, 1, 0] } },
        { "id": "sky", "clouds": { "bottom": 1000, "top": 2000 },
          "weather": { "state": "clear", "lightning": 0, "thunder": "assets/thunder.wav", "thunder_volume": 0.8 } }
    ] })");
    GameSession session;
    GameSessionDesc desc;
    desc.game_folder = game.path();
    desc.start_scene = "scenes/storm.json";
    desc.hot_reload = false;
    REQUIRE(session.init(desc));
    REQUIRE(session.has_started());
    session.update(1.0 / 60.0);
    CHECK(session.audio().stats().clips == 1);  // preloaded with the scene
    CHECK(session.audio().stats().voices_playing == 0);
    REQUIRE(session.weather() != nullptr);
    session.weather()->flash_now();
    // The flash is 1.5 to 7 km away and at least 1 km up: 4.3 s at the earliest.
    for (int i = 0; i < 240; ++i) session.update(1.0 / 60.0);
    CHECK(session.audio().stats().voices_playing == 0);
    int frames = 0;
    while (session.audio().stats().voices_playing == 0 && frames < 60 * 25) {
        session.update(1.0 / 60.0);
        ++frames;
    }
    const double heard = 4.0 + frames / 60.0;
    INFO("heard after " << heard << " s");
    CHECK(session.audio().stats().voices_playing == 1);
    CHECK(heard > 4.3);
    CHECK(heard < 21.5);  // sqrt(7000^2 + 1000^2) / 343 = 20.6 s
}
