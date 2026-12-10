// The audio engine (engine/audio/AudioEngine.h) on its null backend: no device, mixed by update()
// or mix(), so every test is silent and deterministic.

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <vector>

#include "AllocationCounter.h"
#include "TempGameFolder.h"
#include "audio/AudioEngine.h"
#include "audio/WavWriter.h"
#include "core/JobSystem.h"

using namespace engine;
using namespace engine::audio;
using Catch::Approx;

namespace {

struct Engine {
    test::TempGameFolder game;
    AudioEngine audio;
    explicit Engine(std::uint32_t voices = 64, JobSystem* jobs = nullptr) {
        test::write_constant_wav(game, "assets/dc.wav", 2.0f, 0.5f);
        test::write_constant_wav(game, "assets/short.wav", 0.1f, 0.5f);
        test::write_constant_wav(game, "assets/stereo.wav", 0.5f, 0.25f, 2);
        test::write_tone_wav(game, "assets/tone.wav", 1.0f, 440.0f, 2, 44100);
        AudioEngineDesc d;
        d.settings.voices = voices;
        d.game_folder = game.path();
        d.jobs = jobs;
        REQUIRE(audio.init(d));
        REQUIRE_FALSE(audio.has_device());
    }
    ClipHandle clip(const char* path, bool stream = false) {
        std::string error;
        const ClipHandle h = audio.acquire_clip(path, stream, error);
        INFO(error);
        REQUIRE(h.valid());
        audio.wait_for_loads();
        REQUIRE(audio.clip_state(h) == ClipState::Ready);
        return h;
    }
    // Mean of the left channel over `frames` frames after `settle` frames.
    float level(std::uint32_t settle, std::uint32_t frames) {
        std::vector<float> buf(static_cast<std::size_t>(std::max(settle, frames)) * 2);
        if (settle > 0) audio.mix(buf.data(), settle);
        audio.mix(buf.data(), frames);
        double sum = 0.0;
        for (std::uint32_t i = 0; i < frames; ++i) sum += buf[2 * i];
        return static_cast<float>(sum / frames);
    }
};

}  // namespace

TEST_CASE("Attenuation curves", "[audio]") {
    AttenuationDesc a;
    a.min_distance = 2.0f;
    a.max_distance = 20.0f;
    a.rolloff = 1.0f;
    a.model = Attenuation::Inverse;
    CHECK(attenuation_gain(a, 0.0f) == Approx(1.0f));
    CHECK(attenuation_gain(a, 2.0f) == Approx(1.0f));
    CHECK(attenuation_gain(a, 4.0f) == Approx(0.5f));   // 2 / (2 + 2)
    CHECK(attenuation_gain(a, 10.0f) == Approx(0.2f));  // 2 / (2 + 8)
    CHECK(attenuation_gain(a, 1000.0f) == Approx(0.1f));  // clamped at max_distance: 2 / 20
    a.model = Attenuation::Linear;
    CHECK(attenuation_gain(a, 2.0f) == Approx(1.0f));
    CHECK(attenuation_gain(a, 11.0f) == Approx(0.5f));
    CHECK(attenuation_gain(a, 20.0f) == Approx(0.0f));
    a.rolloff = 2.0f;
    CHECK(attenuation_gain(a, 20.0f) == 0.0f);  // never negative
    a.model = Attenuation::Exponential;
    a.rolloff = 1.0f;
    CHECK(attenuation_gain(a, 4.0f) == Approx(0.5f));
    a.rolloff = 2.0f;
    CHECK(attenuation_gain(a, 4.0f) == Approx(0.25f));
    a.model = Attenuation::None;
    CHECK(attenuation_gain(a, 100.0f) == 1.0f);
    a.model = Attenuation::Inverse;
    a.max_distance = a.min_distance;  // degenerate: no attenuation
    CHECK(attenuation_gain(a, 50.0f) == 1.0f);
}

TEST_CASE("The mixer attenuates spatial sounds by the documented curves", "[audio]") {
    for (Attenuation model : {Attenuation::Inverse, Attenuation::Linear, Attenuation::Exponential}) {
        INFO(static_cast<int>(model));
        Engine e;
        const ClipHandle dc = e.clip("assets/dc.wav");
        e.audio.set_listener(glm::vec3(0.0f), glm::vec3(0, 0, -1), glm::vec3(0, 1, 0), glm::vec3(0.0f));
        PlayParams p;
        p.spatial = true;
        p.loop = true;
        p.attenuation = {model, 1.0f, 30.0f, 1.0f};
        p.position = glm::vec3(0.0f, 0.0f, -1.0f);  // straight ahead at min_distance: gain 1
        const VoiceHandle v = e.audio.play(dc, p);
        REQUIRE(v.valid());
        const float reference = e.level(8192, 2048);
        REQUIRE(reference > 0.05f);
        for (float d : {3.0f, 8.0f, 20.0f}) {
            e.audio.set_position(v, glm::vec3(0.0f, 0.0f, -d), glm::vec3(0.0f));
            const float measured = e.level(8192, 2048) / reference;
            INFO("distance " << d);
            CHECK(measured == Approx(attenuation_gain(p.attenuation, d)).margin(0.01));
        }
    }
}

TEST_CASE("Panning: a sound to the right is louder on the right", "[audio]") {
    Engine e;
    const ClipHandle dc = e.clip("assets/dc.wav");
    e.audio.set_listener(glm::vec3(0.0f), glm::vec3(0, 0, -1), glm::vec3(0, 1, 0), glm::vec3(0.0f));
    PlayParams p;
    p.spatial = true;
    p.loop = true;
    p.position = glm::vec3(3.0f, 0.0f, 0.0f);
    REQUIRE(e.audio.play(dc, p).valid());
    std::vector<float> buf(8192 * 2);
    e.audio.mix(buf.data(), 8192);
    e.audio.mix(buf.data(), 1024);
    double left = 0.0, right = 0.0;
    for (int i = 0; i < 1024; ++i) {
        left += std::abs(buf[2 * i]);
        right += std::abs(buf[2 * i + 1]);
    }
    CHECK(right > 2.0 * left);
}

TEST_CASE("Play and stop: one-shots end, loops play until stopped", "[audio]") {
    Engine e;
    const ClipHandle shot = e.clip("assets/short.wav");  // 0.1 s
    const VoiceHandle a = e.audio.play(shot, {});
    REQUIRE(a.valid());
    CHECK(e.audio.is_playing(a));
    e.audio.update(0.05);
    CHECK(e.audio.is_playing(a));
    for (int i = 0; i < 10; ++i) e.audio.update(1.0 / 60.0);
    CHECK_FALSE(e.audio.is_playing(a));
    e.audio.update(1.0 / 60.0);
    CHECK(e.audio.stats().voices_playing == 0);

    PlayParams loop;
    loop.loop = true;
    const VoiceHandle b = e.audio.play(shot, loop);
    for (int i = 0; i < 60; ++i) e.audio.update(1.0 / 60.0);
    CHECK(e.audio.is_playing(b));
    e.audio.stop(b);
    CHECK_FALSE(e.audio.is_playing(b));  // fading out (5 ms) counts as stopped
    for (int i = 0; i < 3; ++i) e.audio.update(1.0 / 60.0);
    CHECK(e.audio.stats().voices_playing == 0);
    // An old handle stays harmless after its voice was reused.
    const VoiceHandle c = e.audio.play(shot, loop);
    REQUIRE(c.valid());
    e.audio.stop(b);
    e.audio.set_volume(b, 0.0f);
    CHECK(e.audio.is_playing(c));
    CHECK(e.audio.params(c).volume == 1.0f);
}

TEST_CASE("Pause and resume keep the position", "[audio]") {
    Engine e;
    const ClipHandle shot = e.clip("assets/short.wav");
    const VoiceHandle v = e.audio.play(shot, {});
    e.audio.pause_all();
    CHECK(e.audio.paused());
    for (int i = 0; i < 30; ++i) e.audio.update(1.0 / 60.0);
    CHECK(e.audio.is_playing(v));  // paused, not ended
    CHECK(e.level(0, 512) == 0.0f);
    const VoiceHandle during = e.audio.play(shot, {});  // started while paused: plays
    e.audio.resume_all();
    CHECK(e.audio.is_playing(v));
    for (int i = 0; i < 12; ++i) e.audio.update(1.0 / 60.0);
    CHECK_FALSE(e.audio.is_playing(v));
    CHECK_FALSE(e.audio.is_playing(during));
}

TEST_CASE("Buses scale their voices; master scales everything", "[audio]") {
    Engine e;
    const ClipHandle dc = e.clip("assets/dc.wav");
    PlayParams p;
    p.loop = true;
    p.bus = Bus::Music;
    REQUIRE(e.audio.play(dc, p).valid());
    const float full = e.level(2048, 1024);
    REQUIRE(full > 0.05f);
    e.audio.set_bus_volume(Bus::Music, 0.5f);
    CHECK(e.level(2048, 1024) == Approx(full * 0.5f).margin(0.005));
    e.audio.set_bus_volume(Bus::Sfx, 0.0f);  // another bus: no change
    CHECK(e.level(2048, 1024) == Approx(full * 0.5f).margin(0.005));
    e.audio.set_bus_volume(Bus::Master, 0.5f);
    CHECK(e.level(2048, 1024) == Approx(full * 0.25f).margin(0.005));
    CHECK(e.audio.bus_volume(Bus::Master) == 0.5f);
}

TEST_CASE("The voice pool: full pools drop sounds, inaudible one-shots are culled", "[audio]") {
    Engine e(8);  // 6 mono + 2 stereo voices
    const ClipHandle dc = e.clip("assets/dc.wav");
    PlayParams p;
    p.spatial = true;
    p.loop = true;
    int started = 0;
    for (int i = 0; i < 9; ++i) started += e.audio.play(dc, p).valid() ? 1 : 0;
    CHECK(started == 8);  // spatial sounds take the stereo voices once the mono ones are busy
    CHECK(e.audio.stats().dropped == 1);
    e.audio.stop_all();
    for (int i = 0; i < 3; ++i) e.audio.update(1.0 / 60.0);
    CHECK(e.audio.stats().voices_playing == 0);

    PlayParams far;
    far.spatial = true;
    far.attenuation = {Attenuation::Linear, 1.0f, 10.0f, 1.0f};
    far.position = glm::vec3(0.0f, 0.0f, -50.0f);
    CHECK_FALSE(e.audio.play(dc, far).valid());
    CHECK(e.audio.stats().culled == 1);
    far.loop = true;  // loops are kept: their source may come closer
    CHECK(e.audio.play(dc, far).valid());
}

TEST_CASE("Voices are reused without allocating", "[audio][allocation]") {
    Engine e(16);
    const ClipHandle shot = e.clip("assets/short.wav");
    const ClipHandle stereo = e.clip("assets/stereo.wav");
    PlayParams spatial;
    spatial.spatial = true;
    spatial.position = glm::vec3(1.0f, 0.0f, -2.0f);
    // Warm up once (first use of every voice).
    for (int i = 0; i < 16; ++i) e.audio.play(i % 2 ? shot : stereo, i % 3 ? spatial : PlayParams{});
    for (int i = 0; i < 60; ++i) e.audio.update(1.0 / 60.0);

    const std::uint64_t before = test::allocation_count();
    const std::uint64_t mixer_before = e.audio.stats().mixer_allocations;
    std::uint32_t generations = 0;
    for (int frame = 0; frame < 600; ++frame) {
        if (frame % 2 != 0) {
            e.audio.update(1.0 / 60.0);
            continue;
        }
        const VoiceHandle v = e.audio.play(frame % 6 == 0 ? stereo : shot, frame % 3 ? spatial : PlayParams{});
        if (v.valid()) {
            generations = std::max(generations, v.generation);
        }
        if (frame % 7 == 0) e.audio.stop(v);
        e.audio.set_listener(glm::vec3(0.01f * frame, 0, 0), glm::vec3(0, 0, -1), glm::vec3(0, 1, 0), glm::vec3(0.0f));
        e.audio.update(1.0 / 60.0);
    }
    CHECK(test::allocation_count() - before == 0);
    CHECK(e.audio.stats().mixer_allocations - mixer_before == 0);
    CHECK(generations > 10);  // the same voices were used again and again
    CHECK(e.audio.stats().played >= 300);
    CHECK(e.audio.stats().dropped == 0);
    for (int i = 0; i < 60; ++i) e.audio.update(1.0 / 60.0);
    CHECK(e.audio.stats().voices_playing == 0);
}

TEST_CASE("Clips: shared, reference counted, failures reported", "[audio]") {
    Engine e;
    std::string error;
    const ClipHandle a = e.audio.acquire_clip("assets/tone.wav", false, error);
    const ClipHandle b = e.audio.acquire_clip("assets/./tone.wav", false, error);
    CHECK(a == b);
    e.audio.wait_for_loads();
    CHECK(e.audio.clip_duration(a) == Approx(1.0f).margin(0.01));
    CHECK(static_cast<double>(e.audio.stats().clip_bytes) == Approx(48000.0 * 2 * sizeof(float)).margin(64.0));  // resampled to the mixer's 48 kHz, stereo
    CHECK(e.audio.find_clip("assets/tone.wav", false) == a);
    CHECK_FALSE(e.audio.find_clip("assets/tone.wav", true).valid());  // the streamed form is another entry
    e.audio.release_clip(a);
    CHECK(e.audio.find_clip("assets/tone.wav", false).valid());
    e.audio.release_clip(b);
    CHECK_FALSE(e.audio.find_clip("assets/tone.wav", false).valid());

    CHECK_FALSE(e.audio.acquire_clip("assets/missing.wav", false, error).valid());
    CHECK_FALSE(error.empty());
    e.game.write("assets/bad.wav", "not a sound file");
    const ClipHandle bad = e.audio.acquire_clip("assets/bad.wav", false, error);
    REQUIRE(bad.valid());
    e.audio.wait_for_loads();
    CHECK(e.audio.clip_state(bad) == ClipState::Failed);
    CHECK_FALSE(e.audio.clip_error(bad).empty());
    CHECK_FALSE(e.audio.play(bad, {}).valid());
}

TEST_CASE("Clips load on the job system; a sound waits for its clip", "[audio]") {
    JobSystem jobs;
    REQUIRE(jobs.init());
    {
        Engine e(64, &jobs);
        std::string error;
        const ClipHandle h = e.audio.acquire_clip("assets/short.wav", false, error);
        const VoiceHandle v = e.audio.play(h, {});  // may still be loading
        REQUIRE(v.valid());
        CHECK(e.audio.is_playing(v));
        e.audio.wait_for_loads();
        e.audio.update(1.0 / 60.0);
        CHECK(e.audio.is_playing(v));
        for (int i = 0; i < 12; ++i) e.audio.update(1.0 / 60.0);
        CHECK_FALSE(e.audio.is_playing(v));
        e.audio.release_clip(h);
    }
    jobs.shutdown();
}

TEST_CASE("Hot reload decodes the file again", "[audio]") {
    Engine e;
    const ClipHandle h = e.clip("assets/short.wav");
    CHECK(e.audio.clip_version(h) == 1);
    test::write_constant_wav(e.game, "assets/short.wav", 0.3f, 0.5f);
    CHECK(e.audio.reload("assets/short.wav"));
    e.audio.wait_for_loads();
    CHECK(e.audio.clip_version(h) == 2);
    CHECK(e.audio.clip_duration(h) == Approx(0.3f).margin(0.01));
    CHECK_FALSE(e.audio.reload("assets/other.wav"));
}

TEST_CASE("Streams play from disk and end", "[audio]") {
    JobSystem jobs;
    REQUIRE(jobs.init());
    {
        Engine e(16, &jobs);
        test::write_tone_wav(e.game, "assets/long.wav", 2.0f, 220.0f, 2, 44100);
        const ClipHandle s = e.clip("assets/long.wav", true);
        CHECK(e.audio.clip_duration(s) == Approx(2.0f).margin(0.01));
        CHECK(e.audio.stats().clip_bytes == 0);  // nothing decoded into memory
        const VoiceHandle v = e.audio.play(s, {});
        REQUIRE(v.valid());
        e.audio.wait_for_loads();  // the stream opens on a worker (also waits for refills)
        bool heard = false;
        std::vector<float> buf(800 * 2);
        for (int i = 0; i < 60; ++i) {  // 1 s: wait for the stream to open, then listen
            e.audio.update(0.0);
            e.audio.mix(buf.data(), 800);
            for (float x : buf) heard = heard || std::abs(x) > 0.1f;
            e.audio.wait_for_loads();
        }
        CHECK(heard);
        CHECK(e.audio.is_playing(v));
        CHECK(e.audio.stats().streams_playing == 1);
        for (int i = 0; i < 120 && e.audio.is_playing(v); ++i) {
            e.audio.update(1.0 / 60.0);
            e.audio.wait_for_loads();
        }
        CHECK_FALSE(e.audio.is_playing(v));
        // Looping streams keep playing past their end.
        PlayParams loop;
        loop.loop = true;
        const VoiceHandle w = e.audio.play(s, loop);
        e.audio.wait_for_loads();
        for (int i = 0; i < 300; ++i) {
            e.audio.update(1.0 / 60.0);
            e.audio.wait_for_loads();
        }
        CHECK(e.audio.is_playing(w));
        e.audio.stop(w);
        for (int i = 0; i < 5; ++i) e.audio.update(1.0 / 60.0);
        CHECK(e.audio.stats().streams_playing == 0);
    }
    jobs.shutdown();
}

