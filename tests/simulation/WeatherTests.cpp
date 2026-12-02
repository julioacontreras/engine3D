// The weather system (Phase 9c; simulation/Weather.h): names, presets, starting values, blended
// transitions (per parameter, interrupted without jumps), wetness and snow that build up and
// fade, and deterministic lightning.

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <vector>

#include "simulation/Weather.h"

using namespace engine;
using Catch::Approx;
using weather::Param;
using weather::State;

namespace {

void run(weather::WeatherSystem& w, double seconds, double dt = 1.0 / 60.0) {
    for (double t = 0.0; t < seconds - 1e-9; t += dt) w.update(dt);
}

}  // namespace

TEST_CASE("weather: names of states and parameters", "[weather]") {
    for (std::size_t i = 0; i < weather::kStateCount; ++i) {
        const auto s = static_cast<State>(i);
        CHECK(weather::parse_state(weather::state_name(s)) == s);
    }
    CHECK_FALSE(weather::parse_state("hail").has_value());
    for (std::size_t i = 0; i < weather::kParamCount; ++i) {
        const auto p = static_cast<Param>(i);
        CHECK(weather::parse_param(weather::params()[i].name) == p);
        CHECK(weather::params()[i].min < weather::params()[i].max);
    }
    CHECK(weather::parse_param("cloud_coverage") == Param::CloudCoverage);
    CHECK_FALSE(weather::parse_param("humidity").has_value());
}

TEST_CASE("weather: presets are in range and tell the states apart", "[weather]") {
    for (std::size_t s = 0; s < weather::kStateCount; ++s) {
        const weather::Values v = weather::preset(static_cast<State>(s));
        for (std::size_t i = 0; i < weather::kParamCount; ++i) {
            CHECK(v[i] >= weather::params()[i].min);
            CHECK(v[i] <= weather::params()[i].max);
        }
    }
    const auto p = [](State s, Param q) { return weather::preset(s)[static_cast<std::size_t>(q)]; };
    CHECK(p(State::Clear, Param::CloudCoverage) < p(State::Cloudy, Param::CloudCoverage));
    CHECK(p(State::Cloudy, Param::CloudCoverage) < p(State::Storm, Param::CloudCoverage));
    CHECK(p(State::Clear, Param::Rain) == 0.0f);
    CHECK(p(State::Rain, Param::Rain) > 0.0f);
    CHECK(p(State::Storm, Param::Lightning) > 0.0f);
    CHECK(p(State::Rain, Param::Lightning) == 0.0f);
    CHECK(p(State::Fog, Param::Fog) > p(State::Rain, Param::Fog));
    CHECK(p(State::Snow, Param::Snow) > 0.0f);
    CHECK(p(State::Storm, Param::WindSpeed) > p(State::Clear, Param::WindSpeed));
}

TEST_CASE("weather: reset starts at the state with its overrides, wet when it rains", "[weather]") {
    weather::WeatherSystem w;
    weather::WeatherDesc d;
    d.state = State::Rain;
    d.has_override[static_cast<std::size_t>(Param::Rain)] = true;
    d.overrides[static_cast<std::size_t>(Param::Rain)] = 0.3f;
    d.has_override[static_cast<std::size_t>(Param::Fog)] = true;
    d.overrides[static_cast<std::size_t>(Param::Fog)] = 5.0f;  // clamped to the range
    w.reset(d);
    CHECK(w.state() == State::Rain);
    CHECK(w.value(Param::Rain) == 0.3f);
    CHECK(w.value(Param::Fog) == 0.1f);
    CHECK(w.value(Param::CloudCoverage) == weather::preset(State::Rain)[0]);
    CHECK(w.wetness() == 1.0f);
    CHECK(w.snow_cover() == 0.0f);
    CHECK(w.progress() == 1.0f);

    d = {};
    d.state = State::Clear;
    d.wetness = 0.4f;
    w.reset(d);
    CHECK(w.wetness() == 0.4f);
    d.state = State::Snow;
    d.wetness = -1.0f;
    w.reset(d);
    CHECK(w.snow_cover() == 1.0f);
    CHECK(w.wetness() == 0.0f);
}

TEST_CASE("weather: set_state blends every parameter with a smoothstep", "[weather]") {
    weather::WeatherSystem w;
    w.reset({});
    const weather::Values clear = weather::preset(State::Clear), storm = weather::preset(State::Storm);
    w.set_state(State::Storm, 10.0f);
    CHECK(w.state() == State::Storm);
    CHECK(w.value(Param::CloudCoverage) == Approx(clear[0]));  // nothing moves before the first update
    run(w, 5.0, 0.25);
    CHECK(w.progress() == Approx(0.5f));
    // Halfway: smoothstep(0.5) = 0.5.
    CHECK(w.value(Param::CloudCoverage) == Approx(0.5f * (clear[0] + storm[0])).margin(1e-5));
    run(w, 1.0, 0.25);
    // smoothstep(0.6) = 0.648
    const auto wind = static_cast<std::size_t>(Param::WindSpeed);
    CHECK(w.value(Param::WindSpeed) == Approx(clear[wind] + (storm[wind] - clear[wind]) * 0.648f).margin(1e-4));
    run(w, 5.0, 0.25);
    CHECK(w.progress() == 1.0f);
    CHECK(w.values() == storm);

    // At once.
    w.set_state(State::Clear, 0.0f);
    CHECK(w.values() == clear);
}

TEST_CASE("weather: an interrupted transition continues from where it was", "[weather]") {
    weather::WeatherSystem w;
    w.reset({});
    w.set_state(State::Storm, 10.0f);
    run(w, 4.0, 0.5);
    const float midway = w.value(Param::CloudCoverage);
    w.set_state(State::Clear, 8.0f);
    CHECK(w.value(Param::CloudCoverage) == Approx(midway));  // no jump
    w.update(0.5);
    CHECK(w.value(Param::CloudCoverage) < midway);
    run(w, 8.0, 0.5);
    CHECK(w.value(Param::CloudCoverage) == Approx(weather::preset(State::Clear)[0]));
}

TEST_CASE("weather: one parameter on its own, until the next state", "[weather]") {
    weather::WeatherSystem w;
    w.reset({});
    w.set_state(State::Rain, 0.0f);
    w.set(Param::Rain, 0.2f, 2.0f);
    CHECK(w.target(Param::Rain) == 0.2f);
    run(w, 1.0, 0.25);
    CHECK(w.value(Param::Rain) == Approx(0.5f * (weather::preset(State::Rain)[10] + 0.2f)));
    run(w, 1.0, 0.25);
    CHECK(w.value(Param::Rain) == 0.2f);
    CHECK(w.value(Param::CloudCoverage) == weather::preset(State::Rain)[0]);  // untouched
    w.set(Param::Lightning, 99.0f, 0.0f);  // clamped
    CHECK(w.value(Param::Lightning) == 30.0f);
    w.set_state(State::Rain, 0.0f);  // drops the change
    CHECK(w.value(Param::Rain) == weather::preset(State::Rain)[10]);
}

TEST_CASE("weather: rain soaks surfaces, the sun dries them; snow settles and melts", "[weather]") {
    weather::WeatherSystem w;
    w.reset({});
    CHECK(w.wetness() == 0.0f);
    w.set(Param::Rain, 1.0f, 0.0f);
    run(w, weather::WeatherSystem::kSoakSeconds * 0.5);
    CHECK(w.wetness() == Approx(0.5f).margin(0.01));
    run(w, weather::WeatherSystem::kSoakSeconds);
    CHECK(w.wetness() == 1.0f);
    w.set(Param::Rain, 0.0f, 0.0f);
    run(w, weather::WeatherSystem::kDrySeconds * 0.25);
    CHECK(w.wetness() == Approx(0.75f).margin(0.01));
    run(w, weather::WeatherSystem::kDrySeconds);
    CHECK(w.wetness() == 0.0f);

    w.set(Param::Snow, 1.0f, 0.0f);
    run(w, weather::WeatherSystem::kSettleSeconds);
    CHECK(w.snow_cover() == Approx(1.0f).margin(0.01));
    w.set(Param::Snow, 0.0f, 0.0f);
    run(w, weather::WeatherSystem::kMeltSeconds * 0.5);
    CHECK(w.snow_cover() == Approx(0.5f).margin(0.01));
}

TEST_CASE("weather: lightning flashes at the storm's rate, the same for the same seed", "[weather]") {
    auto flashes = [](std::uint32_t seed, std::vector<double>& times) {
        weather::WeatherSystem w;
        weather::WeatherDesc d;
        d.state = State::Storm;
        d.seed = seed;
        w.reset(d);
        float peak = 0.0f;
        std::uint64_t last = 0;
        double t = 0.0;
        for (int i = 0; i < 60 * 600; ++i) {  // ten minutes
            w.update(1.0 / 60.0);
            t += 1.0 / 60.0;
            peak = std::max(peak, w.flash());
            if (w.flash_count() != last) {
                last = w.flash_count();
                times.push_back(t);
                const glm::vec2 o = w.flash_offset();
                CHECK(glm::length(o) >= 1500.0f);
                CHECK(glm::length(o) <= 7000.0f);
            }
        }
        CHECK(peak > 0.5f);
        CHECK(peak <= 1.5f);
        return w.flash_count();
    };
    std::vector<double> a, b, c;
    const std::uint64_t na = flashes(7, a);
    const std::uint64_t nb = flashes(7, b);
    flashes(8, c);
    CHECK(na == nb);
    CHECK(a == b);
    CHECK(a != c);
    // About 5 per minute, with at least 2.5 s between them.
    CHECK(na > 20);
    CHECK(na < 70);
    for (std::size_t i = 1; i < a.size(); ++i) CHECK(a[i] - a[i - 1] >= 2.5);

    // No lightning outside storms; flash_now starts one.
    weather::WeatherSystem w;
    w.reset({});
    run(w, 120.0, 0.5);
    CHECK(w.flash_count() == 0);
    w.flash_now();
    w.update(0.02);
    CHECK(w.flash() > 0.3f);
    run(w, 3.0);
    CHECK(w.flash() == 0.0f);
}
