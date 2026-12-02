// The wind field (Phase 9c): direction convention, the mean wind, gusts that travel downwind,
// turbulence bounds, the noise behind them, and the velocity <-> description conversion that
// scene.set_wind uses. The GPU mirror is shaders/include/wind.slang.

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>

#include "simulation/Wind.h"

using namespace engine;
using Catch::Approx;

TEST_CASE("wind: direction convention matches the ocean's", "[wind]") {
    // 0 degrees blows toward -Z, 90 toward -X.
    const glm::vec2 a = wind::direction_vector(0.0f);
    CHECK(a.x == Approx(0.0f).margin(1e-6));
    CHECK(a.y == Approx(-1.0f));
    const glm::vec2 b = wind::direction_vector(90.0f);
    CHECK(b.x == Approx(-1.0f));
    CHECK(b.y == Approx(0.0f).margin(1e-6));
}

TEST_CASE("wind: calm and steady winds", "[wind]") {
    wind::WindDesc w;
    w.speed = 0.0f;
    CHECK(glm::length(wind::wind_at(w, {}, glm::vec3(10.0f, 0.0f, -3.0f))) == 0.0f);

    // No gusts and no turbulence: the mean wind everywhere.
    w.speed = 7.0f;
    w.direction = 30.0f;
    w.gusts = 0.0f;
    w.turbulence = 0.0f;
    w.updraft = 0.5f;
    const glm::vec3 mean = wind::mean_velocity(w);
    for (float x : {-100.0f, 0.0f, 333.0f}) {
        const glm::vec3 v = wind::wind_at(w, {}, glm::vec3(x, 2.0f, x * 0.5f));
        CHECK(v.x == Approx(mean.x));
        CHECK(v.y == Approx(0.5f));
        CHECK(v.z == Approx(mean.z));
    }
    CHECK(glm::length(glm::vec2(mean.x, mean.z)) == Approx(7.0f));
}

TEST_CASE("wind: gusts stay in range and roll downwind with the mean wind", "[wind]") {
    wind::WindDesc w;
    w.speed = 10.0f;
    w.direction = 60.0f;
    w.gusts = 0.6f;
    w.gust_size = 40.0f;
    w.turbulence = 0.0f;
    float lo = 10.0f, hi = 0.0f;
    for (int i = 0; i < 400; ++i) {
        const glm::vec3 p(static_cast<float>(i) * 7.3f, 0.0f, static_cast<float>(i % 37) * 11.1f);
        const float g = wind::gust_factor(w, {}, p);
        lo = std::min(lo, g);
        hi = std::max(hi, g);
    }
    CHECK(lo >= 1.0f - 0.5f * w.gusts - 1e-5f);
    CHECK(hi <= 1.0f + 1.5f * w.gusts + 1e-5f);
    CHECK(hi - lo > 0.5f);  // there are gusts and lulls

    // After dt seconds the pattern has moved speed * dt metres downwind.
    wind::WindPhase phase;
    wind::advance(phase, w, 2.5);
    const glm::vec2 d = wind::direction_vector(w.direction);
    for (const glm::vec3 p : {glm::vec3(0.0f), glm::vec3(120.0f, 0.0f, -40.0f), glm::vec3(-7.0f, 3.0f, 900.0f)}) {
        const glm::vec3 moved = p + glm::vec3(d.x, 0.0f, d.y) * (w.speed * 2.5f);
        CHECK(wind::gust_factor(w, phase, moved) == Approx(wind::gust_factor(w, {}, p)).margin(2e-4));
    }
}

TEST_CASE("wind: turbulence wobbles direction and speed within bounds", "[wind]") {
    wind::WindDesc w;
    w.speed = 5.0f;
    w.gusts = 0.0f;
    w.turbulence = 1.0f;
    const glm::vec2 mean = wind::direction_vector(w.direction);
    bool varied = false;
    for (int i = 0; i < 200; ++i) {
        const glm::vec3 v = wind::wind_at(w, {0.0, i * 0.37}, glm::vec3(static_cast<float>(i) * 1.7f, 0.0f, 3.0f));
        const glm::vec2 h(v.x, v.z);
        const float speed = glm::length(h);
        CHECK(speed >= 5.0f * 0.6f - 1e-4f);
        CHECK(speed <= 5.0f * 1.4f + 1e-4f);
        const float angle = std::acos(std::clamp(glm::dot(h / speed, mean), -1.0f, 1.0f));
        CHECK(angle <= 0.6f + 1e-4f);  // at most 0.5 x 1.2 radians off the mean direction
        varied = varied || angle > 0.05f;
    }
    CHECK(varied);
}

TEST_CASE("wind: value noise is deterministic, bounded, continuous and periodic", "[wind]") {
    CHECK(wind::value_noise(3.25f, -7.5f, 11u) == wind::value_noise(3.25f, -7.5f, 11u));
    CHECK(wind::value_noise(3.25f, -7.5f, 11u) != wind::value_noise(3.25f, -7.5f, 12u));
    for (int i = 0; i < 1000; ++i) {
        const float x = static_cast<float>(i) * 0.731f - 300.0f, y = static_cast<float>(i % 97) * 1.37f;
        const float n = wind::value_noise(x, y, 5u);
        CHECK(n >= 0.0f);
        CHECK(n <= 1.0f);
        CHECK(std::abs(wind::value_noise(x + 1e-3f, y, 5u) - n) < 0.01f);
        // The lattice repeats every kLatticePeriod cells (wrapped phases stay seamless).
        CHECK(wind::value_noise(x + static_cast<float>(wind::kLatticePeriod), y, 5u) == Approx(n).margin(2e-3));
    }
}

TEST_CASE("wind: phases wrap and scene.set_wind's velocity round trips", "[wind]") {
    wind::WindDesc w;
    w.speed = 30.0f;
    w.gust_size = 5.0f;
    wind::WindPhase phase;
    for (int i = 0; i < 10000; ++i) wind::advance(phase, w, 1.0 / 60.0);
    CHECK(phase.gust >= 0.0);
    CHECK(phase.gust < wind::kLatticePeriod);
    CHECK(phase.swirl >= 0.0);
    CHECK(phase.swirl < wind::kLatticePeriod);

    wind::WindDesc v;
    v.gusts = 0.4f;
    wind::set_from_velocity(v, glm::vec3(-3.0f, 1.0f, -4.0f));
    CHECK(v.speed == Approx(5.0f));
    CHECK(v.updraft == Approx(1.0f));
    CHECK(v.gusts == 0.4f);  // untouched
    const glm::vec3 back = wind::mean_velocity(v);
    CHECK(back.x == Approx(-3.0f));
    CHECK(back.y == Approx(1.0f));
    CHECK(back.z == Approx(-4.0f));
    // A vertical-only vector keeps the direction.
    const float before = v.direction;
    wind::set_from_velocity(v, glm::vec3(0.0f, 2.0f, 0.0f));
    CHECK(v.direction == before);
    CHECK(v.speed == 0.0f);
}
