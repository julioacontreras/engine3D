#include <array>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "simulation/WeatherThunder.h"

using namespace engine::weather;
using Catch::Approx;

TEST_CASE("Thunder is heard after the sound's travel time", "[weather]") {
    ThunderScheduler s;
    s.flash({0, 0, 0}, {0, 0, 3430}, 1.0f);  // 3430 m: 10 s
    std::array<ThunderEvent, 4> out{};
    REQUIRE(s.update(9.9f, out) == 0);
    REQUIRE(s.pending() == 1);
    REQUIRE(s.update(0.2f, out) == 1);
    CHECK(out[0].distance == Approx(3430.0f));
    CHECK(out[0].direction.z == Approx(1.0f));
    CHECK(s.pending() == 0);
}

TEST_CASE("Thunder is quieter and lower with distance", "[weather]") {
    CHECK(ThunderScheduler::volume_at(500.0f) == Approx(1.0f));
    CHECK(ThunderScheduler::volume_at(3000.0f) == Approx(0.5f));
    CHECK(ThunderScheduler::volume_at(1e6f) == Approx(ThunderScheduler::kMinVolume));
    CHECK(ThunderScheduler::pitch_at(500.0f) == Approx(1.0f));
    CHECK(ThunderScheduler::pitch_at(4500.0f) < 1.0f);
    CHECK(ThunderScheduler::pitch_at(20000.0f) == Approx(0.7f));
}

TEST_CASE("Thunder events come out in arrival order within the budget", "[weather]") {
    ThunderScheduler s;
    s.flash({0, 0, 0}, {6860, 0, 0});  // 20 s
    s.flash({0, 0, 0}, {1715, 0, 0});  // 5 s
    std::array<ThunderEvent, 2> out{};
    REQUIRE(s.update(6.0f, out) == 1);
    CHECK(out[0].distance == Approx(1715.0f));
    REQUIRE(s.update(15.0f, out) == 1);
    CHECK(out[0].distance == Approx(6860.0f));

    // Full: a nearer flash replaces the farthest waiting one; a farther one is dropped.
    for (int i = 0; i < 8; ++i) s.flash({0, 0, 0}, {1000.0f + 500.0f * float(i), 0, 0});
    REQUIRE(s.pending() == ThunderScheduler::kMaxPending);
    s.flash({0, 0, 0}, {20000, 0, 0});
    CHECK(s.pending() == ThunderScheduler::kMaxPending);
    s.flash({0, 0, 0}, {800, 0, 0});
    float farthest = 0.0f;
    for (std::size_t i = 0; i < s.pending(); ++i) farthest = std::max(farthest, s.event(i).distance);
    CHECK(farthest == Approx(4000.0f));
}
