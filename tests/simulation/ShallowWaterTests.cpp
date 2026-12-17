// Shallow water (simulation/ShallowWater.h): the virtual-pipes solver keeps a lake at rest, conserves
// the water it is given, runs downhill and out of open borders, drains at the rate asked, makes a
// whirlpool over an open drain, and gives the same bits with any number of workers.

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstring>

#include "core/JobSystem.h"
#include "simulation/ShallowWater.h"

using namespace engine;
using namespace engine::water;

namespace {

ShallowWaterDesc grid(std::uint32_t n, float cell) {
    ShallowWaterDesc d;
    d.cells_x = d.cells_z = n;
    d.cell_size = cell;
    return d;
}

// A round bowl: 0 in the middle, rising to `rim` at radius `r`, flat beyond.
BedFunction bowl(glm::vec2 c, float r, float rim) {
    return [=](float x, float z) {
        const float t = std::min(glm::length(glm::vec2(x, z) - c) / r, 1.0f);
        return rim * t * t;
    };
}

void run(ShallowWater& w, float seconds, float dt = 1.0f / 60.0f) {
    const int steps = static_cast<int>(std::lround(seconds / dt));
    for (int i = 0; i < steps; ++i) w.step(dt);
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

}  // namespace

TEST_CASE("shallow water: a lake at rest stays at rest", "[water]") {
    ShallowWaterDesc d = grid(64, 1.0f);
    d.initial_fill = true;
    d.initial_level = 6.0f;
    ShallowWater w;
    REQUIRE(w.init(d, bowl({32.0f, 32.0f}, 30.0f, 10.0f)));
    const double v0 = w.volume();
    REQUIRE(v0 > 1000.0);
    run(w, 10.0f);
    CHECK(w.stats().max_speed < 1e-4f);
    CHECK(w.volume() == Catch::Approx(v0).epsilon(1e-6));
    const WaterSample s = w.sample(32.0f, 32.0f);
    CHECK(s.wet);
    CHECK(s.height == Catch::Approx(6.0f).margin(1e-3));
    // On the rim, above the water: dry, the surface is the bed.
    const WaterSample dry = w.sample(62.0f, 32.0f);
    CHECK_FALSE(dry.wet);
    CHECK(dry.height == Catch::Approx(dry.bed));
}

TEST_CASE("shallow water: a dam break conserves the water and levels out", "[water]") {
    ShallowWaterDesc d = grid(80, 1.0f);
    ShallowWater w;
    REQUIRE(w.init(d, [](float, float) { return 0.0f; }));
    // 2 m of water on the left half.
    REQUIRE(w.add_water(20.0f, 40.0f, 0.0f, 0.0) == 0.0);
    for (int j = 0; j < 80; ++j) {
        for (int i = 0; i < 40; ++i) w.add_water(i + 0.5f, j + 0.5f, 0.1f, 2.0);
    }
    const double v0 = w.volume();
    CHECK(v0 == Catch::Approx(80.0 * 40.0 * 2.0).epsilon(1e-5));
    // The front runs out at a few m/s (the pipes model slows a front over dry ground).
    run(w, 5.0f);
    CHECK(w.sample(55.0f, 40.0f).wet);
    CHECK_FALSE(w.sample(75.0f, 40.0f).wet);
    CHECK(w.stats().max_speed > 0.5f);
    run(w, 115.0f);
    CHECK(w.volume() == Catch::Approx(v0).epsilon(1e-4));
    // Closed box: it settles towards the mean depth, 1 m.
    CHECK(w.sample(10.0f, 40.0f).depth == Catch::Approx(1.0f).margin(0.05));
    CHECK(w.sample(70.0f, 40.0f).depth == Catch::Approx(1.0f).margin(0.05));
}

TEST_CASE("shallow water: a river runs downhill and out of an open border", "[water]") {
    ShallowWaterDesc d = grid(96, 1.0f);
    d.border[1] = Border::Open;  // +x
    WaterSource spring;
    spring.id = "spring";
    spring.center = {4.0f, 48.0f};
    spring.radius = 3.0f;
    spring.rate = 4.0f;
    d.sources.push_back(spring);
    ShallowWater w;
    // A slope down towards +x, with a channel along z = 48.
    REQUIRE(w.init(d, [](float x, float z) { return 20.0f - 0.1f * x + 0.02f * (z - 48.0f) * (z - 48.0f); }));
    run(w, 90.0f);
    CHECK(w.outflow_total() > 0.0);
    const WaterSample mid = w.sample(48.0f, 48.0f);
    CHECK(mid.wet);
    CHECK(mid.velocity.x > 0.1f);
    CHECK_FALSE(w.sample(48.0f, 5.0f).wet);
    // Everything added is in the grid or went out.
    CHECK(w.added_total() == Catch::Approx(w.volume() + w.outflow_total()).epsilon(1e-3));
    CHECK(w.source(0).rate == 4.0f);
    CHECK(w.find_source("spring") == 0);
    CHECK(w.find_source("nope") == -1);
}

TEST_CASE("shallow water: a drain empties a basin at its rate and makes a whirlpool", "[water]") {
    ShallowWaterDesc d = grid(64, 1.0f);
    d.initial_fill = true;
    d.initial_level = 3.0f;
    WaterDrain outlet;
    outlet.id = "outlet";
    outlet.center = {32.0f, 32.0f};
    outlet.radius = 2.0f;
    outlet.rate = 20.0f;
    outlet.enabled = false;
    d.drains.push_back(outlet);
    ShallowWater w;
    REQUIRE(w.init(d, [](float, float) { return 0.0f; }));
    const double v0 = w.volume();
    run(w, 2.0f);
    CHECK(w.drained_total() == 0.0);
    CHECK(w.vortex_height(34.0f, 32.0f) == 0.0f);

    w.set_drain_enabled(0, true);
    run(w, 30.0f);
    CHECK(w.drain_outflow(0) == Catch::Approx(20.0f).epsilon(0.02));
    CHECK(w.drained_total() == Catch::Approx(600.0).epsilon(0.02));
    CHECK(w.volume() + w.drained_total() == Catch::Approx(v0).epsilon(1e-4));

    // The whirlpool: the surface dips over the drain and the water turns around it.
    const WaterSample near = w.sample(34.0f, 32.0f);
    const WaterSample far = w.sample(5.0f, 5.0f);
    CHECK(near.height < far.height - 0.05f);
    // Counter-clockwise seen from above: east of the drain the water goes to -z.
    CHECK(w.vortex_velocity(34.0f, 32.0f).y < -0.5f);
    CHECK(w.vortex_velocity(30.0f, 32.0f).y > 0.5f);

    // Closing it stops the outflow and the whirlpool.
    w.set_drain_enabled(0, false);
    CHECK(w.drain_outflow(0) == 0.0f);
    CHECK(w.vortex_height(34.0f, 32.0f) == 0.0f);
}

TEST_CASE("shallow water: a drain with reach lowers a big lake evenly, and fill_to refills it", "[water]") {
    ShallowWaterDesc d = grid(128, 2.0f);
    d.initial_fill = true;
    d.initial_level = 10.0f;
    WaterDrain spillway;
    spillway.id = "spillway";
    spillway.center = {128.0f, 128.0f};
    spillway.radius = 4.0f;
    spillway.reach = 200.0f;
    spillway.rate = 4000.0f;
    spillway.enabled = true;
    d.drains.push_back(spillway);
    ShallowWater w;
    // A flat-bottomed basin 6 m deep at y = 4, rising at the edges.
    REQUIRE(w.init(d, [](float x, float z) {
        const float e = std::max(std::abs(x - 128.0f), std::abs(z - 128.0f));
        return e < 100.0f ? 4.0f : 4.0f + (e - 100.0f);
    }));
    const double v0 = w.volume();
    run(w, 20.0f);
    CHECK(w.drained_total() == Catch::Approx(80000.0).epsilon(0.02));
    CHECK(w.volume() + w.drained_total() == Catch::Approx(v0).epsilon(1e-4));
    // The level fell everywhere, not only at the drain (no hole): within half a metre.
    const float centre = w.sample(140.0f, 128.0f).height - w.vortex_height(140.0f, 128.0f);
    const float edge = w.sample(50.0f, 50.0f).height;
    CHECK(edge < 9.0f);
    CHECK(std::abs(centre - edge) < 0.5f);
    // The whirlpool at full rate.
    CHECK(glm::length(w.vortex_velocity(131.0f, 128.0f)) > 2.0f);

    // Close it and refill to 10 m.
    w.set_drain_enabled(0, false);
    w.fill_to(10.0f, 8000.0f, 128.0f, 128.0f);
    CHECK(w.filling());
    run(w, 30.0f);
    CHECK_FALSE(w.filling());
    run(w, 10.0f);
    CHECK(w.sample(50.0f, 50.0f).height == Catch::Approx(10.0f).margin(0.05));
    CHECK(w.volume() == Catch::Approx(v0).epsilon(0.01));
}

TEST_CASE("shallow water: rain fills a basin", "[water]") {
    ShallowWaterDesc d = grid(32, 2.0f);
    ShallowWater w;
    REQUIRE(w.init(d, bowl({32.0f, 32.0f}, 30.0f, 5.0f)));
    w.set_rain(0.01f);  // 1 cm/s: a downpour for a quick test
    run(w, 10.0f);
    CHECK(w.added_total() == Catch::Approx(64.0 * 64.0 * 0.1).epsilon(1e-3));
    CHECK(w.volume() == Catch::Approx(w.added_total()).epsilon(1e-4));
    run(w, 60.0f);
    // The water ran into the middle.
    CHECK(w.sample(32.0f, 32.0f).depth > w.sample(58.0f, 32.0f).depth + 0.2f);
}

TEST_CASE("shallow water: the initial fill only floods the seed's basin", "[water]") {
    ShallowWaterDesc d = grid(64, 1.0f);
    d.initial_fill = true;
    d.initial_level = 2.0f;
    d.has_fill_seed = true;
    d.fill_seed = {16.0f, 32.0f};
    // Two pits separated by a ridge at x = 32.
    ShallowWater w;
    REQUIRE(w.init(d, [](float x, float) { return std::abs(x - 32.0f) < 2.0f ? 5.0f : 0.0f; }));
    CHECK(w.sample(16.0f, 32.0f).depth == Catch::Approx(2.0f));
    CHECK_FALSE(w.sample(48.0f, 32.0f).wet);
}

TEST_CASE("shallow water: a splash keeps the volume", "[water]") {
    ShallowWaterDesc d = grid(64, 1.0f);
    d.initial_fill = true;
    d.initial_level = 2.0f;
    ShallowWater w;
    REQUIRE(w.init(d, [](float, float) { return 0.0f; }));
    const double v0 = w.volume();
    w.disturb(32.0f, 32.0f, 8.0f, 0.5f);
    CHECK(w.sample(32.0f, 32.0f).depth > 2.2f);
    CHECK(w.volume() == Catch::Approx(v0).epsilon(1e-6));
    run(w, 3.0f);
    CHECK(w.stats().max_speed > 0.01f);
    CHECK(w.volume() == Catch::Approx(v0).epsilon(1e-5));
}

TEST_CASE("shallow water: the same bits with any number of workers", "[water]") {
    ShallowWaterDesc d = grid(160, 1.0f);
    d.initial_fill = true;
    d.initial_level = 4.0f;
    d.border[0] = Border::Open;
    WaterDrain drain;
    drain.center = {80.0f, 80.0f};
    drain.rate = 30.0f;
    drain.enabled = true;
    d.drains.push_back(drain);
    WaterSource src;
    src.center = {150.0f, 150.0f};
    src.rate = 10.0f;
    d.sources.push_back(src);
    d.rain = 1e-4f;
    const BedFunction bed = bowl({80.0f, 80.0f}, 70.0f, 8.0f);

    JobSystem jobs2;
    jobs2.init({.worker_count = 2});
    JobSystem jobs7;
    jobs7.init({.worker_count = 7});
    ShallowWater a, b, c;
    REQUIRE(a.init(d, bed, nullptr));
    REQUIRE(b.init(d, bed, &jobs2));
    REQUIRE(c.init(d, bed, &jobs7));
    for (int i = 0; i < 120; ++i) {
        a.step(1.0f / 60.0f);
        b.step(1.0f / 60.0f);
        c.step(1.0f / 60.0f);
    }
    CHECK(same_bits(a.depths(), b.depths()));
    CHECK(same_bits(a.depths(), c.depths()));
    CHECK(a.volume() == c.volume());
    CHECK(a.drained_total() == c.drained_total());
}

TEST_CASE("shallow water: bad descriptions are refused", "[water]") {
    ShallowWater w;
    CHECK_FALSE(w.init(grid(1, 1.0f), [](float, float) { return 0.0f; }));
    CHECK_FALSE(w.error().empty());
    CHECK_FALSE(w.init(grid(8, 0.0f), [](float, float) { return 0.0f; }));
    CHECK_FALSE(w.init(grid(8, 1.0f), BedFunction{}));
    CHECK_FALSE(w.valid());
    CHECK_FALSE(w.sample(1.0f, 1.0f).wet);
}

// Timing at the showcase's size (hidden: run with "[.water-perf]").
TEST_CASE("shallow water: step time on a 512 x 512 lake", "[.water-perf]") {
    ShallowWaterDesc d = grid(512, 2.0f);
    d.initial_fill = true;
    d.initial_level = 12.0f;
    WaterDrain drain;
    drain.center = {512.0f, 512.0f};
    drain.rate = 80.0f;
    drain.enabled = true;
    d.drains.push_back(drain);
    JobSystem jobs;
    jobs.init();
    ShallowWater w;
    REQUIRE(w.init(d, bowl({512.0f, 512.0f}, 480.0f, 30.0f), &jobs));
    run(w, 1.0f);
    double total = 0.0;
    for (int i = 0; i < 120; ++i) {
        w.step(1.0f / 60.0f);
        total += w.stats().step_ms;
    }
    WARN("512^2 step: " << total / 120.0 << " ms, substeps " << w.stats().substeps << ", workers " << jobs.worker_count());
}
