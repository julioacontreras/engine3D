// Terrain erosion and holes (Phase 9a follow-ups; README "Terrain erosion", "Terrain holes"):
// erosion is deterministic for any worker count and changes the heights in the expected way;
// the hole mask marks the right samples and hole_at() follows the triangle rule of the physics
// height field.

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

#include "core/JobSystem.h"
#include "simulation/TerrainErosion.h"
#include "physics/PhysicsTypes.h"
#include "simulation/TerrainHeightfield.h"

using namespace engine;
using namespace engine::terrain;

namespace {

TerrainShape eroded_shape() {
    TerrainShape s;
    s.size = 512.0f;
    s.resolution = 256;
    s.height = 160.0f;
    s.seed = 11;
    s.feature_size = 400.0f;
    s.erosion_sim.droplets_per_km2 = 400000.0f;  // ~105k droplets on 0.26 km2
    s.erosion_sim.thermal_iterations = 10;
    return s;
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

}  // namespace

TEST_CASE("terrain erosion: deterministic for any number of workers", "[terrain][erosion]") {
    const TerrainShape shape = eroded_shape();
    std::string error;
    auto single = build_heightfield(shape, nullptr, error);
    REQUIRE(single != nullptr);
    JobSystem jobs2;
    jobs2.init({.worker_count = 2});
    JobSystem jobs7;
    jobs7.init({.worker_count = 7});
    auto two = build_heightfield(shape, &jobs2, error);
    auto seven = build_heightfield(shape, &jobs7, error);
    auto again = build_heightfield(shape, &jobs7, error);
    REQUIRE(two != nullptr);
    REQUIRE(seven != nullptr);
    CHECK(same_bits(single->heights, two->heights));
    CHECK(same_bits(single->heights, seven->heights));
    CHECK(same_bits(seven->heights, again->heights));
    CHECK(single->erosion_droplets > 100000);

    // Another erosion seed gives other heights.
    TerrainShape other = shape;
    other.erosion_sim.seed = 5;
    auto reseeded = build_heightfield(other, &jobs2, error);
    REQUIRE(reseeded != nullptr);
    CHECK_FALSE(same_bits(single->heights, reseeded->heights));
}

TEST_CASE("terrain erosion: carves and deposits, mass roughly kept, GPU heights uploaded", "[terrain][erosion]") {
    TerrainShape plain = eroded_shape();
    plain.erosion_sim = TerrainErosion{};
    CHECK(plain.gpu_generated());
    CHECK_FALSE(eroded_shape().gpu_generated());
    std::string error;
    JobSystem jobs;
    jobs.init({.worker_count = 4});
    auto before = build_heightfield(plain, &jobs, error);
    auto after = build_heightfield(eroded_shape(), &jobs, error);
    REQUIRE(before != nullptr);
    REQUIRE(after != nullptr);
    double sum_before = 0.0, sum_after = 0.0;
    float lowered = 0.0f, raised = 0.0f;
    for (std::size_t i = 0; i < before->heights.size(); ++i) {
        sum_before += before->heights[i];
        sum_after += after->heights[i];
        lowered = std::max(lowered, before->heights[i] - after->heights[i]);
        raised = std::max(raised, after->heights[i] - before->heights[i]);
    }
    CHECK(lowered > 0.05f);  // gullies
    CHECK(raised > 0.05f);   // deposits
    CHECK(lowered < 40.0f);  // no runaway pits
    CHECK(raised < 40.0f);
    CHECK(after->erosion_max_lowered == Catch::Approx(lowered));
    // Droplets that leave the grid carry their sediment away and evaporated droplets drop
    // theirs: the volume stays within a small share of the relief.
    const double mean_change = std::abs(sum_after - sum_before) / static_cast<double>(before->heights.size());
    CHECK(mean_change < 0.5);

    // Thermal only: slopes steeper than the talus relax, nothing gets steeper overall.
    TerrainShape thermal = plain;
    thermal.erosion_sim.thermal_iterations = 40;
    thermal.erosion_sim.talus = 25.0f;
    auto relaxed = build_heightfield(thermal, &jobs, error);
    REQUIRE(relaxed != nullptr);
    auto max_step = [](const TerrainHeightfield& h) {
        float m = 0.0f;
        for (std::uint32_t j = 0; j < h.samples; ++j) {
            for (std::uint32_t i = 0; i + 1 < h.samples; ++i) m = std::max(m, std::abs(h.sample(i + 1, j) - h.sample(i, j)));
        }
        return m;
    };
    CHECK(max_step(*relaxed) < max_step(*before));
}

TEST_CASE("run-time erosion of a disc: deterministic, inside the disc, bounds refreshed", "[terrain][erosion]") {
    TerrainShape plain = eroded_shape();
    plain.erosion_sim = TerrainErosion{};
    std::string error;
    auto base = build_heightfield(plain, nullptr, error);
    REQUIRE(base != nullptr);
    TerrainErosion e;
    e.droplets_per_km2 = 3.0e6f;
    e.thermal_iterations = 6;
    const float cx = 100.0f, cy = 140.0f, radius = 40.0f;
    auto run = [&](JobSystem* jobs, ErosionRect& rect) {
        TerrainHeightfield h = *base;
        erode_disc(h.heights, h.samples, h.spacing, e, 7u, cx, cy, radius, jobs, rect);
        refresh_bounds(h, rect.x0, rect.y0, rect.x0 + rect.size - 1, rect.y0 + rect.size - 1);
        return h;
    };
    JobSystem jobs3;
    jobs3.init({.worker_count = 3});
    ErosionRect a, b;
    const TerrainHeightfield single = run(nullptr, a);
    const TerrainHeightfield three = run(&jobs3, b);
    CHECK(same_bits(single.heights, three.heights));
    CHECK(a.x0 == b.x0);
    CHECK(a.size == 81);
    CHECK(a.x0 == 60);
    CHECK(a.y0 == 100);
    float changed_inside = 0.0f, changed_outside = 0.0f;
    for (std::uint32_t j = 0; j < single.samples; ++j) {
        for (std::uint32_t i = 0; i < single.samples; ++i) {
            const float d = std::abs(single.sample(i, j) - base->sample(i, j));
            const float r = std::hypot(static_cast<float>(i) - cx, static_cast<float>(j) - cy);
            (r < radius ? changed_inside : changed_outside) = std::max(r < radius ? changed_inside : changed_outside, d);
        }
    }
    CHECK(changed_inside > 0.05f);
    CHECK(changed_outside == 0.0f);
    // The LOD bounds still hold every sample after the edit.
    const TerrainHeightfield::NodeLevel& level0 = single.node_levels.front();
    for (std::uint32_t b0 = 0; b0 < level0.nodes; ++b0) {
        for (std::uint32_t a0 = 0; a0 < level0.nodes; ++a0) {
            const glm::vec2 m = level0.min_max[std::size_t{b0} * level0.nodes + a0];
            for (std::uint32_t j = b0 * kNodeCells; j <= (b0 + 1) * kNodeCells; ++j)
                for (std::uint32_t i = a0 * kNodeCells; i <= (a0 + 1) * kNodeCells; ++i) {
                    REQUIRE(single.sample(i, j) >= m.x);
                    REQUIRE(single.sample(i, j) <= m.y);
                }
        }
    }
    const auto [lo, hi] = std::minmax_element(single.heights.begin(), single.heights.end());
    CHECK(single.min_height == *lo);
    CHECK(single.max_height == *hi);
}

TEST_CASE("terrain holes: mask from shapes, triangle rule, physics data", "[terrain][holes]") {
    TerrainShape s;
    s.size = 256.0f;
    s.resolution = 256;  // 1 m spacing, samples at entity-relative -128 .. 128
    s.height = 50.0f;
    TerrainHole circle;
    circle.center = glm::vec2(-50.0f, 20.0f);
    circle.radius = 4.0f;
    TerrainHole box;
    box.shape = TerrainHole::Shape::Box;
    box.center = glm::vec2(40.0f, -30.0f);
    box.size = glm::vec2(10.0f, 2.0f);
    box.rotation = 90.0f;  // 2 m along x, 10 m along z
    s.holes = {circle, box};
    CHECK(s.has_holes());
    std::string error;
    auto h = build_heightfield(s, nullptr, error);
    REQUIRE(h != nullptr);
    REQUIRE(h->holes.size() == std::size_t{h->samples} * h->samples);
    // Circle: samples within 4 m of (-50, 20) -> local (78, 148).
    CHECK(h->hole_sample(78, 148));
    CHECK(h->hole_sample(81, 148));
    CHECK_FALSE(h->hole_sample(83, 148));
    // Box rotated 90 degrees: 2 m wide in x, 10 m long in z around local (168, 98).
    CHECK(h->hole_sample(168, 103));
    CHECK(h->hole_sample(168, 94));
    CHECK_FALSE(h->hole_sample(171, 98));
    CHECK_FALSE(h->hole_sample(168, 105));
    // Count: pi r^2 ~ 50 samples plus 3 x 11 box samples.
    CHECK(h->hole_samples > 70);
    CHECK(h->hole_samples < 100);
    // hole_at: every triangle touching a hole sample is removed.
    CHECK(h->hole_at(78.2f, 148.3f));
    CHECK(h->hole_at(82.5f, 148.5f));        // cell (82, 148): its corner (82, 148) is exactly 4 m away
    CHECK_FALSE(h->hole_at(100.0f, 100.0f));
    CHECK_FALSE(h->hole_at(-1.0f, 5.0f));
    // Coverage pyramid for the renderer: level 0 is the mask; level 1 averages 2 x 2.
    REQUIRE(h->hole_levels.size() >= 2);
    CHECK(h->hole_levels[0][std::size_t{148} * h->samples + 78] == 255);
    CHECK(h->hole_levels[1][std::size_t{74} * (h->samples / 2) + 39] == 255);
    // No holes: nothing allocated, nothing removed.
    TerrainShape plain = s;
    plain.holes.clear();
    auto p = build_heightfield(plain, nullptr, error);
    REQUIRE(p != nullptr);
    CHECK(p->holes.empty());
    CHECK(p->hole_levels.empty());
    CHECK_FALSE(p->hole_at(78.0f, 148.0f));
    // Holes do not change the heights.
    CHECK(same_bits(p->heights, h->heights));
}

TEST_CASE("terrain physics: height fields of any power-of-two size cook, with holes", "[terrain][holes]") {
    // Regression: Jolt's bits-per-sample estimate read past the samples of a 1025^2 island.
    TerrainShape s;
    s.size = 1024.0f;
    s.resolution = 1024;
    s.height = 300.0f;
    s.seed = 3;
    s.feature_size = 500.0f;
    s.island = 0.6f;
    s.holes = {TerrainHole{}};
    std::string error;
    auto h = build_heightfield(s, nullptr, error);
    REQUIRE(h != nullptr);
    CHECK(cook_heightfield(h->heights, h->samples, h->spacing, 0.01f, error, h->holes) != nullptr);
    CHECK(cook_heightfield(h->heights, h->samples, h->spacing, 0.01f, error) != nullptr);
}
