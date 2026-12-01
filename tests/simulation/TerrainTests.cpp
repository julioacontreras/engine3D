// Terrain (Phase 9a): the CPU height function, the heightfield's sampling and normals.
// The GPU generator's agreement with the CPU is in TerrainGpuTests.cpp.

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>

#include "core/JobSystem.h"
#include "simulation/TerrainHeightfield.h"
#include "simulation/TerrainNoise.h"

using namespace engine;
using namespace engine::terrain;

namespace {

TerrainShape small_shape(std::uint32_t seed = 7) {
    TerrainShape s;
    s.size = 512.0f;
    s.resolution = 256;
    s.height = 200.0f;
    s.seed = seed;
    s.feature_size = 400.0f;
    return s;
}

}  // namespace

TEST_CASE("terrain noise: deterministic, seeded, continuous", "[terrain]") {
    // Lattice hash: fixed values (CPU and GPU must agree bit for bit).
    CHECK(lattice_hash(0, 0, 0) == lattice_hash(0, 0, 0));
    CHECK(lattice_hash(1, 2, 3) != lattice_hash(2, 1, 3));
    CHECK(lattice_hash(-5, 7, 1) != lattice_hash(-5, 7, 2));

    // Gradient noise is 0 at lattice points and continuous elsewhere.
    CHECK(gradient_noise(3.0f, -4.0f, 9) == Catch::Approx(0.0f).margin(1e-6));
    const float a = gradient_noise(3.25f, 1.5f, 9);
    const float b = gradient_noise(3.25f + 1e-4f, 1.5f, 9);
    CHECK(std::abs(a - b) < 1e-3f);

    // The analytic derivative matches a finite difference.
    float dx = 0.0f, dy = 0.0f;
    const float v = gradient_noise_d(0.37f, 2.81f, 5, dx, dy);
    const float e = 1e-3f;
    float unused0 = 0.0f, unused1 = 0.0f;
    const float vx = gradient_noise_d(0.37f + e, 2.81f, 5, unused0, unused1);
    const float vy = gradient_noise_d(0.37f, 2.81f + e, 5, unused0, unused1);
    CHECK(dx == Catch::Approx((vx - v) / e).margin(0.02));
    CHECK(dy == Catch::Approx((vy - v) / e).margin(0.02));
    CHECK(v == Catch::Approx(gradient_noise(0.37f, 2.81f, 5)).margin(1e-6));

    // Same seed, same heights; another seed, other heights.
    const NoiseParams p1 = make_noise_params(small_shape(7));
    const NoiseParams p2 = make_noise_params(small_shape(8));
    CHECK(sample_height(p1, 10, 20) == sample_height(p1, 10, 20));
    float diff = 0.0f;
    for (std::uint32_t i = 0; i < 64; ++i) diff += std::abs(sample_height(p1, i * 3, i * 2) - sample_height(p2, i * 3, i * 2));
    CHECK(diff > 1.0f);
}

TEST_CASE("terrain heightfield: built heights match the height function, range and node bounds", "[terrain]") {
    std::string error;
    const auto hf = build_heightfield(small_shape(), nullptr, error);
    REQUIRE(hf != nullptr);
    CHECK(hf->samples == 257);
    CHECK(hf->spacing == Catch::Approx(2.0f));
    const NoiseParams p = make_noise_params(small_shape());
    CHECK(hf->sample(0, 0) == sample_height(p, 0, 0));
    CHECK(hf->sample(100, 37) == sample_height(p, 100, 37));
    CHECK(hf->sample(256, 256) == sample_height(p, 256, 256));
    // Heights spread over a good part of [0, height]: hills, not a flat plane.
    CHECK(hf->min_height >= -1.0f);
    CHECK(hf->max_height <= 1.6f * 200.0f);
    CHECK(hf->max_height - hf->min_height > 40.0f);

    // Node bounds: level 0 has resolution / 64 nodes per side; each node's range holds its samples.
    REQUIRE(hf->node_levels.size() == 3);  // 4x4, 2x2, 1x1
    CHECK(hf->node_levels[0].nodes == 4);
    CHECK(hf->node_levels[2].nodes == 1);
    const glm::vec2 root = hf->node_levels[2].min_max[0];
    CHECK(root.x == hf->min_height);
    CHECK(root.y == hf->max_height);
    const glm::vec2 n12 = hf->node_levels[0].min_max[2 * 4 + 1];  // node (1, 2): samples 64..128 x 128..192
    for (std::uint32_t j = 128; j <= 192; j += 8) {
        for (std::uint32_t i = 64; i <= 128; i += 8) {
            CHECK(hf->sample(i, j) >= n12.x);
            CHECK(hf->sample(i, j) <= n12.y);
        }
    }

    // A job system gives the same heights.
    JobSystem jobs;
    jobs.init({});
    const auto hf2 = build_heightfield(small_shape(), &jobs, error);
    REQUIRE(hf2 != nullptr);
    CHECK(hf2->heights == hf->heights);
    jobs.shutdown();
}

TEST_CASE("terrain heightfield: sampling follows the triangles, normals follow the slope", "[terrain]") {
    std::string error;
    const auto hf = build_heightfield(small_shape(), nullptr, error);
    REQUIRE(hf != nullptr);
    const float s = hf->spacing;
    // At samples: exact.
    CHECK(hf->height_at(10 * s, 20 * s) == Catch::Approx(hf->sample(10, 20)));
    // On the cell diagonal (i, j) -> (i + 1, j + 1): the average of its ends.
    CHECK(hf->height_at(10.5f * s, 20.5f * s) == Catch::Approx(0.5f * (hf->sample(10, 20) + hf->sample(11, 21))));
    // Below the diagonal (fx > fz): plane through (i, j), (i + 1, j), (i + 1, j + 1).
    const float h00 = hf->sample(10, 20), h10 = hf->sample(11, 20), h11 = hf->sample(11, 21);
    CHECK(hf->height_at(10.75f * s, 20.25f * s) == Catch::Approx(h00 + 0.75f * (h10 - h00) + 0.25f * (h11 - h10)));
    // Outside: the border.
    CHECK(hf->height_at(-50.0f, 0.0f) == Catch::Approx(hf->sample(0, 0)));
    CHECK(hf->height_at(1e6f, 1e6f) == Catch::Approx(hf->sample(256, 256)));

    // Normals: unit length, up, and they tilt against the slope.
    const glm::vec3 n = hf->normal_at(100.3f * s, 50.7f * s);
    CHECK(glm::length(n) == Catch::Approx(1.0f).margin(1e-5));
    CHECK(n.y > 0.0f);
    std::uint32_t checked = 0;
    for (std::uint32_t j = 4; j < 250; j += 31) {
        for (std::uint32_t i = 4; i < 250; i += 29) {
            const float dhdx = (hf->sample(i + 1, j) - hf->sample(i - 1, j)) / (2.0f * s);
            const glm::vec3 sn = hf->sample_normal(i, j);
            if (std::abs(dhdx) > 0.05f) {
                CHECK((sn.x < 0.0f) == (dhdx > 0.0f));
                ++checked;
            }
        }
    }
    CHECK(checked > 5);
    // A flat heightfield has vertical normals.
    TerrainShape flat = small_shape();
    flat.height = 0.0f;
    const auto hf0 = build_heightfield(flat, nullptr, error);
    REQUIRE(hf0 != nullptr);
    CHECK(hf0->normal_at(33.0f, 77.0f).y == Catch::Approx(1.0f));
}

TEST_CASE("terrain shape validation", "[terrain]") {
    std::string error;
    TerrainShape s = small_shape();
    CHECK(validate_shape(s, error));
    s.resolution = 300;
    CHECK_FALSE(validate_shape(s, error));
    CHECK(error.find("power of two") != std::string::npos);
    s.resolution = 128;
    CHECK_FALSE(validate_shape(s, error));
    s = small_shape();
    s.heightmap = "assets/h.png";  // not resolved to a file
    CHECK_FALSE(validate_shape(s, error));
    CHECK(build_heightfield(s, nullptr, error) == nullptr);
}

// Not run by default: generation time of a large terrain (`engine_tests "[.terrain-bench]"`).
TEST_CASE("terrain heightfield: generation time", "[.terrain-bench]") {
    JobSystem jobs;
    jobs.init({});
    TerrainShape s;
    s.size = 4096.0f;
    s.resolution = 4096;
    s.height = 450.0f;
    std::string error;
    const auto t0 = std::chrono::steady_clock::now();
    const auto hf = build_heightfield(s, &jobs, error);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    REQUIRE(hf != nullptr);
    std::printf("4097^2 terrain: %.1f ms on %u workers, heights %.1f .. %.1f m\n", ms, jobs.worker_count(),
                hf->min_height, hf->max_height);
    jobs.shutdown();
}
