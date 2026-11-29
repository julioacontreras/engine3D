#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "rendering/Camera.h"
#include "rendering/TemporalJitter.h"

using namespace engine;
using Catch::Approx;

TEST_CASE("halton radical inverse matches the reference values", "[taa]") {
    CHECK(halton(0, 2) == Approx(0.0f));
    CHECK(halton(1, 2) == Approx(0.5f));
    CHECK(halton(2, 2) == Approx(0.25f));
    CHECK(halton(3, 2) == Approx(0.75f));
    CHECK(halton(1, 3) == Approx(1.0f / 3.0f));
    CHECK(halton(2, 3) == Approx(2.0f / 3.0f));
    CHECK(halton(4, 3) == Approx(4.0f / 9.0f));
}

TEST_CASE("jitter stays inside the pixel, repeats, and averages near the center", "[taa]") {
    const std::uint32_t n = 8;
    glm::vec2 sum(0.0f);
    for (std::uint64_t f = 0; f < n; ++f) {
        const glm::vec2 j = halton_jitter(f, n);
        CHECK(j.x > -0.5f);
        CHECK(j.x < 0.5f);
        CHECK(j.y > -0.5f);
        CHECK(j.y < 0.5f);
        CHECK(halton_jitter(f + n, n) == j);
        sum += j;
    }
    CHECK(std::abs(sum.x / n) < 0.07f);
    CHECK(std::abs(sum.y / n) < 0.07f);
}

TEST_CASE("jitter phase count grows with the upscaling ratio", "[taa]") {
    CHECK(jitter_phase_count(1.0f) == 8);
    CHECK(jitter_phase_count(1.5f) == 18);
    CHECK(jitter_phase_count(2.0f) == 32);
    CHECK(jitter_phase_count(10.0f) == 64);
    CHECK(jitter_phase_count(0.5f) == 8);
}

TEST_CASE("jittered projection moves the image by the jitter in pixels", "[taa]") {
    const std::uint32_t w = 1920, h = 1080;
    const glm::mat4 proj = perspective_reverse_z(glm::radians(45.0f), static_cast<float>(w) / h, 0.1f);
    const glm::vec2 jitter(0.25f, -0.375f);  // x right, y down
    const glm::mat4 jittered = jitter_projection(proj, jitter, w, h);
    for (const glm::vec4 p : {glm::vec4(0.3f, -0.2f, -2.0f, 1.0f), glm::vec4(-5.0f, 3.0f, -40.0f, 1.0f)}) {
        const glm::vec4 a = proj * p;
        const glm::vec4 b = jittered * p;
        // Pixel coordinates (x right, y down) from NDC.
        const glm::vec2 pa((a.x / a.w * 0.5f + 0.5f) * w, (0.5f - a.y / a.w * 0.5f) * h);
        const glm::vec2 pb((b.x / b.w * 0.5f + 0.5f) * w, (0.5f - b.y / b.w * 0.5f) * h);
        CHECK(pb.x - pa.x == Approx(jitter.x).margin(1e-3));
        CHECK(pb.y - pa.y == Approx(jitter.y).margin(1e-3));
        CHECK(b.z / b.w == Approx(a.z / a.w));  // depth unchanged
    }
}
