// Octahedral impostor view mapping (Phase 9c; rendering/Impostor.h, mirrored in
// shaders/include/impostor_common.slang): encode/decode, the frame grid, the three-frame blend
// and the projection into a frame and the atlas.

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>

#include "rendering/Impostor.h"

using namespace engine;
using Catch::Approx;

namespace {

glm::vec3 direction(float azimuth_deg, float elevation_deg) {
    const float a = glm::radians(azimuth_deg), e = glm::radians(elevation_deg);
    return glm::vec3(std::cos(e) * std::sin(a), std::sin(e), std::cos(e) * std::cos(a));
}

}  // namespace

TEST_CASE("impostor: octahedral and hemi-octahedral maps round trip", "[impostor]") {
    for (float el = -85.0f; el <= 90.0f; el += 7.0f) {
        for (float az = -180.0f; az < 180.0f; az += 13.0f) {
            const glm::vec3 d = direction(az, el);
            const glm::vec2 uv = impostor::encode(d, false);
            CHECK(uv.x >= 0.0f);
            CHECK(uv.x <= 1.0f);
            CHECK(uv.y >= 0.0f);
            CHECK(uv.y <= 1.0f);
            const glm::vec3 back = impostor::decode(uv, false);
            CHECK(glm::dot(back, d) == Approx(1.0f).margin(1e-4));
            if (el >= 0.0f) {
                const glm::vec3 hemi = impostor::decode(impostor::encode(d, true), true);
                CHECK(glm::dot(hemi, d) == Approx(1.0f).margin(1e-4));
            }
        }
    }
    // Below the horizon the hemisphere map clamps to the horizon.
    const glm::vec3 below = impostor::decode(impostor::encode(direction(40.0f, -30.0f), true), true);
    CHECK(below.y == Approx(0.0f).margin(1e-5));
    // The grid's corners and centre.
    // Hemisphere: the grid's corners lie on the horizon, its centre looks straight down.
    CHECK(impostor::frame_direction(0, 0, 8, true).y == Approx(0.0f).margin(1e-6));
    CHECK(impostor::frame_direction(7, 7, 8, true).y == Approx(0.0f).margin(1e-6));
    CHECK(impostor::frame_direction(4, 4, 9, true).y == Approx(1.0f));
    CHECK(impostor::decode(glm::vec2(0.5f), false).y == Approx(1.0f));
}

TEST_CASE("impostor: three frames around any direction, weights sum to one", "[impostor]") {
    for (const bool hemi : {true, false}) {
        const std::uint32_t frames = 8;
        for (float el = hemi ? 0.0f : -80.0f; el <= 90.0f; el += 9.0f) {
            for (float az = -180.0f; az < 180.0f; az += 17.0f) {
                const glm::vec3 d = direction(az, el);
                const impostor::FrameBlend b = impostor::blend_frames(d, frames, hemi);
                CHECK(b.weights.x + b.weights.y + b.weights.z == Approx(1.0f));
                CHECK(glm::all(glm::greaterThanEqual(b.weights, glm::vec3(-1e-6f))));
                for (const glm::uvec2& f : b.frames) {
                    CHECK(f.x < frames);
                    CHECK(f.y < frames);
                    // Each blended frame looks from near the view direction.
                    const glm::vec3 fd = impostor::frame_direction(f.x, f.y, frames, hemi);
                    CHECK(glm::dot(fd, d) > (hemi ? 0.75f : 0.55f));
                }
            }
        }
    }
    // Exactly at a frame's direction, that frame alone.
    const glm::vec3 d = impostor::frame_direction(3, 5, 8, true);
    const impostor::FrameBlend b = impostor::blend_frames(d, 8, true);
    float w = 0.0f;
    for (int k = 0; k < 3; ++k) {
        if (b.frames[static_cast<std::size_t>(k)] == glm::uvec2(3, 5)) w += b.weights[k];
    }
    CHECK(w == Approx(1.0f).margin(1e-4));
}

TEST_CASE("impostor: projection into a frame and the atlas", "[impostor]") {
    const glm::vec3 centre(1.0f, 2.0f, 3.0f);
    const float radius = 4.0f;
    for (const glm::vec3 d : {glm::vec3(0.0f, 0.0f, 1.0f), glm::normalize(glm::vec3(1.0f, 1.0f, 0.0f)),
                              glm::vec3(0.0f, 1.0f, 0.0f)}) {
        glm::vec3 right, up;
        impostor::frame_basis(d, right, up);
        CHECK(glm::dot(right, d) == Approx(0.0f).margin(1e-6));
        CHECK(glm::dot(up, d) == Approx(0.0f).margin(1e-6));
        CHECK(glm::length(right) == Approx(1.0f));
        CHECK(glm::length(glm::cross(right, up) - d) == Approx(0.0f).margin(1e-5));  // right-handed, d toward the viewer
        CHECK(glm::length(impostor::project_to_frame(centre, centre, radius, d)) == Approx(0.0f).margin(1e-6));
        const glm::vec2 p = impostor::project_to_frame(centre + right * radius + d * 3.0f, centre, radius, d);
        CHECK(p.x == Approx(1.0f));
        CHECK(p.y == Approx(0.0f).margin(1e-6));
        // Any point of the bounding sphere stays inside the frame.
        const glm::vec2 q = impostor::project_to_frame(centre + glm::normalize(right + up) * radius, centre, radius, d);
        CHECK(std::abs(q.x) <= 1.0f);
        CHECK(std::abs(q.y) <= 1.0f);
    }
    // Atlas: frame (2, 1) of 4 covers u in [0.5, 0.75], v in [0.25, 0.5]; frame-local y is up.
    const glm::vec2 c = impostor::atlas_uv(glm::uvec2(2, 1), glm::vec2(0.0f), 4);
    CHECK(c.x == Approx(0.625f));
    CHECK(c.y == Approx(0.375f));
    const glm::vec2 top_left = impostor::atlas_uv(glm::uvec2(2, 1), glm::vec2(-1.0f, 1.0f), 4);
    CHECK(top_left.x == Approx(0.5f));
    CHECK(top_left.y == Approx(0.25f));
}
