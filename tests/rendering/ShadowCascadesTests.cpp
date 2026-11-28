#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>

#include "rendering/ShadowCascades.h"

using namespace engine;

namespace {

// Shadow-map texel coordinate of a world point in cascade `c`.
glm::vec2 texel_of(const CascadeSetup& s, std::uint32_t c, const glm::vec3& p, float resolution) {
    const glm::vec4 clip = s.view_proj[c] * glm::vec4(p, 1.0f);
    return (glm::vec2(clip) * 0.5f + 0.5f) * resolution;
}

}  // namespace

TEST_CASE("cascade splits increase and end at the maximum distance", "[shadows]") {
    CascadeSettings s;
    s.max_distance = 40.0f;
    const auto splits = cascade_splits(s);
    for (std::uint32_t i = 1; i < kShadowCascades; ++i) REQUIRE(splits[i] > splits[i - 1]);
    REQUIRE(splits.back() == Catch::Approx(40.0f));
}

TEST_CASE("cascades are stable: camera motion moves the shadow grid by whole texels only", "[shadows]") {
    CascadeSettings settings;
    settings.max_distance = 30.0f;
    const glm::vec3 light = glm::normalize(glm::vec3(-0.3f, -0.8f, -0.5f));
    const glm::vec3 smin(-20.0f, 0.0f, -10.0f), smax(20.0f, 15.0f, 10.0f);
    CascadeView view;
    view.position = glm::vec3(1.0f, 2.0f, 3.0f);
    view.forward = glm::normalize(glm::vec3(1.0f, -0.1f, 0.2f));
    view.aspect = 16.0f / 9.0f;
    const CascadeSetup a = compute_cascades(view, light, smin, smax, settings);

    // Translate and rotate the camera a little.
    view.position += glm::vec3(0.0137f, 0.002f, -0.0213f);
    view.forward = glm::normalize(glm::vec3(1.0f, -0.12f, 0.25f));
    const CascadeSetup b = compute_cascades(view, light, smin, smax, settings);

    const float res = static_cast<float>(settings.resolution);
    const glm::vec3 point(2.3f, 0.7f, -1.9f);
    for (std::uint32_t c = 0; c < kShadowCascades; ++c) {
        REQUIRE(a.radius[c] == b.radius[c]);  // size independent of orientation
        const glm::vec2 ta = texel_of(a, c, point, res), tb = texel_of(b, c, point, res);
        const glm::vec2 delta = tb - ta;
        // The world point lands on the same sub-texel position: no shimmering.
        REQUIRE(std::abs(delta.x - std::round(delta.x)) < 1e-2f);
        REQUIRE(std::abs(delta.y - std::round(delta.y)) < 1e-2f);
    }
}

TEST_CASE("cascade depth is reverse Z and covers the scene", "[shadows]") {
    CascadeSettings settings;
    const glm::vec3 light(0.0f, -1.0f, 0.0f);
    const glm::vec3 smin(-5.0f, 0.0f, -5.0f), smax(5.0f, 10.0f, 5.0f);
    CascadeView view;
    view.position = glm::vec3(0.0f, 1.0f, 0.0f);
    const CascadeSetup s = compute_cascades(view, light, smin, smax, settings);
    for (std::uint32_t c = 0; c < kShadowCascades; ++c) {
        const float top = (s.view_proj[c] * glm::vec4(0.0f, 10.0f, 0.0f, 1.0f)).z;
        const float bottom = (s.view_proj[c] * glm::vec4(0.0f, 0.0f, 0.0f, 1.0f)).z;
        REQUIRE(top > bottom);  // nearer the light = larger depth
        REQUIRE(top <= 1.0f);
        REQUIRE(bottom >= 0.0f);
    }
}
