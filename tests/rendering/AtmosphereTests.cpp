#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>

#include "rendering/Atmosphere.h"

using namespace engine;

TEST_CASE("atmosphere: transmittance LUT mapping round-trips", "[atmosphere]") {
    const atmosphere::Parameters p;
    for (float v = 0.05f; v < 1.0f; v += 0.1f) {
        for (float u = 0.05f; u < 1.0f; u += 0.1f) {
            float r = 0.0f, mu = 0.0f;
            atmosphere::transmittance_r_mu(p, {u, v}, r, mu);
            CHECK(r >= p.bottom_radius);
            CHECK(r <= p.top_radius);
            const glm::vec2 uv = atmosphere::transmittance_uv(p, r, mu);
            CHECK(uv.x == Catch::Approx(u).margin(1e-3));
            CHECK(uv.y == Catch::Approx(v).margin(1e-3));
        }
    }
}

TEST_CASE("atmosphere: transmittance is physically plausible", "[atmosphere]") {
    const atmosphere::Parameters p;
    const glm::vec3 zenith = atmosphere::transmittance(p, 0.0f, 1.0f);
    const glm::vec3 low = atmosphere::transmittance(p, 0.0f, std::sin(glm::radians(5.0f)));
    const glm::vec3 below = atmosphere::transmittance(p, 0.0f, -0.2f);
    // Clear sky at sea level, sun overhead: ~90% red, ~70-75% blue (Rayleigh ~ 1 / lambda^4).
    CHECK(zenith.r > 0.85f);
    CHECK(zenith.r < 0.97f);
    CHECK(zenith.b > 0.6f);
    CHECK(zenith.b < zenith.g);
    CHECK(zenith.g < zenith.r);
    // Low sun: much less light, and redder.
    CHECK(low.r < zenith.r);
    CHECK(low.b / low.r < zenith.b / zenith.r);
    CHECK(low.b < 0.3f);
    // Through the planet: nothing.
    CHECK(below.r < 1e-3f);
    // Higher up, more light.
    CHECK(atmosphere::transmittance(p, 5.0f, 0.2f).b > atmosphere::transmittance(p, 0.0f, 0.2f).b);
}

TEST_CASE("atmosphere: the sky is blue, brighter toward the sun, and dark when the sun has set", "[atmosphere]") {
    const atmosphere::Parameters p;
    const glm::vec3 to_sun = glm::normalize(glm::vec3(0.0f, std::sin(glm::radians(40.0f)), std::cos(glm::radians(40.0f))));
    const glm::vec3 zenith = atmosphere::sky_radiance(p, {0.0f, 1.0f, 0.0f}, to_sun);
    CHECK(zenith.b > zenith.g);
    CHECK(zenith.g > zenith.r);
    // Per unit sun illuminance, a clear zenith sky has a radiance of a few percent per sr.
    CHECK(zenith.g > 0.005f);
    CHECK(zenith.g < 0.1f);
    const glm::vec3 near_sun = atmosphere::sky_radiance(p, glm::normalize(to_sun + glm::vec3(0.0f, 0.0f, 0.05f)), to_sun);
    CHECK(near_sun.r > zenith.r);  // Mie forward scattering around the sun
    const float day = atmosphere::sky_mean_luminance(p, to_sun);
    const float night = atmosphere::sky_mean_luminance(p, glm::normalize(glm::vec3(0.0f, -0.3f, 1.0f)));
    CHECK(day > 0.0f);
    CHECK(night < day * 0.02f);
}
