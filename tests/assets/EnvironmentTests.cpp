#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>

#include "assets/EnvironmentImage.h"

using namespace engine;

namespace {

// Uniform sky of luminance 1 with a small, very bright disc around `sun_dir`.
ImageRgbF sky_with_sun(const glm::vec3& sun_dir, float sun_radiance) {
    ImageRgbF img;
    img.width = 512;
    img.height = 256;
    img.pixels.assign(std::size_t{img.width} * img.height * 3, 1.0f);
    const float cos_disc = std::cos(glm::radians(1.5f));
    for (std::uint32_t y = 0; y < img.height; ++y) {
        for (std::uint32_t x = 0; x < img.width; ++x) {
            const glm::vec3 d = equirect_direction((x + 0.5f) / img.width, (y + 0.5f) / img.height);
            if (glm::dot(d, sun_dir) > cos_disc) {
                for (int c = 0; c < 3; ++c) img.pixels[(std::size_t{y} * img.width + x) * 3 + c] = sun_radiance;
            }
        }
    }
    return img;
}

float azimuth_deg(const glm::vec3& d) { return glm::degrees(std::atan2(d.x, d.z)); }

}  // namespace

TEST_CASE("equirect_direction follows the documented convention", "[environment]") {
    const glm::vec3 forward = equirect_direction(0.5f, 0.5f);
    REQUIRE(forward.z == Catch::Approx(-1.0f).margin(1e-5));
    const glm::vec3 right = equirect_direction(0.75f, 0.5f);
    REQUIRE(right.x == Catch::Approx(1.0f).margin(1e-5));
    const glm::vec3 up = equirect_direction(0.3f, 0.0f);
    REQUIRE(up.y == Catch::Approx(1.0f).margin(1e-5));
}

TEST_CASE("extract_sun finds the sun and moves its energy into a directional light", "[environment]") {
    const glm::vec3 to_sun = glm::normalize(glm::vec3(0.4f, 0.7f, -0.3f));
    ImageRgbF img = sky_with_sun(to_sun, 5000.0f);
    const SunEstimate sun = extract_sun(img);
    REQUIRE(sun.found);
    // Light travels away from the sun.
    REQUIRE(glm::dot(-sun.direction, to_sun) > std::cos(glm::radians(1.0f)));
    // Disc solid angle ~ 2 pi (1 - cos 1.5 deg); removed radiance ~ 5000 - clamp level.
    const float expected = 2.0f * 3.14159265f * (1.0f - std::cos(glm::radians(1.5f))) * (5000.0f - 1.0f);
    REQUIRE(sun.illuminance.r == Catch::Approx(expected).epsilon(0.1));
    // The sky keeps its own level.
    REQUIRE(sun.sky_luminance == Catch::Approx(1.0f).epsilon(0.05));
    for (float v : img.pixels) REQUIRE(v <= 1.0f + 1e-4f);
}

TEST_CASE("extract_sun ignores skies without a distinct sun", "[environment]") {
    ImageRgbF img = make_default_sky();
    const ImageRgbF before = img;
    const SunEstimate sun = extract_sun(img);
    REQUIRE_FALSE(sun.found);
    REQUIRE(img.pixels == before.pixels);
}

TEST_CASE("rotate_environment adds the rotation to the sun's azimuth", "[environment]") {
    const glm::vec3 to_sun = glm::normalize(glm::vec3(0.0f, 0.5f, 1.0f));  // azimuth 0
    ImageRgbF img = sky_with_sun(to_sun, 5000.0f);
    rotate_environment(img, 90.0f);
    const SunEstimate sun = extract_sun(img);
    REQUIRE(sun.found);
    REQUIRE(azimuth_deg(-sun.direction) == Catch::Approx(90.0f).margin(1.0f));
}
