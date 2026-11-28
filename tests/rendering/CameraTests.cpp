#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <glm/glm.hpp>

#include "rendering/Camera.h"

using namespace engine;
using Catch::Approx;

namespace {
float depth_at(const glm::mat4& proj, float view_z) {
    const glm::vec4 clip = proj * glm::vec4(0.0f, 0.0f, view_z, 1.0f);
    return clip.z / clip.w;
}
}  // namespace

TEST_CASE("Reverse-Z projection maps near to 1 and far toward 0", "[rendering][camera]") {
    const glm::mat4 p = perspective_reverse_z(glm::radians(60.0f), 16.0f / 9.0f, 0.1f);
    REQUIRE(depth_at(p, -0.1f) == Approx(1.0f));
    REQUIRE(depth_at(p, -1.0f) == Approx(0.1f));
    REQUIRE(depth_at(p, -1e6f) == Approx(0.0f).margin(1e-6));
    // Farther is smaller (GreaterEqual depth test).
    REQUIRE(depth_at(p, -10.0f) < depth_at(p, -5.0f));
}

TEST_CASE("Projection keeps +Y up and respects the aspect ratio", "[rendering][camera]") {
    const float aspect = 2.0f;
    const glm::mat4 p = perspective_reverse_z(glm::radians(90.0f), aspect, 0.1f);
    // At 90 degrees vertical FOV, a point at y == -z is on the top edge.
    glm::vec4 top = p * glm::vec4(0.0f, 1.0f, -1.0f, 1.0f);
    REQUIRE(top.y / top.w == Approx(1.0f));
    glm::vec4 right = p * glm::vec4(aspect, 0.0f, -1.0f, 1.0f);
    REQUIRE(right.x / right.w == Approx(1.0f));
}

TEST_CASE("Orbit camera frames bounds and looks at their center", "[rendering][camera]") {
    OrbitCamera cam;
    cam.frame_bounds(glm::vec3(-1.0f, 0.0f, -1.0f), glm::vec3(1.0f, 2.0f, 1.0f));
    REQUIRE(cam.target.x == Approx(0.0f));
    REQUIRE(cam.target.y == Approx(1.0f));
    REQUIRE(cam.target.z == Approx(0.0f));
    // The target is in front of the camera (negative view-space z), centered.
    const glm::vec4 t = cam.view() * glm::vec4(cam.target, 1.0f);
    REQUIRE(t.x == Approx(0.0f).margin(1e-5));
    REQUIRE(t.y == Approx(0.0f).margin(1e-5));
    REQUIRE(t.z == Approx(-cam.distance));
    // The bounding sphere fits in the vertical field of view.
    const float radius = glm::length(glm::vec3(2.0f, 2.0f, 2.0f)) * 0.5f;
    REQUIRE(cam.distance > radius);
}
