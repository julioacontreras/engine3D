#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <glm/glm.hpp>

#include <glm/gtc/matrix_transform.hpp>

#include "rendering/Camera.h"
#include "rendering/DrawCulling.h"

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

// ---- Finite far plane, culling and per-instance data (rendering/DrawCulling.h) -------------

TEST_CASE("Reverse-Z projection with a finite far plane maps far to 0", "[rendering][camera]") {
    const glm::mat4 p = perspective_reverse_z(glm::radians(60.0f), 1.5f, 0.1f, 100.0f);
    REQUIRE(depth_at(p, -0.1f) == Approx(1.0f));
    REQUIRE(depth_at(p, -100.0f) == Approx(0.0f).margin(1e-6));
    REQUIRE(depth_at(p, -50.0f) > 0.0f);
    REQUIRE(depth_at(p, -200.0f) < 0.0f);  // beyond the far plane: clipped
    // The SSAO linearization in ssao_depth.slang: d = near / (depth * (1 - k) + k), k = near / far.
    const float k = 0.1f / 100.0f;
    const float depth = depth_at(p, -7.0f);
    REQUIRE(0.1f / (depth * (1.0f - k) + k) == Approx(7.0f).epsilon(1e-4));
    // far <= near means infinite, like the default.
    const glm::mat4 inf = perspective_reverse_z(glm::radians(60.0f), 1.5f, 0.1f, 0.0f);
    REQUIRE(inf == perspective_reverse_z(glm::radians(60.0f), 1.5f, 0.1f));
}

TEST_CASE("Frustum culling accepts visible boxes and rejects boxes outside", "[rendering][culling]") {
    const glm::mat4 view = glm::lookAt(glm::vec3(0.0f), glm::vec3(0.0f, 0.0f, -1.0f), glm::vec3(0.0f, 1.0f, 0.0f));
    const glm::mat4 proj = perspective_reverse_z(glm::radians(60.0f), 1.0f, 0.1f);
    const FrustumPlanes planes = frustum_planes(proj * view);
    auto box = [](glm::vec3 c, float h) { return Aabb{c - glm::vec3(h), c + glm::vec3(h)}; };
    auto visible = [&](const FrustumPlanes& p, Aabb b) { return box_visible(p, b.min, b.max); };

    REQUIRE(visible(planes, box({0, 0, -5}, 0.5f)));
    REQUIRE_FALSE(visible(planes, box({0, 0, 5}, 0.5f)));     // behind the camera
    REQUIRE_FALSE(visible(planes, box({20, 0, -5}, 0.5f)));   // far to the right
    REQUIRE_FALSE(visible(planes, box({0, -20, -5}, 0.5f)));  // far below
    REQUIRE(visible(planes, box({3.2f, 0, -5}, 0.5f)));      // straddles the right plane
    // Infinite far plane: arbitrarily distant boxes in front stay visible.
    REQUIRE(visible(planes, box({0, 0, -1e5f}, 1.0f)));
    REQUIRE(planes[5] == glm::vec4(0.0f, 0.0f, 0.0f, 1.0f));

    const FrustumPlanes finite = frustum_planes(perspective_reverse_z(glm::radians(60.0f), 1.0f, 0.1f, 50.0f) * view);
    REQUIRE(visible(finite, box({0, 0, -49}, 0.5f)));
    REQUIRE(visible(finite, box({0, 0, -50.2f}, 0.5f)));  // straddles the far plane
    REQUIRE_FALSE(visible(finite, box({0, 0, -60}, 0.5f)));
}

TEST_CASE("transform_aabb bounds a rotated, scaled and translated box", "[rendering][culling]") {
    glm::mat4 m = glm::translate(glm::mat4(1.0f), glm::vec3(10.0f, 0.0f, 0.0f));
    m = glm::rotate(m, glm::radians(45.0f), glm::vec3(0.0f, 1.0f, 0.0f));
    m = glm::scale(m, glm::vec3(2.0f));
    const Aabb b = transform_aabb(m, glm::vec3(-1.0f), glm::vec3(1.0f));
    const float r = 2.0f * std::sqrt(2.0f);  // half-diagonal of the rotated 4 x 4 square
    REQUIRE(b.min.x == Approx(10.0f - r));
    REQUIRE(b.max.x == Approx(10.0f + r));
    REQUIRE(b.min.y == Approx(-2.0f));
    REQUIRE(b.max.y == Approx(2.0f));
    REQUIRE(b.min.z == Approx(-r));
    REQUIRE(b.max.z == Approx(r));
}

TEST_CASE("Instance data packs both transforms and a normal matrix", "[rendering][culling]") {
    glm::mat4 world = glm::translate(glm::mat4(1.0f), glm::vec3(1.0f, 2.0f, 3.0f));
    world = glm::scale(world, glm::vec3(2.0f, 1.0f, 1.0f));
    const glm::mat4 prev = glm::translate(glm::mat4(1.0f), glm::vec3(0.5f, 2.0f, 3.0f));
    const gpu::InstanceData d = pack_instance(world, prev);
    REQUIRE(d.model == world);
    REQUIRE(d.prev_model == prev);
    // Non-uniform scale: a normal on the stretched axis keeps its direction but the matrix
    // is the inverse transpose (x scaled by 1/2), not the model matrix.
    const glm::vec3 n = glm::vec3(d.normal_model * glm::vec4(1.0f, 1.0f, 0.0f, 0.0f));
    REQUIRE(n.x == Approx(0.5f));
    REQUIRE(n.y == Approx(1.0f));
    REQUIRE(d.normal_model[3] == glm::vec4(0.0f, 0.0f, 0.0f, 1.0f));

    // Scale 0 (a script shrinking an object away): finite values, no NaN.
    const gpu::InstanceData z = pack_instance(glm::scale(glm::mat4(1.0f), glm::vec3(0.0f)), glm::mat4(1.0f));
    for (int c = 0; c < 4; ++c) {
        for (int r = 0; r < 4; ++r) REQUIRE(std::isfinite(z.normal_model[c][r]));
    }
}

TEST_CASE("Draw sort key orders by pipeline, then model, then material, then instance", "[rendering][culling]") {
    REQUIRE(draw_sort_key(0, 5, 9, 9) < draw_sort_key(1, 0, 0, 0));
    REQUIRE(draw_sort_key(1, 0, 9, 9) < draw_sort_key(1, 1, 0, 0));
    REQUIRE(draw_sort_key(1, 1, 3, 9) < draw_sort_key(1, 1, 4, 0));
    REQUIRE(draw_sort_key(1, 1, 4, 2) < draw_sort_key(1, 1, 4, 3));
    // Fields do not bleed into each other at their limits.
    REQUIRE(draw_sort_key(0, 0xFFF, 0xFFFFFF, 0xFFFFFF) < draw_sort_key(1, 0, 0, 0));
}
