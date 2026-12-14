#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <glm/gtc/matrix_transform.hpp>

#include "editor/Gizmo.h"
#include "rendering/Camera.h"

using namespace engine;
using namespace engine::editor::gizmo;
using Catch::Approx;

namespace {

View camera(const glm::vec3& eye, const glm::vec3& up = {0, 1, 0}) {
    View v;
    v.view = glm::lookAt(eye, glm::vec3(0.0f), up);
    v.proj = perspective_reverse_z(glm::radians(60.0f), 800.0f / 600.0f, 0.05f);
    v.pos = {100.0f, 50.0f};
    v.size = {800.0f, 600.0f};
    return v;
}

glm::vec2 screen(const View& v, const glm::vec3& p) {
    glm::vec2 s;
    REQUIRE(to_screen(v, p, s));
    return s;
}

}  // namespace

TEST_CASE("Gizmo: screen points and rays agree with the reverse-Z camera", "[editor][gizmo]") {
    const View v = camera({0, 0, 10});
    CHECK(screen(v, {0, 0, 0}).x == Approx(500.0f));  // the viewport's center
    CHECK(screen(v, {0, 0, 0}).y == Approx(350.0f));
    CHECK(screen(v, {1, 0, 0}).x > 500.0f);
    CHECK(screen(v, {0, 1, 0}).y < 350.0f);  // up on screen
    glm::vec2 behind;
    CHECK_FALSE(to_screen(v, {0, 0, 20}, behind));

    const Ray r = screen_ray(v, screen(v, {2, -1, 0}));
    const auto p = ray_plane(r, {0, 0, 0}, {0, 0, 1});
    REQUIRE(p.has_value());
    CHECK(p->x == Approx(2.0f).margin(1e-3));
    CHECK(p->y == Approx(-1.0f).margin(1e-3));

    // Constant size on screen: twice as far, twice the world size.
    CHECK(world_per_point(camera({0, 0, 20}), {0, 0, 0}) == Approx(2.0f * world_per_point(v, {0, 0, 0})));
    const Frame f = make_frame(v, {0, 0, 0}, glm::quat(1, 0, 0, 0), 90.0f);
    CHECK(glm::length(screen(v, f.axes[0] * f.length) - screen(v, {0, 0, 0})) == Approx(90.0f).margin(0.5));
}

TEST_CASE("Gizmo: helpers", "[editor][gizmo]") {
    Ray r;
    r.origin = {0, 5, 3};
    r.dir = {0, -1, 0};
    CHECK(closest_on_axis(r, {0, 0, 0}, {0, 0, 1}) == Approx(3.0f));
    CHECK(signed_angle({1, 0, 0}, {0, 0, -1}, {0, 1, 0}) == Approx(glm::radians(90.0f)));
    CHECK(signed_angle({1, 0, 0}, {0, 0, 1}, {0, 1, 0}) == Approx(glm::radians(-90.0f)));
    CHECK(distance_to_segment({5, 3}, {0, 0}, {10, 0}) == Approx(3.0f));
    CHECK(distance_to_segment({-4, 3}, {0, 0}, {10, 0}) == Approx(5.0f));
    CHECK(snap(0.74f, 0.5f) == Approx(0.5f));
    CHECK(snap(-0.8f, 0.5f) == Approx(-1.0f));
}

TEST_CASE("Gizmo: hit testing finds the handle under the mouse", "[editor][gizmo]") {
    const View v = camera({4, 3, 10});
    const Frame f = make_frame(v, {0, 0, 0}, glm::quat(1, 0, 0, 0));
    CHECK(hit(v, f, Mode::Translate, screen(v, f.axes[0] * f.length * 0.6f)) == Handle::X);
    CHECK(hit(v, f, Mode::Translate, screen(v, f.axes[1] * f.length * 0.6f)) == Handle::Y);
    CHECK(hit(v, f, Mode::Translate, screen(v, f.axes[2] * f.length * 0.6f)) == Handle::Z);
    CHECK(hit(v, f, Mode::Translate, screen(v, {0, 0, 0})) == Handle::Center);
    CHECK(hit(v, f, Mode::Scale, screen(v, {0, 0, 0})) == Handle::Center);
    CHECK(hit(v, f, Mode::Translate, screen(v, {0, 0, 0}) + glm::vec2(200, 200)) == Handle::None);
    CHECK(hit(v, f, Mode::Rotate, screen(v, ring_point(f, 1, 1.0f))) == Handle::Y);
    CHECK(hit(v, f, Mode::Rotate, screen(v, {0, 0, 0})) == Handle::None);  // no center ring

    // An axis pointing straight at the camera cannot be grabbed.
    const View down = camera({0, 10, 0}, {0, 0, -1});
    const Frame fd = make_frame(down, {0, 0, 0}, glm::quat(1, 0, 0, 0));
    CHECK(hit(down, fd, Mode::Translate, screen(down, {0, 0, 0}) + glm::vec2(0, 3)) != Handle::Y);
}

TEST_CASE("Gizmo: dragging an arrow moves along its axis by what the mouse covered", "[editor][gizmo]") {
    const View v = camera({3, 4, 10});
    const Frame f = make_frame(v, {0, 0, 0}, glm::quat(1, 0, 0, 0));
    Drag d;
    REQUIRE(begin_drag(v, f, Mode::Translate, Handle::X, screen(v, {0.5f, 0, 0}), d));
    const Delta m = drag_delta(v, d, screen(v, {2.5f, 0, 0}), false);
    CHECK(m.translation.x == Approx(2.0f).margin(1e-3));
    CHECK(m.translation.y == Approx(0.0f).margin(1e-5));
    CHECK(m.translation.z == Approx(0.0f).margin(1e-5));
    // The mouse off the axis still moves along it only.
    const Delta off = drag_delta(v, d, screen(v, {2.5f, 0, 0}) + glm::vec2(0, 30), false);
    CHECK(off.translation.y == Approx(0.0f).margin(1e-5));
    // Snapping: 0.5 m steps.
    const Delta s = drag_delta(v, d, screen(v, {1.2f, 0, 0}), true);
    CHECK(s.translation.x == Approx(0.5f).margin(1e-5));

    // A local frame: the arrow follows the rotated axis.
    const glm::quat q = glm::angleAxis(glm::radians(90.0f), glm::vec3(0, 1, 0));  // local X = world -Z
    const Frame lf = make_frame(v, {0, 0, 0}, q);
    REQUIRE(begin_drag(v, lf, Mode::Translate, Handle::X, screen(v, {0, 0, -0.5f}), d));
    const Delta lm = drag_delta(v, d, screen(v, {0, 0, -1.5f}), false);
    CHECK(lm.translation.z == Approx(-1.0f).margin(1e-3));
    CHECK(lm.translation.x == Approx(0.0f).margin(1e-4));
}

TEST_CASE("Gizmo: the center moves on the view plane", "[editor][gizmo]") {
    const View v = camera({0, 0, 10});
    const Frame f = make_frame(v, {0, 0, 0}, glm::quat(1, 0, 0, 0));
    Drag d;
    REQUIRE(begin_drag(v, f, Mode::Translate, Handle::Center, screen(v, {0, 0, 0}), d));
    const Delta m = drag_delta(v, d, screen(v, {1, 2, 0}), false);
    CHECK(m.translation.x == Approx(1.0f).margin(1e-3));
    CHECK(m.translation.y == Approx(2.0f).margin(1e-3));
    CHECK(m.translation.z == Approx(0.0f).margin(1e-3));
}

TEST_CASE("Gizmo: dragging a ring rotates around its axis", "[editor][gizmo]") {
    const View v = camera({0, 10, 0.01f});  // looking down at the Y ring
    const Frame f = make_frame(v, {0, 0, 0}, glm::quat(1, 0, 0, 0));
    Drag d;
    REQUIRE(begin_drag(v, f, Mode::Rotate, Handle::Y, screen(v, {1, 0, 0}), d));
    const Delta r = drag_delta(v, d, screen(v, {0, 0, -1}), false);
    const glm::quat want = glm::angleAxis(glm::radians(90.0f), glm::vec3(0, 1, 0));
    CHECK(std::abs(glm::dot(r.rotation, want)) == Approx(1.0f).margin(1e-4));
    // Snapping: 40 degrees rounds to 45.
    const glm::vec3 at40 = glm::angleAxis(glm::radians(40.0f), glm::vec3(0, 1, 0)) * glm::vec3(1, 0, 0);
    const Delta s = drag_delta(v, d, screen(v, at40), true);
    const glm::quat want45 = glm::angleAxis(glm::radians(45.0f), glm::vec3(0, 1, 0));
    CHECK(std::abs(glm::dot(s.rotation, want45)) == Approx(1.0f).margin(1e-4));
}

TEST_CASE("Gizmo: scale handles", "[editor][gizmo]") {
    const View v = camera({3, 4, 10});
    const Frame f = make_frame(v, {0, 0, 0}, glm::quat(1, 0, 0, 0));
    Drag d;
    REQUIRE(begin_drag(v, f, Mode::Scale, Handle::Y, screen(v, {0, 1, 0}), d));
    const Delta s = drag_delta(v, d, screen(v, {0, 2, 0}), false);
    CHECK(s.scale.y == Approx(2.0f).margin(1e-3));
    CHECK(s.scale.x == 1.0f);
    CHECK(s.scale.z == 1.0f);
    // Never zero or negative.
    CHECK(drag_delta(v, d, screen(v, {0, -1, 0}), false).scale.y > 0.0f);

    REQUIRE(begin_drag(v, f, Mode::Scale, Handle::Center, screen(v, {0, 0, 0}), d));
    const Delta u = drag_delta(v, d, screen(v, {0, 0, 0}) + glm::vec2(150, 0), false);
    CHECK(u.scale == glm::vec3(2.0f));
}
