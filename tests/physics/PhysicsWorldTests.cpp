#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <vector>

#include "core/JobSystem.h"
#include "physics/PhysicsWorld.h"
#include "physics/ScenePhysics.h"
#include "scene/SceneSerializer.h"

using namespace engine;
using Catch::Approx;

namespace {

constexpr float kStep = 1.0f / 60.0f;

BodyId add_box(PhysicsWorld& w, RigidBodyType type, glm::vec3 pos, glm::vec3 half, std::uint64_t user,
               std::uint8_t layer = kLayerDefault) {
    BodyDesc d;
    d.type = type;
    d.shape.type = ShapeType::Box;
    d.shape.half_extents = half;
    d.position = pos;
    d.user_data = user;
    d.layer = layer;
    std::string error;
    BodyId id = w.create_body(d, error);
    INFO(error);
    REQUIRE(id.valid());
    return id;
}

BodyId add_floor(PhysicsWorld& w, std::uint64_t user = 1) {
    return add_box(w, RigidBodyType::Static, {0, -0.5f, 0}, {50, 0.5f, 50}, user, kLayerStatic);
}

// A pile of tumbling boxes; returns every box's position and rotation after `steps`.
std::vector<float> simulate_pile(JobSystem* jobs, int steps) {
    PhysicsWorld w;
    REQUIRE(w.init({}, jobs));
    add_floor(w);
    std::vector<BodyId> boxes;
    for (int i = 0; i < 20; ++i) {
        BodyDesc d;
        d.type = RigidBodyType::Dynamic;
        d.shape.type = i % 3 == 0 ? ShapeType::Sphere : ShapeType::Box;
        d.shape.half_extents = glm::vec3(0.4f);
        d.shape.radius = 0.4f;
        d.position = glm::vec3(0.3f * static_cast<float>(i % 4), 0.5f + 0.9f * static_cast<float>(i), 0.1f * static_cast<float>(i % 3));
        d.rotation = glm::angleAxis(0.3f * static_cast<float>(i), glm::normalize(glm::vec3(1, 1, 0)));
        d.material.restitution = 0.2f;
        d.user_data = 100 + static_cast<std::uint64_t>(i);
        std::string error;
        boxes.push_back(w.create_body(d, error));
        REQUIRE(boxes.back().valid());
    }
    for (int s = 0; s < steps; ++s) w.step(kStep);
    std::vector<float> out;
    for (BodyId b : boxes) {
        glm::vec3 p;
        glm::quat q;
        w.transform(b, p, q);
        out.insert(out.end(), {p.x, p.y, p.z, q.x, q.y, q.z, q.w});
    }
    return out;
}

bool has_event(const PhysicsWorld& w, PhysicsEventType type, std::uint64_t a, std::uint64_t b) {
    for (const PhysicsEvent& e : w.events()) {
        if (e.type == type && e.user_a == a && e.user_b == b) return true;
    }
    return false;
}

}  // namespace

TEST_CASE("Physics steps are deterministic, also across thread counts", "[physics]") {
    const std::vector<float> a = simulate_pile(nullptr, 180);
    const std::vector<float> b = simulate_pile(nullptr, 180);
    REQUIRE(a == b);  // bit for bit

    JobSystem jobs;
    JobSystemDesc jd;
    jd.worker_count = 4;
    REQUIRE(jobs.init(jd));
    const std::vector<float> c = simulate_pile(&jobs, 180);
    const std::vector<float> d = simulate_pile(&jobs, 180);
    jobs.shutdown();
    REQUIRE(c == d);
    REQUIRE(a == c);

    // The pile came to rest above the floor.
    for (std::size_t i = 0; i < a.size(); i += 7) REQUIRE(a[i + 1] > 0.0f);
}

TEST_CASE("Gravity drops a dynamic body onto a static floor; a collision begins once", "[physics]") {
    PhysicsWorld w;
    REQUIRE(w.init());
    add_floor(w, 1);
    const BodyId box = add_box(w, RigidBodyType::Dynamic, {0, 3, 0}, glm::vec3(0.5f), 2);
    int begins = 0;
    for (int i = 0; i < 180; ++i) {
        w.step(kStep);
        for (const PhysicsEvent& e : w.events()) {
            if (e.type == PhysicsEventType::CollisionBegin) {
                ++begins;
                REQUIRE(e.speed > 1.0f);
                REQUIRE(((e.user_a == 1 && e.user_b == 2) || (e.user_a == 2 && e.user_b == 1)));
            }
        }
    }
    REQUIRE(begins == 1);
    glm::vec3 p;
    glm::quat q;
    w.transform(box, p, q);
    REQUIRE(p.y == Approx(0.5f).margin(0.03f));  // Jolt allows 2 cm penetration
    REQUIRE_FALSE(w.is_active(box));  // asleep
}

TEST_CASE("Raycasts hit the closest body, honour layers and skip triggers", "[physics]") {
    PhysicsWorld w;
    REQUIRE(w.init());
    add_floor(w, 1);
    const BodyId box = add_box(w, RigidBodyType::Static, {0, 1, 0}, glm::vec3(0.5f), 2, kLayerDefault);
    BodyDesc trig;
    trig.shape.half_extents = glm::vec3(1.0f);
    trig.position = {0, 4, 0};
    trig.is_trigger = true;
    trig.layer = kLayerTrigger;
    trig.user_data = 3;
    std::string error;
    REQUIRE(w.create_body(trig, error).valid());

    RayHit hit;
    REQUIRE(w.raycast({0, 10, 0}, {0, -1, 0}, 100.0f, hit));
    REQUIRE(hit.user_data == 2);  // through the trigger, onto the box
    REQUIRE(hit.body == box);
    REQUIRE(hit.point.y == Approx(1.5f).margin(1e-3f));
    REQUIRE(hit.distance == Approx(8.5f).margin(1e-3f));
    REQUIRE(hit.normal.y == Approx(1.0f).margin(1e-3f));

    QueryFilter only_static;
    only_static.layers = 1u << kLayerStatic;
    REQUIRE(w.raycast({0, 10, 0}, {0, -2, 0}, 100.0f, hit, only_static));  // direction need not be unit
    REQUIRE(hit.user_data == 1);
    REQUIRE(hit.point.y == Approx(0.0f).margin(1e-3f));

    QueryFilter skip_box;
    skip_box.ignore = box;
    REQUIRE(w.raycast({0, 10, 0}, {0, -1, 0}, 100.0f, hit, skip_box));
    REQUIRE(hit.user_data == 1);

    REQUIRE_FALSE(w.raycast({0, 10, 0}, {0, 1, 0}, 100.0f, hit));  // up: nothing
    REQUIRE_FALSE(w.raycast({0, 10, 0}, {0, -1, 0}, 5.0f, hit));   // too short

    // Sphere cast: stops when the sphere touches the box top.
    ShapeDesc sphere;
    sphere.type = ShapeType::Sphere;
    sphere.radius = 0.25f;
    REQUIRE(w.shape_cast(sphere, {0, 10, 0}, glm::quat(1, 0, 0, 0), {0, -1, 0}, 100.0f, hit));
    REQUIRE(hit.user_data == 2);
    REQUIRE(hit.distance == Approx(8.25f).margin(0.02f));
}

TEST_CASE("A triangle mesh cooked from vertices is solid ground", "[physics]") {
    const std::vector<glm::vec3> verts = {{-10, 0, -10}, {10, 0, -10}, {10, 0, 10}, {-10, 0, 10}};
    const std::vector<std::uint32_t> indices = {0, 2, 1, 0, 3, 2};  // counter-clockwise seen from above
    std::string error;
    CookedShapeRef mesh = cook_triangle_mesh(verts, indices, error);
    INFO(error);
    REQUIRE(mesh);
    REQUIRE(cooked_triangle_count(*mesh) == 2);
    REQUIRE_FALSE(cook_triangle_mesh(verts, std::vector<std::uint32_t>{0, 1}, error));
    REQUIRE_FALSE(error.empty());

    PhysicsWorld w;
    REQUIRE(w.init());
    BodyDesc d;
    d.shape.type = ShapeType::Cooked;
    d.shape.cooked = mesh;
    d.user_data = 7;
    REQUIRE(w.create_body(d, error).valid());
    d.type = RigidBodyType::Dynamic;
    REQUIRE_FALSE(w.create_body(d, error).valid());  // meshes cannot be dynamic
    REQUIRE(cooked_shape_in_use(*mesh));

    const BodyId ball = [&] {
        BodyDesc b;
        b.type = RigidBodyType::Dynamic;
        b.shape.type = ShapeType::Sphere;
        b.shape.radius = 0.5f;
        b.position = {1, 2, 1};
        return w.create_body(b, error);
    }();
    for (int i = 0; i < 120; ++i) w.step(kStep);
    glm::vec3 p;
    glm::quat q;
    w.transform(ball, p, q);
    REQUIRE(p.y == Approx(0.5f).margin(0.03f));
}

TEST_CASE("Triggers report enter and exit once per body pair", "[physics]") {
    PhysicsWorld w;
    PhysicsWorldDesc desc;
    desc.gravity = glm::vec3(0.0f);
    REQUIRE(w.init(desc));
    BodyDesc trig;
    trig.shape.half_extents = glm::vec3(1.0f);
    trig.position = {5, 0, 0};
    trig.is_trigger = true;
    trig.layer = kLayerTrigger;
    trig.user_data = 10;
    std::string error;
    const BodyId trigger = w.create_body(trig, error);
    REQUIRE(trigger.valid());
    REQUIRE(w.is_trigger(trigger));

    BodyDesc ball;
    ball.type = RigidBodyType::Dynamic;
    ball.shape.type = ShapeType::Sphere;
    ball.shape.radius = 0.25f;
    ball.linear_velocity = {6, 0, 0};
    ball.linear_damping = 0.0f;
    ball.user_data = 11;
    const BodyId b = w.create_body(ball, error);
    REQUIRE(b.valid());

    int enters = 0, exits = 0, enter_step = -1, exit_step = -1;
    for (int i = 0; i < 120; ++i) {
        w.step(kStep);
        if (has_event(w, PhysicsEventType::TriggerEnter, 10, 11)) {
            ++enters;
            enter_step = i;
        }
        if (has_event(w, PhysicsEventType::TriggerExit, 10, 11)) {
            ++exits;
            exit_step = i;
        }
        for (const PhysicsEvent& e : w.events()) REQUIRE(e.type != PhysicsEventType::CollisionBegin);  // no collision
    }
    REQUIRE(enters == 1);
    REQUIRE(exits == 1);
    // Enters at x = 3.75 (0.625 s), leaves at x = 6.25 (1.04 s).
    REQUIRE(enter_step >= 35);
    REQUIRE(enter_step <= 39);
    REQUIRE(exit_step >= 60);
    REQUIRE(exit_step <= 64);
    glm::vec3 p;
    glm::quat q;
    w.transform(b, p, q);
    REQUIRE(p.x == Approx(12.0f).margin(0.1f));  // not slowed down

    // A removed body leaves no dangling pair: no exit event for it.
    w.set_transform(b, {5, 0, 0}, glm::quat(1, 0, 0, 0));
    w.set_linear_velocity(b, glm::vec3(0.0f));
    w.step(kStep);
    REQUIRE(has_event(w, PhysicsEventType::TriggerEnter, 10, 11));
    w.destroy_body(b);
    w.step(kStep);
    REQUIRE(w.events().empty());
}

TEST_CASE("Layers filter collisions in both directions", "[physics]") {
    PhysicsWorld w;
    REQUIRE(w.init());
    add_floor(w, 1);
    BodyDesc d;
    d.type = RigidBodyType::Dynamic;
    d.shape.half_extents = glm::vec3(0.5f);
    d.position = {0, 2, 0};
    d.layer = 4;  // debris
    d.collides_with = static_cast<std::uint8_t>(kPhysicsAllLayers & ~(1u << kLayerStatic));
    d.user_data = 2;
    std::string error;
    const BodyId ghost = w.create_body(d, error);
    for (int i = 0; i < 60; ++i) w.step(kStep);
    glm::vec3 p;
    glm::quat q;
    w.transform(ghost, p, q);
    REQUIRE(p.y < -1.0f);  // fell through the floor
}

TEST_CASE("A character stands on the floor, is blocked by a wall, climbs a step and jumps", "[physics]") {
    PhysicsWorld w;
    REQUIRE(w.init());
    add_floor(w, 1);
    add_box(w, RigidBodyType::Static, {3, 1.5f, 0}, {0.5f, 1.5f, 5}, 2, kLayerStatic);    // wall: x from 2.5
    add_box(w, RigidBodyType::Static, {0, 0.1f, -3}, {1, 0.1f, 1}, 3, kLayerStatic);     // 0.2 m step at z -2..-4
    CharacterDesc cd;
    cd.position = {0, 0.3f, 0};
    cd.user_data = 50;
    std::string error;
    const CharacterId ch = w.create_character(cd, error);
    INFO(error);
    REQUIRE(ch.valid());

    for (int i = 0; i < 60; ++i) w.step(kStep);
    REQUIRE(w.character_grounded(ch));
    REQUIRE(w.character_position(ch).y == Approx(0.0f).margin(0.03f));
    REQUIRE(w.character_ground_normal(ch).y == Approx(1.0f).margin(1e-3f));

    // Raycasts see the character (its inner body).
    RayHit hit;
    REQUIRE(w.raycast({0, 5, 0}, {0, -1, 0}, 10.0f, hit));
    REQUIRE(hit.user_data == 50);
    QueryFilter skip;
    skip.ignore_character = ch;
    REQUIRE(w.raycast({0, 5, 0}, {0, -1, 0}, 10.0f, hit, skip));
    REQUIRE(hit.user_data == 1);

    // Walk into the wall: stopped at the wall minus the radius.
    w.set_character_walk_velocity(ch, {3, 0, 0});
    bool touched_wall = false;
    for (int i = 0; i < 120; ++i) {
        w.step(kStep);
        touched_wall = touched_wall || has_event(w, PhysicsEventType::CollisionBegin, 50, 2);
    }
    REQUIRE(touched_wall);
    REQUIRE(w.character_position(ch).x < 2.5f - cd.radius + 0.05f);
    REQUIRE(w.character_position(ch).x > 2.5f - cd.radius - 0.1f);
    REQUIRE(w.character_grounded(ch));

    // Walk onto the 0.2 m step (step height 0.35 m).
    w.set_character_position(ch, {0, 0, 0});
    w.set_character_walk_velocity(ch, {0, 0, -2});
    for (int i = 0; i < 90; ++i) w.step(kStep);
    REQUIRE(w.character_position(ch).z < -2.5f);
    REQUIRE(w.character_position(ch).y == Approx(0.2f).margin(0.03f));

    // Jump: rises, lands again.
    w.set_character_walk_velocity(ch, glm::vec3(0.0f));
    for (int i = 0; i < 10; ++i) w.step(kStep);
    REQUIRE(w.character_jump(ch, 5.0f));
    float top = 0.0f;
    bool left_ground = false;
    for (int i = 0; i < 120; ++i) {
        w.step(kStep);
        top = std::max(top, w.character_position(ch).y);
        left_ground = left_ground || !w.character_grounded(ch);
    }
    REQUIRE(left_ground);
    REQUIRE(top > 1.2f);  // v^2 / 2g = 1.27 m above the step
    REQUIRE(w.character_grounded(ch));
    REQUIRE_FALSE([&] {
        for (int i = 0; i < 3; ++i) w.step(kStep);
        return !w.character_grounded(ch);
    }());
}

TEST_CASE("Characters are detected by triggers", "[physics]") {
    PhysicsWorld w;
    REQUIRE(w.init());
    add_floor(w, 1);
    BodyDesc trig;
    trig.shape.half_extents = glm::vec3(0.5f, 1.0f, 0.5f);
    trig.position = {3, 1, 0};
    trig.is_trigger = true;
    trig.layer = kLayerTrigger;
    trig.user_data = 20;
    std::string error;
    REQUIRE(w.create_body(trig, error).valid());
    CharacterDesc cd;
    cd.user_data = 21;
    const CharacterId ch = w.create_character(cd, error);
    REQUIRE(ch.valid());
    w.set_character_walk_velocity(ch, {3, 0, 0});
    int enters = 0, exits = 0;
    for (int i = 0; i < 180; ++i) {
        w.step(kStep);
        enters += has_event(w, PhysicsEventType::TriggerEnter, 20, 21) ? 1 : 0;
        exits += has_event(w, PhysicsEventType::TriggerExit, 20, 21) ? 1 : 0;
    }
    REQUIRE(enters == 1);
    REQUIRE(exits == 1);
    REQUIRE(w.character_position(ch).x > 8.0f);  // walked through it
}

TEST_CASE("Triggers ignore static bodies but still see moving ones", "[physics]") {
    // A moving kinematic trigger resting against static geometry (the collector's bottles
    // in Sponza) must not collide with the static bodies at every step: that cost 3-4 ms
    // per step against a triangle mesh. Dynamic bodies are still detected.
    PhysicsWorld w;
    PhysicsWorldDesc desc;
    desc.gravity = glm::vec3(0.0f);
    REQUIRE(w.init(desc));
    add_floor(w, 1);
    add_box(w, RigidBodyType::Static, {0, 1, -1}, {2, 1, 0.25f}, 2, kLayerStatic);  // a wall it touches
    BodyDesc trig;
    trig.type = RigidBodyType::Kinematic;
    trig.shape.type = ShapeType::Sphere;
    trig.shape.radius = 1.25f;
    trig.position = {0, 1, 0};  // overlaps the floor and the wall
    trig.is_trigger = true;
    trig.layer = kLayerTrigger;
    trig.user_data = 30;
    std::string error;
    const BodyId trigger = w.create_body(trig, error);
    REQUIRE(trigger.valid());

    BodyDesc ball;
    ball.type = RigidBodyType::Dynamic;
    ball.shape.type = ShapeType::Sphere;
    ball.shape.radius = 0.25f;
    ball.position = {-5, 1, 0};
    ball.linear_velocity = {6, 0, 0};
    ball.linear_damping = 0.0f;
    ball.user_data = 31;
    REQUIRE(w.create_body(ball, error).valid());

    int ball_enters = 0;
    for (int i = 0; i < 90; ++i) {
        // Spins and bobs like a collectible: a kinematic body that moves every step.
        const float t = static_cast<float>(i) * kStep;
        w.move_kinematic(trigger, {0, 1.0f + 0.1f * std::sin(t * 2.0f), 0}, glm::angleAxis(t, glm::vec3(0, 1, 0)),
                         kStep);
        w.step(kStep);
        for (const PhysicsEvent& e : w.events()) {
            REQUIRE_FALSE((e.user_a == 30 && (e.user_b == 1 || e.user_b == 2)));
            REQUIRE_FALSE((e.user_b == 30 && (e.user_a == 1 || e.user_a == 2)));
        }
        ball_enters += has_event(w, PhysicsEventType::TriggerEnter, 30, 31) ? 1 : 0;
    }
    REQUIRE(ball_enters == 1);
}

TEST_CASE("Triggers ignore other triggers but still see moving bodies", "[physics]") {
    // Overlapping pickup zones (the collector's bottles) must not report each other.
    PhysicsWorld w;
    PhysicsWorldDesc desc;
    desc.gravity = glm::vec3(0.0f);
    REQUIRE(w.init(desc));
    std::string error;
    auto make_trigger = [&](glm::vec3 position, std::uint64_t user) {
        BodyDesc t;
        t.type = RigidBodyType::Kinematic;
        t.shape.type = ShapeType::Sphere;
        t.shape.radius = 1.25f;
        t.position = position;
        t.is_trigger = true;
        t.layer = kLayerTrigger;
        t.user_data = user;
        return w.create_body(t, error);
    };
    const BodyId a = make_trigger({0, 1, 0}, 40);
    const BodyId b = make_trigger({1, 1, 0}, 41);  // overlaps a
    REQUIRE(a.valid());
    REQUIRE(b.valid());

    BodyDesc ball;
    ball.type = RigidBodyType::Dynamic;
    ball.shape.type = ShapeType::Sphere;
    ball.shape.radius = 0.25f;
    ball.position = {-5, 1, 0};
    ball.linear_velocity = {6, 0, 0};
    ball.linear_damping = 0.0f;
    ball.user_data = 42;
    REQUIRE(w.create_body(ball, error).valid());

    int ball_enters_a = 0;
    for (int i = 0; i < 90; ++i) {
        const float t = static_cast<float>(i) * kStep;
        w.move_kinematic(a, {0, 1.0f + 0.1f * std::sin(t * 2.0f), 0}, glm::quat(1, 0, 0, 0), kStep);
        w.move_kinematic(b, {1, 1.0f + 0.1f * std::cos(t * 2.0f), 0}, glm::quat(1, 0, 0, 0), kStep);
        w.step(kStep);
        for (const PhysicsEvent& e : w.events()) {
            const bool trigger_pair = (e.user_a == 40 && e.user_b == 41) || (e.user_a == 41 && e.user_b == 40);
            REQUIRE_FALSE(trigger_pair);
        }
        ball_enters_a += has_event(w, PhysicsEventType::TriggerEnter, 40, 42) ? 1 : 0;
    }
    REQUIRE(ball_enters_a == 1);
}

TEST_CASE("Forces and impulses move dynamic bodies", "[physics]") {
    PhysicsWorld w;
    PhysicsWorldDesc desc;
    desc.gravity = glm::vec3(0.0f);
    REQUIRE(w.init(desc));
    const BodyId ball = [&] {
        BodyDesc b;
        b.type = RigidBodyType::Dynamic;
        b.shape.type = ShapeType::Sphere;
        b.mass = 2.0f;
        b.linear_damping = 0.0f;
        std::string error;
        return w.create_body(b, error);
    }();
    w.add_impulse(ball, {4, 0, 0});  // 2 kg: 2 m/s
    w.step(kStep);
    REQUIRE(w.linear_velocity(ball).x == Approx(2.0f).margin(1e-3f));
    w.set_linear_velocity(ball, glm::vec3(0.0f));
    for (int i = 0; i < 60; ++i) {
        w.add_force(ball, {0, 2, 0});  // 1 m/s^2 for 1 s
        w.step(kStep);
    }
    REQUIRE(w.linear_velocity(ball).y == Approx(1.0f).margin(0.02f));
    REQUIRE(w.body_type(ball) == RigidBodyType::Dynamic);
}

// ---- Physics view (debug lines) ---------------------------------------------------------------

namespace {

// A flat level: `cells` x `cells` quads of 1 m centred on the origin at y = 0, front faces up.
CookedShapeRef grid_mesh(int cells) {
    std::vector<glm::vec3> verts;
    std::vector<std::uint32_t> indices;
    const float h = 0.5f * static_cast<float>(cells);
    for (int z = 0; z <= cells; ++z) {
        for (int x = 0; x <= cells; ++x) verts.emplace_back(static_cast<float>(x) - h, 0.0f, static_cast<float>(z) - h);
    }
    const auto at = [cells](int x, int z) { return static_cast<std::uint32_t>(z * (cells + 1) + x); };
    for (int z = 0; z < cells; ++z) {
        for (int x = 0; x < cells; ++x) {
            indices.insert(indices.end(), {at(x, z), at(x, z + 1), at(x + 1, z)});
            indices.insert(indices.end(), {at(x + 1, z), at(x, z + 1), at(x + 1, z + 1)});
        }
    }
    std::string error;
    CookedShapeRef mesh = cook_triangle_mesh(verts, indices, error);
    INFO(error);
    REQUIRE(mesh);
    return mesh;
}

std::size_t count_rgb(const DebugLineList& l, std::uint32_t color) {
    return static_cast<std::size_t>(std::count_if(l.lines.begin(), l.lines.end(), [color](const DebugLine& d) {
        return (d.color & 0x00FFFFFFu) == (color & 0x00FFFFFFu);
    }));
}

bool is_static_color(std::uint32_t c) {
    return (c & 0x00FFFFFFu) == (debug_colors::kStatic & 0x00FFFFFFu) ||
           (c & 0x00FFFFFFu) == (debug_colors::kStaticSteep & 0x00FFFFFFu);
}

// A level of 2 x 160 x 160 = 51200 triangles, a trigger, a kinematic box, a dynamic ball and
// a character standing on the level.
struct ViewWorld {
    PhysicsWorld w;
    CharacterId player;
    ViewWorld() {
        REQUIRE(w.init());
        std::string error;
        BodyDesc level;
        level.shape.type = ShapeType::Cooked;
        level.shape.cooked = grid_mesh(160);
        level.layer = kLayerStatic;
        REQUIRE(w.create_body(level, error).valid());
        BodyDesc trigger;
        trigger.type = RigidBodyType::Kinematic;
        trigger.is_trigger = true;
        trigger.shape.type = ShapeType::Sphere;
        trigger.shape.radius = 0.5f;
        trigger.position = {2, 1, -4};
        trigger.layer = kLayerTrigger;
        REQUIRE(w.create_body(trigger, error).valid());
        BodyDesc box;
        box.type = RigidBodyType::Kinematic;
        box.shape.half_extents = glm::vec3(0.5f);
        box.position = {-2, 1, -4};
        REQUIRE(w.create_body(box, error).valid());
        BodyDesc ball;
        ball.type = RigidBodyType::Dynamic;
        ball.shape.type = ShapeType::Sphere;
        ball.shape.radius = 0.25f;
        ball.position = {0, 3, -6};
        REQUIRE(w.create_body(ball, error).valid());
        CharacterDesc c;
        c.position = {0, 0.05f, 0};
        player = w.create_character(c, error);
        REQUIRE(player.valid());
        for (int i = 0; i < 30; ++i) w.step(kStep);
        REQUIRE(w.character_grounded(player));
    }
};

// The view after the eye has been at one place for a while: the selection of level
// triangles is spread over frames after the first one.
void settled_view(const PhysicsWorld& w, DebugLineList& out, const DebugViewParams& p) {
    for (int frame = 0; frame < 120; ++frame) {
        out.clear();
        w.collect_debug_lines(out, p);
    }
}

DebugViewParams view_from(glm::vec3 eye, glm::vec3 forward) {
    DebugViewParams p;
    p.eye = eye;
    p.forward = forward;
    return p;
}

}  // namespace

TEST_CASE("Physics view: triggers, characters and moving bodies come first and whole when a level exceeds the budget",
          "[physics][debug]") {
    ViewWorld v;
    // Seen from a third-person eye, so the character is drawn whole.
    DebugViewParams p = view_from({0, 3, 4}, {0, -0.4f, -1});
    p.static_radius = 50.0f;
    p.static_triangle_budget = 100000;  // more than fits: the line cap decides
    DebugLineList out;
    out.max_lines = 2000;
    v.w.collect_debug_lines(out, p);

    // Trigger sphere: equator + silhouette, 24 segments each. Kinematic box: 12 edges.
    // Character capsule: 2 rings + 4 half circles + 4 lines. Ball: equator + silhouette.
    REQUIRE(count_rgb(out, debug_colors::kTrigger) == 48);
    REQUIRE(count_rgb(out, debug_colors::kKinematic) == 12);
    REQUIRE(count_rgb(out, debug_colors::kCharacter) == 2 * 24 + 4 * 12 + 4);
    REQUIRE(count_rgb(out, debug_colors::kDynamic) + count_rgb(out, debug_colors::kTouching) +
                count_rgb(out, debug_colors::kSleeping) ==
            48);
    REQUIRE(count_rgb(out, debug_colors::kGroundNormal) == 3);  // the character stands: an arrow
    REQUIRE(out.stats.priority_bodies == 4);

    // The level filled the rest, up to the cap, and the priority lines come last (on top).
    REQUIRE(out.size() <= out.max_lines);
    REQUIRE(out.size() + 3 > out.max_lines);  // whole triangles
    REQUIRE_FALSE(out.truncated);
    REQUIRE(out.stats.static_lines + out.stats.priority_lines == out.size());
    REQUIRE(out.stats.static_triangles_over_budget > 0);
    for (std::uint32_t i = 0; i < out.stats.static_lines; ++i) REQUIRE(is_static_color(out.lines[i].color));
    for (std::uint32_t i = out.stats.static_lines; i < out.size(); ++i) REQUIRE_FALSE(is_static_color(out.lines[i].color));

    // A cap smaller than the priority lines: those are cut (and reported), no static line.
    DebugLineList tiny;
    tiny.max_lines = 50;
    v.w.collect_debug_lines(tiny, p);
    REQUIRE(tiny.size() == 50);
    REQUIRE(tiny.truncated);
    REQUIRE(tiny.stats.static_lines == 0);
}

TEST_CASE("Physics view: level triangles are the nearest ones in view, facing the eye, within the budget",
          "[physics][debug]") {
    ViewWorld v;
    const glm::vec3 eye(0, 1.7f, 0);
    DebugViewParams p = view_from(eye, {0, 0, -1});
    p.static_triangle_budget = 200;
    DebugLineList out;
    v.w.collect_debug_lines(out, p);
    REQUIRE(out.stats.static_triangles == 200);
    REQUIRE(out.stats.static_lines == 600);
    REQUIRE(out.stats.static_triangles_over_budget > 0);
    float farthest = 0.0f;
    for (std::uint32_t i = 0; i < out.stats.static_lines; ++i) {
        for (const glm::vec3& q : {out.lines[i].from, out.lines[i].to}) {
            farthest = std::max(farthest, glm::length(q - eye));
            REQUIRE(q.z < 1.5f);  // nothing well behind the eye (the cone has a margin)
        }
    }
    // 200 triangles of half a square metre, in the view cone (about 125 degrees wide here,
    // the floor below the eye is outside it): a sector of about 10 m. Approximately nearest
    // first (by distance from where the level was gathered, here the eye).
    REQUIRE(farthest < 12.0f);
    // Nearer triangles are more opaque.
    std::uint8_t near_alpha = 0, far_alpha = 255;
    for (std::uint32_t i = 0; i < out.stats.static_lines; ++i) {
        const float d = glm::length(out.lines[i].from - eye);
        if (d < 2.5f) near_alpha = std::max(near_alpha, debug_color_alpha(out.lines[i].color));
        if (d > 5.0f) far_alpha = std::min(far_alpha, debug_color_alpha(out.lines[i].color));
    }
    REQUIRE(near_alpha > far_alpha);

    // From below the level every triangle faces away: none is drawn.
    DebugLineList below;
    settled_view(v.w, below, view_from({0, -2, 0}, {0, 0, -1}));
    REQUIRE(below.stats.static_triangles == 0);
    // Without culling they are.
    DebugViewParams all = view_from({0, -2, 0}, {0, 0, -1});
    all.cull_static_to_view = false;
    all.static_triangle_budget = 50;
    DebugLineList unculled;
    settled_view(v.w, unculled, all);
    REQUIRE(unculled.stats.static_triangles == 50);
}

TEST_CASE("Physics view: rebuilding the list each frame keeps its storage", "[physics][debug]") {
    ViewWorld v;
    DebugLineList out;
    DebugViewParams p = view_from({0, 1.7f, 0}, {0, 0, -1});
    v.w.collect_debug_lines(out, p);
    out.clear();
    v.w.collect_debug_lines(out, p);
    const DebugLine* data = out.lines.data();
    const std::size_t capacity = out.lines.capacity();
    const std::uint32_t lines = out.size();
    for (int frame = 0; frame < 20; ++frame) {
        v.w.step(kStep);
        p.eye.z -= 0.05f;  // walking: the selection is redone every few frames
        out.clear();
        v.w.collect_debug_lines(out, p);
        REQUIRE(out.lines.data() == data);
        REQUIRE(out.lines.capacity() == capacity);
    }
    REQUIRE(lines > 0);
}

TEST_CASE("Physics view: recent collisions show contact points and normals", "[physics][debug]") {
    PhysicsWorld w;
    REQUIRE(w.init());
    add_floor(w);
    add_box(w, RigidBodyType::Dynamic, {0, 1, 0}, glm::vec3(0.25f), 5);
    bool began = false;
    for (int i = 0; i < 120 && !began; ++i) {
        w.step(kStep);
        began = has_event(w, PhysicsEventType::CollisionBegin, 1, 5) || has_event(w, PhysicsEventType::CollisionBegin, 5, 1);
    }
    REQUIRE(began);
    DebugViewParams p = view_from({0, 2, 5}, {0, -0.3f, -1});
    DebugLineList out;
    w.collect_debug_lines(out, p);
    REQUIRE(out.stats.contacts >= 1);
    REQUIRE(count_rgb(out, debug_colors::kContact) >= 6);  // a cross and an arrow
    // They fade out after contact_steps.
    for (std::uint32_t i = 0; i < p.contact_steps; ++i) w.step(kStep);
    out.clear();
    w.collect_debug_lines(out, p);
    REQUIRE(out.stats.contacts == 0);
}

TEST_CASE("Physics view: scene raycasts and sphere casts are drawn for a few frames", "[physics][debug]") {
    const SceneLoadResult r = parse_scene(R"({ "format_version": 1, "entities": [
        { "id": "floor", "transform": { "position": [0, -0.5, 0] }, "collider": { "shape": "box", "size": [20, 1, 20] } } ] })",
                                          "scenes/t.json");
    REQUIRE(r.clean());
    ScenePhysics physics;
    REQUIRE(physics.init(*r.scene, nullptr, nullptr, nullptr));
    SceneRayHit hit;
    REQUIRE(physics.raycast({0, 2, 0}, {0, -1, 0}, 10.0f, kPhysicsAllLayers, entt::null, hit));
    REQUIRE_FALSE(physics.raycast({0, 2, 0}, {0, 1, 0}, 10.0f, kPhysicsAllLayers, entt::null, hit));
    REQUIRE(physics.sphere_cast({3, 2, 0}, 0.5f, {0, -1, 0}, 10.0f, kPhysicsAllLayers, entt::null, hit));

    DebugViewParams p = view_from({0, 2, 6}, {0, -0.3f, -1});
    p.query_frames = 3;
    DebugLineList out;
    physics.collect_debug_lines(out, p);
    REQUIRE(out.stats.queries == 3);
    // Hit ray: the ray, a cross, the normal. Miss: the ray. Sphere cast: as a hit, plus a circle.
    REQUIRE(count_rgb(out, debug_colors::kQueryHit) == (1 + 3 + 1) + 1 + (1 + 3 + 1 + 24));
    const auto ray = std::find_if(out.lines.begin(), out.lines.end(), [](const DebugLine& l) {
        return l.color == debug_colors::kQueryHit && l.from == glm::vec3(0, 2, 0);
    });
    REQUIRE(ray != out.lines.end());
    REQUIRE(ray->to.y == Approx(0.0f).margin(1e-3f));  // up to the hit on the floor
    REQUIRE(out.stats.build_ms >= 0.0f);
    for (int frame = 0; frame < 3; ++frame) {
        out.clear();
        physics.collect_debug_lines(out, p);
    }
    REQUIRE(out.stats.queries == 0);  // older than query_frames
}
