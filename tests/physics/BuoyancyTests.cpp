// Buoyancy and swimming (Phase 9b; physics/ScenePhysics.h set_water): a box floats at the draft
// where its weight equals the weight of the water it displaces, a body denser than water sinks,
// floating bodies drift with the water, and a character in deep water rises to swimming depth.

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <string>

#include "physics/ScenePhysics.h"
#include "scene/SceneSerializer.h"

using namespace engine;

namespace {

constexpr float kStep = 1.0f / 60.0f;

struct World {
    std::unique_ptr<Scene> scene;
    ScenePhysics physics;
};

void load(World& w, const std::string& json) {
    SceneLoadResult r = parse_scene(json, "scenes/test.json");
    INFO((r.errors.empty() ? std::string() : r.errors.front()));
    REQUIRE(r.clean());
    w.scene = std::move(r.scene);
    REQUIRE(w.physics.init(*w.scene, nullptr, nullptr, nullptr));
}

glm::vec3 position(World& w, std::string_view id) {
    const PhysicsBody* pb = w.physics.find(w.scene->find(id));
    REQUIRE(pb != nullptr);
    glm::vec3 p;
    glm::quat q;
    if (pb->character.valid()) return w.physics.world().character_position(pb->character);
    w.physics.world().transform(pb->body, p, q);
    return p;
}

}  // namespace

TEST_CASE("buoyancy: boxes float at their draft, a dense one sinks", "[physics][ocean]") {
    World w;
    // Fresh water (1000 kg/m^3). A 1 m box of 500 kg floats half under (dropped flat: a cube of
    // that density floats flat only in balance, it is unstable); a 2 x 0.5 x 2 m plank of 500 kg
    // (a quarter of the water's density) floats an eighth of a metre deep and rights itself
    // when dropped tilted (wide and flat is stable); a 1500 kg box sinks to the floor at y = -10.
    load(w, R"({ "format_version": 1, "entities": [
        { "id": "floor", "transform": { "position": [0, -10.5, 0] }, "collider": { "shape": "box", "size": [100, 1, 100] } },
        { "id": "half", "transform": { "position": [0, 2, 0] }, "rigid_body": { "mass": 500 },
          "collider": { "shape": "box", "size": [1, 1, 1] }, "buoyancy": { "water_density": 1000 } },
        { "id": "quarter", "transform": { "position": [5, 3, 0], "rotation": [30, 0, 20] }, "rigid_body": { "mass": 500 },
          "collider": { "shape": "box", "size": [2, 0.5, 2] }, "buoyancy": { "water_density": 1000, "samples": 3 } },
        { "id": "anchor", "transform": { "position": [-5, 1, 0] }, "rigid_body": { "mass": 1500 },
          "collider": { "shape": "box", "size": [1, 1, 1] }, "buoyancy": { "water_density": 1000 } }
    ] })");
    w.physics.set_water([](float, float) { return WaterSample{0.0f, glm::vec3(0.0f)}; });
    for (int i = 0; i < 900; ++i) w.physics.fixed_step(kStep);
    const glm::vec3 half = position(w, "half"), quarter = position(w, "quarter"), anchor = position(w, "anchor");
    INFO("centres: half " << half.y << ", quarter " << quarter.y << ", anchor " << anchor.y);
    // Draft d: the centre sits (height / 2 - d) above the water.
    CHECK(std::abs(half.y - 0.0f) < 0.02f);
    CHECK(std::abs(quarter.y - 0.125f) < 0.02f);
    CHECK(std::abs(anchor.y - -9.5f) < 0.05f);
    // At rest (the water damps the bobbing), and the tilted box turned flat.
    const PhysicsBody* pb = w.physics.find(w.scene->find("quarter"));
    CHECK(glm::length(w.physics.world().linear_velocity(pb->body)) < 0.02f);
    glm::vec3 p;
    glm::quat q;
    w.physics.world().transform(pb->body, p, q);
    const glm::vec3 up = q * glm::vec3(0.0f, 1.0f, 0.0f);
    CHECK(std::abs(up.y) > 0.99f);
}

TEST_CASE("buoyancy: floating bodies drift with the water; nothing floats without water", "[physics][ocean]") {
    World w;
    load(w, R"({ "format_version": 1, "entities": [
        { "id": "crate", "transform": { "position": [0, 0.1, 0] }, "rigid_body": { "mass": 300 },
          "collider": { "shape": "box", "size": [1, 1, 1] }, "buoyancy": {} }
    ] })");
    w.physics.set_water([](float, float) { return WaterSample{0.0f, glm::vec3(1.0f, 0.0f, 0.0f)}; });
    for (int i = 0; i < 600; ++i) w.physics.fixed_step(kStep);
    const PhysicsBody* pb = w.physics.find(w.scene->find("crate"));
    const glm::vec3 v = w.physics.world().linear_velocity(pb->body);
    INFO("velocity " << v.x << ", " << v.y << ", " << v.z);
    CHECK(std::abs(v.x - 1.0f) < 0.1f);  // carried by the current
    CHECK(position(w, "crate").y > -0.5f);
    w.physics.set_water({});
    for (int i = 0; i < 60; ++i) w.physics.fixed_step(kStep);
    CHECK(position(w, "crate").y < -2.0f);  // falls
}

TEST_CASE("swimming: a character in deep water rises to swimming depth, walks in shallow water", "[physics][ocean]") {
    World w;
    load(w, R"({ "format_version": 1, "entities": [
        { "id": "seabed", "transform": { "position": [0, -20.5, 0] }, "collider": { "shape": "box", "size": [200, 1, 200] } },
        { "id": "shore", "transform": { "position": [50, -0.6, 0] }, "collider": { "shape": "box", "size": [20, 1, 20] } },
        { "id": "swimmer", "transform": { "position": [0, -5, 0] }, "character": { "height": 1.8, "radius": 0.3 } },
        { "id": "wader", "transform": { "position": [50, 0, 0] }, "character": { "height": 1.8, "radius": 0.3 } }
    ] })");
    w.physics.set_water([](float, float) { return WaterSample{0.0f, glm::vec3(0.0f)}; });
    for (int i = 0; i < 600; ++i) w.physics.fixed_step(kStep);
    const glm::vec3 swimmer = position(w, "swimmer"), wader = position(w, "wader");
    INFO("swimmer feet " << swimmer.y << ", wader feet " << wader.y);
    CHECK(std::abs(swimmer.y - -0.65f * 1.8f) < 0.1f);  // floats with the head out
    CHECK(std::abs(wader.y - -0.1f) < 0.05f);           // stands on the shallow ground
}
