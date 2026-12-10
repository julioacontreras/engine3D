// Wind and vegetation (Phase 9c) in a running session: the layers are scattered while the
// scene loads and handed to the renderer with their models, the wind component drives the
// render world (particles' wind, the vegetation's field) and the ocean when it has no wind of
// its own, scripts change it, and environment.wind still sets the mean wind.

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <vector>
#include <format>
#include <string>

#include "TempGameFolder.h"
#include "physics/ScenePhysics.h"
#include "runtime/GameSession.h"

using namespace engine;

namespace {

constexpr double kStep = 1.0 / 60.0;

void frames(GameSession& s, int n) {
    for (int i = 0; i < n; ++i) {
        s.fixed_update(kStep);
        s.update(kStep, 1.0);
    }
}

void lua(GameSession& s, const char* code) {
    std::string error;
    const bool ok = s.scripts().run_string(code, "=test", &error);
    INFO(error);
    REQUIRE(ok);
}

GameSessionDesc desc_for(const test::TempGameFolder& game, const char* scene) {
    GameSessionDesc d;
    d.game_folder = game.path();
    d.start_scene = scene;
    d.hot_reload = false;
    return d;
}

// A one-triangle glTF (positions and 16-bit indices in a data URI), 2 m tall.
constexpr const char* kTriangle = R"({ "asset": { "version": "2.0" }, "scene": 0, "scenes": [ { "nodes": [0] } ],
    "nodes": [ { "mesh": 0 } ], "meshes": [ { "primitives": [ { "attributes": { "POSITION": 0 }, "indices": 1 } ] } ],
    "accessors": [
      { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 2, 0] },
      { "bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR" } ],
    "bufferViews": [ { "buffer": 0, "byteOffset": 0, "byteLength": 36 }, { "buffer": 0, "byteOffset": 36, "byteLength": 6 } ],
    "buffers": [ { "byteLength": 44,
      "uri": "data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAAEAAAAAAAAABAAIAAAA=" } ] })";

}  // namespace

TEST_CASE("vegetation in a session: scatter, models and wind reach the renderer", "[vegetation][session]") {
    test::TempGameFolder game;
    game.write("assets/tree.gltf", kTriangle);
    game.write("scenes/main.json", R"({ "format_version": 1, "entities": [
        { "id": "air", "wind": { "direction": 90, "speed": 5, "gusts": 0.4 } },
        { "id": "land", "terrain": { "size": 512, "resolution": 256, "height": 40, "seed": 3, "feature_size": 300 },
          "vegetation": { "grass": { "density": 30 },
                          "layers": [ { "name": "trees", "model": "assets/tree.gltf", "density": 0.004, "slope": [0, 60],
                                        "height": [-100, 1000], "on": ["grass", "dirt", "rock", "snow"] } ] } },
        { "id": "camera", "transform": { "position": [10, 30, 20] }, "camera": {} }
    ] })");
    GameSession session;
    REQUIRE(session.init(desc_for(game, "scenes/main.json")));
    REQUIRE(session.has_started());
    const SceneVegetation::Build* v = session.vegetation();
    REQUIRE(v != nullptr);
    REQUIRE(v->instances.size() == 1);
    // 512 x 512 m at 0.004 / m^2: about 1050 instances (the rules allow everything here).
    CHECK(v->instances[0]->size() > 700);
    CHECK(v->instances[0]->size() < 1400);

    const SceneRenderAssets assets = session.render_assets();
    REQUIRE(assets.vegetation.enabled);
    CHECK(assets.vegetation.grass.enabled);
    CHECK(assets.vegetation.grass.density == 30.0f);
    REQUIRE(assets.vegetation.layers.size() == 1);
    const RenderVegetationLayer& layer = assets.vegetation.layers[0];
    CHECK(layer.desc.name == "trees");
    CHECK(layer.instances == v->instances[0]);
    CHECK(assets.vegetation.version == v->version);
    // The layer's model is one of the scene's models.
    bool listed = false;
    for (const RenderModelAsset& m : assets.models) listed = listed || m.id == layer.model;
    CHECK(listed);
    // Every instance stands on the terrain.
    const SceneTerrain::Build* t = session.terrain();
    REQUIRE(t != nullptr);
    lua(session, R"(
        _G.check = function(x, y, z)
          local h = terrain.height(x, z)
          assert(h and math.abs(h - y) < 1.5, "instance at " .. y .. ", ground " .. tostring(h))
        end)");
    for (std::size_t i = 0; i < v->instances[0]->size(); i += 97) {
        const vegetation::Instance& inst = (*v->instances[0])[i];
        lua(session, std::format("check({}, {}, {})", inst.position.x, inst.position.y, inst.position.z).c_str());
    }

    // The wind: the component's field, the particles' wind at the camera.
    frames(session, 3);
    RenderWorld world;
    session.build_render_world(world);
    CHECK(world.wind_field.desc.speed == 5.0f);
    CHECK(world.wind_field.desc.direction == 90.0f);
    CHECK(world.wind_field.phase.gust > 0.0);  // gusts have moved
    const glm::vec3 expected = wind::wind_at(world.wind_field.desc, world.wind_field.phase, glm::vec3(10, 30, 20));
    CHECK(glm::length(world.wind - expected) < 1e-4f);
    CHECK(world.wind.x < 0.0f);  // 90 degrees blows toward -X
    lua(session, "wind.set_speed(12); wind.set_direction(0)");
    frames(session, 1);
    session.build_render_world(world);
    CHECK(world.wind_field.desc.speed == 12.0f);
    CHECK(world.wind.z < 0.0f);
}

TEST_CASE("wind: the ocean follows it when its file gives no wind; environment.wind still works",
          "[vegetation][session][ocean]") {
    test::TempGameFolder game;
    game.write("scenes/follow.json", R"({ "format_version": 1, "entities": [
        { "id": "air", "wind": { "direction": 30, "speed": 9 } },
        { "id": "sea", "ocean": {} } ] })");
    game.write("scenes/own.json", R"({ "format_version": 1, "entities": [
        { "id": "air", "wind": { "direction": 30, "speed": 9 } },
        { "id": "sea", "ocean": { "wind_speed": 4, "wind_direction": 180 } } ] })");
    game.write("scenes/legacy.json", R"({ "format_version": 1, "entities": [
        { "id": "env", "environment": { "wind": [3, 0, -4] } } ] })");
    {
        GameSession session;
        REQUIRE(session.init(desc_for(game, "scenes/follow.json")));
        REQUIRE(session.ocean() != nullptr);
        CHECK(session.ocean()->waves().wind_speed == 9.0f);
        CHECK(session.ocean()->waves().wind_direction == 30.0f);
        lua(session, "wind.set_speed(3)");
        frames(session, 1);
        CHECK(session.ocean()->waves().wind_speed == 3.0f);
    }
    {
        GameSession session;
        REQUIRE(session.init(desc_for(game, "scenes/own.json")));
        REQUIRE(session.ocean() != nullptr);
        CHECK(session.ocean()->waves().wind_speed == 4.0f);
        lua(session, "wind.set_speed(3)");
        frames(session, 1);
        CHECK(session.ocean()->waves().wind_speed == 4.0f);
    }
    {
        GameSession session;
        REQUIRE(session.init(desc_for(game, "scenes/legacy.json")));
        CHECK(std::abs(session.wind().speed - 5.0f) < 1e-5f);
        const glm::vec3 mean = wind::mean_velocity(session.wind());
        CHECK(glm::length(mean - glm::vec3(3, 0, -4)) < 1e-4f);
        lua(session, "assert((scene.wind() - vec3(3, 0, -4)):length() < 1e-4)");
    }
}

TEST_CASE("vegetation: layers with a collider get solid trunks; others stay passable", "[vegetation][session][physics]") {
    test::TempGameFolder game;
    game.write("assets/tree.gltf", kTriangle);
    game.write("scenes/main.json", R"({ "format_version": 1, "entities": [
        { "id": "land", "terrain": { "size": 512, "resolution": 256, "height": 40, "seed": 3, "feature_size": 300 },
          "vegetation": { "layers": [
            { "name": "trees", "model": "assets/tree.gltf", "density": 0.002, "slope": [0, 60], "height": [-100, 1000],
              "on": ["grass", "dirt", "rock", "snow"], "collider": { "radius": 0.4, "height": 5 } },
            { "name": "bushes", "model": "assets/tree.gltf", "density": 0.002, "slope": [0, 60], "height": [-100, 1000],
              "on": ["grass", "dirt", "rock", "snow"], "seed": 7 } ] } }
    ] })");
    GameSession session;
    REQUIRE(session.init(desc_for(game, "scenes/main.json")));
    const SceneVegetation::Build* v = session.vegetation();
    REQUIRE(v != nullptr);
    REQUIRE(v->instances.size() == 2);
    CHECK(v->collider_capsules == v->instances[0]->size());  // the trees only
    CHECK(v->colliders.size() == 16);                        // 512 m in 128 m tiles
    ScenePhysics* physics = session.physics();
    REQUIRE(physics != nullptr);
    const entt::entity land = session.scene().find("land");

    // A horizontal ray 1 m above a tree's base, aimed at its axis from 3 m away, hits the
    // trunk 0.4 m (times the scale) before the axis; the terrain entity owns it.
    auto ray_at = [&](const vegetation::Instance& inst, SceneRayHit& hit) {
        const glm::vec3 axis = inst.position + glm::vec3(0.0f, 1.0f, 0.0f);
        return physics->raycast(axis - glm::vec3(3.0f, 0.0f, 0.0f), glm::vec3(1.0f, 0.0f, 0.0f), 3.0f,
                                kPhysicsAllLayers, entt::null, hit);
    };
    int checked = 0;
    for (std::size_t i = 0; i < v->instances[0]->size(); i += 53) {
        const vegetation::Instance& inst = (*v->instances[0])[i];
        SceneRayHit hit;
        REQUIRE(ray_at(inst, hit));
        CHECK(hit.entity == land);
        // Closer than the trunk's surface only if another trunk or the ground is in the way.
        CHECK(hit.distance <= 3.0f - 0.4f * inst.scale + 1e-3f);
        ++checked;
    }
    CHECK(checked > 5);
    // A bush with no tree within 4 m: the ray reaches its axis unobstructed (or only the ground).
    int passable = 0;
    for (const vegetation::Instance& b : *v->instances[1]) {
        bool near_tree = false;
        for (const vegetation::Instance& t : *v->instances[0]) {
            near_tree = near_tree || glm::length(glm::vec2(t.position.x - b.position.x, t.position.z - b.position.z)) < 4.0f;
        }
        if (near_tree) continue;
        SceneRayHit hit;
        const bool blocked = ray_at(b, hit) && hit.distance < 2.99f;
        // The ground may rise across the ray; check flat spots only.
        if (blocked && std::abs(hit.normal.y) > 0.5f) continue;
        CHECK_FALSE(blocked);
        if (++passable == 10) break;
    }
    CHECK(passable == 10);
}

TEST_CASE("vegetation: pooled trunk colliders follow the camera within their budget", "[vegetation][session][physics]") {
    test::TempGameFolder game;
    game.write("assets/tree.gltf", kTriangle);
    game.write("scenes/main.json", R"({ "format_version": 1, "entities": [
        { "id": "cam", "camera": {}, "transform": { "position": [0, 60, 0] } },
        { "id": "land", "terrain": { "size": 512, "resolution": 256, "height": 40, "seed": 3, "feature_size": 300 },
          "vegetation": { "trunks": { "pool": true, "budget": 12, "distance": 30 }, "layers": [
            { "name": "trees", "model": "assets/tree.gltf", "density": 0.01, "slope": [0, 60], "height": [-100, 1000],
              "on": ["grass", "dirt", "rock", "snow"], "scale": [0.8, 1.2], "collider": { "radius": 0.4, "height": 5 } } ] } }
    ] })");
    GameSession session;
    REQUIRE(session.init(desc_for(game, "scenes/main.json")));
    const SceneVegetation::Build* v = session.vegetation();
    REQUIRE(v != nullptr);
    CHECK(v->colliders.empty());  // no static tiles
    REQUIRE(v->trunk_cells.trunks.size() == v->instances[0]->size());
    const VegetationColliderPool& pool = session.trunk_pool();
    REQUIRE(pool.active());
    CHECK(pool.budget() == 12);
    ScenePhysics* physics = session.physics();
    REQUIRE(physics != nullptr);

    auto check_near = [&](const glm::vec3& eye) {
        session.scene().registry().get<Transform>(session.scene().find("cam")).set_position(eye);
        frames(session, 2);
        // The trunks within reach, nearest first (distance as the pool measures it).
        std::vector<std::pair<float, const CapsulePlacement*>> near;
        for (const CapsulePlacement& c : v->trunk_cells.trunks) {
            const float dy = std::max({c.base.y - eye.y, eye.y - (c.base.y + c.height), 0.0f});
            const float d = std::sqrt((c.base.x - eye.x) * (c.base.x - eye.x) + (c.base.z - eye.z) * (c.base.z - eye.z) + dy * dy);
            if (d <= 30.0f) near.push_back({d, &c});
        }
        std::sort(near.begin(), near.end());
        INFO("eye " << eye.x << " " << eye.z << ", " << near.size() << " trunks in reach");
        CHECK(pool.in_world() == std::min<std::size_t>(near.size(), 12));
        CHECK(pool.in_world() <= pool.budget());
        // The nearest trunk is solid: a horizontal ray at its axis hits it before the axis.
        if (!near.empty()) {
            const CapsulePlacement& c = *near.front().second;
            const glm::vec3 axis = c.base + glm::vec3(0.0f, 1.0f, 0.0f);
            SceneRayHit hit;
            REQUIRE(physics->raycast(axis - glm::vec3(3, 0, 0), glm::vec3(1, 0, 0), 3.0f, kPhysicsAllLayers, entt::null, hit));
            CHECK(hit.distance <= 3.0f - c.radius + 0.03f);
            CHECK(hit.entity == session.scene().find("land"));
        }
        // A trunk beyond the budget's reach is passable.
        for (const CapsulePlacement& c : v->trunk_cells.trunks) {
            const float d = glm::length(glm::vec2(c.base.x - eye.x, c.base.z - eye.z));
            if (d < 120.0f) continue;
            const glm::vec3 axis = c.base + glm::vec3(0.0f, 1.0f, 0.0f);
            SceneRayHit hit;
            const bool blocked = physics->raycast(axis - glm::vec3(3, 0, 0), glm::vec3(1, 0, 0), 3.0f,
                                                  kPhysicsAllLayers, entt::null, hit) &&
                                 std::abs(hit.normal.y) < 0.5f;
            CHECK_FALSE(blocked);
            break;
        }
    };
    const float ground = session.vegetation()->heights->height_at(0.0f, 0.0f);
    check_near({0.0f, ground + 1.7f, 0.0f});
    const std::uint64_t moves = pool.moves();
    check_near({0.3f, ground + 1.7f, 0.2f});  // under the refresh distance: nothing moves
    CHECK(pool.moves() == moves);
    const float g2 = session.vegetation()->heights->height_at(150.0f, -100.0f);
    check_near({150.0f, g2 + 1.7f, -100.0f});
    CHECK(pool.moves() > moves);
    CHECK(pool.cached_shapes() <= 40);  // sizes rounded: a few cooked capsules serve all trunks
}
