// The particle fluid (Phase 9d) in a running session: the scene's `fluid` component starts the
// controller at the entity's position, the renderer is handed the frame's spawns and the physics
// bodies near the domain every frame (and its pool at the commit), emitters emit per fixed step,
// Lua's fluid.* reaches the same controller, the renderer's feedback reaches Lua and pushes light
// dynamic bodies, and a scene without a fluid has none.

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <string>

#include "TempGameFolder.h"
#include "ecs/Components.h"
#include "physics/ScenePhysics.h"
#include "runtime/GameSession.h"

using namespace engine;

namespace {

constexpr double kStep = 1.0 / 60.0;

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

constexpr const char* kScene = R"({ "format_version": 1, "entities": [
    { "id": "camera", "transform": { "position": [0, 3, 6] }, "camera": {} },
    { "id": "water", "transform": { "position": [10, 1, 0] },
      "fluid": { "bounds": { "min": [-1, 0, -1], "max": [1, 1.5, 1] }, "particle_radius": 0.05, "max_particles": 4096,
                 "emitters": [ { "name": "tap", "position": [0, 1.2, 0], "radius": 0.1, "speed": 2 } ],
                 "blocks": [ { "min": [-1, 0, -1], "max": [1, 0.2, 1] } ] } },
    { "id": "floor_box", "transform": { "position": [10, 0.9, 0] }, "collider": { "shape": "box", "size": [2, 0.2, 2] } },
    { "id": "ball", "transform": { "position": [10, 1.3, 0.5] }, "rigid_body": { "mass": 1 },
      "collider": { "shape": "sphere", "radius": 0.2 } },
    { "id": "far_box", "transform": { "position": [-20, 0, 0] }, "collider": { "shape": "box", "size": [1, 1, 1] } }
] })";

}  // namespace

TEST_CASE("fluid in a session: controller, render world, emitters and Lua", "[fluid][session]") {
    test::TempGameFolder game;
    game.write("scenes/main.json", kScene);
    GameSession session;
    REQUIRE(session.init(desc_for(game, "scenes/main.json")));
    fluid::FluidController* f = session.fluid();
    REQUIRE(f != nullptr);
    CHECK(f->origin() == glm::vec3(10.0f, 1.0f, 0.0f));
    // The block: 20 x 2 x 20 particles of spacing 0.1.
    CHECK(f->count() == 800u);

    // The commit's description: the pool and the domain at the entity.
    const SceneRenderAssets assets = session.render_assets();
    REQUIRE(assets.fluid.enabled);
    CHECK(assets.fluid.desc.max_particles == 4096u);
    CHECK(assets.fluid.origin == glm::vec3(10.0f, 1.0f, 0.0f));
    CHECK(assets.fluid.ground == nullptr);  // no terrain

    // One frame with one step: the block and the tap's layers of that step; the shapes near the
    // domain (the floor box and the ball, not the far box).
    session.fixed_update(kStep);
    session.update(kStep, 0.5);
    RenderWorld world;
    session.build_render_world(world);
    REQUIRE(world.fluid.enabled);
    CHECK(world.fluid.desc == &f->desc());
    CHECK(world.fluid.frame.steps == 1u);
    CHECK(world.fluid.alpha == 0.5f);
    REQUIRE(world.fluid.frame.spawns.size() >= 2u);
    CHECK(world.fluid.frame.spawns[0].d.x == 800u);
    const std::uint32_t per_layer = fluid::disc_points(0.1f, 0.1f);
    CHECK(world.fluid.frame.spawns[1].d.x == per_layer);
    CHECK(world.fluid.shapes.size() == 2u);
    bool dynamic_ball = false;
    for (const fluid::CollisionShape& s : world.fluid.shapes) {
        if (s.type == fluid::ShapeType::Sphere) dynamic_ball = s.dynamic == 1u && s.size.x == 0.2f;
    }
    CHECK(dynamic_ball);
    REQUIRE(world.fluid.feedback == &f->feedback());

    // A frame without a fixed step (120 Hz) hands over nothing to simulate.
    session.update(kStep * 0.5, 1.0);
    session.build_render_world(world);
    CHECK(world.fluid.frame.steps == 0u);
    CHECK(world.fluid.frame.spawns.empty());

    // Lua reaches the same controller: closing the tap stops the layers; a block is queued.
    lua(session, R"(
        assert(fluid.exists())
        fluid.set_emitter_rate("tap", 0)
        local n = fluid.spawn_block(vec3(9.5, 1.5, -0.5), vec3(10.5, 2, 0.5))
        assert(n == 500, n)
    )");
    session.fixed_update(kStep);
    session.update(kStep, 1.0);
    session.build_render_world(world);
    REQUIRE(world.fluid.frame.spawns.size() == 1u);
    CHECK(world.fluid.frame.spawns[0].d.x == 500u);

    // The renderer's feedback (a few frames late) is what Lua reads, and pushes the ball.
    fluid::FluidFeedback& fb = f->feedback();
    fb.valid = true;
    fb.generation = f->generation();
    fb.frame = 1;
    fb.count = 1234;
    fb.body_count = 1;
    fb.body_ids[0] = world.fluid.shapes[1].type == fluid::ShapeType::Sphere ? world.fluid.shapes[1].id
                                                                            : world.fluid.shapes[0].id;
    fb.body_impulses[0] = glm::vec3(0.0f, 0.3f, 0.0f);
    lua(session, "assert(fluid.count() == 1234)");
    ScenePhysics* physics = session.physics();
    REQUIRE(physics != nullptr);
    const PhysicsBody* ball = physics->find(session.scene().find("ball"));
    REQUIRE(ball != nullptr);
    const float v0 = physics->world().linear_velocity(ball->body).y;
    session.fixed_update(kStep);
    const float v1 = physics->world().linear_velocity(ball->body).y;
    // +0.3 m/s from the water, -0.16 m/s of gravity over the step.
    CHECK(v1 - v0 > 0.1f);
    CHECK(session.scripts().error_count() == 0);
}

TEST_CASE("fluid in a session: a scene without a fluid has none", "[fluid][session]") {
    test::TempGameFolder game;
    game.write("scenes/main.json", R"({ "format_version": 1, "entities": [
        { "id": "camera", "transform": { "position": [0, 3, 6] }, "camera": {} } ] })");
    GameSession session;
    REQUIRE(session.init(desc_for(game, "scenes/main.json")));
    CHECK(session.fluid() == nullptr);
    CHECK_FALSE(session.render_assets().fluid.enabled);
    session.fixed_update(kStep);
    session.update(kStep, 1.0);
    RenderWorld world;
    session.build_render_world(world);
    CHECK_FALSE(world.fluid.enabled);
    lua(session, "assert(not fluid.exists()); assert(fluid.count() == 0)");
}

TEST_CASE("fluid in a session: a light body floats at its waterline on the fluid's surface and drifts with it",
          "[fluid][session][buoyancy]") {
    test::TempGameFolder game;
    // A fluid whose domain floor is at y = 1 (the entity's y); a 0.3 m cube of 400 kg/m^3 above it.
    game.write("scenes/main.json", R"({ "format_version": 1, "entities": [
        { "id": "camera", "transform": { "position": [0, 3, 6] }, "camera": {} },
        { "id": "water", "transform": { "position": [0, 1, 0] },
          "fluid": { "bounds": { "min": [-1, 0, -1], "max": [1, 1.5, 1] }, "particle_radius": 0.025, "max_particles": 1024,
                     "buoyancy": "surface" } },
        { "id": "cube", "transform": { "position": [0, 1.6, 0] }, "rigid_body": { "mass": 10.8 },
          "collider": { "shape": "box", "size": [0.3, 0.3, 0.3] } },
        { "id": "stone", "transform": { "position": [0.6, 1.6, 0.6] }, "rigid_body": { "mass": 270 },
          "collider": { "shape": "box", "size": [0.3, 0.3, 0.3] } }
    ] })");
    GameSession session;
    REQUIRE(session.init(desc_for(game, "scenes/main.json")));
    fluid::FluidController* f = session.fluid();
    REQUIRE(f != nullptr);
    ScenePhysics* physics = session.physics();
    REQUIRE(physics != nullptr);
    REQUIRE(physics->has_water());
    const entt::entity cube = session.scene().find("cube"), stone = session.scene().find("stone");
    CHECK(physics->floats(cube));
    CHECK_FALSE(physics->floats(stone));  // 10000 kg/m^3: a stone

    // What the renderer would read back: flat water up to y = 1.3 (the highest particle's centre
    // 1.275 m, half a spacing under the surface), flowing at `flow` m/s along x. The fluid's grid
    // is 20 x 20 columns of 0.1 m over x, z = -1..1.
    auto feed = [&](float flow) {
        fluid::FluidFeedback& fb = f->feedback();
        fb.valid = true;
        fb.generation = f->generation();
        ++fb.frame;
        fb.columns_x = fb.columns_z = 20;
        fb.column_cell = 0.1f;
        fb.column_origin = glm::vec2(-1.0f);
        fb.column_floor = 1.0f;
        fb.columns.assign(400, fluid::WaterColumn{1.275f, 40u, glm::vec3(flow, 0.0f, 0.0f)});
    };
    auto pos = [&](entt::entity e) { return session.scene().registry().get<Transform>(e).world_position(); };
    RenderWorld world;
    auto run = [&](int steps, float flow) {
        for (int i = 0; i < steps; ++i) {
            feed(flow);
            session.fixed_update(kStep);
            session.update(kStep, 1.0);
            session.build_render_world(world);  // the shapes of the bodies (masking and pushes)
        }
    };
    run(300, 0.0f);
    const PhysicsBody* cb = physics->find(cube);
    const PhysicsBody* sb = physics->find(stone);
    REQUIRE(cb != nullptr);
    REQUIRE(sb != nullptr);
    // The cube floats: 0.4 x 0.3 m under water, so its centre 3 cm above the waterline, at rest.
    const glm::vec3 p = pos(cube);
    INFO("cube at " << p.y);
    CHECK(p.y == Catch::Approx(1.33f).margin(0.02f));
    CHECK(glm::length(physics->world().linear_velocity(cb->body)) < 0.05f);
    // The stone sinks through the water (its centre falls well below the surface).
    CHECK(pos(stone).y < 1.3f - 0.3f);

    // A current carries it.
    run(120, 0.6f);
    const glm::vec3 v = physics->world().linear_velocity(cb->body);
    CHECK(v.x > 0.3f);
    CHECK(pos(cube).y == Catch::Approx(1.33f).margin(0.03f));
    CHECK(session.scripts().error_count() == 0);
}

// Buoyancy::Volume (the default; simulation/FluidBuoyancy.h): Archimedes from the water the GPU
// counted around each body. A fake readback holds flat water up to y = 1.3 in the occupancy cells
// (the cells the bodies cover read as holes, as the particles would leave them).
TEST_CASE("fluid in a session: bodies float at the waterline of the volume they displace",
          "[fluid][session][buoyancy]") {
    test::TempGameFolder game;
    game.write("scenes/main.json", R"({ "format_version": 1, "entities": [
        { "id": "camera", "transform": { "position": [0, 3, 6] }, "camera": {} },
        { "id": "water", "transform": { "position": [0, 1, 0] },
          "fluid": { "bounds": { "min": [-1, 0, -1], "max": [1, 1.5, 1] }, "particle_radius": 0.025, "max_particles": 1024 } },
        { "id": "cube", "transform": { "position": [-0.4, 1.6, 0] }, "rigid_body": { "mass": 10.8 },
          "collider": { "shape": "box", "size": [0.3, 0.3, 0.3] } },
        { "id": "ball", "transform": { "position": [0.4, 1.6, -0.4] }, "rigid_body": { "mass": 2.0944 },
          "collider": { "shape": "sphere", "radius": 0.1 } },
        { "id": "stone", "transform": { "position": [0.5, 1.6, 0.5] }, "rigid_body": { "mass": 54 },
          "collider": { "shape": "box", "size": [0.3, 0.3, 0.3] } }
    ] })");
    GameSession session;
    REQUIRE(session.init(desc_for(game, "scenes/main.json")));
    fluid::FluidController* f = session.fluid();
    REQUIRE(f != nullptr);
    REQUIRE(f->desc().buoyancy == fluid::Buoyancy::Volume);
    ScenePhysics* physics = session.physics();
    REQUIRE(physics != nullptr);
    const entt::entity cube = session.scene().find("cube"), ball = session.scene().find("ball"),
                       stone = session.scene().find("stone");
    CHECK_FALSE(physics->floats(cube));  // not on the surface model: the fluid lifts it
    const SceneFluid& sf = session.scene_fluid();
    REQUIRE(sf.volume_buoyancy());

    // Occupancy cells of 0.2 m over the domain (10 x 8 x 10 from (-1, 1, -1)): the bottom layer
    // full, the second half full (water to y = 1.3), dry above; still water in the columns.
    auto feed = [&](float flow) {
        fluid::FluidFeedback& fb = f->feedback();
        fb.valid = true;
        fb.generation = f->generation();
        ++fb.frame;
        fb.columns_x = fb.columns_z = 20;
        fb.column_cell = 0.1f;
        fb.column_origin = glm::vec2(-1.0f);
        fb.column_floor = 1.0f;
        fb.columns.assign(400, fluid::WaterColumn{1.275f, 40u, glm::vec3(flow, 0.0f, 0.0f)});
        fb.occupancy_dims = glm::uvec3(10, 8, 10);
        fb.occupancy_cell = 0.2f;
        fb.occupancy_origin = glm::vec3(-1.0f, 1.0f, -1.0f);
        fb.occupancy.assign(800, 0.0f);
        for (std::uint32_t z = 0; z < 10; ++z) {
            for (std::uint32_t x = 0; x < 10; ++x) {
                fb.occupancy[(z * 8 + 0) * 10 + x] = 1.0f;
                fb.occupancy[(z * 8 + 1) * 10 + x] = 0.5f;
            }
        }
    };
    auto pos = [&](entt::entity e) { return session.scene().registry().get<Transform>(e).world_position(); };
    RenderWorld world;
    auto run = [&](int steps, float flow) {
        for (int i = 0; i < steps; ++i) {
            feed(flow);
            session.fixed_update(kStep);
            session.update(kStep, 1.0);
            session.build_render_world(world);  // the bodies' shapes and poses
        }
    };
    run(360, 0.0f);
    const PhysicsBody* cb = physics->find(cube);
    REQUIRE(cb != nullptr);
    INFO("cube " << pos(cube).y << ", ball " << pos(ball).y << ", stone " << pos(stone).y << ", cube submerged "
                 << sf.submerged(cube));
    // 400 kg/m^3: 40% of 0.3 m under water, its centre 3 cm over the waterline, at rest.
    CHECK(pos(cube).y == Catch::Approx(1.33f).margin(0.01f));
    CHECK(sf.submerged(cube) == Catch::Approx(0.4f).margin(0.03f));
    CHECK(glm::length(physics->world().linear_velocity(cb->body)) < 0.05f);
    // A ball of 500 kg/m^3 floats half under: its centre on the waterline.
    CHECK(pos(ball).y == Catch::Approx(1.3f).margin(0.015f));
    // 2000 kg/m^3: sinks to the floor of the domain (no collider there: through it, under the water).
    CHECK(pos(stone).y < 1.15f);

    // A current carries the floating cube along (the drag against the water's velocity).
    run(120, 0.6f);
    CHECK(physics->world().linear_velocity(cb->body).x > 0.3f);
    CHECK(pos(cube).y == Catch::Approx(1.33f).margin(0.02f));
    CHECK(session.scripts().error_count() == 0);
}
