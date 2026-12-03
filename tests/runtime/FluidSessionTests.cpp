// The particle fluid (Phase 9d) in a running session: the scene's `fluid` component starts the
// controller at the entity's position, the renderer is handed the frame's spawns and the physics
// bodies near the domain every frame (and its pool at the commit), emitters emit per fixed step,
// Lua's fluid.* reaches the same controller, the renderer's feedback reaches Lua and pushes light
// dynamic bodies, and a scene without a fluid has none.

#include <catch2/catch_test_macros.hpp>

#include <string>

#include "TempGameFolder.h"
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
