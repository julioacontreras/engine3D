// The ocean (Phase 9b) in a running session: the renderer is handed the ocean every frame, Lua's
// ocean.* queries are the CPU waves, ocean.set_wind changes the waves for physics, Lua and the
// renderer at once, a crate with buoyancy floats on the waves, and a scene without an ocean
// answers nil.

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <string>

#include "TempGameFolder.h"
#include "runtime/GameSession.h"

using namespace engine;

namespace {

constexpr double kStep = 1.0 / 60.0;

void frames(GameSession& s, int n, double frame_dt = kStep) {
    // Fixed steps of 1/60 s; frames of frame_dt (at 120 Hz most frames run no step).
    static double accumulator = 0.0;
    for (int i = 0; i < n; ++i) {
        accumulator += frame_dt;
        while (accumulator >= kStep - 1e-9) {
            s.fixed_update(kStep);
            accumulator -= kStep;
        }
        s.update(frame_dt, accumulator / kStep);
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

}  // namespace

TEST_CASE("ocean in a session: render world, Lua queries, wind and floating", "[ocean][session]") {
    for (const double frame_dt : {1.0 / 60.0, 1.0 / 120.0}) {
        test::TempGameFolder game;
        game.write("scenes/main.json", R"({ "format_version": 1, "entities": [
            { "id": "sea", "transform": { "position": [0, 1.5, 0] }, "ocean": { "wind_speed": 8, "seed": 4 } },
            { "id": "camera", "transform": { "position": [0, 20, 0] }, "camera": {} },
            { "id": "crate", "transform": { "position": [10, 3, 4] }, "rigid_body": { "mass": 200 },
              "collider": { "shape": "box", "size": [1, 1, 1] }, "buoyancy": {} }
        ] })");
        GameSession session;
        REQUIRE(session.init(desc_for(game, "scenes/main.json")));
        REQUIRE(session.ocean() != nullptr);
        CHECK(session.ocean()->sea_level() == 1.5f);

        frames(session, 600, frame_dt);  // 5 or 10 s: the crate settles on the waves
        REQUIRE(session.scripts().error_count() == 0);
        RenderWorld world;
        session.build_render_world(world);
        REQUIRE(world.ocean.enabled);
        CHECK(world.ocean.sea_level == 1.5f);
        CHECK(world.ocean.desc.waves.wind_speed == 8.0f);
        CHECK(std::abs(world.ocean.time - session.time().elapsed) < 1e-9);
        CHECK_FALSE(world.ocean.camera_underwater);

        lua(session, R"(
            assert(ocean.exists())
            assert(ocean.sea_level() == 1.5)
            local h = ocean.height(10, 4)
            assert(h and math.abs(h - 1.5) < 3, "height " .. tostring(h))
            local n = ocean.normal(10, 4)
            assert(math.abs(n:length() - 1) < 1e-4 and n.y > 0.5)
            assert(ocean.velocity(10, 4))
            -- The crate floats: its centre within half a metre of the surface.
            local p = scene.find("crate"):world_position()
            local w = ocean.height(p.x, p.z)
            assert(math.abs(p.y - w) < 0.6, "crate " .. p.y .. " water " .. w)
            local speed, direction = ocean.wind()
            assert(speed == 8 and direction == 0)
            ocean.set_wind(2, 90)
            local s2, d2 = ocean.wind()
            assert(s2 == 2 and d2 == 90)
            ocean.set_waves({ choppiness = 0.5, wave_scale = 0.5 })
            assert(not pcall(ocean.set_wind, 80))
            assert(not pcall(ocean.set_waves, { choppiness = 9 }))
        )");
        session.build_render_world(world);
        CHECK(world.ocean.desc.waves.wind_speed == 2.0f);
        CHECK(world.ocean.desc.waves.wind_direction == 90.0f);
        CHECK(world.ocean.desc.waves.choppiness == 0.5f);
        CHECK(session.ocean()->waves().wave_scale == 0.5f);
    }
}

TEST_CASE("ocean: a scene without one answers nil; the camera under the surface is flagged", "[ocean][session]") {
    test::TempGameFolder game;
    game.write("scenes/dry.json", R"({ "format_version": 1, "entities": [ { "id": "camera", "camera": {} } ] })");
    game.write("scenes/wet.json", R"({ "format_version": 1, "entities": [
        { "id": "sea", "ocean": { "wind_speed": 0 } },
        { "id": "camera", "transform": { "position": [0, -3, 0] }, "camera": {} }
    ] })");
    GameSession session;
    REQUIRE(session.init(desc_for(game, "scenes/dry.json")));
    CHECK(session.ocean() == nullptr);
    lua(session, R"(
        assert(not ocean.exists())
        assert(ocean.height(0, 0) == nil and ocean.normal(0, 0) == nil and ocean.sea_level() == nil)
        assert(not pcall(ocean.set_wind, 5))
    )");
    RenderWorld world;
    session.build_render_world(world);
    CHECK_FALSE(world.ocean.enabled);
    REQUIRE(session.load_scene("scenes/wet.json"));
    frames(session, 2);
    session.build_render_world(world);
    REQUIRE(world.ocean.enabled);
    CHECK(world.ocean.camera_underwater);
    lua(session, "assert(ocean.height(5, 5) == 0, 'calm sea: flat')");
}
