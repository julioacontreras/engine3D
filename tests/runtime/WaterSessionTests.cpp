// Terrain water (lakes, rivers) in a running session: the scene loads with a terrain and a
// `water` component, a lake at rest stays put, a buoyant box floats at the water's height and
// drifts with a river's current, Lua's water.* reads and drives the simulation (set_drain lowers
// the volume, fill_to refills it), the renderer is handed the grids and the whirlpool, and the
// ocean's two run-time additions (set_sea_level, set_look) reach the renderer.

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <format>
#include <functional>
#include <string>

#include "TempGameFolder.h"
#include "core/JobSystem.h"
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

void lua(GameSession& s, const std::string& code) {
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

// A 129 x 129 raw 16-bit heightmap over a 256 m terrain (2 m between samples) centred on the
// origin; with "height": 65.535 a value of 1000 is 1 m. `metres(x, z)` gives the ground at world
// (x, z).
std::string heightmap(const std::function<float(float, float)>& metres) {
    std::string raw;
    for (int j = 0; j < 129; ++j) {
        for (int i = 0; i < 129; ++i) {
            const float h = std::clamp(metres(-128.0f + 2.0f * static_cast<float>(i), -128.0f + 2.0f * static_cast<float>(j)),
                                       0.0f, 65.0f);
            const auto v = static_cast<std::uint16_t>(std::lround(h * 1000.0f));
            raw.push_back(static_cast<char>(v & 0xFF));
            raw.push_back(static_cast<char>(v >> 8));
        }
    }
    return raw;
}

// A round basin: 2 m deep at the centre, rising 0.0008 m per m^2 (a 10 m level is 100 m out).
float bowl(float x, float z) { return 2.0f + 0.0008f * (x * x + z * z); }

// A channel along x falling 5 cm per metre, 16 m wide and 3 m deep between high banks.
float channel(float x, float z) { return 20.0f - 0.05f * x + (std::abs(z) > 8.0f ? 3.0f : 0.0f); }

constexpr const char* kTerrain = R"("terrain": { "size": 256, "resolution": 256, "height": 65.535, "heightmap": "assets/h.r16" })";

std::string lake_scene(const std::string& extra_entities = "") {
    return std::string(R"({ "format_version": 1, "entities": [
        { "id": "land", )") + kTerrain + R"( },
        { "id": "lake", "water": { "size": [240, 240], "cell_size": 2, "level": 10, "fill_from": [0, 0],
                                   "rain_from_weather": false,
                                   "drains": [ { "id": "plug", "position": [0, 0], "radius": 4, "rate": 400,
                                                 "reach": 60, "swirl": 80 } ] } },
        { "id": "camera", "transform": { "position": [30, 20, 0] }, "camera": {} })" +
           extra_entities + " ] }";
}

}  // namespace

TEST_CASE("water in a session: a lake at rest, floating, Lua and the render world", "[water][session]") {
    test::TempGameFolder game;
    game.write("assets/h.r16", heightmap(bowl));
    game.write("scenes/main.json", lake_scene(R"(,
        { "id": "crate", "transform": { "position": [20, 12, 10] }, "rigid_body": { "mass": 500 },
          "collider": { "shape": "box", "size": [1, 1, 1] }, "buoyancy": {} })"));
    GameSession session;
    REQUIRE(session.init(desc_for(game, "scenes/main.json")));
    REQUIRE(session.terrain() != nullptr);
    REQUIRE(session.water() != nullptr);
    REQUIRE(session.physics() != nullptr);
    CHECK(session.physics()->has_water());
    const double v0 = session.water()->volume();
    // The basin to 10 m: pi r^2 h / 2 of a paraboloid of radius 100 m and depth 8 m (the grid's
    // cells are 2 m, so within a few percent).
    CHECK(std::abs(v0 - 3.14159 * 100.0 * 100.0 * 8.0 / 2.0) < 0.05 * v0);

    frames(session, 300);  // 5 s: the crate settles; the lake does not move
    REQUIRE(session.scripts().error_count() == 0);
    CHECK(std::abs(session.water()->volume() - v0) < 1e-3 * v0);
    CHECK(session.water()->stats().max_speed < 0.05f);

    lua(session, R"(
        assert(water.exists())
        local h = water.height(0, 0)
        assert(h and math.abs(h - 10) < 0.01, "level " .. tostring(h))
        assert(math.abs(water.depth(0, 0) - 8) < 0.05, "depth " .. water.depth(0, 0))
        assert(water.wet(50, 0) and not water.wet(115, 0))
        assert(water.height(115, 0) == nil, "dry ground has no surface")
        assert(water.depth(115, 0) == 0)
        assert(water.wetness(0, 0) == 1)
        assert(math.abs(water.bed(0, 0) - 2) < 0.05)
        assert(water.bed(500, 0) == nil, "outside the grid")
        local v = water.velocity(0, 0)
        assert(v.y == 0 and v:length() < 0.05)
        local s = water.stats()
        assert(s.wet_cells > 1000 and s.substeps >= 1 and s.max_depth > 7)
        local hit = water.raycast(vec3(0, 30, 0), vec3(0, -1, 0))
        assert(hit and math.abs(hit.y - 10) < 0.01 and math.abs(hit.x) < 1e-3, "raycast")
        assert(water.raycast(vec3(0, 30, 0), vec3(0, 1, 0)) == nil, "looking up")
        local slanted = water.raycast(vec3(-60, 25, 0), vec3(1, -0.5, 0))
        assert(slanted and math.abs(slanted.y - 10) < 0.02 and math.abs(slanted.x - -30) < 0.1, "slanted " .. tostring(slanted))
        -- The crate floats at the water's height (its centre within half a metre).
        local p = scene.find("crate"):world_position()
        assert(math.abs(p.y - 10) < 0.5, "crate at " .. p.y)
        assert(scene.find("lake"):has_component("water"))
        -- Sources and drains by id.
        assert(water.source("nope") == nil and water.drain("nope") == nil)
        assert(not water.set_drain("nope", { enabled = true }))
        local d = water.drain("plug")
        assert(d and d.rate == 400 and d.enabled == false and d.outflow == 0 and d.x == 0 and d.z == 0)
        assert(not pcall(water.set_drain, "plug", { flow = 3 }))
        assert(not pcall(water.set_rain, -1))
        assert(water.set_look({ clarity = 9, shallow_color = vec3(0.1, 0.2, 0.3), flow_foam = 0.1 }))
        assert(water.set_look({ deep_color = { 0.01, 0.02, 0.03 } }))
        assert(not pcall(water.set_look, { clarity = 99 }))
        assert(not pcall(water.set_look, { sparkle = 1 }))
        assert(water.set_wind(9, 45))
        local ws, wd = water.wind()
        assert(ws == 9 and wd == 45)
        assert(not pcall(water.set_wind, 99))
    )");

    RenderWorld world;
    session.build_render_world(world);
    REQUIRE(world.water.enabled);
    const water::ShallowWater& sim = *session.water();
    CHECK(world.water.cells_x == 120);
    CHECK(world.water.cells_z == 120);
    CHECK(world.water.origin == glm::vec2(-120.0f, -120.0f));
    CHECK(world.water.depth.data() == sim.depths().data());
    CHECK(world.water.depth.size() == 120u * 120u);
    CHECK(world.water.bed.size() == 120u * 120u);
    CHECK(world.water.revision == sim.revision());
    CHECK(std::abs(world.water.time - session.time().elapsed) < 1e-9);
    CHECK(world.water.desc.look.clarity == 9.0f);
    CHECK(world.water.desc.look.deep_color == glm::vec3(0.01f, 0.02f, 0.03f));
    CHECK(world.water.desc.waves.wind_speed == 9.0f);
    CHECK(world.water.desc.sources.empty());  // the lists are not copied every frame
    CHECK(world.water.vortex_count == 0);
    CHECK_FALSE(world.water.camera_underwater);
    CHECK_FALSE(world.ocean.enabled);
    // The floating crate is 14 m from the camera: it pushes the local waves.
    REQUIRE(world.water.wakes.size() == 1);
    CHECK(std::abs(world.water.wakes[0].position.y - 10.0f) < 0.01f);

    // A ripple: the solver's splash at once, and a fading wake for the renderer.
    const std::uint64_t revision = sim.revision();
    lua(session, "assert(water.ripple(10, 0, 0.3, 4)) assert(not water.ripple(115, 0, 0.3))");
    CHECK(sim.revision() > revision);
    session.build_render_world(world);
    REQUIRE(world.water.wakes.size() == 2);
    CHECK(world.water.wakes[0].strength > 0.29f);
    frames(session, 70);  // more than a second: the ripple's wake is gone
    session.build_render_world(world);
    CHECK(world.water.wakes.size() == 1);
}

TEST_CASE("water in a session: a drain empties the lake, fill_to refills it", "[water][session]") {
    test::TempGameFolder game;
    game.write("assets/h.r16", heightmap(bowl));
    game.write("scenes/main.json", lake_scene());
    GameSession session;
    REQUIRE(session.init(desc_for(game, "scenes/main.json")));
    REQUIRE(session.water() != nullptr);
    const double v0 = session.water()->volume();

    lua(session, R"(
        assert(math.abs(water.volume() - )" + std::to_string(v0) + R"() < 1)
        assert(water.set_drain("plug", { enabled = true }))
    )");
    frames(session, 60);  // 1 s at 400 m^3/s
    lua(session, "local V0 = " + std::to_string(v0) + R"(
        local v = water.volume()
        assert(v < V0 - 300 and v > V0 - 500, "drained " .. (V0 - v))
        local d = water.drain("plug")
        assert(d.enabled and math.abs(d.outflow - 400) < 1, "outflow " .. d.outflow)
        -- The whirlpool: water turns around the drain and the surface dips there.
        local v = water.velocity(6, 0)
        assert(math.abs(v.z) > 0.5, "swirl " .. v.z)
        assert(water.height(0.5, 0) < water.height(40, 0) - 0.1, "funnel")
    )");
    RenderWorld world;
    session.build_render_world(world);
    REQUIRE(world.water.vortex_count == 1);
    CHECK(std::abs(world.water.vortices[0].circulation - 80.0f) < 0.5f);
    CHECK(world.water.vortices[0].center == glm::vec2(0.0f, 0.0f));

    // Close it and refill to the level at 2000 m^3/s.
    lua(session, R"(
        assert(water.set_drain("plug", false))
        assert(water.fill_to(10, 2000, 0, 0))
        assert(water.filling())
    )");
    frames(session, 120);
    lua(session, "assert(not water.filling(), 'the fill finished')");
    frames(session, 600);  // the surface settles
    CHECK(std::abs(session.water()->volume() - v0) < 0.002 * v0);
    lua(session, "local h = water.height(30, 10) assert(math.abs(h - 10) < 0.02, 'refilled to ' .. h)");

    // Rain from scripts: mm/h over the rectangle.
    lua(session, "assert(water.set_rain(1000)) assert(water.rain() == 1000)");  // 1 mm in 3.6 s
    const double before = session.water()->volume();
    frames(session, 216);
    // 1 mm over 240 x 240 m (the dry banks too: the rain runs into the lake).
    CHECK(std::abs(session.water()->volume() - before - 0.001 * 240.0 * 240.0) < 1.0);
}

TEST_CASE("water in a session: a buoyant box drifts down a river", "[water][session]") {
    test::TempGameFolder game;
    game.write("assets/h.r16", heightmap(channel));
    game.write("scenes/main.json", std::string(R"({ "format_version": 1, "entities": [
        { "id": "land", )") + kTerrain + R"( },
        { "id": "river", "water": { "size": [240, 40], "cell_size": 2, "borders": { "+x": "open" },
                                    "sources": [ { "id": "spring", "position": [-110, 0], "radius": 6, "rate": 40 } ] } },
        { "id": "boat", "transform": { "position": [-60, 24, 0] }, "rigid_body": { "mass": 30 },
          "collider": { "shape": "box", "size": [1, 0.4, 0.6] }, "buoyancy": { "water_density": 1000, "samples": 1 } }
    ] })");
    GameSession session;
    REQUIRE(session.init(desc_for(game, "scenes/main.json")));
    REQUIRE(session.water() != nullptr);
    lua(session, "assert(water.source('spring').rate == 40 and water.source('spring').x == -110)");
    frames(session, 60 * 25);  // the river reaches the open end and the boat rides it
    REQUIRE(session.scripts().error_count() == 0);
    lua(session, R"(
        local v = water.velocity(0, 0)
        assert(v.x > 0.3, "the river flows to +x: " .. v.x)
        assert(water.depth(0, 0) > 0.1, "depth " .. water.depth(0, 0))
        assert(water.depth(0, 15) == 0, "the banks stay dry")
        local p = scene.find("boat"):world_position()
        assert(p.x > -40, "the boat drifted downstream to x = " .. p.x)
    )");
    // With the source off the river runs dry through the open border.
    lua(session, "assert(water.set_source('spring', { enabled = false }))");
    frames(session, 60 * 30);
    CHECK(session.water()->volume() < 50.0);
    CHECK(session.water()->outflow_total() > 0.0);
}

TEST_CASE("water in a session: a run-time terrain erosion moves the water's bed", "[water][session][erosion]") {
    test::TempGameFolder game;
    game.write("assets/h.r16", heightmap(bowl));
    game.write("scenes/main.json", lake_scene());
    GameSession session;
    REQUIRE(session.init(desc_for(game, "scenes/main.json")));
    REQUIRE(session.water() != nullptr);
    // (91, 1) is a cell centre of the water's grid on the bank: there the bed is the terrain's height.
    const float b0 = session.water()->sample(91.0f, 1.0f).bed;
    lua(session, R"(
        assert(math.abs(water.bed(91, 1) - terrain.height(91, 1)) < 1e-3)
        assert(terrain.erode(91, 1, 20, { droplets = 20000, thermal = 10, seed = 3 }) > 0)
    )");
    const double v0 = session.water()->volume();
    for (int i = 0; i < 20000 && session.terrain_erosion().pending() > 0; ++i) frames(session, 1);
    REQUIRE(session.terrain_erosion().pending() == 0);
    lua(session, R"(
        local b = water.bed(91, 1)
        assert(math.abs(b - terrain.height(91, 1)) < 1e-3, "bed " .. b .. " terrain " .. terrain.height(91, 1))
    )");
    CHECK(std::abs(session.water()->sample(91.0f, 1.0f).bed - b0) > 1e-4f);  // the erosion changed the ground there
    // The edit keeps the surface where it was: little water is made or lost.
    CHECK(std::abs(session.water()->volume() - v0) < 0.01 * v0);
}

TEST_CASE("water: a scene without water answers nil; the ocean's sea level and look", "[water][ocean][session]") {
    test::TempGameFolder game;
    game.write("scenes/sea.json", R"({ "format_version": 1, "entities": [
        { "id": "sea", "transform": { "position": [0, 1, 0] }, "ocean": { "wind_speed": 0 } },
        { "id": "camera", "transform": { "position": [0, 5, 0] }, "camera": {} }
    ] })");
    GameSession session;
    REQUIRE(session.init(desc_for(game, "scenes/sea.json")));
    CHECK(session.water() == nullptr);
    lua(session, R"(
        assert(not water.exists())
        assert(water.height(0, 0) == nil and water.depth(0, 0) == nil and water.velocity(0, 0) == nil)
        assert(water.volume() == nil and water.stats() == nil and water.drain("x") == nil)
        assert(not water.wet(0, 0) and not water.filling())
        assert(water.set_drain("x", true) == false and water.set_rain(1) == false and water.ripple(0, 0, 1) == false)
        assert(water.set_look({ clarity = 3 }) == false and water.fill_to(1, 1, 0, 0) == false)
        assert(water.raycast(vec3(0, 1, 0), vec3(0, -1, 0)) == nil)
        ocean.set_sea_level(3.5)
        assert(ocean.sea_level() == 3.5 and ocean.height(4, 4) == 3.5)
        ocean.set_look({ clarity = 12, deep_color = vec3(0, 0, 0.1) })
        assert(not pcall(ocean.set_look, { flow_foam = 1 }))
    )");
    frames(session, 2);
    RenderWorld world;
    session.build_render_world(world);
    CHECK_FALSE(world.water.enabled);
    REQUIRE(world.ocean.enabled);
    CHECK(world.ocean.sea_level == 3.5f);
    CHECK(world.ocean.desc.look.clarity == 12.0f);
    CHECK(world.ocean.desc.look.deep_color == glm::vec3(0.0f, 0.0f, 0.1f));
    CHECK(world.ocean.camera_underwater == false);
}

// Buoyancy cost with many small floaters (a thousand paper boats): the physics step with 1,000
// buoyant boxes on the terrain water, samples 1 and 2. Run by hand: engine_tests "[.water-bench]".
TEST_CASE("water: buoyancy cost of 1,000 floating boxes", "[.water-bench]") {
    for (const int samples : {1, 2}) {
        test::TempGameFolder game;
        game.write("assets/h.r16", heightmap(bowl));
        std::string boats;
        for (int i = 0; i < 1000; ++i) {
            const float x = -60.0f + 4.0f * static_cast<float>(i % 32), z = -60.0f + 4.0f * static_cast<float>(i / 32);
            boats += std::format(R"(, {{ "id": "b{}", "transform": {{ "position": [{}, 10.2, {}] }}, "rigid_body": {{ "mass": 2 }},
                "collider": {{ "shape": "box", "size": [0.6, 0.2, 0.3] }}, "buoyancy": {{ "water_density": 1000, "samples": {} }} }})",
                                 i, x, z, samples);
        }
        game.write("scenes/main.json", lake_scene(boats));
        JobSystem jobs;
        REQUIRE(jobs.init({}));
        GameSessionDesc desc = desc_for(game, "scenes/main.json");
        desc.jobs = &jobs;
        GameSession session;
        REQUIRE(session.init(desc));
        session.load_scene("scenes/main.json");
        REQUIRE(session.water() != nullptr);
        frames(session, 120);  // settle
        double total = 0.0, worst = 0.0;
        constexpr int kSteps = 300;
        for (int i = 0; i < kSteps; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            session.physics()->fixed_step(static_cast<float>(kStep));
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            total += ms;
            worst = std::max(worst, ms);
            session.update(kStep, 1.0);
        }
        // The same steps with the water query alone (what buoyancy adds per sample).
        const water::ShallowWater& w = *session.water();
        const auto q0 = std::chrono::steady_clock::now();
        float sink = 0.0f;
        const int queries = 1000 * samples * samples * samples;
        for (int r = 0; r < 100; ++r) {
            for (int i = 0; i < queries; ++i) sink += w.sample(-60.0f + 0.13f * static_cast<float>(i % 900), 0.1f * static_cast<float>(r)).height;
        }
        const double query_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - q0).count() / 100.0;
        WARN(std::format("samples {}: physics step with 1,000 floating boxes {:.3f} ms mean, {:.3f} ms worst; {} water "
                         "queries per step {:.3f} ms (sink {})",
                         samples, total / kSteps, worst, queries, query_ms, sink > 0.0f));
        jobs.shutdown();
    }
}
