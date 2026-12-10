// Terrain (Phase 9a) in a running session: the heights are built with the scene, physics has
// a height field that characters stand on and raycasts hit, Lua's terrain.* queries agree
// with it, the renderer is handed the terrain, and a heightmap file (.r16) loads.

#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <chrono>
#include <cstring>
#include <thread>
#include <format>
#include <string>
#include <vector>

#include "TempGameFolder.h"
#include "core/JobSystem.h"
#include "physics/ScenePhysics.h"
#include "runtime/GameSession.h"
#include "simulation/TerrainHeightfield.h"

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

}  // namespace

TEST_CASE("terrain in a session: physics height field, Lua queries and render assets", "[terrain][session]") {
    test::TempGameFolder game;
    game.write("scenes/main.json", R"({ "format_version": 1, "entities": [
        { "id": "land", "transform": { "position": [100, 5, -50] },
          "terrain": { "size": 512, "resolution": 256, "height": 60, "seed": 3, "feature_size": 300 } },
        { "id": "player", "transform": { "position": [110, 0, -40] }, "character": {},
          "script": { "path": "scripts/player.lua" } }
    ] })");
    game.write("scripts/player.lua", R"(
        function on_start(self)
          local p = self.entity:position()
          self.entity:set_position(vec3(p.x, terrain.height(p.x, p.z) + 0.3, p.z))
        end)");
    GameSession session;
    REQUIRE(session.init(desc_for(game, "scenes/main.json")));
    REQUIRE(session.terrain() != nullptr);
    REQUIRE(session.terrain()->heights != nullptr);
    REQUIRE(session.terrain()->shape_ref != nullptr);
    CHECK(session.terrain()->heights->samples == 257);

    // The renderer gets the terrain: the CPU heights and the world position of local (0, 0, 0).
    const SceneRenderAssets assets = session.render_assets();
    REQUIRE(assets.terrain.enabled);
    CHECK(assets.terrain.data == session.terrain()->heights);
    CHECK(assets.terrain.origin == glm::vec3(100.0f - 256.0f, 5.0f, -50.0f - 256.0f));
    CHECK(assets.terrain.version == session.terrain()->version);
    CHECK(assets.terrain.desc.shape.size == 512.0f);

    frames(session, 90);  // the character settles on the ground
    REQUIRE(session.scripts().error_count() == 0);
    lua(session, R"(
        assert(terrain.exists())
        assert(terrain.size() == 512)
        local c = terrain.center()
        assert(c.x == 100 and c.y == 5 and c.z == -50, "center " .. tostring(c))
        assert(terrain.contains(100, -50) and not terrain.contains(400, -50))
        assert(terrain.height(400, -50) == nil and terrain.normal(400, -50) == nil, "nil outside")

        -- Physics: a ray straight down meets the terrain where terrain.height says (Jolt
        -- compresses heights to within 1 cm).
        for _, q in ipairs({ {100, -50}, {37.3, 101.9}, {300.5, -250.2}, {-120, 0} }) do
          local h = terrain.height(q[1], q[2])
          local hit = physics.raycast(vec3(q[1], 500, q[2]), vec3(0, -1, 0), 1000)
          assert(hit and hit.entity:id() == "land", "the ray hits the terrain entity")
          assert(math.abs(hit.point.y - h) < 0.03, "ray " .. hit.point.y .. " vs height " .. h)
          local n = terrain.normal(q[1], q[2])
          assert(math.abs(n:length() - 1) < 1e-4 and n.y > 0.2, "unit normal")
          assert(n:dot(hit.normal) > 0.9, "smooth normal close to the triangle's")
        end

        -- The character stands on the terrain.
        local p = scene.find("player")
        assert(p:is_grounded(), "grounded")
        local pos = p:world_position()
        local ground = terrain.height(pos.x, pos.z)
        assert(math.abs(pos.y - ground) < 0.05, "feet " .. pos.y .. " on the ground " .. ground)
        assert(scene.find("land"):has_component("terrain"))
    )");
}

TEST_CASE("terrain: a raw .r16 heightmap and a scene without terrain", "[terrain][session]") {
    test::TempGameFolder game;
    // 65 x 65 samples, a ramp along x: value = 1000 * i.
    std::string raw;
    for (int j = 0; j < 65; ++j) {
        for (int i = 0; i < 65; ++i) {
            const std::uint16_t v = static_cast<std::uint16_t>(1000 * i);
            raw.push_back(static_cast<char>(v & 0xFF));
            raw.push_back(static_cast<char>(v >> 8));
        }
    }
    game.write("assets/ramp.r16", raw);
    game.write("scenes/map.json", R"({ "format_version": 1, "entities": [
        { "id": "land", "terrain": { "size": 256, "resolution": 256, "height": 65.535, "heightmap": "assets/ramp.r16" } }
    ] })");
    game.write("scenes/none.json", R"({ "format_version": 1, "entities": [ { "id": "x" } ] })");

    GameSession session;
    REQUIRE(session.init(desc_for(game, "scenes/map.json")));
    REQUIRE(session.terrain() != nullptr);
    // Sample i of the file sits at x = i * 4 m (64 file intervals over 256 m); height = i.
    lua(session, R"(
        local h = terrain.height(-128 + 40, 0)   -- 40 m from the -x edge: file sample 10
        assert(math.abs(h - 10) < 0.01, "ramp height " .. h)
        local m = terrain.height(-128 + 42, 7)   -- halfway between samples 10 and 11
        assert(math.abs(m - 10.5) < 0.01, "ramp midpoint " .. m)
        local n = terrain.normal(0, 0)
        assert(n.x < 0 and math.abs(n.z) < 1e-3, "normal leans against the slope")
    )");

    session.request_scene("scenes/none.json");
    session.apply_pending();
    REQUIRE(session.terrain() == nullptr);
    lua(session, R"(
        assert(not terrain.exists() and terrain.height(0, 0) == nil and terrain.size() == 0)
    )");
}

TEST_CASE("several terrains: Lua queries and physics agree on each, holes included", "[terrain][session]") {
    test::TempGameFolder game;
    // A low island inside a higher plateau's hole: the island's ground shows through the hole.
    game.write("scenes/main.json", R"({ "format_version": 1, "entities": [
        { "id": "plateau", "transform": { "position": [0, 20, 0] },
          "terrain": { "size": 256, "resolution": 128, "height": 10, "seed": 3, "feature_size": 200,
                       "holes": [ { "shape": "circle", "center": [0, 0], "radius": 30 } ] } },
        { "id": "island", "transform": { "position": [0, 0, 0] },
          "terrain": { "size": 128, "resolution": 128, "height": 5, "seed": 9, "feature_size": 100 } },
        { "id": "far", "transform": { "position": [1000, -10, 0] },
          "terrain": { "size": 128, "resolution": 64, "height": 5, "seed": 4 } }
    ] })");
    GameSession session;
    REQUIRE(session.init(desc_for(game, "scenes/main.json")));
    frames(session, 1);
    lua(session, R"(
        assert(terrain.count() == 3, "count " .. terrain.count())
        local ids = terrain.ids()
        assert(ids[1] == "plateau" and ids[2] == "island" and ids[3] == "far")
        assert(terrain.size("island") == 128 and terrain.size("far") == 128 and terrain.size() == 256)
        local c = terrain.center("far")
        assert(c.x == 1000 and c.y == -10 and c.z == 0)
        -- In the hole: no plateau ground there; the island answers.
        assert(terrain.hole(0, 0, "plateau"))
        assert(not terrain.hole(0, 0))            -- the island's ground covers it
        assert(terrain.at(0, 0) == "island")
        assert(terrain.height(0, 0, "plateau") == nil)
        assert(math.abs(terrain.height(0, 0) - terrain.height(0, 0, "island")) < 1e-4)
        -- Outside the hole the plateau is the highest ground.
        assert(terrain.at(50, 50) == "plateau")
        assert(terrain.height(50, 50) > 19)
        -- The far terrain on its own.
        assert(terrain.at(1000, 10) == "far")
        assert(terrain.contains(1000, 10, "far") and not terrain.contains(1000, 10, "island"))
        assert(terrain.height(500, 0) == nil)
        assert(terrain.normal(1000, 10).y > 0.5)
    )");
    // Physics: each terrain's ground is where Lua says (downward rays from above).
    ScenePhysics* physics = session.physics();
    REQUIRE(physics != nullptr);
    struct Probe {
        float x, z;
        const char* id;
    };
    for (const Probe& p : {Probe{0, 0, "island"}, Probe{50, 50, "plateau"}, Probe{1010, 5, "far"}, Probe{-12, 7, "island"}}) {
        SceneRayHit hit;
        REQUIRE(physics->raycast({p.x, 200.0f, p.z}, {0, -1, 0}, 400.0f, kPhysicsAllLayers, entt::null, hit));
        CHECK(hit.entity == session.scene().find(p.id));
        std::string error;
        const std::string code = std::format("_G.h = terrain.height({}, {})", p.x, p.z);
        REQUIRE(session.scripts().run_string(code, "=test", &error));
        lua(session, std::format("assert(math.abs(h - {}) < 0.05, 'height ' .. h)", hit.point.y).c_str());
    }
}

TEST_CASE("run-time erosion: terrain.erode changes Lua heights, physics and the render world, deterministically",
          "[terrain][session][erosion]") {
    test::TempGameFolder game;
    game.write("scenes/main.json", R"({ "format_version": 1, "entities": [
        { "id": "land", "transform": { "position": [0, 0, 0] },
          "terrain": { "size": 512, "resolution": 256, "height": 80, "seed": 4, "feature_size": 250 } }
    ] })");
    auto erode_in = [&](JobSystem* jobs, std::vector<float>& out, GameSession& s) {
        GameSessionDesc d = desc_for(game, "scenes/main.json");
        d.jobs = jobs;
        REQUIRE(s.init(d));
        // With workers the scene loads in the background: wait until it runs.
        for (int i = 0; i < 5000 && (!s.has_started() || s.terrain() == nullptr); ++i) {
            if (jobs != nullptr) jobs->run_main_thread_tasks();
            s.apply_pending();
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        REQUIRE(s.terrain() != nullptr);
        const std::uint64_t v0 = s.terrain()->version;
        const auto before = s.terrain()->heights;
        lua(s, R"(
            h0 = terrain.height(20, -30)
            local id = terrain.erode(20, -30, 60, { droplets = 20000, thermal = 10, seed = 3 })
            assert(id > 0)
            assert(terrain.erosion_pending() == 1)
            assert(terrain.erode(5000, 0, 10) == 0, "off the terrain: nothing")
        )");
        for (int i = 0; i < 20000 && s.terrain_erosion().pending() > 0; ++i) {  // batches run on the workers
            frames(s, 1);
            if (jobs != nullptr) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        REQUIRE(s.terrain_erosion().pending() == 0);
        CHECK(s.terrain_erosion().batches() == 5);  // 3 hydraulic (8192 each) + 2 thermal (8 each)
        CHECK(s.terrain()->version != v0);
        CHECK(s.terrain()->heights != before);
        out = s.terrain()->heights->heights;
    };
    std::vector<float> single, workers;
    GameSession a;
    erode_in(nullptr, single, a);
    {
        JobSystem jobs;
        jobs.init({.worker_count = 4});
        GameSession b;
        erode_in(&jobs, workers, b);
        b.shutdown();
    }
    CHECK(single.size() == workers.size());
    CHECK(std::memcmp(single.data(), workers.data(), single.size() * sizeof(float)) == 0);

    // Lua, physics and the renderer see the new ground.
    lua(a, R"(
        local h = terrain.height(20, -30)
        assert(h ~= h0, "the ground changed under the disc")
        for _, q in ipairs({ {20, -30}, {40, -10}, {0, -60}, {-20, -30} }) do
          local g = terrain.height(q[1], q[2])
          local hit = physics.raycast(vec3(q[1], 500, q[2]), vec3(0, -1, 0), 1000)
          assert(hit and math.abs(hit.point.y - g) < 0.05, "ray " .. hit.point.y .. " vs height " .. g)
        end
    )");
    RenderWorld w;
    a.build_render_world(w);
    CHECK(w.terrain_live[0].version == a.terrain()->version);
    CHECK(w.terrain_live[0].data == a.terrain()->heights);
    REQUIRE(w.terrain_live[0].edit_count == 5);
    const glm::uvec4 r = w.terrain_live[0].edits[0].rect;
    // Centre (20, -30) m = sample (138, 113) at 2 m spacing, radius 30 samples.
    CHECK(r.x == 108);
    CHECK(r.y == 83);
    CHECK(r.z == 108 + 61);
    CHECK(w.terrain_live[0].edits[1].previous == w.terrain_live[0].edits[0].version);
}
