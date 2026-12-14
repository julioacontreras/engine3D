#include <catch2/catch_test_macros.hpp>

#include "TempGameFolder.h"
#include "runtime/GameSession.h"

using namespace engine;

namespace {

void write_game(const test::TempGameFolder& game) {
    game.write("assets/Bottle.glb", "not parsed by the session");
    game.write("assets/Other.glb", "x");
    game.write("scenes/a.json", R"({ "format_version": 1, "name": "A", "entities": [
        { "id": "cam", "transform": { "position": [0, 1, 4] }, "camera": {} },
        { "id": "b1", "transform": { "position": [1, 0, 0] }, "mesh_renderer": { "model": "assets/Bottle.glb" } },
        { "id": "b2", "transform": { "position": [2, 0, 0] }, "mesh_renderer": { "model": "assets/Bottle.glb" },
          "script": { "path": "scripts/switch.lua" } },
        { "id": "other", "mesh_renderer": { "model": "assets/Other.glb" } },
        { "id": "sun", "light": { "type": "directional" } }
    ] })");
    game.write("scenes/b.json", R"({ "format_version": 1, "name": "B", "entities": [
        { "id": "only", "mesh_renderer": { "model": "assets/Bottle.glb" }, "script": { "path": "scripts/b.lua" } }
    ] })");
    game.write("scenes/broken.json", R"({ "format_version": 1, "entities": [ }")");
    game.write("scripts/switch.lua", R"(
        function on_update(self, dt)
          if time.frame() == 2 then scene.load("scenes/b.json") end
        end)");
    game.write("scripts/b.lua", "function on_start(self) self.entity:set_position(vec3(5, 0, 0)) end");
}

}  // namespace

TEST_CASE("Scene assets are shared and the render world has every instance", "[session]") {
    test::TempGameFolder game;
    write_game(game);
    GameSession session;
    GameSessionDesc desc;
    desc.game_folder = game.path();
    desc.start_scene = "scenes/a.json";
    desc.hot_reload = false;
    REQUIRE(session.init(desc));
    REQUIRE(session.scene().name == "A");
    REQUIRE(session.assets().live_model_count() == 2);

    const SceneRenderAssets assets = session.render_assets();
    REQUIRE(assets.models.size() == 2);
    REQUIRE(assets.models[0].path.filename() == "Bottle.glb");  // first used in the file

    session.update(1.0 / 60.0);
    RenderWorld world;
    session.build_render_world(world);
    REQUIRE(world.meshes.size() == 3);
    REQUIRE(world.lights.size() == 1);
    REQUIRE(world.has_camera);
    REQUIRE(glm::vec3(world.camera.world[3]) == glm::vec3(0, 1, 4));
    int bottles = 0;
    for (const auto& m : world.meshes) bottles += m.model == assets.models[0].id ? 1 : 0;
    REQUIRE(bottles == 2);
}

TEST_CASE("Scene switching from Lua happens between frames; a broken scene keeps the current one", "[session]") {
    test::TempGameFolder game;
    write_game(game);
    GameSession session;
    GameSessionDesc desc;
    desc.game_folder = game.path();
    desc.start_scene = "scenes/a.json";
    desc.hot_reload = false;
    REQUIRE(session.init(desc));

    for (int frame = 0; frame < 2; ++frame) {
        REQUIRE_FALSE(session.apply_pending());
        session.update(1.0 / 60.0);
    }
    // Frame 2 requested the switch; it happens at the next apply_pending.
    REQUIRE(session.scene().name == "A");
    REQUIRE(session.apply_pending());
    REQUIRE(session.scene().name == "B");
    REQUIRE(session.scene_path() == "scenes/b.json");
    REQUIRE(session.assets().live_model_count() == 1);  // Other.glb released, Bottle.glb kept
    session.update(1.0 / 60.0);
    const auto only = session.scene().find("only");
    REQUIRE(session.scene().registry().get<Transform>(only).position().x == 5.0f);  // b.lua started

    session.request_scene("scenes/broken.json");
    REQUIRE_FALSE(session.apply_pending());
    REQUIRE(session.scene().name == "B");
    session.request_scene("scenes/missing.json");
    REQUIRE_FALSE(session.apply_pending());
    REQUIRE(session.scene().name == "B");
}

TEST_CASE("Scripts start when their scene becomes active, before the first update", "[session]") {
    // on_start (compiling the scripts, capturing the mouse) belongs to the scene switch,
    // not to the first timed frame.
    test::TempGameFolder game;
    write_game(game);
    GameSession session;
    GameSessionDesc desc;
    desc.game_folder = game.path();
    desc.start_scene = "scenes/b.json";
    desc.hot_reload = false;
    REQUIRE(session.init(desc));
    const auto only = session.scene().find("only");
    REQUIRE(session.scene().registry().get<Transform>(only).position().x == 5.0f);  // no update yet
}

TEST_CASE("With swap_after_upload the swap waits for the renderer's upload", "[session]") {
    test::TempGameFolder game;
    write_game(game);
    GameSession session;
    GameSessionDesc desc;
    desc.game_folder = game.path();
    desc.start_scene = "scenes/a.json";
    desc.hot_reload = false;
    desc.swap_after_upload = true;
    REQUIRE(session.init(desc));
    REQUIRE(session.scene().name == "A");
    session.render_assets_uploaded();

    for (int frame = 0; frame < 2; ++frame) {
        REQUIRE_FALSE(session.apply_pending());
        session.update(1.0 / 60.0);
    }
    // B has loaded: the renderer is asked to upload it while A keeps running.
    const std::uint64_t before = session.render_assets_serial();
    REQUIRE(session.apply_pending());
    const std::uint64_t upload_b = session.render_assets_serial();
    REQUIRE(upload_b != before);
    REQUIRE(session.scene().name == "A");
    REQUIRE(session.loading());
    REQUIRE(session.render_assets().models.size() == 1);  // B's assets, not A's two
    REQUIRE_FALSE(session.apply_pending());              // asked once per request
    REQUIRE(session.render_assets_serial() == upload_b);
    session.update(1.0 / 60.0);
    REQUIRE(session.scene().name == "A");

    // A newer request replaces B before its upload finished: B's upload is stale.
    session.request_scene("scenes/a.json");
    REQUIRE(session.apply_pending());
    REQUIRE(session.render_assets_serial() != upload_b);
    REQUIRE(session.render_assets().models.size() == 2);
    REQUIRE(session.scene().name == "A");
    session.render_assets_uploaded();  // the upload of the newest request finished: swap
    REQUIRE(session.scene().name == "A");
    REQUIRE_FALSE(session.loading());
    REQUIRE(session.scene_path() == "scenes/a.json");
    REQUIRE_FALSE(session.apply_pending());
}

TEST_CASE("A start scene that fails leaves an empty scene running", "[session]") {
    test::TempGameFolder game;
    write_game(game);
    GameSession session;
    GameSessionDesc desc;
    desc.game_folder = game.path();
    desc.start_scene = "scenes/broken.json";
    desc.hot_reload = false;
    REQUIRE(session.init(desc));
    REQUIRE(session.scene().entity_count() == 0);
    session.update(0.016);
}

TEST_CASE("The render world carries mesh_name and skips disabled lights", "[session]") {
    test::TempGameFolder game;
    game.write("assets/Bottle.glb", "x");
    game.write("scenes/a.json", R"({ "format_version": 1, "entities": [
        { "id": "m", "mesh_renderer": { "model": "assets/Bottle.glb", "mesh": "Cap" } },
        { "id": "whole", "mesh_renderer": { "model": "assets/Bottle.glb" } },
        { "id": "on", "light": { "type": "point" } },
        { "id": "off", "light": { "type": "point", "enabled": false } }
    ] })");
    GameSession session;
    GameSessionDesc desc;
    desc.game_folder = game.path();
    desc.start_scene = "scenes/a.json";
    desc.hot_reload = false;
    REQUIRE(session.init(desc));
    session.update(1.0 / 60.0);
    RenderWorld world;
    session.build_render_world(world);
    REQUIRE(world.meshes.size() == 2);
    int named = 0;
    for (const auto& m : world.meshes) named += m.mesh_name == "Cap" ? 1 : 0;
    REQUIRE(named == 1);
    REQUIRE(world.lights.size() == 1);
}

TEST_CASE("A paused session simulates nothing but shows edits", "[session][scene-editor]") {
    test::TempGameFolder game;
    game.write("scenes/main.json", R"({ "format_version": 1, "entities": [
        { "id": "floor", "transform": { "position": [0, -0.5, 0] }, "collider": { "shape": "box", "size": [20, 1, 20] } },
        { "id": "ball", "transform": { "position": [0, 5, 0] }, "rigid_body": { "mass": 1 },
          "collider": { "shape": "sphere", "radius": 0.2 } },
        { "id": "mover", "transform": { "position": [0, 0, 0] }, "script": { "path": "scripts/move.lua" } },
        { "id": "child", "parent": "mover", "transform": { "position": [0, 1, 0] } }
    ] })");
    game.write("scripts/move.lua", R"(
        function on_update(self, dt) self.entity:set_position(self.entity:position() + vec3(1, 0, 0)) end)");
    GameSession session;
    GameSessionDesc desc;
    desc.game_folder = game.path();
    desc.start_scene = "scenes/main.json";
    desc.hot_reload = false;
    REQUIRE(session.init(desc));
    Scene& scene = session.scene();
    auto& reg = scene.registry();
    const entt::entity ball = scene.find("ball");
    const entt::entity mover = scene.find("mover");
    auto step = [&](int frames) {
        for (int i = 0; i < frames; ++i) {
            session.fixed_update(1.0 / 60.0);
            session.update(1.0 / 60.0);
        }
    };

    step(2);  // running: the script moves, the ball falls
    const float mover_x = reg.get<Transform>(mover).position().x;
    REQUIRE(mover_x > 0.0f);
    REQUIRE(reg.get<Transform>(ball).position().y < 5.0f);

    session.set_paused(true);
    REQUIRE(session.paused());
    const glm::vec3 ball_at = reg.get<Transform>(ball).position();
    step(30);
    CHECK(reg.get<Transform>(mover).position().x == mover_x);
    CHECK(reg.get<Transform>(ball).position() == ball_at);

    // An edit shows: the world matrices follow, children included.
    reg.get<Transform>(mover).set_position({10, 0, 0});
    step(1);
    CHECK(glm::vec3(reg.get<Transform>(scene.find("child")).world()[3]) == glm::vec3(10, 1, 0));
    // A delete happens.
    scene.destroy(ball);
    step(1);
    CHECK_FALSE(scene.valid(ball));

    session.set_paused(false);
    step(1);
    CHECK(reg.get<Transform>(mover).position().x == 11.0f);
}
