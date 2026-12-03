// Light probes (Phase 10a) in a running session: the scene's components reach the renderer's
// upload (the volume with its world centre, the reflection probes in file order), mesh
// instances say whether they are static geometry, and scripts' changes reach every frame.

#include <catch2/catch_test_macros.hpp>

#include <string>

#include "TempGameFolder.h"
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

const RenderMeshInstance* mesh_of(const RenderWorld& w, const GameSession& s, const char* id) {
    const auto e = static_cast<std::uint32_t>(entt::to_integral(s.scene().find(id)));
    for (const RenderMeshInstance& m : w.meshes) {
        if (m.entity == e) return &m;
    }
    return nullptr;
}

}  // namespace

TEST_CASE("light probes in a session: volume, reflection probes and static geometry", "[probes][session]") {
    test::TempGameFolder game;
    game.write("assets/Box.glb", "not parsed by the session");
    game.write("scenes/main.json", R"({ "format_version": 1, "entities": [
        { "id": "room", "transform": { "position": [0, 1, 0] } },
        { "id": "gi", "parent": "room", "transform": { "position": [1, 2, 3] },
          "light_probes": { "size": [10, 4, 8], "spacing": 1 } },
        { "id": "alcove", "transform": { "position": [2, 1, 0] }, "reflection_probe": { "size": [2, 2, 2], "priority": 1 } },
        { "id": "hall", "transform": { "position": [0, 2, 0] }, "reflection_probe": { "size": [10, 4, 8] } },
        { "id": "wall", "mesh_renderer": { "model": "assets/Box.glb" }, "collider": { "shape": "box" } },
        { "id": "crate", "mesh_renderer": { "model": "assets/Box.glb" },
          "rigid_body": { "type": "dynamic" }, "collider": { "shape": "box" } },
        { "id": "platform", "mesh_renderer": { "model": "assets/Box.glb" },
          "rigid_body": { "type": "kinematic" }, "collider": { "shape": "box" } },
        { "id": "on_crate", "parent": "crate", "mesh_renderer": { "model": "assets/Box.glb" } },
        { "id": "statue", "mesh_renderer": { "model": "assets/Box.glb" } }
    ] })");
    GameSessionDesc d;
    d.game_folder = game.path();
    d.start_scene = "scenes/main.json";
    d.hot_reload = false;
    GameSession session;
    REQUIRE(session.init(d));
    REQUIRE(session.has_started());

    const SceneRenderAssets assets = session.render_assets();
    REQUIRE(assets.probes.volume);
    CHECK(assets.probes.desc.size == glm::vec3(10.0f, 4.0f, 8.0f));
    CHECK(assets.probes.center == glm::vec3(1.0f, 3.0f, 3.0f));  // the parent's offset applied
    REQUIRE(assets.probes.reflection_probes.size() == 2);
    CHECK(assets.probes.reflection_probes[0].position == glm::vec3(2.0f, 1.0f, 0.0f));  // file order
    CHECK(assets.probes.reflection_probes[0].desc.priority == 1);
    CHECK(assets.probes.reflection_probes[1].desc.size == glm::vec3(10.0f, 4.0f, 8.0f));

    session.fixed_update(kStep);
    session.update(kStep, 1.0);
    RenderWorld world;
    session.build_render_world(world);
    REQUIRE(mesh_of(world, session, "wall") != nullptr);
    CHECK(mesh_of(world, session, "wall")->static_geometry);
    CHECK(mesh_of(world, session, "statue")->static_geometry);
    CHECK_FALSE(mesh_of(world, session, "crate")->static_geometry);
    CHECK_FALSE(mesh_of(world, session, "platform")->static_geometry);
    CHECK_FALSE(mesh_of(world, session, "on_crate")->static_geometry);  // moves with its parent's body
    CHECK(world.probe_control.enabled);
    CHECK(world.probe_control.intensity == 1.0f);

    lua(session, R"(
        light_probes.set_intensity(2)
        light_probes.update()
        reflection_probe.update(scene.find("hall"))
    )");
    session.update(kStep, 1.0);
    session.build_render_world(world);
    CHECK(world.probe_control.intensity == 2.0f);
    CHECK(world.probe_control.relight_serial == 1u);
    CHECK(world.probe_control.probe_capture_serial[1] == 1u);  // "hall" is the second probe
    CHECK(world.probe_control.probe_capture_serial[0] == 0u);
}

TEST_CASE("light probes in a session: a scene without probes hands nothing over", "[probes][session]") {
    test::TempGameFolder game;
    game.write("scenes/main.json", R"({ "format_version": 1, "entities": [ { "id": "camera", "camera": {} } ] })");
    GameSessionDesc d;
    d.game_folder = game.path();
    d.start_scene = "scenes/main.json";
    d.hot_reload = false;
    GameSession session;
    REQUIRE(session.init(d));
    const SceneRenderAssets assets = session.render_assets();
    CHECK_FALSE(assets.probes.volume);
    CHECK(assets.probes.reflection_probes.empty());
    std::string error;
    CHECK(session.scripts().run_string("assert(not light_probes.exists()); assert(reflection_probe.count() == 0)",
                                       "=test", &error));
}
