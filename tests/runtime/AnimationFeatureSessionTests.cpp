// Root motion, IK and morph targets in a running session (scene file, Lua API, physics).

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "TempGameFolder.h"
#include "animation/TestRig.h"
#include "runtime/GameSession.h"
#include "scene/SceneSerializer.h"

using namespace engine;
using Catch::Approx;

namespace {

struct Session {
    test::TempGameFolder game;
    GameSession session;
    void start() {
        GameSessionDesc desc;
        desc.game_folder = game.path();
        desc.start_scene = "scenes/a.json";
        desc.hot_reload = false;
        REQUIRE(session.init(desc));
        REQUIRE(session.has_started());
    }
    void frame() {
        session.apply_pending();
        session.fixed_update(1.0 / 60.0);
        session.update(1.0 / 60.0);
    }
    entt::entity find(const char* id) { return session.scene().find(id); }
    Transform& transform(const char* id) { return session.scene().registry().get<Transform>(find(id)); }
    Animator& animator(const char* id) { return session.scene().registry().get<Animator>(find(id)); }
};

}  // namespace

TEST_CASE("Root motion moves the entity (transform) by what the root bone moves", "[session][animation][root_motion]") {
    Session s;
    test::write_test_rig(s.game);
    // "Cubic" lifts the hip from y = 1 to 3 over 1 s: with vertical root motion the entity rises
    // by 2 * its scale and the hip stays at its start height in the pose.
    s.game.write("scenes/a.json", R"({ "format_version": 1, "entities": [
        { "id": "lift", "transform": { "position": [1, 0, 0], "scale": 0.5 },
          "mesh_renderer": { "model": "assets/rig.gltf" },
          "animator": { "clip": "Cubic", "loop": false, "root_motion": { "bone": "hip", "vertical": true } } },
        { "id": "still", "transform": { "position": [3, 0, 0] }, "mesh_renderer": { "model": "assets/rig.gltf" },
          "animator": { "clip": "Cubic", "loop": false }, "script": { "path": "scripts/t.lua" } }
      ] })");
    s.game.write("scripts/t.lua", R"(
      function on_start(self)
        local l = scene.find("lift")
        assert(l:root_motion() == true and l:root_motion_bone() == "hip")
        assert(self.entity:root_motion() == false)
        local ok, err = pcall(function() self.entity:set_root_motion(true, "tail") end)
        assert(not ok and string.find(err, 'no bone "tail"', 1, true), err)
      end
      function on_update(self, dt)
        self.frames = (self.frames or 0) + 1
        if self.frames == 70 then
          local d = scene.find("lift"):root_motion_delta()
          assert(d:length() < 1e-6, tostring(d))   -- the clip ended: no more motion
        end
      end)");
    s.start();
    for (int i = 0; i < 80; ++i) s.frame();
    REQUIRE(s.session.scripts().error_count() == 0);
    CHECK(s.transform("lift").position().y == Approx(1.0f).margin(1e-3));  // 2 model units * 0.5
    CHECK(s.transform("lift").position().x == Approx(1.0f).margin(1e-5));
    const anim::AnimationInstance& inst = s.animator("lift").instance;
    CHECK(glm::vec3(inst.model_matrices()[1][3]).y == Approx(1.0f).margin(1e-4));  // hip at its start
    CHECK(s.transform("still").position().y == 0.0f);
}

TEST_CASE("Root motion drives a character controller with collisions", "[session][animation][root_motion]") {
    Session s;
    test::write_test_rig(s.game);
    // "Cubic" lifts the hip 2 units along model +Y in 1 s. The model is turned 90 degrees about Z
    // under the character, so model +Y is world -X: with vertical root motion the character walks
    // 2 m toward -X, through its controller, into a wall at x = -1.
    s.game.write("scenes/a.json", R"({ "format_version": 1, "entities": [
        { "id": "floor", "transform": { "position": [0, -0.5, 0] }, "collider": { "shape": "box", "size": [40, 1, 40] } },
        { "id": "wall", "transform": { "position": [-1.0, 1, 0] }, "collider": { "shape": "box", "size": [0.2, 2, 4] } },
        { "id": "player", "transform": { "position": [0, 0.05, 0] }, "character": { "radius": 0.3, "height": 1.6 } },
        { "id": "model", "parent": "player", "transform": { "rotation": [0, 0, 90] },
          "mesh_renderer": { "model": "assets/rig.gltf" },
          "animator": { "clip": "Cubic", "loop": false, "root_motion": { "bone": "hip", "vertical": true } } }
      ] })");
    s.start();
    const float x0 = s.transform("player").position().x;
    for (int i = 0; i < 30; ++i) s.frame();
    const float x1 = s.transform("player").position().x;
    CHECK(x1 < x0 - 0.2f);  // moved by the animation, through the character controller
    CHECK(s.animator("model").root_motion_moved.x < 0.0f);
    for (int i = 0; i < 60; ++i) s.frame();
    const float x2 = s.transform("player").position().x;
    CHECK(x2 > -0.75f);  // stopped by the wall (-1 + 0.1 + radius 0.3), not at -2
    CHECK(x2 < -0.5f);
    CHECK(s.transform("player").position().y == Approx(0.0f).margin(0.1));  // on the floor
}

TEST_CASE("Animator root_motion and ik: scene file round trip and errors", "[scene][animation][ik]") {
    SceneLoadResult r = parse_scene(R"({ "format_version": 1, "entities": [
        { "id": "a", "mesh_renderer": { "model": "m.glb" },
          "animator": { "root_motion": { "bone": "hips", "vertical": true },
                        "ik": { "chains": { "left_foot": { "bones": ["t", "s", "f"], "ground": true } },
                                "pelvis": "hips", "max_step": 0.4, "foot_alignment": 20,
                                "look_at": { "bone": "head", "max_angle": 60 } } } },
        { "id": "b", "mesh_renderer": { "model": "m.glb" }, "animator": { "root_motion": "root" } },
        { "id": "c", "mesh_renderer": { "model": "m.glb" },
          "animator": { "root_motion": 5, "ik": { "chains": { "x": { "bones": ["a", "b"] } } } } }
      ] })",
                                    "s.json");
    REQUIRE(r.ok());
    REQUIRE(r.errors.size() == 2);  // c: root_motion 5, the chain's bones
    Scene& scene = *r.scene;
    const Animator& a = scene.registry().get<Animator>(scene.find("a"));
    CHECK(a.root_motion.enabled);
    CHECK(a.root_motion.bone == "hips");
    CHECK(a.root_motion.options.vertical);
    REQUIRE(a.ik.chains.size() == 1);
    CHECK(a.ik.chains[0].ground);
    CHECK(a.ik.max_step == 0.4f);
    CHECK(a.ik.look_bone == "head");
    CHECK(a.ik.foot_alignment == Approx(20.0f / 57.29578f));
    const Animator& b = scene.registry().get<Animator>(scene.find("b"));
    CHECK(b.root_motion.enabled);
    CHECK(b.root_motion.bone == "root");
    CHECK(!scene.registry().get<Animator>(scene.find("c")).root_motion.enabled);

    const std::string saved = serialize_scene(scene);
    SceneLoadResult again = parse_scene(saved, "saved.json");
    REQUIRE(again.ok());
    REQUIRE(serialize_scene(*again.scene) == saved);
    CHECK(saved.find("\"foot_alignment\": 20") != std::string::npos);
    CHECK(again.scene->registry().get<Animator>(again.scene->find("a")).ik.pelvis == "hips");
}

TEST_CASE("Lua: IK targets, foot IK switch and morph weights", "[session][animation][ik][morph]") {
    Session s;
    test::write_test_rig(s.game);
    s.game.write("scenes/a.json", R"({ "format_version": 1, "entities": [
        { "id": "rig", "mesh_renderer": { "model": "assets/rig.gltf" },
          "animator": { "clip": "Step", "ik": { "chains": { "arm": { "bones": ["armature", "hip", "head"] } },
                                                "look_at": { "bone": "head", "axis": [0, 1, 0] } } },
          "script": { "path": "scripts/t.lua" } }
      ] })");
    s.game.write("scripts/t.lua", R"(
      function on_start(self)
        local e = self.entity
        e:set_ik_target("arm", vec3(1, 1, 0))
        local ok, err = pcall(function() e:set_ik_target("leg", vec3(0, 0, 0)) end)
        assert(not ok and string.find(err, 'no IK chain "leg"', 1, true), err)
        ok, err = pcall(function() e:set_morph_weight(1, 0.5) end)
        assert(not ok and string.find(err, "no morph targets", 1, true), err)
        assert(e:foot_ik() == true)
        e:set_foot_ik(false)
        assert(e:foot_ik() == false)
        e:set_look_at(vec3(0, 5, 5), 1)
      end)");
    s.start();
    for (int i = 0; i < 3; ++i) s.frame();
    REQUIRE(s.session.scripts().error_count() == 0);
}
