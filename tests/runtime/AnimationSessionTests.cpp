#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>

#include "TempGameFolder.h"
#include "animation/TestRig.h"
#include "core/JobSystem.h"
#include "runtime/GameSession.h"
#include "scene/SceneSerializer.h"

using namespace engine;
using Catch::Approx;

namespace {

void write_game(const test::TempGameFolder& game) {
    test::write_test_rig(game);
    game.write("animations/rig.json", R"({
      "parameters": { "bend": "bool" },
      "start": "rest",
      "states": { "rest": { "clip": "Step" }, "bend": { "clip": "Bend", "loop": false } },
      "transitions": [
        { "from": "rest", "to": "bend", "when": [["bend"]], "duration": 0.1 },
        { "from": "bend", "to": "rest", "exit_time": 1, "duration": 0 }
      ] })");
    game.write("scenes/a.json", R"({ "format_version": 1, "entities": [
        { "id": "rig", "mesh_renderer": { "model": "assets/rig.gltf" },
          "animator": { "state_machine": "animations/rig.json" }, "script": { "path": "scripts/rig.lua" } },
        { "id": "hat", "parent": "rig", "parent_bone": "head", "transform": { "position": [0, 0.5, 0] } },
        { "id": "plain", "transform": { "position": [3, 0, 0] }, "mesh_renderer": { "model": "assets/rig.gltf" },
          "animator": { "clip": "Cubic", "loop": false, "speed": 2 } },
        { "id": "inline", "mesh_renderer": { "model": "assets/rig.gltf" },
          "animator": { "state_machine": { "states": { "only": { "clip": "Bend" } } } } },
        { "id": "static", "mesh_renderer": { "model": "assets/rig.gltf" } }
      ] })");
    game.write("scripts/rig.lua", R"(
      function on_start(self)
        local e = self.entity
        assert(e:has_animator() and e:has_component("animator"))
        local clips = e:anim_clips()
        assert(#clips == 3 and clips[1] == "Bend" and clips[3] == "Cubic", "clips")
        assert(e:anim_state() == "rest", tostring(e:anim_state()))
        assert(e:anim_clip() == "Step", tostring(e:anim_clip()))
        assert(e:anim_param("bend") == false)
        assert(math.abs(e:anim_duration("Bend") - 1) < 1e-6)
        assert(e:animation_speed() == 1)
        local ok, err = pcall(function() e:play_animation("Nope") end)
        assert(not ok and string.find(err, 'no clip "Nope"', 1, true), err)
        ok, err = pcall(function() e:set_anim_param("bend", 3) end)
        assert(not ok and string.find(err, "true or false", 1, true), err)
        ok, err = pcall(function() e:set_anim_param("nope", 1) end)
        assert(not ok and string.find(err, 'no parameter "nope"', 1, true), err)
        ok, err = pcall(function() scene.find("hat"):play_animation("Bend") end)
        assert(not ok and string.find(err, "no animator", 1, true), err)
        ok, err = pcall(function() e:play_animation("Bend", { fade = -1 }) end)
        assert(not ok, "negative fade")
        self.frames = 0
      end
      function on_update(self, dt)
        self.frames = self.frames + 1
        if self.frames == 2 then
          local s = scene.spawn{ id = "spawned", mesh_renderer = { model = "assets/rig.gltf" },
                                 animator = { clip = "Bend" } }
          assert(s and s:anim_clip() == "Bend")
          s:cross_fade("Step", 0.2, { speed = 0.5 })
          assert(s:anim_clip() == "Step")
        elseif self.frames == 3 then
          self.entity:set_anim_param("bend", true)
        elseif self.frames == 5 then
          assert(self.entity:anim_state() == "bend", tostring(self.entity:anim_state()))
          self.entity:set_anim_param("bend", false)
        end
      end
      function on_animation_event(self, event, clip)
        if event == "end" then
          assert(clip == "Bend", clip)
          self.entity:add_tag("bend_ended")
        elseif event == "loop" then
          assert(clip == "Step", clip)
          self.entity:add_tag("looped")
        end
      end)");
}

struct Fixture {
    test::TempGameFolder game;
    GameSession session;
    Fixture() {
        write_game(game);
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
    const Animator& animator(const char* id) { return session.scene().registry().get<Animator>(find(id)); }
    bool has_tag(const char* id, const char* tag) {
        const Tags* t = session.scene().registry().try_get<Tags>(find(id));
        return t != nullptr && std::find(t->values.begin(), t->values.end(), tag) != t->values.end();
    }
};

}  // namespace

TEST_CASE("Animator: scene, state machine file, Lua API and events", "[session][animation]") {
    Fixture f;
    REQUIRE(f.animator("rig").instance.bound());
    REQUIRE(f.animator("rig").instance.graph() != nullptr);
    REQUIRE(f.animator("inline").instance.current_state() == 0);
    REQUIRE(f.animator("plain").instance.speed() == 2.0f);

    f.frame();
    // The hat follows the head bone: rig origin * head (0, 2, 0) * local (0, 0.5, 0).
    const Transform& hat = f.session.scene().registry().get<Transform>(f.find("hat"));
    REQUIRE(glm::length(hat.world_position() - glm::vec3(0, 2.5f, 0)) < 1e-4f);

    for (int i = 0; i < 150; ++i) f.frame();
    REQUIRE(f.session.scripts().error_count() == 0);
    REQUIRE(f.has_tag("rig", "bend_ended"));
    REQUIRE(f.has_tag("rig", "looped"));
    REQUIRE(f.animator("rig").instance.current_state() == 0);  // back to "rest" through the exit time
    const entt::entity spawned = f.find("spawned");
    REQUIRE(spawned != entt::null);
    REQUIRE(f.session.scene().registry().get<Animator>(spawned).instance.bound());
    // "plain" played Cubic once at double speed and holds its last key.
    REQUIRE(f.animator("plain").instance.normalized_time() == 1.0f);
}

TEST_CASE("Animator: the skinning frame is parallel to the render world", "[session][animation]") {
    Fixture f;
    f.frame();
    f.frame();
    RenderWorld world;
    f.session.build_render_world(world);
    const anim::SkinningFrame& skin = f.session.skinning_frame();
    REQUIRE(skin.meshes.size() == world.meshes.size());
    REQUIRE(world.meshes.size() == 5);  // rig, plain, inline, static, spawned
    std::size_t skinned = 0;
    for (std::size_t i = 0; i < world.meshes.size(); ++i) {
        const entt::entity e = static_cast<entt::entity>(world.meshes[i].entity);
        const bool animated = f.session.scene().registry().all_of<Animator>(e);
        const anim::SkinRange& r = skin.meshes[i];
        if (!animated) {
            REQUIRE(r.count == 0);
            continue;
        }
        ++skinned;
        REQUIRE(r.count == 2);
        REQUIRE(r.offset + r.count <= skin.matrices.size());
        REQUIRE(r.has_bounds);
        REQUIRE(r.bounds_min.x <= r.bounds_max.x);
        // The palette in the frame is the animator's.
        const auto palette = f.session.scene().registry().get<Animator>(e).instance.palette();
        REQUIRE(skin.matrices[r.offset + 1] == palette[1]);
    }
    REQUIRE(skinned == 4);
    REQUIRE(skin.previous_matrices.size() == skin.matrices.size());
}

TEST_CASE("Animator: scene file round trip and errors", "[scene][animation]") {
    SceneLoadResult r = parse_scene(R"({ "format_version": 1, "entities": [
        { "id": "a", "mesh_renderer": { "model": "m.glb" },
          "animator": { "state_machine": { "parameters": { "go": "bool" }, "states": { "s": { "clip": "Walk" } } },
                        "parameters": { "go": true }, "speed": 1.5, "play_on_start": false } },
        { "id": "b", "parent": "a", "parent_bone": "head" },
        { "id": "c", "mesh_renderer": { "model": "m.glb" }, "animator": { "clip": "Run", "loop": false } },
        { "id": "d", "animator": {} },
        { "id": "e", "parent_bone": "head" }
      ] })",
                                    "s.json");
    REQUIRE(r.ok());
    REQUIRE(r.errors.size() == 2);  // d: no mesh_renderer; e: parent_bone without parent
    Scene& scene = *r.scene;
    const Animator& a = scene.registry().get<Animator>(scene.find("a"));
    REQUIRE(a.inline_graph != nullptr);
    REQUIRE(a.speed == 1.5f);
    REQUIRE(!a.play_on_start);
    REQUIRE(a.parameters.size() == 1);
    REQUIRE(a.parameters[0].boolean);
    REQUIRE(scene.registry().get<BoneAttachment>(scene.find("b")).bone == "head");
    REQUIRE(!scene.registry().all_of<Animator>(scene.find("d")));

    const std::string saved = serialize_scene(scene);
    SceneLoadResult again = parse_scene(saved, "saved.json");
    REQUIRE(again.clean());
    REQUIRE(serialize_scene(*again.scene) == saved);
    REQUIRE(saved.find("\"parent_bone\": \"head\"") != std::string::npos);
    REQUIRE(saved.find("\"go\": true") != std::string::npos);
    const Animator& c = again.scene->registry().get<Animator>(again.scene->find("c"));
    REQUIRE(c.clip == "Run");
    REQUIRE(!c.loop);
}

TEST_CASE("SceneAnimation evaluates many animators on the job system", "[animation]") {
    test::TempGameFolder game;
    test::write_test_rig(game);
    AssetManager assets;  // no job system: loads inline
    assets.set_game_folder(game.path());
    std::string error;
    const ModelHandle model = assets.acquire_model("assets/rig.gltf", error);
    REQUIRE(model.valid());
    REQUIRE(assets.model(model)->animation != nullptr);

    auto make_scene = [&](Scene& scene) {
        for (int i = 0; i < 40; ++i) {
            const entt::entity e = scene.create_entity();
            MeshRenderer m;
            m.model = "assets/rig.gltf";
            m.handle = model;
            scene.registry().emplace<MeshRenderer>(e, m);
            Animator a;
            a.clip = i % 2 == 0 ? "Bend" : "Cubic";
            a.speed = 0.5f + 0.01f * static_cast<float>(i);
            scene.registry().emplace<Animator>(e, std::move(a));
        }
    };
    Scene serial_scene, parallel_scene;
    make_scene(serial_scene);
    make_scene(parallel_scene);
    SceneAnimation serial, parallel;
    serial.start(serial_scene, assets);
    parallel.start(parallel_scene, assets);
    JobSystem jobs;
    REQUIRE(jobs.init({.worker_count = 4, .job_capacity = 64}));
    for (int frame = 0; frame < 30; ++frame) {
        serial.update(serial_scene, assets, 1.0f / 60.0f, nullptr);
        parallel.update(parallel_scene, assets, 1.0f / 60.0f, &jobs);
    }
    REQUIRE(parallel.evaluated_count() == 40);
    auto sv = serial_scene.registry().view<const Animator>();
    auto pv = parallel_scene.registry().view<const Animator>();
    std::vector<glm::mat4> a, b;
    for (auto e : sv) {
        for (const glm::mat4& m : sv.get<const Animator>(e).instance.palette()) a.push_back(m);
    }
    for (auto e : pv) {
        for (const glm::mat4& m : pv.get<const Animator>(e).instance.palette()) b.push_back(m);
    }
    REQUIRE(a.size() == 80);
    REQUIRE(a == b);
    jobs.shutdown();
}

TEST_CASE("Animator: a changed state machine file is bound again, keeping the state", "[session][animation]") {
    Fixture f;
    f.frame();
    REQUIRE(f.animator("rig").instance.current_state() == 0);  // "rest" playing Step
    REQUIRE(f.animator("rig").instance.current_clip() == 1);
    // The new version plays Cubic in "rest" and adds a parameter.
    f.game.write("animations/rig.json", R"({
      "parameters": { "extra": "float", "bend": "bool" },
      "start": "rest",
      "states": { "bend": { "clip": "Bend", "loop": false }, "rest": { "clip": "Cubic" } },
      "transitions": [ { "from": "rest", "to": "bend", "when": [["bend"]] } ] })");
    REQUIRE(f.session.assets().reload_animation_graphs() == 1);  // what the file watcher triggers
    f.frame();
    const anim::AnimationInstance& inst = f.animator("rig").instance;
    REQUIRE(inst.graph()->parameters.size() == 2);
    REQUIRE(inst.current_state() == inst.graph()->find_state("rest"));
    REQUIRE(inst.current_clip() == 2);  // Cubic
    REQUIRE(f.session.scripts().error_count() == 0);
}
