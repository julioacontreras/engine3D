#include <catch2/catch_test_macros.hpp>

#include "TempGameFolder.h"
#include "scene/SceneSerializer.h"
#include "scripting/ScriptHost.h"

using namespace engine;
using engine::test::TempGameFolder;

namespace {

struct Fixture {
    TempGameFolder game;
    std::unique_ptr<Scene> scene = std::make_unique<Scene>();
    ScriptTime time;
    ScriptHost host;
    std::string requested_scene;

    bool init() {
        ScriptContext ctx;
        ctx.game_folder = game.path();
        ctx.time = &time;
        ctx.request_scene_load = [this](const std::string& p, PropertyValue) { requested_scene = p; };
        ctx.instruction_budget = 5'000'000;
        return host.init(*scene, std::move(ctx));
    }
    entt::entity add(std::string_view id, std::string_view script, PropertyValue props = PropertyValue::Object{}) {
        const auto e = scene->create_entity(id);
        scene->registry().emplace<Script>(e, std::string(script), std::move(props), Script::kNoInstance);
        return e;
    }
    void frame(double dt = 0.5) {
        host.fixed_update(dt);
        host.update(dt);
        scene->flush_destroyed([this](entt::entity e) { host.on_entity_destroyed(e); });
        scene->update_transforms();
    }
    glm::vec3 pos(std::string_view id) { return scene->registry().get<Transform>(scene->find(id)).position(); }
};

}  // namespace

TEST_CASE("Sandbox: forbidden functions and libraries are nil", "[scripting]") {
    Fixture f;
    REQUIRE(f.init());
    std::string error;
    const char* checks = R"(
        assert(io == nil, "io")
        assert(os.execute == nil and os.remove == nil and os.rename == nil and os.exit == nil and os.getenv == nil, "os")
        assert(os.clock ~= nil and os.time ~= nil, "os.clock/time kept")
        assert(loadfile == nil and dofile == nil and load == nil, "loaders")
        assert(string.dump == nil, "string.dump")
        assert(debug == nil and package == nil, "debug/package")
        assert(collectgarbage == nil, "collectgarbage")
        assert(math.sin ~= nil and string.format ~= nil and table.insert ~= nil, "safe libraries")
    )";
    REQUIRE(f.host.run_string(checks, "=sandbox", &error));
    INFO(error);
    REQUIRE(error.empty());
}

TEST_CASE("Sandbox: require loads modules from scripts/ only", "[scripting]") {
    Fixture f;
    f.game.write("scripts/util/mathx.lua", "return { double = function(x) return 2 * x end }");
    f.game.write("secret.lua", "return 1");
    REQUIRE(f.init());
    std::string error;
    REQUIRE(f.host.run_string("assert(require('util.mathx').double(4) == 8)", "=t", &error));
    REQUIRE_FALSE(f.host.run_string("require('../secret')", "=t", &error));
    REQUIRE(error.find("module names use") != std::string::npos);
    REQUIRE_FALSE(f.host.run_string("require('missing')", "=t", &error));
    REQUIRE(error.find("file not found") != std::string::npos);
}

TEST_CASE("Lifecycle: on_start, on_fixed_update, on_update, on_destroy; self has the properties", "[scripting]") {
    Fixture f;
    f.game.write("scripts/mover.lua", R"(
        function on_start(self)
          assert(self.id == "mover")
          assert(self.entity:id() == "mover")
          self.fixed = 0
          self.entity:set_position(vec3(0, 0, 0))
        end
        function on_fixed_update(self, dt) self.fixed = self.fixed + 1 end
        function on_update(self, dt)
          self.entity:translate(vec3(self.speed * dt, 0, 0))
          if self.fixed >= 2 then self.entity:set_scale(2) end
        end
        function on_destroy(self)
          scene.find("witness"):set_position(vec3(9, 9, 9))
        end
    )");
    f.add("mover", "scripts/mover.lua", PropertyValue::Object{{"speed", PropertyValue(2.0)}});
    f.scene->create_entity("witness");
    REQUIRE(f.init());
    f.frame(0.5);
    REQUIRE(f.pos("mover").x == 1.0f);
    f.frame(0.5);
    REQUIRE(f.pos("mover").x == 2.0f);
    REQUIRE(f.scene->registry().get<Transform>(f.scene->find("mover")).scale().x == 2.0f);
    REQUIRE(f.host.instance_count() == 1);
    f.scene->destroy(f.scene->find("mover"));
    f.frame();
    REQUIRE(f.pos("witness").x == 9.0f);
    REQUIRE(f.host.instance_count() == 0);
    REQUIRE(f.host.error_count() == 0);
}

TEST_CASE("A failing script is disabled; other scripts and the engine keep running", "[scripting]") {
    Fixture f;
    f.game.write("scripts/bad.lua", "function on_update(self, dt) local x = nil; x.y = 1 end");
    f.game.write("scripts/bad_api.lua", "function on_update(self, dt) self.entity:set_position('up') end");
    f.game.write("scripts/syntax.lua", "function on_update(self, dt) this is not lua end");
    f.game.write("scripts/loop.lua", "function on_update(self, dt) while true do end end");
    f.game.write("scripts/good.lua", "function on_update(self, dt) self.entity:translate(vec3(1, 0, 0)) end");
    f.add("bad", "scripts/bad.lua");
    f.add("bad_api", "scripts/bad_api.lua");
    f.add("syntax", "scripts/syntax.lua");
    f.add("loop", "scripts/loop.lua");
    f.add("missing", "scripts/missing.lua");
    f.add("good", "scripts/good.lua");
    REQUIRE(f.init());
    f.frame();
    f.frame();
    REQUIRE(f.pos("good").x == 2.0f);
    REQUIRE(f.host.disabled_count() == 5);
    REQUIRE(f.host.error_count() == 5);  // each failing instance reports once, then stays quiet
}

TEST_CASE("Hot reload rebuilds the instances of a script and keeps entity state", "[scripting]") {
    Fixture f;
    f.game.write("scripts/r.lua", "function on_update(self, dt) self.entity:translate(vec3(1, 0, 0)) end");
    f.add("a", "scripts/r.lua");
    f.add("b", "scripts/r.lua");
    REQUIRE(f.init());
    f.frame();
    REQUIRE(f.pos("a").x == 1.0f);
    f.game.write("scripts/r.lua", R"(
        function on_start(self) self.step = 10 end
        function on_update(self, dt) self.entity:translate(vec3(self.step, 0, 0)) end)");
    REQUIRE(f.host.reload_script("scripts/r.lua") == 2);
    f.frame();
    REQUIRE(f.pos("a").x == 11.0f);  // kept its position, runs the new code
    REQUIRE(f.pos("b").x == 11.0f);

    // A broken version disables the instances; fixing the file brings them back.
    f.game.write("scripts/r.lua", "function on_update(self, dt) error('boom') end");
    f.host.reload_script("scripts/r.lua");
    f.frame();
    REQUIRE(f.host.disabled_count() == 2);
    f.game.write("scripts/r.lua", "function on_update(self, dt) self.entity:translate(vec3(1, 0, 0)) end");
    f.host.reload_script("scripts/r.lua");
    f.frame();
    REQUIRE(f.host.disabled_count() == 0);
    REQUIRE(f.pos("a").x == 12.0f);
}

TEST_CASE("Scene API: find, spawn, destroy, load", "[scripting]") {
    Fixture f;
    f.game.write("scripts/spawner.lua", R"(
        function on_start(self)
          local e, err = scene.spawn{ id = "child", parent = self.entity,
                                      transform = { position = vec3(1, 2, 3) },
                                      script = { path = "scripts/tag.lua", properties = { n = 7 } } }
          assert(e, err)
          assert(scene.find("child") == e)
          assert(e:parent() == self.entity)
          local bad, msg = scene.spawn{ id = "child" }
          assert(bad == nil and msg:find("already used"), msg)
          local anon = scene.spawn{}
          assert(anon:id() ~= "")
          anon:destroy()
          scene.load("scenes/next.json")
        end
    )");
    f.game.write("scripts/tag.lua", "function on_start(self) self.entity:set_scale(self.n) end");
    f.add("spawner", "scripts/spawner.lua");
    REQUIRE(f.init());
    f.frame();
    REQUIRE(f.host.error_count() == 0);
    REQUIRE(f.scene->find("child") != entt::null);
    REQUIRE(f.pos("child") == glm::vec3(1, 2, 3));
    REQUIRE(f.scene->registry().get<Transform>(f.scene->find("child")).scale().x == 7.0f);  // spawned script ran
    REQUIRE(f.scene->entity_count() == 2);  // the anonymous one was destroyed
    REQUIRE(f.requested_scene == "scenes/next.json");
}

TEST_CASE("Calling into a destroyed entity is a script error, not a crash", "[scripting]") {
    Fixture f;
    f.game.write("scripts/a.lua", R"(
        function on_start(self) self.other = scene.find("victim"); self.other:destroy() end
        function on_update(self, dt)
          assert(not self.other:valid())
          self.other:position()
        end)");
    f.scene->create_entity("victim");
    f.add("a", "scripts/a.lua");
    REQUIRE(f.init());
    f.frame();
    f.frame();
    REQUIRE(f.host.error_count() == 1);
    REQUIRE(f.host.disabled_count() == 1);
}
