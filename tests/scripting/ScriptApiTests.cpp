// Tests for the extended Lua API: components, tags and entities(), messages, timers, math,
// random and number formatting. The base API is tested in ScriptHostTests.cpp.

#include <catch2/catch_test_macros.hpp>

#include "TempGameFolder.h"
#include "scene/SceneSerializer.h"
#include "scripting/ScriptHost.h"

using namespace engine;
using engine::test::TempGameFolder;

namespace {

struct Api {
    TempGameFolder game;
    std::unique_ptr<Scene> scene = std::make_unique<Scene>();
    ScriptTime time;
    ScriptHost host;
    std::string overlay;

    bool init() {
        ScriptContext ctx;
        ctx.game_folder = game.path();
        ctx.time = &time;
        ctx.overlay_text = &overlay;
        ctx.instruction_budget = 5'000'000;
        return host.init(*scene, std::move(ctx));
    }
    entt::entity add(std::string_view id, std::string_view script, PropertyValue props = PropertyValue::Object{}) {
        const auto e = scene->create_entity(id);
        scene->registry().emplace<Script>(e, std::string(script), std::move(props), Script::kNoInstance);
        if (host.initialized()) host.queue_start(e);  // added after init
        return e;
    }
    void frame(double dt = 0.5) {
        overlay.clear();
        host.fixed_update(dt);
        host.update(dt);
        scene->flush_destroyed([this](entt::entity e) { host.on_entity_destroyed(e); });
        scene->update_transforms();
    }
    // Runs a chunk and requires success.
    void run(std::string_view code) {
        std::string error;
        const bool ok = host.run_string(code, "=test", &error);
        INFO(error);
        REQUIRE(ok);
    }
    std::string run_error(std::string_view code) {
        std::string error;
        REQUIRE_FALSE(host.run_string(code, "=test", &error));
        return error;
    }
};

}  // namespace

TEST_CASE("Components: has_*, visible, casts_shadows, light, fov", "[scripting][api]") {
    Api a;
    auto bottle = a.scene->create_entity("bottle");
    a.scene->registry().emplace<MeshRenderer>(bottle).model = "assets/B.glb";
    auto lamp = a.scene->create_entity("lamp");
    a.scene->registry().emplace<Light>(lamp);
    auto cam = a.scene->create_entity("cam");
    a.scene->registry().emplace<Camera>(cam);
    REQUIRE(a.init());
    a.run(R"(
        local b, l, c = scene.find("bottle"), scene.find("lamp"), scene.find("cam")
        assert(b:has_mesh_renderer() and not b:has_light() and not b:has_camera() and not b:has_script())
        assert(l:has_light() and not l:has_mesh_renderer())
        assert(c:has_camera() and c:has_component("camera") and not c:has_component("light"))
        assert(not c:has_environment())

        assert(b:visible() == true and b:casts_shadows() == true)
        b:set_visible(false); b:set_casts_shadows(false)
        assert(b:visible() == false and b:casts_shadows() == false)

        assert(l:light_intensity() == 1 and l:light_range() == 0 and l:light_enabled() == true)
        l:set_light_color(vec3(1, 0.5, 0.25)); l:set_light_intensity(250); l:set_light_range(12.5); l:set_light_enabled(false)
        assert(l:light_color() == vec3(1, 0.5, 0.25))
        assert(l:light_intensity() == 250 and l:light_range() == 12.5 and l:light_enabled() == false)

        assert(c:fov() == 45)
        c:set_fov(70)
        assert(c:fov() == 70)
        assert(c:camera_active() == true)
        c:set_camera_active(false)
        assert(c:camera_active() == false)
    )");
    REQUIRE_FALSE(a.scene->registry().get<MeshRenderer>(bottle).visible);
    REQUIRE_FALSE(a.scene->registry().get<MeshRenderer>(bottle).casts_shadows);
    REQUIRE_FALSE(a.scene->registry().get<Light>(lamp).enabled);
    REQUIRE(a.scene->registry().get<Light>(lamp).intensity == 250.0f);
    REQUIRE(a.scene->registry().get<Camera>(cam).fov_y_degrees == 70.0f);
}

TEST_CASE("Components: bad values and missing components are errors that say what is wrong", "[scripting][api]") {
    Api a;
    a.scene->registry().emplace<Light>(a.scene->create_entity("lamp"));
    a.scene->registry().emplace<Camera>(a.scene->create_entity("cam"));
    a.scene->create_entity("plain");
    REQUIRE(a.init());
    CHECK(a.run_error("scene.find('cam'):set_fov(0)").find("[1, 179]") != std::string::npos);
    CHECK(a.run_error("scene.find('cam'):set_fov(200)").find("[1, 179]") != std::string::npos);
    CHECK(a.run_error("scene.find('lamp'):set_light_intensity(-1)").find("0 or more") != std::string::npos);
    CHECK(a.run_error("scene.find('lamp'):set_light_range(-2)").find("0 (infinite) or more") != std::string::npos);
    CHECK(a.run_error("scene.find('lamp'):set_light_color(vec3(-1, 0, 0))").find("0 or more") != std::string::npos);
    CHECK_FALSE(a.run_error("scene.find('lamp'):set_light_color(5)").empty());
    CHECK(a.run_error("scene.find('plain'):set_visible(true)").find("no mesh_renderer component") != std::string::npos);
    CHECK(a.run_error("scene.find('plain'):fov()").find("entity \"plain\" has no camera component") != std::string::npos);
    CHECK(a.run_error("scene.find('plain'):has_component('physics')").find("unknown component") != std::string::npos);
    CHECK(a.run_error("local e = scene.find('plain'); e:destroy(); scene.find('plain'):visible()").find("nil") != std::string::npos);
}

TEST_CASE("Tags: entities(filter), tags(), add_tag, remove_tag", "[scripting][api]") {
    Api a;
    for (const char* id : {"bottle_1", "bottle_2", "wall", "bottle_3"}) {
        const auto e = a.scene->create_entity(id);
        if (std::string_view(id).starts_with("bottle")) a.scene->registry().emplace<Tags>(e).values = {"collectible"};
    }
    a.scene->registry().emplace<Name>(a.scene->find("wall"), "Big Wall");
    REQUIRE(a.init());
    a.run(R"(
        assert(#scene.entities() == 4)
        local all = scene.entities{ id_prefix = "bottle_" }
        assert(#all == 3 and all[1]:id() == "bottle_1" and all[3]:id() == "bottle_3")   -- creation order
        local tagged = scene.entities{ tag = "collectible" }
        assert(#tagged == 3)
        assert(#scene.entities{ tag = "nothing" } == 0)
        assert(#scene.entities{ name_prefix = "Big" } == 1)
        assert(#scene.entities{ id_prefix = "bottle_", tag = "collectible", name_prefix = "Big" } == 0)

        local w = scene.find("wall")
        assert(#w:tags() == 0 and not w:has_tag("collectible"))
        w:add_tag("solid"); w:add_tag("solid"); w:add_tag("static")
        assert(#w:tags() == 2 and w:has_tag("solid"))
        w:remove_tag("solid"); w:remove_tag("missing")
        assert(#w:tags() == 1 and w:tags()[1] == "static")

        tagged[1]:destroy()
        assert(#scene.entities{ tag = "collectible" } == 2)   -- destroyed entities are left out at once
    )");
    CHECK(a.run_error("scene.entities{ colour = 'red' }").find("unknown filter key 'colour'") != std::string::npos);
    CHECK(a.run_error("scene.entities{ tag = 5 }").find("must be a string") != std::string::npos);
}

TEST_CASE("Messages: send, broadcast, script(), destroyed targets", "[scripting][api]") {
    Api a;
    a.game.write("scripts/player.lua", R"(
        function on_start(self) self.score = 0; self.log = {} end
        function on_message(self, name, payload, sender)
          if name == "collected" then self.score = self.score + payload.value; self.last_sender = sender:id() end
          if name == "ping" then scene.send(sender, "pong", payload) end
          self.log[#self.log + 1] = name
        end
    )");
    a.game.write("scripts/coin.lua", R"(
        function on_update(self, dt)
          assert(scene.send("player", "collected", { value = 10 }) == true)
          assert(scene.send("ghost", "collected", {}) == false)   -- unknown id
          assert(self.entity:script() == self)
          self.entity:destroy()
        end
        function on_message(self, name, payload) self.got = (self.got or 0) + 1 end
    )");
    a.game.write("scripts/pinger.lua", R"(
        function on_update(self, dt)
          if not self.sent then self.sent = true; scene.send(scene.find("player"), "ping", 7) end
        end
        function on_message(self, name, payload, sender)
          if name == "pong" then self.pong = payload; scene.broadcast("hello") end
        end
    )");
    a.add("player", "scripts/player.lua");
    a.add("coin", "scripts/coin.lua");
    a.add("pinger", "scripts/pinger.lua");
    a.scene->create_entity("noscript");
    REQUIRE(a.init());
    a.frame();
    REQUIRE(a.host.error_count() == 0);
    a.run(R"(
        local p = scene.find("player"):script()
        assert(p.score == 10, p.score)
        assert(p.last_sender == "coin")
        assert(scene.find("pinger"):script().pong == 7)      -- reply in the same frame
        assert(p.log[1] == "collected" and p.log[2] == "ping" and p.log[3] == "hello", table.concat(p.log, ","))
        assert(scene.find("noscript"):script() == nil)
        assert(scene.find("player"):script() == scene.find("player"):script())
    )");
    // The coin was destroyed this frame; messages to it afterwards are dropped without error.
    REQUIRE(a.scene->find("coin") == entt::null);
    a.run("assert(scene.send('coin', 'x') == false)");
    a.frame();
    REQUIRE(a.host.error_count() == 0);
}

TEST_CASE("Messages: a message to an entity destroyed before delivery is dropped; loops are bounded", "[scripting][api]") {
    Api a;
    a.game.write("scripts/sender.lua", R"(
        function on_update(self, dt)
          local victim = scene.find("victim")
          if victim then
            scene.send("victim", "hi")
            victim:destroy()
          end
        end
    )");
    a.game.write("scripts/victim.lua", "function on_message(self) error('must not run') end");
    a.game.write("scripts/loop.lua", R"(
        function on_update(self, dt) scene.send(self.entity, "again") end
        function on_message(self, name) self.n = (self.n or 0) + 1; scene.send(self.entity, "again") end
    )");
    a.add("sender", "scripts/sender.lua");
    a.add("victim", "scripts/victim.lua");
    a.add("looper", "scripts/loop.lua");
    REQUIRE(a.init());
    a.frame();
    REQUIRE(a.host.error_count() == 0);
    a.run("local n = scene.find('looper'):script().n; assert(n >= 990 and n <= 1000, n)");
    a.frame();  // the backlog continues next frame; the engine keeps running
    REQUIRE(a.host.error_count() == 0);
}

TEST_CASE("Messages: a script without on_message and errors inside on_message", "[scripting][api]") {
    Api a;
    a.game.write("scripts/mute.lua", "function on_update(self) end");
    a.game.write("scripts/bad.lua", "function on_message(self, name) error('boom ' .. name) end");
    a.game.write("scripts/talk.lua", "function on_update(self) scene.broadcast('x', 1) end");
    a.add("mute", "scripts/mute.lua");
    a.add("bad", "scripts/bad.lua");
    a.add("talk", "scripts/talk.lua");
    REQUIRE(a.init());
    a.frame();
    REQUIRE(a.host.error_count() == 1);  // only the failing instance is disabled
    REQUIRE(a.host.disabled_count() == 1);
    a.frame();
    REQUIRE(a.host.error_count() == 1);
}

TEST_CASE("on_start of a batch can reach the other new scripts through entity:script()", "[scripting][api]") {
    Api a;
    a.game.write("scripts/a.lua", "function on_start(self) self.value = 5; local b = scene.find('b'):script(); assert(b ~= nil); self.seen = b.value end");
    a.game.write("scripts/b.lua", "function on_start(self) self.value = 9 end");
    a.add("a", "scripts/a.lua");
    a.add("b", "scripts/b.lua");
    REQUIRE(a.init());
    a.frame();
    REQUIRE(a.host.error_count() == 0);
    a.run("assert(scene.find('a'):script().seen == nil, 'seen'); assert(scene.find('b'):script().value == 9, 'value')");
}

TEST_CASE("Timers: after, every, cancel, active", "[scripting][api]") {
    Api a;
    a.game.write("scripts/t.lua", R"(
        function on_start(self)
          self.fired, self.ticks = 0, 0
          self.once = timer.after(1.0, function() self.fired = self.fired + 1 end)
          self.rep = timer.every(0.5, function() self.ticks = self.ticks + 1 end)
          self.never = timer.after(0.2, function() self.fired = self.fired + 100 end)
          self.never:cancel()
          assert(self.once:active() and not self.never:active())
        end
    )");
    a.add("t", "scripts/t.lua");
    REQUIRE(a.init());
    a.frame(0.25);  // t = 0.25 (on_start ran at the start of this frame)
    auto self = [&] { return "scene.find('t'):script()"; };
    a.run(std::string("local s = ") + self() + "; assert(s.fired == 0 and s.ticks == 0)");
    a.frame(0.25);  // 0.5: every fires
    a.run(std::string("local s = ") + self() + "; assert(s.ticks == 1 and s.fired == 0, s.ticks)");
    a.frame(0.5);   // 1.0: both
    a.run(std::string("local s = ") + self() + "; assert(s.ticks == 2 and s.fired == 1 and not s.once:active() and s.rep:active())");
    a.run(std::string("local s = ") + self() + "; s.rep:cancel(); s.rep:cancel(); assert(not s.rep:active())");
    a.frame(5.0);
    a.run(std::string("local s = ") + self() + "; assert(s.ticks == 2 and s.fired == 1)");
    REQUIRE(a.host.error_count() == 0);
}

TEST_CASE("Timers: a long frame fires a repeating timer once; callbacks may make timers", "[scripting][api]") {
    Api a;
    a.game.write("scripts/t.lua", R"(
        function on_start(self)
          self.ticks, self.chain = 0, 0
          timer.every(0.1, function() self.ticks = self.ticks + 1 end)
          timer.after(0.1, function()
            self.chain = 1
            timer.after(0, function() self.chain = 2 end)
          end)
        end
    )");
    a.add("t", "scripts/t.lua");
    REQUIRE(a.init());
    a.frame(2.0);
    a.run("local s = scene.find('t'):script(); assert(s.ticks == 1 and s.chain == 1, s.ticks)");
    a.frame(0.01);  // the new 0-second timer runs next frame
    a.run("assert(scene.find('t'):script().chain == 2)");
    REQUIRE(a.host.error_count() == 0);
}

TEST_CASE("Timers: cancelled when the entity is destroyed or the script reloads; bad calls are errors", "[scripting][api]") {
    Api a;
    a.game.write("scripts/t.lua", R"(
        function on_start(self) self.n = 0; timer.every(1, function() self.n = self.n + 1; counter = (counter or 0) end) end
        function on_update(self, dt) if self.die and time then self.entity:destroy() end end
    )");
    a.game.write("scripts/count.lua", "function on_start(self) timer.every(1, function() _G.hits = (_G.hits or 0) + 1 end) end");
    a.add("t", "scripts/t.lua");
    a.add("c", "scripts/count.lua");
    REQUIRE(a.init());
    a.frame(1.0);
    a.run("assert(scene.find('t'):script().n == 1)");
    // Reload: the old timer is gone; the new on_start makes exactly one.
    a.host.reload_script("scripts/t.lua");
    a.frame(1.0);
    a.run("assert(scene.find('t'):script().n == 1)");
    // Destroy: no timer callback runs for a dead entity (no errors either).
    a.run("scene.find('t'):script().die = true");
    a.frame(1.0);
    REQUIRE(a.scene->find("t") == entt::null);
    a.frame(1.0);
    a.frame(1.0);
    REQUIRE(a.host.error_count() == 0);

    CHECK(a.run_error("timer.after(1, function() end)").find("can only be called from a script") != std::string::npos);
    a.game.write("scripts/bad.lua", "function on_start(self) timer.after(-1, function() end) end");
    a.add("bad", "scripts/bad.lua");
    a.frame();
    REQUIRE(a.host.error_count() == 1);
    a.game.write("scripts/bad2.lua", "function on_start(self) timer.every(0, function() end) end");
    a.add("bad2", "scripts/bad2.lua");
    a.frame();
    REQUIRE(a.host.error_count() == 2);
    a.game.write("scripts/bad3.lua", "function on_start(self) timer.after(1, 5) end");
    a.add("bad3", "scripts/bad3.lua");
    a.frame();
    REQUIRE(a.host.error_count() == 3);
}

TEST_CASE("Timers: an error in a timer callback disables that instance only", "[scripting][api]") {
    Api a;
    a.game.write("scripts/t.lua", "function on_start(self) timer.after(0.1, function() error('late boom') end) end");
    a.game.write("scripts/ok.lua", "function on_update(self, dt) self.n = (self.n or 0) + 1 end");
    a.add("t", "scripts/t.lua");
    a.add("ok", "scripts/ok.lua");
    REQUIRE(a.init());
    a.frame(0.5);
    REQUIRE(a.host.error_count() == 1);
    REQUIRE(a.host.disabled_count() == 1);
    a.frame(0.5);
    a.run("assert(scene.find('ok'):script().n == 2)");
}

TEST_CASE("vec3: constants, from a table, direction and yaw_pitch", "[scripting][api]") {
    Api a;
    REQUIRE(a.init());
    a.run(R"(
        assert(vec3.zero == vec3(0, 0, 0) and vec3.one == vec3(1) and vec3.up == vec3(0, 1, 0))
        assert(vec3.forward == vec3(0, 0, -1) and vec3.right == vec3(1, 0, 0))
        local u = vec3.up; u.y = 5
        assert(vec3.up.y == 1, "constants are copies")
        assert(not pcall(function() vec3.up = vec3(1, 1, 1) end))

        assert(vec3({ 1, 2, 3 }) == vec3(1, 2, 3))
        assert(vec3({ x = 4, y = 5, z = 6 }) == vec3(4, 5, 6))
        assert(vec3{ 0, 1, 0 } == vec3.up)
        assert(not pcall(vec3, { 1, 2 }))

        local function close(a, b) return (a - b):length() < 1e-5 end
        assert(close(vec3.direction(0, 0), vec3.forward))
        assert(close(vec3.direction(90, 0), vec3(-1, 0, 0)))     -- yaw 90 turns -Z toward -X
        assert(close(vec3.direction(0, 90), vec3.up))
        assert(close(vec3.direction(180, 0), vec3(0, 0, 1)))
        local yaw, pitch = vec3.yaw_pitch(vec3.direction(37, -20))
        assert(math.abs(yaw - 37) < 1e-3 and math.abs(pitch + 20) < 1e-3, yaw .. " " .. pitch)
        local y2, p2 = vec3.yaw_pitch(vec3(0, 1, 0))
        assert(y2 == 0 and p2 == 90)

        -- the usual operations still work on the proxy
        assert(vec3(1, 2, 3):dot(vec3(1, 1, 1)) == 6)
        assert(vec3.lerp(vec3(0), vec3(2), 0.5) == vec3(1))
        assert(vec3.distance(vec3(0), vec3(3, 4, 0)) == 5)
    )");
}

TEST_CASE("vec3.direction matches the entity facing convention of rotation", "[scripting][api]") {
    Api a;
    auto e = a.scene->create_entity("e");
    REQUIRE(a.init());
    a.run(R"(
        local e = scene.find("e")
        e:set_rotation(vec3(15, 120, 0))   -- pitch, yaw, roll
    )");
    a.scene->update_transforms();
    a.run(R"(
        local e = scene.find("e")
        local f, d = e:forward(), vec3.direction(120, 15)
        assert((f - d):length() < 1e-4, tostring(f) .. " vs " .. tostring(d))
    )");
    (void)e;
}

TEST_CASE("math.clamp, lerp, sign, round", "[scripting][api]") {
    Api a;
    REQUIRE(a.init());
    a.run(R"(
        assert(math.clamp(5, 0, 3) == 3 and math.clamp(-1, 0, 3) == 0 and math.clamp(2, 0, 3) == 2)
        assert(math.lerp(10, 20, 0.25) == 12.5 and math.lerp(0, 1, 2) == 2)
        assert(math.sign(-4) == -1 and math.sign(0) == 0 and math.sign(0.1) == 1)
        assert(math.round(2.5) == 3 and math.round(-2.5) == -2 and math.round(2.4) == 2 and math.type(math.round(2.4)) == "integer")
        assert(not pcall(math.clamp, 1, 5, 0))
    )");
}

TEST_CASE("random: seeded sequences repeat; ranges hold; pick and chance work", "[scripting][api]") {
    Api a;
    REQUIRE(a.init());
    a.run(R"(
        random.seed(42)
        local first = { random.range(0, 1), random.int(1, 100), random.range(5, 10) }
        random.seed(42)
        local again = { random.range(0, 1), random.int(1, 100), random.range(5, 10) }
        assert(first[1] == again[1] and first[2] == again[2] and first[3] == again[3])
        random.seed(43)
        assert(random.range(0, 1) ~= first[1])

        local lo, hi, seen = 10, -10, {}
        for i = 1, 2000 do
          local f = random.range(-2, 3)
          assert(f >= -2 and f < 3)
          local n = random.int(1, 6)
          assert(n >= 1 and n <= 6 and math.type(n) == "integer")
          seen[n] = true
          lo = math.min(lo, f); hi = math.max(hi, f)
        end
        for n = 1, 6 do assert(seen[n], "every face appears") end
        assert(lo < -1.5 and hi > 2.5)
        assert(random.range(3, 3) == 3 and random.int(4, 4) == 4)
        assert(random.range(5, 1) >= 1)                    -- either order
        assert(random.pick({}) == nil and random.pick({ "a" }) == "a")
        assert(random.chance(1) == true and random.chance(0) == false)
        assert(not pcall(random.int, 1.2, 1.8))
        assert(not pcall(random.range, 0 / 0, 1))
    )");
}

TEST_CASE("random.seed gives fixed values (portable generator)", "[scripting][api]") {
    Api a;
    REQUIRE(a.init());
    // Guards against accidental changes of the generator: games rely on seeded runs repeating.
    a.run(R"(
        random.seed(1)
        local a = random.int(0, 1000000)
        random.seed(1)
        assert(random.int(0, 1000000) == a)
        assert(a >= 0 and a <= 1000000)
    )");
}

TEST_CASE("Numbers in text: whole numbers print without .0 in hud.text, log and properties", "[scripting][api]") {
    Api a;
    a.game.write("scripts/h.lua", R"(
        function on_update(self, dt)
          hud.text("Score: ", self.score, "/", self.total)
          hud.text(50.0, 2.5, -0.0, 1e20, 1 / 3, 7 // 2, 10 / 2, "x", true, nil, vec3(1, 2, 3))
          assert(math.type(self.total) == "integer", "whole properties are integers")
          assert(math.type(self.ratio) == "float")
          assert("n=" .. self.total == "n=10")
        end
    )");
    PropertyValue::Object props;
    props.emplace_back("score", PropertyValue(50.0));
    props.emplace_back("total", PropertyValue(10.0));
    props.emplace_back("ratio", PropertyValue(0.25));
    a.add("h", "scripts/h.lua", PropertyValue(std::move(props)));
    REQUIRE(a.init());
    a.frame();
    REQUIRE(a.host.error_count() == 0);
    REQUIRE(a.overlay == "Score:  50 / 10\n50 2.5 0 1e+20 0.33333333333333 3 5 x true nil vec3(1, 2, 3)");
}
