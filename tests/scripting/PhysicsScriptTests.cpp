#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "TempGameFolder.h"
#include "physics/ScenePhysics.h"
#include "runtime/GameSession.h"

using namespace engine;
using Catch::Approx;

namespace {

constexpr double kStep = 1.0 / 60.0;

void write_game(const test::TempGameFolder& game) {
    game.write("scenes/main.json", R"({ "format_version": 1, "entities": [
        { "id": "floor", "transform": { "position": [0, -0.5, 0] }, "collider": { "shape": "box", "size": [100, 1, 100] } },
        { "id": "wall", "transform": { "position": [8, 1, 0] }, "collider": { "shape": "box", "size": [1, 2, 10] } },
        { "id": "zone", "transform": { "position": [4, 1, 0] },
          "collider": { "shape": "box", "size": [1, 2, 1], "is_trigger": true }, "script": { "path": "scripts/zone.lua" } },
        { "id": "player", "transform": { "position": [0, 0.1, 0] }, "character": {},
          "script": { "path": "scripts/player.lua" } },
        { "id": "ball", "transform": { "position": [0, 5, -5] }, "rigid_body": { "mass": 2 },
          "collider": { "shape": "sphere", "radius": 0.5 }, "script": { "path": "scripts/ball.lua" } }
    ] })");
    game.write("scripts/zone.lua", R"(
        function on_start(self) self.enters, self.exits, self.who = 0, 0, "" end
        function on_trigger_enter(self, other) self.enters = self.enters + 1; self.who = other:id() end
        function on_trigger_exit(self, other) self.exits = self.exits + 1 end)");
    game.write("scripts/player.lua", R"(
        function on_start(self)
          self.entity:set_walk_velocity(vec3(3, 0, 0))
          self.hits, self.triggers = {}, 0
        end
        function on_collision(self, other, info)
          self.hits[#self.hits + 1] = other:id()
          if other:id() == "wall" then self.wall_normal = info.normal end
        end
        function on_trigger_enter(self, other) self.triggers = self.triggers + 1 end)");
    game.write("scripts/ball.lua", R"(
        function on_start(self) self.landed = false end
        function on_collision(self, other, info)
          if other:id() == "floor" then self.landed = true; self.speed = info.speed end
        end)");
}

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

}  // namespace

TEST_CASE("Scene physics: triggers, collisions and the character reach Lua callbacks", "[physics][scripting]") {
    test::TempGameFolder game;
    write_game(game);
    GameSession session;
    GameSessionDesc desc;
    desc.game_folder = game.path();
    desc.start_scene = "scenes/main.json";
    desc.hot_reload = false;
    REQUIRE(session.init(desc));
    REQUIRE(session.physics() != nullptr);
    REQUIRE(session.physics()->world().stats().bodies == 5);  // 4 bodies + the character's inner body

    frames(session, 240);  // 4 s of walking at 3 m/s: through the zone, into the wall
    REQUIRE(session.scripts().error_count() == 0);
    lua(session, R"(
        local zone = scene.find("zone"):script()
        assert(zone.enters == 1 and zone.exits == 1, "zone enters/exits: " .. zone.enters .. "/" .. zone.exits)
        assert(zone.who == "player", zone.who)
        local p = scene.find("player")
        assert(p:script().triggers == 1, "player trigger count")
        assert(p:is_grounded(), "grounded")
        local x = p:position().x
        assert(x > 7.0 and x < 7.5 - 0.3 + 0.05, "blocked by the wall at x = " .. x)
        local hit_wall = false
        for _, id in ipairs(p:script().hits) do hit_wall = hit_wall or id == "wall" end
        assert(hit_wall, "on_collision with the wall")
        assert(p:script().wall_normal.x > 0.9, "normal from the player to the wall")
        local ball = scene.find("ball")
        assert(ball:script().landed and ball:script().speed > 5, "ball landed")
        assert(math.abs(ball:position().y - 0.5) < 0.05, "ball rests on the floor: " .. ball:position().y)
    )");
}

TEST_CASE("Lua physics API: raycasts, forces, character control and errors", "[physics][scripting]") {
    test::TempGameFolder game;
    write_game(game);
    GameSession session;
    GameSessionDesc desc;
    desc.game_folder = game.path();
    desc.start_scene = "scenes/main.json";
    desc.hot_reload = false;
    REQUIRE(session.init(desc));
    frames(session, 1);
    lua(session, R"(
        local hit = physics.raycast(vec3(2, 10, 3), vec3(0, -1, 0), 50)
        assert(hit and hit.entity:id() == "floor", "raycast hits the floor")
        assert(math.abs(hit.point.y) < 1e-3 and math.abs(hit.distance - 10) < 1e-3 and hit.normal.y > 0.99)
        assert(physics.raycast(vec3(2, 10, 3), vec3(0, 1, 0), 50) == nil, "nothing above")
        -- Triggers are not hit; layers filter; ignore skips an entity.
        local z = physics.raycast(vec3(4, 10, 0), vec3(0, -1, 0), 50)
        assert(z.entity:id() == "floor", "rays pass through triggers")
        local p = physics.raycast(vec3(0, 10, 0), vec3(0, -1, 0), 50)
        assert(p.entity:id() == "player", "rays hit characters")
        local q = physics.raycast(vec3(0, 10, 0), vec3(0, -1, 0), 50, nil, scene.find("player"))
        assert(q.entity:id() == "floor", "ignore")
        local r = physics.raycast(vec3(0, 10, 0), vec3(0, -1, 0), 50, { "static" })
        assert(r.entity:id() == "floor", "layers")
        local s = physics.sphere_cast(vec3(2, 10, 3), 0.5, vec3(0, -1, 0), 50)
        assert(s and math.abs(s.distance - 9.5) < 0.02, "sphere cast")
        assert(#physics.layers() == 8 and physics.layers()[1] == "default")

        local ok, err = pcall(physics.raycast, vec3(0, 0, 0), vec3(0, 0, 0), 5)
        assert(not ok and err:find("dir must not be zero"), err)
        ok, err = pcall(physics.raycast, vec3(0, 0, 0), vec3(0, -1, 0), 5, { "walls" })
        assert(not ok and err:find("unknown layer \"walls\""), err)
        ok, err = pcall(function() scene.find("floor"):add_force(vec3(1, 0, 0)) end)
        assert(not ok and err:find("is not a dynamic rigid body"), err)
        ok, err = pcall(function() scene.find("floor"):jump(3) end)
        assert(not ok and err:find("has no character component"), err)
        ok, err = pcall(function() scene.find("zone"):script() ; return scene.spawn{ id = "x" }:velocity() end)
        assert(not ok and err:find("has no physics body"), err)

        local ball = scene.find("ball")
        assert(ball:has_rigid_body() and ball:has_collider() and not ball:has_character())
        assert(ball:has_component("rigid_body") and scene.find("player"):has_component("character"))
        ball:add_impulse(vec3(4, 0, 0))   -- 2 kg: +2 m/s
        assert(math.abs(ball:velocity().x - 2) < 1e-3, "impulse")
        ball:set_velocity(vec3(0, 0, 0))
        ball:set_angular_velocity(vec3(0, 90, 0))
        assert(math.abs(ball:angular_velocity().y - 90) < 1e-2, "degrees per second")

        local player = scene.find("player")
        player:move(vec3(0, 5, 1))
        local w = player:walk_velocity()
        assert(w.y == 0 and w.z == 1, "walk velocity is horizontal")
        player:set_walk_velocity(vec3(0, 0, 0))
        physics.set_gravity(vec3(0, -5, 0))
        assert(physics.gravity().y == -5)
        physics.set_gravity(vec3(0, -9.81, 0))
    )");
    REQUIRE(session.scripts().error_count() == 0);

    // Jump from Lua once the character stands.
    frames(session, 30);
    lua(session, R"(assert(scene.find("player"):is_grounded()); assert(scene.find("player"):jump(5)))");
    frames(session, 15);
    lua(session, R"(
        local p = scene.find("player")
        assert(not p:is_grounded() and p:position().y > 0.5, "in the air")
        assert(p:velocity().y < 5, "gravity slows the jump")
    )");
}

TEST_CASE("Dynamic bodies are interpolated between steps; scripts can teleport them", "[physics][scripting]") {
    test::TempGameFolder game;
    write_game(game);
    GameSession session;
    GameSessionDesc desc;
    desc.game_folder = game.path();
    desc.start_scene = "scenes/main.json";
    desc.hot_reload = false;
    REQUIRE(session.init(desc));
    frames(session, 10);  // the ball falls

    const entt::entity ball = session.scene().find("ball");
    const PhysicsBody* pb = session.physics()->find(ball);
    REQUIRE(pb != nullptr);
    session.fixed_update(kStep);
    const glm::vec3 prev = pb->previous_position, curr = pb->current_position;
    REQUIRE(curr.y < prev.y);
    session.update(kStep * 0.5, 0.25);
    const Transform& t = session.scene().registry().get<Transform>(ball);
    REQUIRE(t.position().y == Approx(prev.y + 0.25f * (curr.y - prev.y)).margin(1e-5f));
    session.update(kStep * 0.5, 0.75);  // a second frame without a step: further along the same step
    REQUIRE(t.position().y == Approx(prev.y + 0.75f * (curr.y - prev.y)).margin(1e-5f));

    // A script sets the position: the body is teleported at the next step.
    lua(session, R"(scene.find("ball"):set_position(vec3(20, 10, 20)); scene.find("ball"):set_velocity(vec3(0, 0, 0)))");
    session.fixed_update(kStep);
    REQUIRE(pb->current_position.x == Approx(20.0f));
    REQUIRE(pb->current_position.y < 10.0f);
    REQUIRE(pb->current_position.y > 9.9f);
    session.update(kStep, 0.0);
    REQUIRE(t.position().x == Approx(20.0f));  // no streak from the old place

    // Destroying the entity removes its body.
    const std::uint32_t bodies = session.physics()->world().stats().bodies;
    lua(session, R"(scene.find("ball"):destroy())");
    session.update(kStep, 1.0);
    REQUIRE(session.physics()->world().stats().bodies == bodies - 1);

    // Spawned entities get bodies.
    lua(session, R"(
        local e = assert(scene.spawn{ id = "crate", transform = { position = vec3(-3, 2, 0) },
                                      rigid_body = { type = "dynamic" }, collider = { shape = "box" } })
        assert(e:has_rigid_body())
    )");
    REQUIRE(session.physics()->world().stats().bodies == bodies);
    frames(session, 120);
    lua(session, R"(assert(math.abs(scene.find("crate"):position().y - 0.5) < 0.05, "crate on the floor"))");

    // The U view's lines.
    session.set_physics_debug_view(true);
    session.update(kStep, 1.0);
    REQUIRE(session.physics_debug_lines().lines.size() > 12);
    session.set_physics_debug_view(false);
    session.update(kStep, 1.0);
    REQUIRE(session.physics_debug_lines().lines.empty());
}

TEST_CASE("A script's move survives frames that run no physics step (120 Hz)", "[physics][scripting]") {
    test::TempGameFolder game;
    write_game(game);
    GameSession session;
    GameSessionDesc desc;
    desc.game_folder = game.path();
    desc.start_scene = "scenes/main.json";
    desc.hot_reload = false;
    REQUIRE(session.init(desc));
    frames(session, 2);

    // Teleport the character up, then run two frames without a fixed step, as at 120 Hz
    // with a 60 Hz physics step: interpolation must not put it back.
    lua(session, R"(local pl = scene.find("player"); pl:set_walk_velocity(vec3(0, 0, 0)); pl:set_position(vec3(-3, 2, 0)))");
    session.update(kStep * 0.5, 0.5);
    session.update(kStep * 0.5, 0.9);
    lua(session, R"(local p = scene.find("player"):position()
                    assert(math.abs(p.x + 3) < 1e-4 and math.abs(p.y - 2) < 1e-4, "kept until the step"))");
    // The next step applies the move; the character then stands near there, not back at x = 0.
    frames(session, 60);
    lua(session, R"(local p = scene.find("player"):position()
                    assert(p.x < -1, "teleported, got x = " .. p.x))");
}
