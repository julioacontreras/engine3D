// Lua API for particle effects (engine/scripting/bindings/Effects.cpp).

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "TempGameFolder.h"
#include "scripting/ScriptHost.h"
#include "scene/Scene.h"

using namespace engine;
using Catch::Matchers::ContainsSubstring;

namespace {

struct Api {
    test::TempGameFolder game;
    std::unique_ptr<Scene> scene = std::make_unique<Scene>();
    ScriptTime time;
    ScriptHost host;
    wind::WindDesc wind;
    std::vector<std::string> available{"builtin:magic_impact", "effects/hit.json"};

    Api() {
        ScriptContext ctx;
        ctx.game_folder = game.path();
        ctx.time = &time;
        ctx.wind = &wind;
        ctx.effect_available = [this](const std::string& ref, std::string& error) {
            if (std::find(available.begin(), available.end(), ref) != available.end()) return true;
            error = "not loaded: " + ref;
            return false;
        };
        ctx.instruction_budget = 5'000'000;
        REQUIRE(host.init(*scene, std::move(ctx)));
    }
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

TEST_CASE("effects.spawn at a position with options", "[scripting][effects]") {
    Api a;
    a.run(R"(
        local e = effects.spawn("builtin:magic_impact", vec3(1, 2, 3),
              { rotation = vec3(0, 90, 0), scale = 2, offset = vec3(0, 0.5, 0), tint = vec3(1, 0.5, 0),
                intensity = 3, rate_scale = 0.5, loop = false, play = false, auto_destroy = false })
        assert(e:valid() and e:has_particles() and e:has_component("particles"))
        assert(e:position() == vec3(1, 2, 3))
        assert(e:parent() == nil)
        assert(not e:effect_playing())
    )");
    const entt::entity e = a.scene->find("entity_1");
    REQUIRE(e != entt::null);
    const Particles& p = a.scene->registry().get<Particles>(e);
    REQUIRE(p.effect == "builtin:magic_impact");
    REQUIRE(p.scale == 2.0f);
    REQUIRE(p.offset == glm::vec3(0, 0.5f, 0));
    REQUIRE(p.tint == glm::vec4(1, 0.5f, 0, 1));
    REQUIRE(p.intensity == 3.0f);
    REQUIRE(p.rate_scale == 0.5f);
    REQUIRE(p.loop == Particles::LoopOverride::Off);
    REQUIRE_FALSE(p.playing);
    REQUIRE_FALSE(p.auto_destroy);
    REQUIRE(a.scene->registry().get<Transform>(e).rotation() != glm::quat(1, 0, 0, 0));
}

TEST_CASE("effects.spawn emit_from and e:set_emit_from pick the mesh of mesh emitters", "[scripting][effects]") {
    Api a;
    a.scene->create_entity("statue");
    a.scene->create_entity("fox");
    a.run(R"(
        local e = effects.spawn("effects/hit.json", vec3(0, 0, 0), { emit_from = scene.find("statue") })
        local f = effects.spawn("effects/hit.json", vec3(0, 0, 0), { emit_from = "fox" })
    )");
    const entt::entity e = a.scene->find("entity_1");
    REQUIRE(a.scene->registry().get<Particles>(e).emit_from == "statue");
    REQUIRE(a.scene->registry().get<Particles>(a.scene->find("entity_2")).emit_from == "fox");
    a.run(R"(scene.find("entity_1"):set_emit_from("fox"))");
    REQUIRE(a.scene->registry().get<Particles>(e).emit_from == "fox");
    a.run(R"(scene.find("entity_1"):set_emit_from(nil))");
    REQUIRE(a.scene->registry().get<Particles>(e).emit_from.empty());
    REQUIRE_THAT(a.run_error(R"(scene.find("entity_1"):set_emit_from("nobody"))"), ContainsSubstring("no entity with id"));
    REQUIRE_THAT(a.run_error(R"(effects.spawn("effects/hit.json", vec3(0, 0, 0), { emit_from = 3 }))"),
                 ContainsSubstring("expected an entity"));
}

TEST_CASE("effects.spawn attached to an entity; defaults", "[scripting][effects]") {
    Api a;
    const entt::entity bottle = a.scene->create_entity("bottle");
    a.run(R"(
        local b = scene.find("bottle")
        local fx = effects.spawn("effects/hit.json", b, { offset = vec3(0, 1, 0) })
        assert(fx:parent() == b)
        assert(fx:position() == vec3(0, 0, 0))
        assert(fx:effect_playing())
    )");
    const entt::entity e = a.scene->find("entity_1");
    REQUIRE(a.scene->parent(e) == bottle);
    const Particles& p = a.scene->registry().get<Particles>(e);
    REQUIRE(p.auto_destroy);  // the default for spawned effects
    REQUIRE(p.offset == glm::vec3(0, 1, 0));
    a.scene->destroy(bottle);  // children go with the parent
    a.scene->flush_destroyed();
    REQUIRE(a.scene->find("entity_1") == entt::null);
}

TEST_CASE("Effect methods: play, stop, emit, parameters", "[scripting][effects]") {
    Api a;
    a.run(R"(
        local e = effects.spawn("builtin:magic_impact", vec3(0, 0, 0))
        e:stop()
        assert(not e:effect_playing())
        e:play()
        assert(e:effect_playing())
        e:emit(5)
        e:emit(3)
        e:set_effect_rate(2)
        e:set_effect_tint(vec3(0, 1, 0))
        e:set_effect_tint({1, 1, 1, 0.5})
        e:set_effect_intensity(4)
    )");
    const Particles& p = a.scene->registry().get<Particles>(a.scene->find("entity_1"));
    REQUIRE(p.emit_pending == 8);
    REQUIRE(p.rate_scale == 2.0f);
    REQUIRE(p.tint == glm::vec4(1, 1, 1, 0.5f));
    REQUIRE(p.intensity == 4.0f);
    REQUIRE(p.play_generation == 2);  // play() restarted it
    a.run(R"(scene.find("entity_1"):set_effect_tint(vec3(0.2, 0.2, 0.2), 0.25))");
    REQUIRE(a.scene->registry().get<Particles>(a.scene->find("entity_1")).tint == glm::vec4(0.2f, 0.2f, 0.2f, 0.25f));
}

TEST_CASE("Effect API errors say what was expected", "[scripting][effects]") {
    Api a;
    REQUIRE_THAT(a.run_error(R"(effects.spawn("effects/other.json", vec3(0, 0, 0)))"), ContainsSubstring("not loaded: effects/other.json"));
    REQUIRE_THAT(a.run_error(R"(effects.spawn("builtin:magic_impact", 5))"), ContainsSubstring("where must be a vec3"));
    REQUIRE_THAT(a.run_error(R"(effects.spawn("builtin:magic_impact", vec3(0, 0, 0), { colour = 1 }))"),
                 ContainsSubstring("unknown option 'colour'"));
    REQUIRE_THAT(a.run_error(R"(effects.spawn("builtin:magic_impact", vec3(0, 0, 0), { scale = 0 }))"),
                 ContainsSubstring("opts.scale must be a number from 0.001 to 1000"));
    REQUIRE_THAT(a.run_error(R"(effects.spawn("builtin:magic_impact", vec3(0, 0, 0), { loop = "yes" }))"),
                 ContainsSubstring("opts.loop must be true or false"));
    REQUIRE_THAT(a.run_error(R"(effects.spawn("builtin:magic_impact", vec3(0, 0, 0), { tint = {1, 2} }))"),
                 ContainsSubstring("opts.tint must be a vec3 or a list"));
    const std::string with_e = R"(local e = effects.spawn("builtin:magic_impact", vec3(0, 0, 0)); )";
    REQUIRE_THAT(a.run_error(with_e + "e:emit(-1)"), ContainsSubstring("n must be a whole number from 0 to 100000"));
    REQUIRE_THAT(a.run_error(with_e + "e:emit(1.5)"), ContainsSubstring("whole number"));
    REQUIRE_THAT(a.run_error(with_e + "e:set_effect_rate(-1)"), ContainsSubstring("x must be a number from 0 to 1000"));
    REQUIRE_THAT(a.run_error(with_e + "e:set_effect_tint(vec3(-1, 0, 0))"), ContainsSubstring("0 or more"));
    REQUIRE_THAT(a.run_error(R"(local plain = scene.spawn{ id = "plain" }; assert(not plain:has_particles()); plain:play())"),
                 ContainsSubstring("has no particles component"));
    REQUIRE_THAT(a.run_error(with_e + "e:destroy(); e:stop()"), ContainsSubstring("destroyed"));
}

TEST_CASE("scene.set_wind and scene.wind", "[scripting][effects]") {
    // Since Phase 9c the velocity sets the shared wind field's mean wind (direction and speed).
    Api a;
    a.run("scene.set_wind(vec3(4, 0, -2)); assert((scene.wind() - vec3(4, 0, -2)):length() < 1e-4)");
    REQUIRE(glm::length(wind::mean_velocity(a.wind) - glm::vec3(4, 0, -2)) < 1e-4f);
    REQUIRE_THAT(a.run_error("scene.set_wind(5)"), ContainsSubstring(""));
}
