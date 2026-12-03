// Lua API for light probes (Phase 10a; engine/scripting/bindings/Probes.cpp).

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "TempGameFolder.h"
#include "ecs/Components.h"
#include "scene/Scene.h"
#include "scripting/ScriptHost.h"

using namespace engine;
using Catch::Matchers::ContainsSubstring;

namespace {

struct Api {
    test::TempGameFolder game;
    std::unique_ptr<Scene> scene = std::make_unique<Scene>();
    ScriptTime time;
    ScriptHost host;
    probes::ProbeControl control;
    entt::entity hall = entt::null, alcove = entt::null, plain = entt::null;

    explicit Api(bool with_probes = true) {
        hall = scene->create_entity("hall");
        alcove = scene->create_entity("alcove");
        plain = scene->create_entity("plain");
        scene->registry().emplace<ReflectionProbe>(hall);
        scene->registry().emplace<ReflectionProbe>(alcove);
        ScriptContext ctx;
        ctx.game_folder = game.path();
        ctx.time = &time;
        if (with_probes) {
            ctx.probe_control = &control;
            ctx.light_probe_volume = true;
            ctx.reflection_probes = {hall, alcove};
        }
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

TEST_CASE("light_probes: settings reach the probe control", "[scripting][probes]") {
    Api api;
    api.run(R"(
        assert(light_probes.exists())
        assert(light_probes.enabled())
        assert(light_probes.intensity() == 1 and light_probes.update_rate() == 1)
        light_probes.set_intensity(1.5)
        light_probes.set_update_rate(0.5)
        light_probes.set_enabled(false)
        assert(not light_probes.enabled())
        assert(light_probes.intensity() == 1.5 and light_probes.update_rate() == 0.5)
        light_probes.update()
        light_probes.update()
    )");
    CHECK(api.control.intensity == 1.5f);
    CHECK(api.control.update_rate == 0.5f);
    CHECK_FALSE(api.control.enabled);
    CHECK(api.control.relight_serial == 2u);
    CHECK_THAT(api.run_error("light_probes.set_intensity(-1)"), ContainsSubstring("[0, 16]"));
    CHECK_THAT(api.run_error("light_probes.set_update_rate(10)"), ContainsSubstring("[0, 4]"));
    CHECK_THAT(api.run_error("light_probes.set_intensity(0/0)"), ContainsSubstring("finite"));
}

TEST_CASE("reflection_probe: update all or one probe", "[scripting][probes]") {
    Api api;
    api.run(R"(
        assert(reflection_probe.count() == 2)
        reflection_probe.update()
        reflection_probe.update(scene.find("alcove"))
        reflection_probe.update(scene.find("alcove"))
    )");
    CHECK(api.control.capture_serial == 1u);
    CHECK(api.control.probe_capture_serial[0] == 0u);
    CHECK(api.control.probe_capture_serial[1] == 2u);
    CHECK_THAT(api.run_error(R"(reflection_probe.update(scene.find("plain")))"),
               ContainsSubstring("no reflection_probe component"));
    api.run(R"(
        local e = scene.find("hall")
        assert(e:has_component("reflection_probe"))
        assert(not scene.find("plain"):has_component("light_probes"))
    )");
}

TEST_CASE("light_probes: without probes the getters answer and the setters explain", "[scripting][probes]") {
    Api api(false);
    api.run(R"(
        assert(not light_probes.exists())
        assert(not light_probes.enabled())
        assert(light_probes.intensity() == 1)
        assert(reflection_probe.count() == 0)
    )");
    CHECK_THAT(api.run_error("light_probes.set_intensity(2)"), ContainsSubstring("not available"));
    CHECK_THAT(api.run_error("reflection_probe.update()"), ContainsSubstring("not available"));
}
