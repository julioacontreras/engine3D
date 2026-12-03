// Lua API for the exposure (engine/scripting/bindings/Exposure.cpp).

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "TempGameFolder.h"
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
    exposure::ExposureControl control;
    exposure::ExposureFeedback feedback;

    explicit Api(bool scene_auto = true) {
        ScriptContext ctx;
        ctx.game_folder = game.path();
        ctx.time = &time;
        ctx.exposure_control = &control;
        ctx.exposure_feedback = &feedback;
        ctx.scene_auto_exposure = scene_auto;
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

TEST_CASE("exposure: auto follows the scene until a script sets it", "[scripting][exposure]") {
    Api api(false);
    api.run("assert(exposure.auto() == false)");
    CHECK(api.control.auto_override == exposure::AutoOverride::Scene);
    api.run("exposure.set_auto(true) assert(exposure.auto() == true)");
    CHECK(api.control.auto_override == exposure::AutoOverride::On);
    api.run("exposure.set_auto(false) assert(exposure.auto() == false)");
    CHECK(api.control.auto_override == exposure::AutoOverride::Off);
}

TEST_CASE("exposure: offset and the measured adaptation", "[scripting][exposure]") {
    Api api;
    api.run("assert(exposure.offset() == 0) assert(exposure.adaptation() == 0)");
    api.run("exposure.set_offset(-2.5)");
    CHECK(api.control.offset_ev == -2.5f);
    api.feedback.valid = true;
    api.feedback.adaptation_ev = 1.25f;
    api.run("assert(exposure.adaptation() == 1.25) assert(exposure.offset() == -2.5)");
    CHECK_THAT(api.run_error("exposure.set_offset(20)"), ContainsSubstring("[-8, 8]"));
}
