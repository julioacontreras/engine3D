// Lua API for baked lightmaps (engine/scripting/bindings/Lightmaps.cpp).

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "TempGameFolder.h"
#include "scene/Scene.h"
#include "scripting/ScriptHost.h"

using namespace engine;
using Catch::Matchers::ContainsSubstring;

TEST_CASE("lightmaps: control from Lua", "[scripting][lightmap]") {
    test::TempGameFolder game;
    auto scene = std::make_unique<Scene>();
    ScriptTime time;
    ScriptHost host;
    lightmap::LightmapControl control;
    ScriptContext ctx;
    ctx.game_folder = game.path();
    ctx.time = &time;
    ctx.lightmap_control = &control;
    ctx.lightmaps_baked = true;
    ctx.instruction_budget = 5'000'000;
    REQUIRE(host.init(*scene, std::move(ctx)));
    std::string error;
    REQUIRE(host.run_string("assert(lightmaps.exists()) assert(lightmaps.enabled()) assert(lightmaps.intensity() == 1)"
                            " lightmaps.set_enabled(false) lightmaps.set_intensity(0.5)",
                            "=test", &error));
    CHECK_FALSE(control.enabled);
    CHECK(control.intensity == 0.5f);
    REQUIRE_FALSE(host.run_string("lightmaps.set_intensity(-1)", "=test", &error));
    CHECK_THAT(error, ContainsSubstring("[0, 16]"));
}
