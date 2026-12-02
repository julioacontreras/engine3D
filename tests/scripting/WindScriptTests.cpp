// Lua API for the wind (Phase 9c; engine/scripting/bindings/Wind.cpp).

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <format>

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
    wind::WindDesc wind;
    wind::WindPhase phase{3.5, 17.25};

    explicit Api(bool with_wind = true) {
        ScriptContext ctx;
        ctx.game_folder = game.path();
        ctx.time = &time;
        if (with_wind) {
            ctx.wind = &wind;
            ctx.wind_phase = &phase;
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

TEST_CASE("wind.*: read and change the scene's wind", "[scripting][wind]") {
    Api a;
    a.wind.speed = 4.0f;
    a.wind.direction = 30.0f;
    a.run(R"(
        assert(wind.speed() == 4 and wind.direction() == 30)
        wind.set_speed(9)
        wind.set_direction(-45)
        wind.set_gusts(0.7, 20)
        wind.set_turbulence(0.1)
        local g, size = wind.gusts()
        assert(math.abs(g - 0.7) < 1e-6 and size == 20)
        assert(math.abs(wind.turbulence() - 0.1) < 1e-6)
    )");
    CHECK(a.wind.speed == 9.0f);
    CHECK(a.wind.direction == -45.0f);
    CHECK(a.wind.gusts == 0.7f);
    CHECK(a.wind.gust_size == 20.0f);
    CHECK(a.wind.turbulence == 0.1f);

    a.run("wind.set{ speed = 2, updraft = 1.5, gust_size = 80 }");
    CHECK(a.wind.speed == 2.0f);
    CHECK(a.wind.updraft == 1.5f);
    CHECK(a.wind.gust_size == 80.0f);
    CHECK(a.wind.direction == -45.0f);  // untouched
}

TEST_CASE("wind.at is the wind field the renderer and particles use", "[scripting][wind]") {
    Api a;
    a.wind.speed = 6.0f;
    a.wind.gusts = 0.5f;
    a.wind.turbulence = 0.4f;
    a.run(R"(
        local v = wind.at(vec3(12, 1, -30))
        _G.vx, _G.vy, _G.vz = v.x, v.y, v.z
        _G.gust = wind.gust(vec3(12, 1, -30))
        local m = wind.velocity()
        assert(math.abs(m:length() - 6) < 1e-4)
    )");
    const glm::vec3 expected = wind::wind_at(a.wind, a.phase, glm::vec3(12.0f, 1.0f, -30.0f));
    a.run(std::format("assert(math.abs(vx - {}) < 1e-4 and math.abs(vy - {}) < 1e-4 and math.abs(vz - {}) < 1e-4)",
                      expected.x, expected.y, expected.z));
    a.run(std::format("assert(math.abs(gust - {}) < 1e-4)",
                      wind::gust_factor(a.wind, a.phase, glm::vec3(12.0f, 1.0f, -30.0f))));
}

TEST_CASE("wind.*: bad values are errors that change nothing", "[scripting][wind]") {
    Api a;
    a.wind.speed = 3.0f;
    REQUIRE_THAT(a.run_error("wind.set_speed(-1)"), ContainsSubstring("wind.set_speed"));
    REQUIRE_THAT(a.run_error("wind.set_gusts(2)"), ContainsSubstring("strength"));
    REQUIRE_THAT(a.run_error("wind.set{ speed = 5, gusts = 9 }"), ContainsSubstring("gusts"));
    REQUIRE_THAT(a.run_error("wind.set{ sped = 5 }"), ContainsSubstring("unknown key"));
    REQUIRE_THAT(a.run_error("wind.at(vec3(0/0, 0, 0))"), ContainsSubstring("finite"));
    CHECK(a.wind.speed == 3.0f);  // the failed wind.set changed nothing
}

TEST_CASE("wind.*: without a wind (tools, tests) reads are neutral and writes fail", "[scripting][wind]") {
    Api a(false);
    a.run("assert(wind.speed() == 0 and wind.at(vec3(1, 2, 3)) == vec3(0, 0, 0) and wind.gust(vec3(0, 0, 0)) == 1)");
    REQUIRE_THAT(a.run_error("wind.set_speed(3)"), ContainsSubstring("not available"));
}
