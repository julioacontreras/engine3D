// Lua API for the weather (Phase 9c; engine/scripting/bindings/Weather.cpp).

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
    weather::WeatherSystem weather;

    explicit Api(bool with_weather = true) {
        weather.reset({});
        ScriptContext ctx;
        ctx.game_folder = game.path();
        ctx.time = &time;
        if (with_weather) ctx.weather = &weather;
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

TEST_CASE("weather.*: states with transitions", "[scripting][weather]") {
    Api a;
    a.run(R"(
        assert(weather.state() == "clear")
        assert(weather.progress() == 1)
        weather.set_state("storm", 4)
        assert(weather.state() == "storm")
        assert(weather.progress() == 0)
        assert(weather.target("rain") == 1)
        assert(weather.get("rain") == 0)
    )");
    a.weather.update(2.0);
    a.run(R"(
        assert(math.abs(weather.progress() - 0.5) < 1e-6)
        local r = weather.get("rain")
        assert(r > 0.4 and r < 0.6, r)
        weather.set_state("clear", 0)
        assert(weather.get("rain") == 0)
        weather.set_state("snow")  -- the default transition (10 s)
        assert(weather.progress() == 0)
    )");
    a.weather.update(10.0);
    CHECK(a.weather.value(weather::Param::Snow) == weather::preset(weather::State::Snow)[11]);
    a.run(R"(
        local names = weather.states()
        assert(#names == 6 and names[1] == "clear" and names[6] == "snow")
        local params = weather.parameters()
        assert(#params == 13 and params[1] == "cloud_coverage")
    )");
}

TEST_CASE("weather.*: single parameters, wetness, lightning, wind", "[scripting][weather]") {
    Api a;
    a.run(R"(
        weather.set("rain", 0.5, 0)
        assert(weather.get("rain") == 0.5)
        weather.set("fog", 0.01)          -- default 5 s
        assert(math.abs(weather.target("fog") - 0.01) < 1e-6 and weather.get("fog") == 0)
        weather.set{ cloud_coverage = 0.9, lightning = 3, seconds = 0 }
        assert(math.abs(weather.get("cloud_coverage") - 0.9) < 1e-6 and weather.get("lightning") == 3)
        weather.set_wetness(0.3)
        assert(math.abs(weather.wetness() - 0.3) < 1e-6)
        weather.set_snow_cover(1)
        assert(weather.snow_cover() == 1)
        assert(weather.lightning() == 0)
        weather.flash()
        assert(weather.drives_wind())
        weather.set_drives_wind(false)
        assert(not weather.drives_wind())
    )");
    CHECK(a.weather.flash_count() == 1);
    a.weather.update(0.02);
    a.run("assert(weather.lightning() > 0)");
}

TEST_CASE("weather.*: errors name the problem and change nothing", "[scripting][weather]") {
    Api a;
    CHECK_THAT(a.run_error("weather.set_state('hail')"), ContainsSubstring("clear, cloudy, rain, fog, storm, snow"));
    CHECK_THAT(a.run_error("weather.set('humidity', 1)"), ContainsSubstring("unknown parameter \"humidity\""));
    CHECK_THAT(a.run_error("weather.set('rain', 7)"), ContainsSubstring("[0, 1.5]"));
    CHECK_THAT(a.run_error("weather.set_state('rain', -1)"), ContainsSubstring("seconds"));
    // A table with one bad entry changes nothing.
    CHECK_THAT(a.run_error("weather.set{ rain = 1, sun = 9, seconds = 0 }"), ContainsSubstring("sun"));
    CHECK(a.weather.value(weather::Param::Rain) == 0.0f);
    CHECK(a.weather.target(weather::Param::Rain) == 0.0f);
    CHECK_THAT(a.run_error("weather.set_wetness(2)"), ContainsSubstring("[0, 1]"));
}

TEST_CASE("weather.*: a scene without weather", "[scripting][weather]") {
    Api a(false);
    a.run(R"(
        assert(weather.state() == "clear")
        assert(weather.wetness() == 0 and weather.lightning() == 0 and not weather.drives_wind())
    )");
    CHECK_THAT(a.run_error("weather.set_state('rain')"), ContainsSubstring("has no weather"));
    CHECK_THAT(a.run_error("weather.get('rain')"), ContainsSubstring("has no weather"));
}
