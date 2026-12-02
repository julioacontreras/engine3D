// Clouds and weather (Phase 9c) in a running session: the scene's components reach the
// renderer (graph flags, the cloud layer with the weather's coverage, the light, fog, wetness),
// the weather drives the wind, the clouds drift downwind, rain and snow are built-in effects
// preloaded with the scene and drawn around the camera, and scripts change all of it.

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <string>

#include "TempGameFolder.h"
#include "runtime/GameSession.h"

using namespace engine;
using Catch::Approx;

namespace {

constexpr double kStep = 1.0 / 60.0;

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

GameSessionDesc desc_for(const test::TempGameFolder& game, const char* scene) {
    GameSessionDesc d;
    d.game_folder = game.path();
    d.start_scene = scene;
    d.hot_reload = false;
    return d;
}

const RenderEffectInstance* weather_effect(const RenderWorld& w, std::uint64_t index) {
    for (const RenderEffectInstance& e : w.effects) {
        if (e.id == 0xFFFF'FFFF'0000'0000ull + index) return &e;
    }
    return nullptr;
}

}  // namespace

TEST_CASE("weather in a session: clouds, light, fog, wind and rain reach the renderer", "[weather][session]") {
    test::TempGameFolder game;
    game.write("scenes/main.json", R"({ "format_version": 1, "entities": [
        { "id": "sky", "environment": { "sky": "atmosphere" },
          "clouds": { "coverage": 0.3, "density": 2, "bottom": 1000, "top": 3000, "speed": 2, "quality": "low" },
          "weather": { "state": "rain", "rain": 0.5 } },
        { "id": "air", "wind": { "direction": 90, "speed": 1 } },
        { "id": "camera", "transform": { "position": [10, 2, -5] }, "camera": {} }
    ] })");
    GameSession session;
    REQUIRE(session.init(desc_for(game, "scenes/main.json")));
    REQUIRE(session.has_started());
    REQUIRE(session.weather() != nullptr);
    CHECK(session.has_clouds());

    const SceneRenderAssets assets = session.render_assets();
    CHECK(assets.clouds);
    CHECK(assets.weather);
    CHECK(assets.cloud_quality == clouds::Quality::Low);
    // The rain and snow effects were loaded with the scene.
    int builtin = 0;
    for (const RenderEffectAsset& e : assets.effects) builtin += e.name == "builtin:rain" || e.name == "builtin:snow";
    CHECK(builtin == 2);

    frames(session, 2);
    RenderWorld world;
    session.build_render_world(world);
    const weather::Values rain = weather::preset(weather::State::Rain);
    REQUIRE(world.clouds.enabled);
    CHECK(world.clouds.desc.coverage == Approx(rain[0]));        // the weather's coverage
    CHECK(world.clouds.desc.density == Approx(2.0f * rain[1]));  // times the layer's density
    CHECK(world.clouds.desc.bottom == 1000.0f);
    REQUIRE(world.weather.active);
    CHECK(world.weather.sun == Approx(rain[3]));
    CHECK(world.weather.exposure_ev == Approx(rain[5]));
    CHECK(world.weather.fog_density == Approx(rain[6]));
    CHECK(world.weather.wetness == 1.0f);  // a rain scene starts wet
    // The weather drives the wind (speed, gusts, turbulence; the direction stays the scene's).
    CHECK(session.wind().speed == Approx(rain[7]));
    CHECK(session.wind().direction == 90.0f);
    // The clouds drift downwind (90 degrees: toward -X) at speed x 2.
    CHECK(session.cloud_drift().x < 0.0);
    CHECK(session.cloud_drift().x == Approx(-rain[7] * 2.0 * 2.0 * kStep).epsilon(0.05));
    // Rain around the camera at the weather's intensity; no snow.
    const RenderEffectInstance* r = weather_effect(world, 0);
    REQUIRE(r != nullptr);
    CHECK(r->rate_scale == Approx(0.5f));
    CHECK(glm::vec3(r->world[3]) == glm::vec3(10, 2, -5));
    CHECK(weather_effect(world, 1) == nullptr);

    // Scripts: a clear sky in 2 s; rain stops, the wind drops, the ground dries slowly.
    lua(session, "weather.set_state('clear', 2)");
    frames(session, 60);
    session.build_render_world(world);
    const weather::Values clear = weather::preset(weather::State::Clear);
    CHECK(world.clouds.desc.coverage < rain[0]);
    CHECK(world.clouds.desc.coverage > clear[0]);
    frames(session, 70);
    session.build_render_world(world);
    CHECK(world.clouds.desc.coverage == Approx(clear[0]));
    CHECK(weather_effect(world, 0) == nullptr);
    CHECK(session.wind().speed == Approx(clear[7]));
    CHECK(world.weather.wetness < 1.0f);
    CHECK(world.weather.wetness > 0.9f);
    // Not driving the wind: scripts own it again.
    lua(session, "weather.set_drives_wind(false); wind.set_speed(20)");
    frames(session, 1);
    CHECK(session.wind().speed == 20.0f);
    // Snow.
    lua(session, "weather.set('snow', 1, 0)");
    frames(session, 1);
    session.build_render_world(world);
    REQUIRE(weather_effect(world, 1) != nullptr);
    CHECK(weather_effect(world, 1)->rate_scale == 1.0f);
}

TEST_CASE("clouds without weather; scenes with neither", "[weather][session]") {
    test::TempGameFolder game;
    game.write("scenes/clouds.json", R"({ "format_version": 1, "entities": [
        { "id": "sky", "environment": { "sky": "atmosphere" }, "clouds": { "coverage": 0.7 } } ] })");
    game.write("scenes/plain.json", R"({ "format_version": 1, "entities": [
        { "id": "sky", "environment": { "sky": "atmosphere" } } ] })");
    {
        GameSession session;
        REQUIRE(session.init(desc_for(game, "scenes/clouds.json")));
        CHECK(session.weather() == nullptr);
        const SceneRenderAssets assets = session.render_assets();
        CHECK(assets.clouds);
        CHECK_FALSE(assets.weather);
        for (const RenderEffectAsset& e : assets.effects) CHECK(e.name != "builtin:rain");
        frames(session, 1);
        RenderWorld world;
        session.build_render_world(world);
        CHECK(world.clouds.enabled);
        CHECK(world.clouds.desc.coverage == 0.7f);
        CHECK_FALSE(world.weather.active);
        CHECK(world.weather.sun == 1.0f);
        std::string error;
        CHECK_FALSE(session.scripts().run_string("weather.set_state('rain')", "=test", &error));
    }
    {
        GameSession session;
        REQUIRE(session.init(desc_for(game, "scenes/plain.json")));
        CHECK_FALSE(session.has_clouds());
        const SceneRenderAssets assets = session.render_assets();
        CHECK_FALSE(assets.clouds);
        CHECK_FALSE(assets.weather);
        frames(session, 1);
        RenderWorld world;
        session.build_render_world(world);
        CHECK_FALSE(world.clouds.enabled);
        CHECK_FALSE(world.weather.active);
    }
}
