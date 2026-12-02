// The `clouds` and `weather` scene components (Phase 9c): parsing, defaults, errors and the
// save round trip.

#include <catch2/catch_test_macros.hpp>

#include <algorithm>

#include "scene/SceneSerializer.h"

using namespace engine;

namespace {

bool has_message(const std::vector<std::string>& messages, std::string_view needle) {
    return std::any_of(messages.begin(), messages.end(),
                       [&](const std::string& m) { return m.find(needle) != std::string::npos; });
}

}  // namespace

TEST_CASE("clouds and weather components: every key is read and saved back", "[scene][weather]") {
    const SceneLoadResult r = parse_scene(R"({ "format_version": 1, "entities": [
        { "id": "sky", "clouds": { "coverage": 0.6, "density": 1.5, "type": 0.8, "bottom": 1200, "top": 5000,
                                   "speed": 2, "size": 1.5, "evolution": 0.5, "darkness": 0.3, "shadows": false,
                                   "shadow_strength": 0.7, "quality": "high" },
          "weather": { "state": "storm", "drive_wind": false, "wetness": 0.2, "snow_cover": 0.1, "seed": 9,
                       "rain": 0.4, "lightning": 2, "cloud_coverage": 0.9 } }
    ] })",
                                          "scenes/w.json");
    INFO((r.errors.empty() ? std::string() : r.errors.front()));
    REQUIRE(r.clean());
    const entt::entity e = r.scene->find("sky");
    const Clouds* c = r.scene->registry().try_get<Clouds>(e);
    REQUIRE(c != nullptr);
    CHECK(c->desc.coverage == 0.6f);
    CHECK(c->desc.density == 1.5f);
    CHECK(c->desc.type == 0.8f);
    CHECK(c->desc.bottom == 1200.0f);
    CHECK(c->desc.top == 5000.0f);
    CHECK(c->desc.speed == 2.0f);
    CHECK(c->desc.size == 1.5f);
    CHECK(c->desc.evolution == 0.5f);
    CHECK(c->desc.darkness == 0.3f);
    CHECK_FALSE(c->desc.shadows);
    CHECK(c->desc.shadow_strength == 0.7f);
    CHECK(c->desc.quality == clouds::Quality::High);
    const Weather* w = r.scene->registry().try_get<Weather>(e);
    REQUIRE(w != nullptr);
    CHECK(w->desc.state == weather::State::Storm);
    CHECK_FALSE(w->desc.drive_wind);
    CHECK(w->desc.wetness == 0.2f);
    CHECK(w->desc.snow_cover == 0.1f);
    CHECK(w->desc.seed == 9u);
    const auto i = [](weather::Param p) { return static_cast<std::size_t>(p); };
    CHECK(w->desc.has_override[i(weather::Param::Rain)]);
    CHECK(w->desc.overrides[i(weather::Param::Rain)] == 0.4f);
    CHECK(w->desc.overrides[i(weather::Param::Lightning)] == 2.0f);
    CHECK(w->desc.overrides[i(weather::Param::CloudCoverage)] == 0.9f);
    CHECK_FALSE(w->desc.has_override[i(weather::Param::Fog)]);

    // Save and load again: the same components.
    const std::string saved = serialize_scene(*r.scene);
    const SceneLoadResult again = parse_scene(saved, "scenes/w2.json");
    REQUIRE(again.clean());
    const entt::entity e2 = again.scene->find("sky");
    REQUIRE(again.scene->registry().try_get<Clouds>(e2) != nullptr);
    REQUIRE(again.scene->registry().try_get<Weather>(e2) != nullptr);
    CHECK(again.scene->registry().get<Clouds>(e2).desc == c->desc);
    CHECK(again.scene->registry().get<Weather>(e2).desc == w->desc);
}

TEST_CASE("clouds and weather components: defaults and minimal files", "[scene][weather]") {
    const SceneLoadResult r = parse_scene(R"({ "format_version": 1, "entities": [
        { "id": "sky", "clouds": {}, "weather": {} } ] })",
                                          "scenes/d.json");
    REQUIRE(r.clean());
    const entt::entity e = r.scene->find("sky");
    CHECK(r.scene->registry().get<Clouds>(e).desc == clouds::CloudsDesc{});
    CHECK(r.scene->registry().get<Weather>(e).desc == weather::WeatherDesc{});
    const std::string saved = serialize_scene(*r.scene);
    CHECK(saved.find("\"state\": \"clear\"") != std::string::npos);
    CHECK(saved.find("\"coverage\"") != std::string::npos);
}

TEST_CASE("clouds and weather components: errors keep the defaults and say why", "[scene][weather]") {
    const SceneLoadResult r = parse_scene(R"({ "format_version": 1, "entities": [
        { "id": "a", "clouds": { "coverage": 2, "quality": "ultra", "bottom": 3000, "top": 3050, "puffy": true },
          "weather": { "state": "hail", "rain": -1, "humidity": 3 } },
        { "id": "b", "clouds": {}, "weather": {} } ] })",
                                          "scenes/e.json");
    CHECK(r.ok());
    CHECK(has_message(r.errors, "coverage"));
    CHECK(has_message(r.errors, "\"low\", \"medium\" or \"high\""));
    CHECK(has_message(r.errors, "at least 100 m above"));
    CHECK(has_message(r.errors, "clear, cloudy, rain, fog, storm, snow"));
    CHECK(has_message(r.errors, "rain"));
    CHECK(has_message(r.warnings, "humidity"));
    CHECK(has_message(r.warnings, "puffy"));
    CHECK(has_message(r.warnings, "one cloud layer"));
    CHECK(has_message(r.warnings, "one weather"));
    const Clouds& c = r.scene->registry().get<Clouds>(r.scene->find("a"));
    CHECK(c.desc.coverage == clouds::CloudsDesc{}.coverage);
    CHECK(c.desc.quality == clouds::Quality::Medium);
    CHECK(c.desc.top == 4000.0f);  // bottom + 1000
    const Weather& w = r.scene->registry().get<Weather>(r.scene->find("a"));
    CHECK(w.desc.state == weather::State::Clear);
    CHECK_FALSE(w.desc.has_override[static_cast<std::size_t>(weather::Param::Rain)]);
    CHECK(r.scene->registry().try_get<Clouds>(r.scene->find("b")) == nullptr);
    CHECK(r.scene->registry().try_get<Weather>(r.scene->find("b")) == nullptr);
}
