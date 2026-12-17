// The `water` scene component (terrain water: lakes, rivers): parsing, defaults, errors, the
// limits of the grid, sources and drains, one per scene, and the save round trip.

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <string>

#include "scene/SceneSerializer.h"

using namespace engine;

namespace {

bool has_message(const std::vector<std::string>& messages, std::string_view needle) {
    return std::any_of(messages.begin(), messages.end(),
                       [&](const std::string& m) { return m.find(needle) != std::string::npos; });
}

}  // namespace

TEST_CASE("water component: every key is read and saved back", "[scene][water]") {
    const SceneLoadResult r = parse_scene(R"({ "format_version": 1, "entities": [
        { "id": "lake", "transform": { "position": [100, 0, -50] },
          "water": { "size": [1024, 512], "cell_size": 4, "level": 412.5, "fill_from": [0, 120],
                     "borders": { "-x": "closed", "+x": "closed", "-z": "open", "+z": "closed" },
                     "damping": 0.1, "bed_drag": 0.03, "max_speed": 20, "wet_decay": 60,
                     "sources": [ { "id": "river", "position": [-400, 10], "radius": 6, "rate": 25, "enabled": true },
                                  { "id": "spring", "position": [5, 5], "rate": 1, "enabled": false } ],
                     "drains": [ { "id": "spillway", "position": [300, -20], "radius": 5, "rate": 6000, "reach": 400,
                                   "enabled": false, "swirl": -60, "core_radius": 3.5, "max_funnel": 6 } ],
                     "rain": 2, "rain_from_weather": false, "weather_rain": 25,
                     "wind_speed": 7, "wind_direction": 30, "fetch": 2000, "wave_scale": 0.5, "choppiness": 1.2,
                     "spread": 0.4, "seed": 11, "quality": "high",
                     "deep_color": [0.01, 0.04, 0.05], "shallow_color": [0.4, 0.7, 0.6], "clarity": 6,
                     "foam_color": [1, 1, 1], "foam_amount": 0.5, "shore_foam": 0.2, "flow_foam": 0.9,
                     "subsurface": 1.5, "refraction": 0.5, "wakes": 2, "caustics": 0.5, "wetness": 0.7 } }
    ] })",
                                          "scenes/w.json");
    INFO((r.errors.empty() ? std::string() : r.errors.front()));
    INFO((r.warnings.empty() ? std::string() : r.warnings.front()));
    REQUIRE(r.clean());
    const Water* wc = r.scene->registry().try_get<Water>(r.scene->find("lake"));
    REQUIRE(wc != nullptr);
    const water::WaterDesc& d = wc->desc;
    CHECK(d.size == glm::vec2(1024.0f, 512.0f));
    CHECK(d.cell_size == 4.0f);
    CHECK(d.has_level);
    CHECK(d.level == 412.5f);
    CHECK(d.has_fill_from);
    CHECK(d.fill_from == glm::vec2(0.0f, 120.0f));
    CHECK(d.border[0] == water::Border::Closed);
    CHECK(d.border[2] == water::Border::Open);
    CHECK(d.damping == 0.1f);
    CHECK(d.bed_drag == 0.03f);
    CHECK(d.max_speed == 20.0f);
    CHECK(d.wet_decay == 60.0f);
    REQUIRE(d.sources.size() == 2);
    CHECK(d.sources[0].id == "river");
    CHECK(d.sources[0].center == glm::vec2(-400.0f, 10.0f));  // relative to the entity, as in the file
    CHECK(d.sources[0].radius == 6.0f);
    CHECK(d.sources[0].rate == 25.0f);
    CHECK_FALSE(d.sources[1].enabled);
    REQUIRE(d.drains.size() == 1);
    const water::WaterDrain& dr = d.drains[0];
    CHECK(dr.id == "spillway");
    CHECK(dr.center == glm::vec2(300.0f, -20.0f));
    CHECK(dr.rate == 6000.0f);
    CHECK(dr.reach == 400.0f);
    CHECK_FALSE(dr.enabled);
    CHECK(dr.swirl == -60.0f);
    CHECK(dr.core_radius == 3.5f);
    CHECK(dr.max_funnel == 6.0f);
    CHECK(d.rain_mm_h == 2.0f);
    CHECK_FALSE(d.rain_from_weather);
    CHECK(d.weather_rain_mm_h == 25.0f);
    CHECK(d.waves.wind_speed == 7.0f);
    CHECK(d.waves.wind_direction == 30.0f);
    CHECK(d.waves.fetch == 2000.0f);
    CHECK(d.waves.seed == 11u);
    CHECK_FALSE(d.wind_from_scene);
    CHECK(d.quality == ocean::Quality::High);
    CHECK(d.look.clarity == 6.0f);
    CHECK(d.look.flow_foam == 0.9f);
    CHECK(d.look.wetness == 0.7f);
    CHECK(d.look.shallow_color == glm::vec3(0.4f, 0.7f, 0.6f));

    const std::string saved = serialize_scene(*r.scene);
    const SceneLoadResult again = parse_scene(saved, "scenes/w.json");
    INFO(saved);
    REQUIRE(again.clean());
    const water::WaterDesc& d2 = again.scene->registry().get<Water>(again.scene->find("lake")).desc;
    CHECK(d2.size == d.size);
    CHECK(d2.cell_size == d.cell_size);
    CHECK(d2.level == d.level);
    CHECK(d2.has_fill_from);
    CHECK(std::equal(std::begin(d2.border), std::end(d2.border), std::begin(d.border)));
    REQUIRE(d2.sources.size() == 2);
    CHECK(d2.sources[1].enabled == false);
    CHECK(d2.sources[1].radius == d.sources[1].radius);
    REQUIRE(d2.drains.size() == 1);
    CHECK(d2.drains[0].swirl == dr.swirl);
    CHECK(d2.drains[0].reach == dr.reach);
    CHECK(d2.rain_mm_h == d.rain_mm_h);
    CHECK(d2.rain_from_weather == d.rain_from_weather);
    CHECK(d2.waves == d.waves);
    CHECK(d2.wind_from_scene == d.wind_from_scene);
    CHECK(d2.look == d.look);
    CHECK(d2.quality == d.quality);
    CHECK(serialize_scene(*again.scene) == saved);
}

TEST_CASE("water component: defaults follow the scene wind and save small", "[scene][water]") {
    const SceneLoadResult r = parse_scene(R"({ "format_version": 1, "entities": [
        { "id": "lake", "water": { "size": [256, 256] } }
    ] })",
                                          "scenes/w.json");
    REQUIRE(r.clean());
    const water::WaterDesc& d = r.scene->registry().get<Water>(r.scene->find("lake")).desc;
    CHECK(d.wind_from_scene);
    CHECK_FALSE(d.has_level);
    CHECK(d.look == water::WaterLook{});
    const std::string saved = serialize_scene(*r.scene);
    CHECK(saved.find("\"wind_speed\"") == std::string::npos);
    CHECK(saved.find("\"clarity\"") == std::string::npos);
    CHECK(saved.find("\"cell_size\"") != std::string::npos);
    const SceneLoadResult again = parse_scene(saved, "scenes/w.json");
    REQUIRE(again.clean());
    CHECK(again.scene->registry().get<Water>(again.scene->find("lake")).desc.wind_from_scene);
}

TEST_CASE("water component: errors, grid limits and one per scene", "[scene][water]") {
    const SceneLoadResult r = parse_scene(R"({ "format_version": 1, "entities": [
        { "id": "lake", "water": { "size": [128, 128], "cell_size": 2, "rain": -1, "clarity": 99,
                                   "borders": { "-x": "leaky", "up": "open" }, "quality": "ultra",
                                   "sources": [ { "id": "a", "rate": 1 }, { "id": "a", "rate": 2 }, 5 ],
                                   "fill_from": [1, 2] } },
        { "id": "lake2", "water": { "size": [64, 64] } },
        { "id": "huge", "water": { "size": [65536, 1000], "cell_size": 1 } },
        { "id": "tiny", "water": { "size": [4, 4], "cell_size": 4 } }
    ] })",
                                          "scenes/w.json");
    REQUIRE(r.ok());
    const Water* wc = r.scene->registry().try_get<Water>(r.scene->find("lake"));
    REQUIRE(wc != nullptr);
    CHECK(wc->desc.rain_mm_h == 0.0f);
    CHECK(wc->desc.look.clarity == water::WaterLook{}.clarity);
    CHECK(wc->desc.border[0] == water::Border::Closed);
    CHECK(wc->desc.sources.size() == 2);
    CHECK_FALSE(wc->desc.has_fill_from);  // no level to fill to
    CHECK(has_message(r.errors, "rain"));
    CHECK(has_message(r.errors, "clarity"));
    CHECK(has_message(r.errors, "\"closed\" or \"open\""));
    CHECK(has_message(r.errors, "\"low\", \"medium\" or \"high\""));
    CHECK(has_message(r.errors, "source skipped"));
    CHECK(has_message(r.warnings, "borders.up"));
    CHECK(has_message(r.warnings, "already used by source 0"));
    CHECK(has_message(r.warnings, "needs a \"level\""));
    CHECK(has_message(r.warnings, "one water"));
    CHECK_FALSE(r.scene->registry().all_of<Water>(r.scene->find("lake2")));
    CHECK_FALSE(r.scene->registry().all_of<Water>(r.scene->find("huge")));
    CHECK(has_message(r.errors, "cells per side, more than 4096"));
    CHECK_FALSE(r.scene->registry().all_of<Water>(r.scene->find("tiny")));
    CHECK(has_message(r.errors, "at least 2 cells"));

    // At most kMaxDrains drains.
    std::string drains;
    for (int i = 0; i < 17; ++i) drains += std::string(i ? ", " : "") + "{ \"rate\": 1 }";
    const SceneLoadResult many = parse_scene(
        R"({ "format_version": 1, "entities": [ { "id": "lake", "water": { "size": [64, 64], "drains": [ )" + drains +
            " ] } } ] }",
        "scenes/w.json");
    REQUIRE(many.ok());
    CHECK(many.scene->registry().get<Water>(many.scene->find("lake")).desc.drains.size() == water::kMaxDrains);
    CHECK(has_message(many.errors, "at most 16 drains"));
}
