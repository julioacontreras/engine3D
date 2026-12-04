// The `lightmaps` scene component (Phase 10b): parsing, defaults, errors and the save round trip.

#include <catch2/catch_test_macros.hpp>

#include <algorithm>

#include "ecs/Components.h"
#include "runtime/SceneLightmaps.h"
#include "scene/SceneSerializer.h"

using namespace engine;

namespace {

bool has_message(const std::vector<std::string>& messages, std::string_view needle) {
    return std::any_of(messages.begin(), messages.end(),
                       [&](const std::string& m) { return m.find(needle) != std::string::npos; });
}

}  // namespace

TEST_CASE("lightmaps component: every key is read and saved back", "[scene][lightmap]") {
    const SceneLoadResult r = parse_scene(R"({ "format_version": 1, "entities": [
        { "id": "lm", "lightmaps": { "enabled": false, "path": "baked/hall", "mode": "full", "intensity": 1.5,
                                     "directional": false, "bake_probes": false, "texels_per_unit": 16,
                                     "samples": 512, "bounces": 4 } } ] })",
                                          "scenes/hall.json");
    INFO((r.errors.empty() ? std::string() : r.errors.front()));
    REQUIRE(r.clean());
    const lightmap::LightmapSettings& s = r.scene->registry().get<Lightmaps>(r.scene->find("lm")).settings;
    CHECK_FALSE(s.enabled);
    CHECK(s.path == "baked/hall");
    CHECK(s.mode == lightmap::Mode::Full);
    CHECK(s.intensity == 1.5f);
    CHECK_FALSE(s.directional);
    CHECK_FALSE(s.bake_probes);
    CHECK(s.texels_per_unit == 16.0f);
    CHECK(s.samples == 512u);
    CHECK(s.bounces == 4u);
    const SceneLoadResult again = parse_scene(serialize_scene(*r.scene), "scenes/hall2.json");
    REQUIRE(again.clean());
    CHECK(again.scene->registry().get<Lightmaps>(again.scene->find("lm")).settings == s);
    CHECK(SceneLightmaps::folder_of(s, "scenes/hall.json") == "baked/hall");
}

TEST_CASE("lightmaps component: defaults, the default folder and errors", "[scene][lightmap]") {
    const SceneLoadResult r = parse_scene(R"({ "format_version": 1, "entities": [ { "id": "lm", "lightmaps": {} } ] })",
                                          "scenes/main.json");
    REQUIRE(r.clean());
    const lightmap::LightmapSettings& s = r.scene->registry().get<Lightmaps>(r.scene->find("lm")).settings;
    CHECK(s == lightmap::LightmapSettings{});
    CHECK(SceneLightmaps::folder_of(s, "scenes/main.json") == "baked/main");
    CHECK(serialize_scene(*r.scene).find("\"lightmaps\": {}") != std::string::npos);

    const SceneLoadResult bad = parse_scene(R"({ "format_version": 1, "entities": [
        { "id": "a", "lightmaps": { "mode": "bright", "path": "../outside", "samples": -3 } },
        { "id": "b", "lightmaps": {} } ] })",
                                            "scenes/bad.json");
    CHECK_FALSE(bad.clean());
    CHECK(has_message(bad.errors, "mode"));
    CHECK(has_message(bad.errors, "path"));
    CHECK(has_message(bad.errors, "samples"));
    CHECK(has_message(bad.warnings, "one lightmaps component"));
}
