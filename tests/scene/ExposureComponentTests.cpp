// environment.auto_exposure (README "Automatic exposure"): parsing, defaults, errors and the save
// round trip.

#include <catch2/catch_test_macros.hpp>

#include <algorithm>

#include "ecs/Components.h"
#include "scene/SceneSerializer.h"

using namespace engine;

namespace {

bool has_message(const std::vector<std::string>& messages, std::string_view needle) {
    return std::any_of(messages.begin(), messages.end(),
                       [&](const std::string& m) { return m.find(needle) != std::string::npos; });
}

const EnvironmentSettings& environment(const SceneLoadResult& r) {
    return r.scene->registry().get<EnvironmentSettings>(r.scene->find("sky"));
}

}  // namespace

TEST_CASE("auto exposure: on by default, every key is read and saved back", "[scene][exposure]") {
    {
        const SceneLoadResult r = parse_scene(R"({ "format_version": 1, "entities": [
            { "id": "sky", "environment": { "exposure": 1.5 } } ] })",
                                              "scenes/a.json");
        REQUIRE(r.clean());
        CHECK(environment(r).auto_exposure == exposure::AutoExposureDesc{});
        CHECK(environment(r).auto_exposure.enabled);
        // Defaults are not written back.
        CHECK(serialize_scene(*r.scene).find("auto_exposure") == std::string::npos);
    }
    const SceneLoadResult r = parse_scene(R"({ "format_version": 1, "entities": [
        { "id": "sky", "environment": { "exposure": 1, "auto_exposure": { "enabled": true, "min_ev": -1.5,
          "max_ev": 4, "speed_up": 0.8, "speed_down": 5, "target": 0.1 } } } ] })",
                                          "scenes/b.json");
    INFO((r.errors.empty() ? std::string() : r.errors.front()));
    REQUIRE(r.clean());
    const exposure::AutoExposureDesc& ae = environment(r).auto_exposure;
    CHECK(ae.enabled);
    CHECK(ae.min_ev == -1.5f);
    CHECK(ae.max_ev == 4.0f);
    CHECK(ae.speed_up == 0.8f);
    CHECK(ae.speed_down == 5.0f);
    CHECK(ae.target == 0.1f);
    const SceneLoadResult again = parse_scene(serialize_scene(*r.scene), "scenes/b2.json");
    REQUIRE(again.clean());
    CHECK(environment(again).auto_exposure == ae);
}

TEST_CASE("auto exposure: false switches it off and saves as false", "[scene][exposure]") {
    const SceneLoadResult r = parse_scene(R"({ "format_version": 1, "entities": [
        { "id": "sky", "environment": { "auto_exposure": false } } ] })",
                                          "scenes/c.json");
    REQUIRE(r.clean());
    CHECK_FALSE(environment(r).auto_exposure.enabled);
    const std::string saved = serialize_scene(*r.scene);
    CHECK(saved.find("\"auto_exposure\": false") != std::string::npos);
    const SceneLoadResult again = parse_scene(saved, "scenes/c2.json");
    REQUIRE(again.clean());
    CHECK_FALSE(environment(again).auto_exposure.enabled);
}

TEST_CASE("auto exposure: bad values are reported", "[scene][exposure]") {
    const SceneLoadResult r = parse_scene(R"({ "format_version": 1, "entities": [
        { "id": "sky", "environment": { "auto_exposure": { "min_ev": 3, "max_ev": 1, "speed_up": -1,
          "target": "bright", "colour": 1 } } } ] })",
                                          "scenes/d.json");
    CHECK_FALSE(r.clean());
    CHECK(has_message(r.errors, "min_ev"));
    CHECK(has_message(r.errors, "speed_up"));
    CHECK(has_message(r.errors, "target"));
    const exposure::AutoExposureDesc& ae = environment(r).auto_exposure;
    CHECK(ae.min_ev <= ae.max_ev);
}
