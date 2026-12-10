// The `light_probes` and `reflection_probe` scene components (Phase 10a): parsing, defaults,
// errors and the save round trip.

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

TEST_CASE("light probe components: every key is read and saved back", "[scene][probes]") {
    const SceneLoadResult r = parse_scene(R"({ "format_version": 1, "entities": [
        { "id": "gi", "transform": { "position": [1, 5, 0] },
          "light_probes": { "size": [22, 11, 10], "spacing": [1.5, 1.2, 1.5], "max_probes": 4000,
                            "rays_per_probe": 192, "probes_per_frame": 300, "hysteresis": 0.9, "intensity": 1.5,
                            "bias": 0.4, "bounce": 0.8, "relocate": false, "classify": false, "follow": "camera" } },
        { "id": "hall", "transform": { "position": [0, 2, 0] },
          "reflection_probe": { "size": [16, 4, 3], "fade": 0.5, "priority": 2, "intensity": 0.8, "parallax": false } }
    ] })",
                                          "scenes/p.json");
    INFO((r.errors.empty() ? std::string() : r.errors.front()));
    REQUIRE(r.clean());
    const LightProbes* lp = r.scene->registry().try_get<LightProbes>(r.scene->find("gi"));
    REQUIRE(lp != nullptr);
    CHECK(lp->desc.size == glm::vec3(22.0f, 11.0f, 10.0f));
    CHECK(lp->desc.spacing == glm::vec3(1.5f, 1.2f, 1.5f));
    CHECK(lp->desc.max_probes == 4000u);
    CHECK(lp->desc.rays_per_probe == 192u);
    CHECK(lp->desc.probes_per_frame == 300u);
    CHECK(lp->desc.hysteresis == 0.9f);
    CHECK(lp->desc.intensity == 1.5f);
    CHECK(lp->desc.bias == 0.4f);
    CHECK(lp->desc.bounce == 0.8f);
    CHECK_FALSE(lp->desc.relocate);
    CHECK_FALSE(lp->desc.classify);
    CHECK(lp->desc.follow == "camera");
    const ReflectionProbe* rp = r.scene->registry().try_get<ReflectionProbe>(r.scene->find("hall"));
    REQUIRE(rp != nullptr);
    CHECK(rp->desc.size == glm::vec3(16.0f, 4.0f, 3.0f));
    CHECK(rp->desc.fade == 0.5f);
    CHECK(rp->desc.priority == 2);
    CHECK(rp->desc.intensity == 0.8f);
    CHECK_FALSE(rp->desc.parallax);

    const std::string saved = serialize_scene(*r.scene);
    const SceneLoadResult again = parse_scene(saved, "scenes/p2.json");
    REQUIRE(again.clean());
    CHECK(again.scene->registry().get<LightProbes>(again.scene->find("gi")).desc == lp->desc);
    CHECK(again.scene->registry().get<ReflectionProbe>(again.scene->find("hall")).desc == rp->desc);
}

TEST_CASE("light probe components: defaults, a single spacing and the automatic volume", "[scene][probes]") {
    const SceneLoadResult r = parse_scene(R"({ "format_version": 1, "entities": [
        { "id": "gi", "light_probes": { "spacing": 2 } },
        { "id": "box", "reflection_probe": {} } ] })",
                                          "scenes/d.json");
    REQUIRE(r.clean());
    const probes::LightProbeVolumeDesc& d = r.scene->registry().get<LightProbes>(r.scene->find("gi")).desc;
    CHECK(d.size == glm::vec3(0.0f));  // automatic: the static geometry's bounds
    CHECK(d.spacing == glm::vec3(2.0f));
    probes::LightProbeVolumeDesc expected;
    expected.spacing = glm::vec3(2.0f);
    CHECK(d == expected);
    CHECK(r.scene->registry().get<ReflectionProbe>(r.scene->find("box")).desc == probes::ReflectionProbeDesc{});
    const std::string saved = serialize_scene(*r.scene);
    CHECK(saved.find("\"spacing\": 2") != std::string::npos);  // one number when uniform
    CHECK(saved.find("\"size\": [") != std::string::npos);     // a reflection probe always writes its box
    CHECK(parse_scene(saved, "scenes/d2.json").clean());
}

TEST_CASE("light probe components: errors keep the defaults and say why", "[scene][probes]") {
    std::string entities;
    for (int i = 0; i < 9; ++i) {
        entities += R"(, { "id": "r)" + std::to_string(i) + R"(", "reflection_probe": { "size": [2, 2, 2] } })";
    }
    const SceneLoadResult r = parse_scene(R"({ "format_version": 1, "entities": [
        { "id": "a", "light_probes": { "size": [-1, 2, 2], "spacing": 0, "rays_per_probe": 100, "hysteresis": 1.5,
                                       "max_probes": 2, "sparkle": true } },
        { "id": "b", "light_probes": { "priority": 2 } },
        { "id": "b2", "light_probes": { "priority": 1.5 } },
        { "id": "b3", "light_probes": {} },
        { "id": "b4", "light_probes": {} },
        { "id": "c", "reflection_probe": { "size": [0, 1, 1], "priority": 2.5, "fade": -1 } })" +
                                              entities + R"( ] })",
                                          "scenes/e.json");
    CHECK(r.ok());
    CHECK(has_message(r.errors, "sizes in [0, 10000]"));
    CHECK(has_message(r.errors, "spacing"));
    CHECK(has_message(r.errors, "hysteresis"));
    CHECK(has_message(r.errors, "max_probes"));
    CHECK(has_message(r.warnings, "rounded up to a multiple of 32: 128"));
    CHECK(has_message(r.warnings, "sparkle"));
    CHECK(has_message(r.warnings, "at most 4 light probe volumes"));
    CHECK(has_message(r.errors, "sizes in [0.1, 10000]"));
    CHECK(has_message(r.errors, "priority"));
    CHECK(has_message(r.errors, "fade"));
    CHECK(has_message(r.warnings, "at most 8 reflection probes"));
    const probes::LightProbeVolumeDesc& d = r.scene->registry().get<LightProbes>(r.scene->find("a")).desc;
    CHECK(d.size == glm::vec3(0.0f));
    CHECK(d.spacing == probes::LightProbeVolumeDesc{}.spacing);
    CHECK(d.rays_per_probe == 128u);
    CHECK(d.hysteresis == probes::LightProbeVolumeDesc{}.hysteresis);
    // Several volumes (README "Light probes", "Several volumes"): up to 4, the fifth is ignored.
    CHECK(r.scene->registry().get<LightProbes>(r.scene->find("b")).desc.priority == 2);
    CHECK(r.scene->registry().get<LightProbes>(r.scene->find("b2")).desc.priority == 0);
    CHECK(r.scene->registry().try_get<LightProbes>(r.scene->find("b3")) != nullptr);
    CHECK(r.scene->registry().try_get<LightProbes>(r.scene->find("b4")) == nullptr);
    const probes::ReflectionProbeDesc& c = r.scene->registry().get<ReflectionProbe>(r.scene->find("c")).desc;
    CHECK(c == probes::ReflectionProbeDesc{});
    CHECK(r.scene->registry().try_get<ReflectionProbe>(r.scene->find("r7")) == nullptr);  // the 9th probe
}
