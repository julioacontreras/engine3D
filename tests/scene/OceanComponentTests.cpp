// The `ocean` and `buoyancy` scene components (Phase 9b): parsing, defaults, errors and the save
// round trip.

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

TEST_CASE("ocean component: every key is read and saved back", "[scene][ocean]") {
    const SceneLoadResult r = parse_scene(R"({ "format_version": 1, "entities": [
        { "id": "sea", "transform": { "position": [0, -2, 0] },
          "ocean": { "wind_speed": 11, "wind_direction": 45, "fetch": 50000, "wave_scale": 1.5, "choppiness": 1.3,
                     "spread": 0.3, "seed": 9, "waves": "gerstner", "quality": "high",
                     "deep_color": [0.01, 0.03, 0.06], "shallow_color": [0.2, 0.7, 0.6], "clarity": 6,
                     "foam_amount": 0.8, "shore_foam": 0.2, "foam_color": [1, 1, 1], "subsurface": 1.5,
                     "refraction": 0.5 } },
        { "id": "crate", "rigid_body": { "mass": 50 }, "collider": { "shape": "box" },
          "buoyancy": { "water_density": 1000, "volume": 0.5, "drag": 2, "angular_drag": 0.5, "samples": 3 } }
    ] })",
                                          "scenes/o.json");
    INFO((r.errors.empty() ? std::string() : r.errors.front()));
    REQUIRE(r.clean());
    const Ocean* o = r.scene->registry().try_get<Ocean>(r.scene->find("sea"));
    REQUIRE(o != nullptr);
    const ocean::WaveDesc& w = o->desc.waves;
    CHECK(w.wind_speed == 11.0f);
    CHECK(w.wind_direction == 45.0f);
    CHECK(w.fetch == 50000.0f);
    CHECK(w.wave_scale == 1.5f);
    CHECK(w.choppiness == 1.3f);
    CHECK(w.spread == 0.3f);
    CHECK(w.seed == 9);
    CHECK(w.model == ocean::WaveModel::Gerstner);
    CHECK(o->desc.quality == ocean::Quality::High);
    CHECK(o->desc.look.deep_color == glm::vec3(0.01f, 0.03f, 0.06f));
    CHECK(o->desc.look.shallow_color == glm::vec3(0.2f, 0.7f, 0.6f));
    CHECK(o->desc.look.clarity == 6.0f);
    CHECK(o->desc.look.foam_amount == 0.8f);
    CHECK(o->desc.look.shore_foam == 0.2f);
    CHECK(o->desc.look.foam_color == glm::vec3(1.0f));
    CHECK(o->desc.look.subsurface == 1.5f);
    CHECK(o->desc.look.refraction == 0.5f);
    const Buoyancy* b = r.scene->registry().try_get<Buoyancy>(r.scene->find("crate"));
    REQUIRE(b != nullptr);
    CHECK(b->water_density == 1000.0f);
    CHECK(b->volume == 0.5f);
    CHECK(b->drag == 2.0f);
    CHECK(b->angular_drag == 0.5f);
    CHECK(b->samples == 3);

    const std::string saved = serialize_scene(*r.scene);
    const SceneLoadResult again = parse_scene(saved, "scenes/o.json");
    REQUIRE(again.clean());
    CHECK(again.scene->registry().get<Ocean>(again.scene->find("sea")).desc == o->desc);
    const Buoyancy& b2 = again.scene->registry().get<Buoyancy>(again.scene->find("crate"));
    CHECK(b2.volume == b->volume);
    CHECK(b2.samples == b->samples);
    CHECK(serialize_scene(*again.scene) == saved);
}

TEST_CASE("ocean component: defaults, errors and one per scene", "[scene][ocean]") {
    const SceneLoadResult r = parse_scene(R"({ "format_version": 1, "entities": [
        { "id": "sea", "ocean": {} },
        { "id": "sea2", "ocean": { "wind_speed": 3 } },
        { "id": "bad", "ocean": { "wind_speed": 90, "waves": "tsunami", "quality": "ultra" } },
        { "id": "floaty", "buoyancy": {} },
        { "id": "static_float", "collider": { "shape": "box" }, "buoyancy": { "samples": 9 } }
    ] })",
                                          "scenes/o.json");
    REQUIRE(r.ok());
    const Ocean& o = r.scene->registry().get<Ocean>(r.scene->find("sea"));
    CHECK(o.desc == ocean::OceanDesc{});
    CHECK_FALSE(r.scene->registry().all_of<Ocean>(r.scene->find("sea2")));
    CHECK(has_message(r.warnings, "one ocean"));
    CHECK(has_message(r.errors, "wind_speed"));
    CHECK(has_message(r.errors, "\"fft\" or \"gerstner\""));
    CHECK(has_message(r.errors, "\"low\", \"medium\" or \"high\""));
    CHECK(has_message(r.errors, "samples"));
    // Buoyancy needs a dynamic body.
    CHECK_FALSE(r.scene->registry().all_of<Buoyancy>(r.scene->find("floaty")));
    CHECK_FALSE(r.scene->registry().all_of<Buoyancy>(r.scene->find("static_float")));
    CHECK(has_message(r.errors, "buoyancy floats a dynamic body"));
}
