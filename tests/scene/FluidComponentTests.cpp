// The `fluid` scene component (Phase 9d): parsing, defaults, errors, the description's own checks
// (fluid::validate) and the save round trip.

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>

#include "scene/SceneSerializer.h"

using namespace engine;

namespace {

bool has_message(const std::vector<std::string>& messages, std::string_view needle) {
    return std::any_of(messages.begin(), messages.end(),
                       [&](const std::string& m) { return m.find(needle) != std::string::npos; });
}

}  // namespace

TEST_CASE("fluid component: every key is read and saved back", "[scene][fluid]") {
    const SceneLoadResult r = parse_scene(R"({ "format_version": 1, "entities": [
        { "id": "pool", "transform": { "position": [2, 0, -3] },
          "fluid": { "bounds": { "min": [-2, 0, -1.5], "max": [2, 1.5, 1.5] }, "container": "open",
                     "particle_radius": 0.03, "max_particles": 32768, "substeps": 3, "iterations": 4,
                     "viscosity": 0.05, "vorticity": 0.4, "cohesion": 0.2, "friction": 0.3, "gravity": [0, -5, 0],
                     "density": 1025, "coupling": 0.5, "collide_terrain": false, "collide_bodies": false,
                     "color": [0.5, 0.7, 0.9], "clarity": 1.5, "scatter": [0.01, 0.02, 0.03], "foam": 0.3,
                     "refraction": 1.5, "smoothing": 2, "anisotropic": false, "half_resolution": true, "buoyancy": "surface",
                     "emitters": [ { "name": "tap", "position": [0, 1.4, 0], "direction": [0, -2, 0], "radius": 0.08,
                                     "speed": 3, "rate": 500, "enabled": false },
                                   { "position": [1, 1, 0], "direction": [1, 0, 0] } ],
                     "blocks": [ { "min": [-2, 0, -1.5], "max": [-1, 1, 1.5], "velocity": [1, 0, 0] } ],
                     "drains": [ { "min": [1.8, 0, -0.2], "max": [2, 0.2, 0.2], "enabled": false } ] } }
    ] })",
                                          "scenes/f.json");
    INFO((r.errors.empty() ? std::string() : r.errors.front()));
    REQUIRE(r.clean());
    const entt::entity e = r.scene->find("pool");
    const Fluid* f = r.scene->registry().try_get<Fluid>(e);
    REQUIRE(f != nullptr);
    const fluid::FluidDesc& d = f->desc;
    CHECK(d.bounds_min == glm::vec3(-2.0f, 0.0f, -1.5f));
    CHECK(d.bounds_max == glm::vec3(2.0f, 1.5f, 1.5f));
    CHECK(d.container == fluid::Container::Open);
    CHECK(d.particle_radius == 0.03f);
    CHECK(d.max_particles == 32768u);
    CHECK(d.substeps == 3u);
    CHECK(d.iterations == 4u);
    CHECK(d.viscosity == 0.05f);
    CHECK(d.vorticity == 0.4f);
    CHECK(d.cohesion == 0.2f);
    CHECK(d.friction == 0.3f);
    CHECK(d.gravity == glm::vec3(0.0f, -5.0f, 0.0f));
    CHECK(d.density == 1025.0f);
    CHECK(d.coupling == 0.5f);
    CHECK_FALSE(d.collide_terrain);
    CHECK_FALSE(d.collide_bodies);
    CHECK(d.look.color == glm::vec3(0.5f, 0.7f, 0.9f));
    CHECK(d.look.clarity == 1.5f);
    CHECK(d.look.scatter == glm::vec3(0.01f, 0.02f, 0.03f));
    CHECK(d.look.foam == 0.3f);
    CHECK(d.look.refraction == 1.5f);
    CHECK(d.look.smoothing == 2.0f);
    CHECK_FALSE(d.look.anisotropic);
    CHECK(d.look.half_resolution);
    CHECK(d.buoyancy == fluid::Buoyancy::Surface);
    REQUIRE(d.emitters.size() == 2);
    CHECK(d.emitters[0].name == "tap");
    CHECK(d.emitters[0].position == glm::vec3(0.0f, 1.4f, 0.0f));
    CHECK(d.emitters[0].direction == glm::vec3(0.0f, -1.0f, 0.0f));  // normalized
    CHECK(d.emitters[0].radius == 0.08f);
    CHECK(d.emitters[0].speed == 3.0f);
    CHECK(d.emitters[0].rate == 500.0f);
    CHECK_FALSE(d.emitters[0].enabled);
    CHECK(d.emitters[1].name.empty());
    CHECK(d.emitters[1].rate < 0.0f);  // full stream
    CHECK(d.emitters[1].enabled);
    REQUIRE(d.blocks.size() == 1);
    CHECK(d.blocks[0].min == glm::vec3(-2.0f, 0.0f, -1.5f));
    CHECK(d.blocks[0].velocity == glm::vec3(1.0f, 0.0f, 0.0f));
    REQUIRE(d.drains.size() == 1);
    CHECK(d.drains[0].max == glm::vec3(2.0f, 0.2f, 0.2f));
    CHECK_FALSE(d.drains[0].enabled);

    const std::string saved = serialize_scene(*r.scene);
    const SceneLoadResult again = parse_scene(saved, "scenes/f2.json");
    INFO(saved);
    REQUIRE(again.clean());
    const Fluid* f2 = again.scene->registry().try_get<Fluid>(again.scene->find("pool"));
    REQUIRE(f2 != nullptr);
    CHECK(f2->desc == d);
}

TEST_CASE("fluid component: defaults and a minimal file", "[scene][fluid]") {
    const SceneLoadResult r = parse_scene(R"({ "format_version": 1, "entities": [
        { "id": "water", "fluid": {} } ] })",
                                          "scenes/d.json");
    REQUIRE(r.clean());
    const Fluid& f = r.scene->registry().get<Fluid>(r.scene->find("water"));
    CHECK(f.desc == fluid::FluidDesc{});
    const std::string saved = serialize_scene(*r.scene);
    CHECK(saved.find("\"bounds\"") != std::string::npos);
    CHECK(saved.find("\"viscosity\"") == std::string::npos);  // defaults are not written
    const SceneLoadResult again = parse_scene(saved, "scenes/d2.json");
    REQUIRE(again.clean());
    CHECK(again.scene->registry().get<Fluid>(again.scene->find("water")).desc == fluid::FluidDesc{});
}

TEST_CASE("fluid component: errors keep the defaults and say why", "[scene][fluid]") {
    const SceneLoadResult r = parse_scene(R"({ "format_version": 1, "entities": [
        { "id": "a", "fluid": { "particle_radius": 1, "max_particles": 100, "substeps": 9, "container": "bucket",
                                "color": [0, 0.5, 2], "viscosity": -1, "splash": true,
                                "emitters": [ { "position": [0, 1, 0], "direction": [0, 0, 0] },
                                              { "position": [0, 1, 0], "speed": 100 } ],
                                "blocks": [ { "min": [0, 0, 0] }, { "min": [1, 1, 1], "max": [0, 2, 2] } ],
                                "drains": "everywhere" } },
        { "id": "b", "fluid": {} } ] })",
                                          "scenes/e.json");
    CHECK(r.ok());
    CHECK(has_message(r.errors, "particle_radius"));
    CHECK(has_message(r.errors, "max_particles"));
    CHECK(has_message(r.errors, "substeps"));
    CHECK(has_message(r.errors, "\"box\" or \"open\""));
    CHECK(has_message(r.errors, "(0, 1]"));
    CHECK(has_message(r.errors, "viscosity"));
    CHECK(has_message(r.errors, "must not be zero"));
    CHECK(has_message(r.errors, "speed"));
    CHECK(has_message(r.errors, "block skipped"));
    CHECK(has_message(r.errors, "list of drains"));
    CHECK(has_message(r.warnings, "splash"));
    CHECK(has_message(r.warnings, "one fluid"));
    const Fluid& f = r.scene->registry().get<Fluid>(r.scene->find("a"));
    const fluid::FluidDesc d;
    CHECK(f.desc.particle_radius == d.particle_radius);
    CHECK(f.desc.max_particles == d.max_particles);
    CHECK(f.desc.substeps == d.substeps);
    CHECK(f.desc.container == fluid::Container::Box);
    CHECK(f.desc.look.color == d.look.color);
    REQUIRE(f.desc.emitters.size() == 1);  // the zero-direction one is skipped
    CHECK(f.desc.emitters[0].speed == fluid::Emitter{}.speed);
    CHECK(f.desc.blocks.empty());
    CHECK(f.desc.drains.empty());
    CHECK(r.scene->registry().try_get<Fluid>(r.scene->find("b")) == nullptr);
}

TEST_CASE("fluid component: a description that fails its checks is skipped", "[scene][fluid]") {
    const SceneLoadResult r = parse_scene(R"({ "format_version": 1, "entities": [
        { "id": "a", "fluid": { "bounds": { "min": [0, 0, 0], "max": [300, 1, 1] } } },
        { "id": "b", "fluid": { "bounds": { "min": [0, 0, 0], "max": [1, 1, -1] } } },
        { "id": "c", "fluid": { "particle_radius": 0.2, "bounds": { "min": [0, 0, 0], "max": [0.5, 1, 1] } } },
        { "id": "d", "fluid": { "emitters": [ {}, {}, {}, {}, {}, {}, {}, {}, {} ] } } ] })",
                                          "scenes/v.json");
    CHECK(r.ok());
    CHECK(has_message(r.errors, "200 m"));
    CHECK(has_message(r.errors, "greater than"));
    CHECK(has_message(r.errors, "two particle spacings"));
    CHECK(has_message(r.errors, "at most 8 emitters"));
    CHECK(r.scene->registry().try_get<Fluid>(r.scene->find("a")) == nullptr);
    // b: the bounds error keeps the default bounds, so its fluid exists with them.
    REQUIRE(r.scene->registry().try_get<Fluid>(r.scene->find("b")) != nullptr);
    CHECK(r.scene->registry().get<Fluid>(r.scene->find("b")).desc.bounds_max == fluid::FluidDesc{}.bounds_max);
    CHECK(r.scene->registry().try_get<Fluid>(r.scene->find("c")) == nullptr);
    CHECK(r.scene->registry().try_get<Fluid>(r.scene->find("d")) == nullptr);  // one fluid per scene: b has it
}
