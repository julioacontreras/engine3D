// The `destructible` scene component (Phase 11): parsing, defaults, errors and the save round trip.

#include <catch2/catch_test_macros.hpp>

#include <algorithm>

#include "scene/SceneSerializer.h"

using namespace engine;

namespace {

bool has_message(const std::vector<std::string>& messages, std::string_view needle) {
    return std::any_of(messages.begin(), messages.end(),
                       [&](const std::string& m) { return m.find(needle) != std::string::npos; });
}

bool same(const fracture::DestructibleDesc& a, const fracture::DestructibleDesc& b) {
    return a.chunks == b.chunks && a.seed == b.seed && a.strength == b.strength &&
           a.debris_lifetime == b.debris_lifetime && a.debris_mass == b.debris_mass &&
           a.interior_material == b.interior_material && a.effect == b.effect &&
           a.fracture_children == b.fracture_children && a.impact_fracture == b.impact_fracture &&
           a.impact_radius == b.impact_radius && a.impact_share == b.impact_share;
}

}  // namespace

TEST_CASE("destructible: every key is read and saved back", "[scene][destruction]") {
    const SceneLoadResult r = parse_scene(R"({ "format_version": 1, "entities": [
        { "id": "wall", "destructible": { "chunks": 40, "seed": 7, "strength": 120.5, "debris_lifetime": 4,
                                          "debris_mass": 300, "interior_material": "Concrete",
                                          "effect": "effects/dust.json", "fracture_children": true } }
    ] })",
                                          "scenes/d.json");
    INFO((r.errors.empty() ? std::string() : r.errors.front()));
    REQUIRE(r.clean());
    const Destructible* d = r.scene->registry().try_get<Destructible>(r.scene->find("wall"));
    REQUIRE(d != nullptr);
    CHECK_FALSE(d->fractured);
    CHECK(d->desc.chunks == 40u);
    CHECK(d->desc.seed == 7u);
    CHECK(d->desc.strength == 120.5f);
    CHECK(d->desc.debris_lifetime == 4.0f);
    CHECK(d->desc.debris_mass == 300.0f);
    CHECK(d->desc.interior_material == "Concrete");
    CHECK(d->desc.effect == "effects/dust.json");
    CHECK(d->desc.fracture_children);

    const SceneLoadResult again = parse_scene(serialize_scene(*r.scene), "scenes/d2.json");
    REQUIRE(again.clean());
    CHECK(same(again.scene->registry().get<Destructible>(again.scene->find("wall")).desc, d->desc));
}

TEST_CASE("destructible: true and an empty object are the defaults; false is none", "[scene][destruction]") {
    const SceneLoadResult r = parse_scene(R"({ "format_version": 1, "entities": [
        { "id": "a", "destructible": true }, { "id": "b", "destructible": {} }, { "id": "c", "destructible": false },
        { "id": "d", "destructible": { "effect": "", "strength": 0 } } ] })",
                                          "scenes/d.json");
    REQUIRE(r.clean());
    const fracture::DestructibleDesc def;
    CHECK(same(r.scene->registry().get<Destructible>(r.scene->find("a")).desc, def));
    CHECK(same(r.scene->registry().get<Destructible>(r.scene->find("b")).desc, def));
    CHECK_FALSE(r.scene->registry().all_of<Destructible>(r.scene->find("c")));
    const auto& d = r.scene->registry().get<Destructible>(r.scene->find("d")).desc;
    CHECK(d.effect.empty());
    CHECK(d.strength == 0.0f);

    const SceneLoadResult again = parse_scene(serialize_scene(*r.scene), "scenes/d2.json");
    REQUIRE(again.clean());
    CHECK(same(again.scene->registry().get<Destructible>(again.scene->find("a")).desc, def));
    CHECK(again.scene->registry().get<Destructible>(again.scene->find("d")).desc.effect.empty());
}

TEST_CASE("destructible: out-of-range and wrong-type values are reported and defaulted", "[scene][destruction]") {
    const SceneLoadResult r = parse_scene(R"({ "format_version": 1, "entities": [
        { "id": "w", "destructible": { "chunks": 1000, "seed": -1, "strength": -5, "debris_lifetime": "long",
                                       "debris_mass": -1, "interior_material": 3, "fracture_children": "yes",
                                       "bogus": 1 } },
        { "id": "x", "destructible": 5 } ] })",
                                          "scenes/d.json");
    CHECK_FALSE(r.clean());
    CHECK(has_message(r.errors, "chunks"));
    CHECK(has_message(r.errors, "[2, 256]"));
    CHECK(has_message(r.errors, "seed"));
    CHECK(has_message(r.errors, "strength"));
    CHECK(has_message(r.errors, "debris_lifetime"));
    CHECK(has_message(r.errors, "debris_mass"));
    CHECK(has_message(r.errors, "interior_material"));
    CHECK(has_message(r.errors, "fracture_children"));
    CHECK(has_message(r.errors, "5"));
    const fracture::DestructibleDesc def;
    CHECK(same(r.scene->registry().get<Destructible>(r.scene->find("w")).desc, def));
    CHECK_FALSE(r.scene->registry().all_of<Destructible>(r.scene->find("x")));
}

TEST_CASE("destructible: impact fracture keys are read, saved back and checked", "[scene][destruction]") {
    const SceneLoadResult r = parse_scene(R"({ "format_version": 1, "entities": [
        { "id": "wall", "destructible": { "impact_fracture": true, "impact_radius": 0.75, "impact_share": 0.8 } },
        { "id": "auto", "destructible": { "impact_fracture": true } },
        { "id": "bad", "destructible": { "impact_fracture": 1, "impact_radius": -2, "impact_share": 1.5 } } ] })",
                                          "scenes/d.json");
    CHECK(has_message(r.errors, "impact_fracture"));
    CHECK(has_message(r.errors, "impact_radius"));
    CHECK(has_message(r.errors, "impact_share"));
    const fracture::DestructibleDesc def;
    CHECK_FALSE(def.impact_fracture);
    const auto& w = r.scene->registry().get<Destructible>(r.scene->find("wall")).desc;
    CHECK(w.impact_fracture);
    CHECK(w.impact_radius == 0.75f);
    CHECK(w.impact_share == 0.8f);
    const auto& a = r.scene->registry().get<Destructible>(r.scene->find("auto")).desc;
    CHECK(a.impact_fracture);
    CHECK(a.impact_radius == def.impact_radius);
    CHECK(a.impact_share == def.impact_share);
    CHECK(same(r.scene->registry().get<Destructible>(r.scene->find("bad")).desc, def));

    const SceneLoadResult again = parse_scene(serialize_scene(*r.scene), "scenes/d2.json");
    REQUIRE(again.clean());
    CHECK(same(again.scene->registry().get<Destructible>(again.scene->find("wall")).desc, w));
    CHECK(same(again.scene->registry().get<Destructible>(again.scene->find("auto")).desc, a));
}
