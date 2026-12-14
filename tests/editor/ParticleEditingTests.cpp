#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <fstream>
#include <iterator>
#include <set>

#include "TempGameFolder.h"
#include "assets/EffectFile.h"
#include "editor/ParticleEditing.h"
#include "scene/SceneSerializer.h"

using namespace engine;
using namespace engine::editor;

namespace {

fx::EffectDesc three_emitters() {
    fx::EffectDesc d;
    for (const char* n : {"a", "b", "c"}) {
        fx::EmitterDesc e;
        e.name = n;
        d.emitters.push_back(e);
    }
    d.emitters[0].collision.splash_emitter = 2;  // a splashes c
    d.emitters[1].collision.splash_emitter = 0;  // b splashes a
    return d;
}

}  // namespace

TEST_CASE("Particle editor: every template is a clean, savable effect", "[editor][particles]") {
    const auto templates = effect_templates();
    REQUIRE(templates.size() >= 8);
    for (std::size_t i = 0; i < templates.size(); ++i) {
        INFO(templates[i].label);
        const fx::EffectDesc d = effect_from_template(i, "mine");
        REQUIRE(d.name == "mine");
        REQUIRE_FALSE(d.emitters.empty());
        std::set<std::string> names;
        for (const fx::EmitterDesc& e : d.emitters) names.insert(e.name);
        REQUIRE(names.size() == d.emitters.size());
        const auto r = fx::parse_effect(fx::write_effect(d), "effects/mine.json", {});
        REQUIRE(r.ok());
        REQUIRE(r.errors.empty());
        REQUIRE(r.warnings.empty());
    }
    // The last one is empty: one default point emitter.
    const fx::EffectDesc empty = effect_from_template(templates.size() - 1, "");
    REQUIRE(empty.emitters.size() == 1);
    REQUIRE(empty.emitters[0].shape.type == fx::EmitterShape::Point);
    // An index past the list also gives the empty effect.
    REQUIRE(effect_from_template(999, "x").emitters.size() == 1);
}

TEST_CASE("Particle editor: emitter names stay unique and not empty", "[editor][particles]") {
    fx::EffectDesc d = three_emitters();
    REQUIRE(unique_emitter_name(d, "d") == "d");
    REQUIRE(unique_emitter_name(d, "a") == "a 2");
    REQUIRE(unique_emitter_name(d, "a", 0) == "a");  // its own name
    REQUIRE(unique_emitter_name(d, "") == "emitter");
    REQUIRE_FALSE(fix_emitter_names(d));
    d.emitters[1].name = "a";
    d.emitters[2].name = "";
    REQUIRE(fix_emitter_names(d));
    REQUIRE(d.emitters[0].name == "a");  // the first keeps it
    REQUIRE(d.emitters[1].name == "a 2");
    REQUIRE(d.emitters[2].name == "emitter");
}

TEST_CASE("Particle editor: adding, copying, removing and moving emitters", "[editor][particles]") {
    SECTION("add up to the limit") {
        fx::EffectDesc d;
        for (std::size_t i = 0; i < fx::kMaxEmittersPerEffect; ++i) REQUIRE(add_emitter(d) == i);
        REQUIRE(add_emitter(d) == SIZE_MAX);
        REQUIRE(duplicate_emitter(d, 0) == SIZE_MAX);
        REQUIRE(d.emitters[1].name == "emitter 2");
    }
    SECTION("copy goes after the original, splashes follow") {
        fx::EffectDesc d = three_emitters();
        REQUIRE(duplicate_emitter(d, 0) == 1);
        REQUIRE(d.emitters.size() == 4);
        REQUIRE(d.emitters[1].name == "a 2");
        REQUIRE(d.emitters[0].collision.splash_emitter == 3);  // c moved to 3
        REQUIRE(d.emitters[1].collision.splash_emitter == 3);  // the copy splashes c too
        REQUIRE(d.emitters[2].collision.splash_emitter == 0);  // b still splashes a
    }
    SECTION("remove: references to it are cleared, later ones shift") {
        fx::EffectDesc d = three_emitters();
        remove_emitter(d, 0);
        REQUIRE(d.emitters.size() == 2);
        REQUIRE(d.emitters[0].name == "b");
        REQUIRE(d.emitters[0].collision.splash_emitter == -1);  // a is gone
        fx::EffectDesc e = three_emitters();
        remove_emitter(e, 1);
        REQUIRE(e.emitters[0].collision.splash_emitter == 1);  // c is now 1
    }
    SECTION("move: references follow the emitters") {
        fx::EffectDesc d = three_emitters();
        move_emitter(d, 2, 0);  // c, a, b
        REQUIRE(d.emitters[0].name == "c");
        REQUIRE(d.emitters[1].name == "a");
        REQUIRE(d.emitters[2].name == "b");
        REQUIRE(d.emitters[1].collision.splash_emitter == 0);  // a -> c
        REQUIRE(d.emitters[2].collision.splash_emitter == 1);  // b -> a
        move_emitter(d, 0, 2);  // back: a, b, c
        REQUIRE(d.emitters[0].name == "a");
        REQUIRE(d.emitters[0].collision.splash_emitter == 2);
        move_emitter(d, 0, 9);  // out of range: nothing
        REQUIRE(d.emitters[0].name == "a");
    }
}

TEST_CASE("Particle editor: curve keys stay sorted, bounded and at least one", "[editor][particles]") {
    fx::Curve c = fx::Curve::constant(1.0f);
    REQUIRE(add_curve_key(c, 1.0f, 0.0f, 0.0f, 1.0f) == 1);
    REQUIRE(add_curve_key(c, 0.5f, 2.0f, 0.0f, 1.0f) == 1);  // between, value clamped
    REQUIRE(c.count == 3);
    REQUIRE(c.keys[1].value == 1.0f);
    REQUIRE(c.evaluate(0.75f) == 0.5f);
    // Moving a key past another re-sorts and returns the new index.
    REQUIRE(set_curve_key(c, 0, 0.9f, 0.2f, 0.0f, 1.0f) == 1);
    REQUIRE(c.keys[0].t == 0.5f);
    REQUIRE(c.keys[1].t == 0.9f);
    REQUIRE(set_curve_key(c, 2, -3.0f, 0.4f, 0.0f, 1.0f) == 0);  // t clamped to 0
    REQUIRE(c.keys[0].t == 0.0f);
    for (int i = 0; i < 10; ++i) add_curve_key(c, 0.1f * static_cast<float>(i), 0.5f, 0.0f, 1.0f);
    REQUIRE(c.count == fx::kMaxCurveKeys);
    REQUIRE(add_curve_key(c, 0.3f, 0.5f, 0.0f, 1.0f) == -1);
    for (std::uint32_t i = 1; i < c.count; ++i) REQUIRE(c.keys[i - 1].t <= c.keys[i].t);
    while (c.count > 1) remove_curve_key(c, 0);
    remove_curve_key(c, 0);
    REQUIRE(c.count == 1);  // never empty
    REQUIRE(set_curve_key(c, 0, 0.3f, 0.7f, 0.0f, 1.0f) == 0);  // a one-key curve moves too
    REQUIRE(c.keys[0].t == 0.3f);
    REQUIRE(c.keys[0].value == 0.7f);

    fx::Gradient g = fx::Gradient::constant(glm::vec3(1.0f));
    REQUIRE(add_gradient_key(g, 1.0f, {0.0f, 0.0f, -1.0f}) == 1);
    REQUIRE(g.keys[1].color == glm::vec3(0.0f));  // no negative colors
    REQUIRE(set_gradient_key(g, 1, 0.0f, {2.0f, 1.0f, 0.0f}) == 1);  // same t: after the existing key
    remove_gradient_key(g, 0);
    remove_gradient_key(g, 0);
    REQUIRE(g.count == 1);
    REQUIRE(g.keys[0].color == glm::vec3(2.0f, 1.0f, 0.0f));
}

TEST_CASE("Particle editor: the summary estimates particles alive at once", "[editor][particles]") {
    fx::EmitterDesc e;
    e.spawn.rate = 10.0f;
    e.motion.lifetime_min = 1.0f;
    e.motion.lifetime_max = 3.0f;
    e.spawn.max_particles = 100;
    EmitterEstimate est = estimate_emitter(e);
    REQUIRE(est.lifetime == 2.0f);
    REQUIRE(est.alive == 20.0f);  // rate x mean lifetime
    REQUIRE_FALSE(est.capped);
    e.spawn.max_particles = 15;
    REQUIRE(estimate_emitter(e).capped);
    // One shot shorter than the lifetime: the rate runs only `duration`.
    e.spawn.loop = false;
    e.spawn.duration = 0.5f;
    REQUIRE(estimate_emitter(e).alive == 5.0f);
    // Bursts: count x the repetitions alive at once.
    e.spawn.rate = 0.0f;
    e.spawn.bursts = {{0.0f, 30, 1, 1.0f}, {0.0f, 10, 0, 0.5f}};  // once; forever every 0.5 s (4 overlap)
    REQUIRE(estimate_emitter(e).alive == 30.0f + 40.0f);
    // Ribbons: the trail point lifetime.
    e.render.mode = fx::RenderMode::Ribbon;
    e.ribbon.lifetime = 0.25f;
    REQUIRE(estimate_emitter(e).lifetime == 0.25f);
}

TEST_CASE("Particle editor: paths, extends and files", "[editor][particles]") {
    REQUIRE(new_effect_path("Fogata Grande") == "effects/fogata-grande.json");
    REQUIRE(new_effect_path("  ") == "effects/effect.json");
    REQUIRE(effect_preview_scene("effects/fogata.json") == "scenes/previews/effects/fogata.json");
    REQUIRE(effect_preview_scene("effects/fx/fogata.json") == "scenes/previews/effects/fx-fogata.json");
    REQUIRE(effect_preview_scene("builtin:fire") == "scenes/previews/effects/builtin-fire.json");

    REQUIRE(is_writable_effect_path("effects/fire.json"));
    REQUIRE(is_writable_effect_path("effects/sub/fire.json"));
    REQUIRE(is_writable_effect_path("assets/fx/fire.json"));
    REQUIRE_FALSE(is_writable_effect_path(""));
    REQUIRE_FALSE(is_writable_effect_path("effects/.json"));
    REQUIRE_FALSE(is_writable_effect_path("/etc/fire.json"));
    REQUIRE_FALSE(is_writable_effect_path("effects/../../fire.json"));
    REQUIRE_FALSE(is_writable_effect_path("effects/fire.png"));
    REQUIRE_FALSE(is_writable_effect_path("builtin:fire"));
    REQUIRE_FALSE(is_writable_effect_path("C:\\fire.json"));

    std::string base;
    REQUIRE(effect_text_extends(R"({ "extends": "builtin:fire", "emitters": [] })", &base));
    REQUIRE(base == "builtin:fire");
    REQUIRE_FALSE(effect_text_extends(R"({ "emitters": [] })"));
    REQUIRE_FALSE(effect_text_extends("not json"));

    test::TempGameFolder game;
    REQUIRE(write_file_atomic(game.path() / "effects/new/x.json", "{}\n").empty());
    std::ifstream in(game.path() / "effects/new/x.json");
    REQUIRE(std::string(std::istreambuf_iterator<char>(in), {}) == "{}\n");
    REQUIRE_FALSE(std::filesystem::exists(game.path() / "effects/new/x.json.tmp"));

    // The Particles tab's list: every .json under effects/, sorted, nothing else.
    REQUIRE(write_file_atomic(game.path() / "effects/a.json", "{}\n").empty());
    REQUIRE(write_file_atomic(game.path() / "effects/textures/smoke.png", "x").empty());
    REQUIRE(list_effect_files(game.path()) == std::vector<std::string>{"effects/a.json", "effects/new/x.json"});
}

TEST_CASE("Particle editor: the generated preview scene loads cleanly", "[editor][particles]") {
    const std::string text = preview_scene_text("effects/fogata.json", "Fogata");
    const SceneLoadResult r = parse_scene(text, "scenes/references/fogata.json");
    INFO(text);
    for (const std::string& e : r.errors) INFO(e);
    REQUIRE(r.clean());
    REQUIRE(r.warnings.empty());
    REQUIRE(text.find("\"effect\": \"effects/fogata.json\"") != std::string::npos);
    REQUIRE(text.find("\"camera\"") != std::string::npos);
}
