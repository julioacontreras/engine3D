#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>

#include "TempGameFolder.h"
#include "assets/AssetManager.h"
#include "assets/EffectFile.h"
#include "assets/Image.h"
#include "rendering/ParticleLibrary.h"

using namespace engine;

namespace {

bool has_message(const std::vector<std::string>& messages, std::string_view needle) {
    return std::any_of(messages.begin(), messages.end(),
                       [&](const std::string& m) { return m.find(needle) != std::string::npos; });
}

const fx::EmitterDesc* find_emitter(const fx::EffectDesc& e, std::string_view name) {
    for (const fx::EmitterDesc& em : e.emitters) {
        if (em.name == name) return &em;
    }
    return nullptr;
}

}  // namespace

TEST_CASE("Effect file: a small file works with defaults", "[effects]") {
    const auto r = fx::parse_effect(R"({ "emitters": [ { "name": "puff", "spawn": { "rate": 25 } } ] })",
                                    "effects/puff.json", {});
    REQUIRE(r.ok());
    REQUIRE(r.errors.empty());
    REQUIRE(r.warnings.empty());
    REQUIRE(r.effect->name == "puff");  // from the file name
    REQUIRE(r.effect->emitters.size() == 1);
    const fx::EmitterDesc& e = r.effect->emitters[0];
    REQUIRE(e.spawn.rate == 25.0f);
    REQUIRE(e.spawn.max_particles == fx::SpawnDesc{}.max_particles);  // defaults
    REQUIRE(e.render.blend == fx::BlendMode::Additive);
    REQUIRE_FALSE(r.effect->light.enabled);
}

TEST_CASE("Effect file: every kind of value", "[effects]") {
    const auto r = fx::parse_effect(R"({
      "name": "all", "light": { "color": "#ff8000", "intensity": 10, "flicker": 0.5 },
      "emitters": [ {
        "name": "e", "local_space": true,
        "shape": { "type": "cone", "angle": 30, "radius": 0.2, "offset": [0, 1, 0] },
        "spawn": { "rate": 5, "loop": false, "duration": 2, "bursts": [ { "time": 0.5, "count": 12, "cycles": 3, "interval": 0.25 } ] },
        "motion": { "lifetime": [1, 2], "speed": 3, "gravity": 1, "acceleration": [0, 1, 0], "wind": 0.5 },
        "appearance": { "size": [0.1, 0.2], "color": [[0, [1, 0.5, 0]], [1, "#000000"]],
                        "opacity": [[0.5, 1], [0, 0], [1, 0]], "size_over_life": 2, "spin": [-10, 10] },
        "render": { "mode": "stretched", "blend": "alpha", "texture": "spark", "lighting": "lit",
                    "flipbook": { "columns": 4, "rows": 2, "frame_rate": 12, "random_start": true } },
        "collision": { "mode": "depth", "bounce": 0.5, "kill": true },
        "camera_volume": { "half_extents": [5, 5, 5] }
      } ] })",
                                    "effects/all.json", {});
    REQUIRE(r.errors.empty());
    REQUIRE(r.warnings.empty());
    const fx::EffectDesc& d = *r.effect;
    REQUIRE(d.name == "all");
    REQUIRE(d.light.enabled);  // naming the light turns it on
    REQUIRE(d.light.color.x == 1.0f);
    REQUIRE(d.light.color.y > 0.2f);  // #80 in sRGB is about 0.216 linear
    REQUIRE(d.light.color.y < 0.23f);
    const fx::EmitterDesc& e = d.emitters[0];
    REQUIRE(e.local_space);
    REQUIRE(e.shape.type == fx::EmitterShape::Cone);
    REQUIRE(e.shape.angle_degrees == 30.0f);
    REQUIRE(e.shape.offset == glm::vec3(0, 1, 0));
    REQUIRE_FALSE(e.spawn.loop);
    REQUIRE(e.spawn.bursts.size() == 1);
    REQUIRE(e.spawn.bursts[0].count == 12);
    REQUIRE(e.spawn.bursts[0].cycles == 3);
    REQUIRE(e.motion.lifetime_min == 1.0f);
    REQUIRE(e.motion.lifetime_max == 2.0f);
    REQUIRE(e.motion.speed_min == 3.0f);
    REQUIRE(e.motion.speed_max == 3.0f);
    REQUIRE(e.appearance.color.count == 2);
    REQUIRE(e.appearance.color.evaluate(1.0f) == glm::vec3(0.0f));
    REQUIRE(e.appearance.opacity.keys[0].t == 0.0f);  // keys are sorted
    REQUIRE(e.appearance.opacity.evaluate(0.25f) == 0.5f);
    REQUIRE(e.appearance.size.evaluate(0.7f) == 2.0f);  // a number is a constant curve
    REQUIRE(e.render.mode == fx::RenderMode::Stretched);
    REQUIRE(e.render.blend == fx::BlendMode::Alpha);
    REQUIRE(e.render.texture == fx::BuiltinTexture::Spark);
    REQUIRE(e.render.lighting == fx::LightingMode::Lit);
    REQUIRE(e.render.flipbook.columns == 4);
    REQUIRE(e.render.flipbook.frame_count == 8);  // the whole grid when "frames" is missing
    REQUIRE(e.render.flipbook.random_start);
    REQUIRE(e.collision.mode == fx::CollisionMode::Depth);
    REQUIRE(e.collision.kill);
    REQUIRE(e.camera_volume.enabled);
    REQUIRE(e.camera_volume.half_extents == glm::vec3(5.0f));
}

TEST_CASE("Effect file: extends a built-in, patching emitters by name", "[effects]") {
    const auto fire = *fx::builtin_effect("fire");
    const auto r = fx::parse_effect(R"({
      "extends": "builtin:fire", "name": "campfire",
      "light": { "intensity": 40 },
      "emitters": [
        { "name": "flames", "spawn": { "rate": 120 }, "appearance": { "size": [1, 1.2] } },
        { "name": "embers", "remove": true },
        { "name": "sparks", "spawn": { "rate": 3 } }
      ] })",
                                    "effects/campfire.json", {});
    REQUIRE(r.errors.empty());
    REQUIRE(r.warnings.empty());
    const fx::EffectDesc& d = *r.effect;
    REQUIRE(d.name == "campfire");
    REQUIRE(d.light.intensity == 40.0f);
    REQUIRE(d.light.radius == fire.light.radius);  // inherited
    REQUIRE(d.emitters.size() == fire.emitters.size());  // one removed, one added
    const fx::EmitterDesc* flames = find_emitter(d, "flames");
    REQUIRE(flames != nullptr);
    REQUIRE(flames->spawn.rate == 120.0f);
    REQUIRE(flames->spawn.max_particles == find_emitter(fire, "flames")->spawn.max_particles);
    REQUIRE(flames->appearance.size_min == 1.0f);
    REQUIRE(flames->appearance.color.count == find_emitter(fire, "flames")->appearance.color.count);
    REQUIRE(find_emitter(d, "embers") == nullptr);
    REQUIRE(find_emitter(d, "sparks") != nullptr);
    REQUIRE(find_emitter(d, "smoke") != nullptr);
}

TEST_CASE("Effect file: extends another file; cycles and missing files are errors", "[effects]") {
    test::TempGameFolder game;
    game.write("effects/base.json", R"({ "emitters": [ { "name": "a", "spawn": { "rate": 10 } } ] })");
    game.write("effects/mid.json", R"({ "extends": "effects/base.json", "emitters": [ { "name": "a", "spawn": { "max_particles": 7 } } ] })");
    game.write("effects/top.json", R"({ "extends": "effects/mid.json", "emitters": [ { "name": "b" } ] })");
    game.write("effects/loop_a.json", R"({ "extends": "effects/loop_b.json" })");
    game.write("effects/loop_b.json", R"({ "extends": "effects/loop_a.json" })");
    game.write("effects/missing.json", R"({ "extends": "effects/nope.json" })");
    game.write("effects/unknown.json", R"({ "extends": "builtin:lava" })");

    const auto top = fx::load_effect(game.path(), "effects/top.json");
    REQUIRE(top.ok());
    REQUIRE(top.effect->emitters.size() == 2);
    REQUIRE(top.effect->emitters[0].spawn.rate == 10.0f);
    REQUIRE(top.effect->emitters[0].spawn.max_particles == 7);

    const auto cycle = fx::load_effect(game.path(), "effects/loop_a.json");
    REQUIRE_FALSE(cycle.ok());
    REQUIRE(has_message(cycle.errors, "extends itself (a cycle)"));

    const auto missing = fx::load_effect(game.path(), "effects/missing.json");
    REQUIRE_FALSE(missing.ok());
    REQUIRE(has_message(missing.errors, "effects/missing.json: extends: file not found"));

    const auto unknown = fx::load_effect(game.path(), "effects/unknown.json");
    REQUIRE_FALSE(unknown.ok());
    REQUIRE(has_message(unknown.errors, "there is no built-in effect \"lava\""));
    REQUIRE(has_message(unknown.errors, "fire, smoke, rain"));

    REQUIRE_FALSE(fx::load_effect(game.path(), "builtin:lava").ok());
    REQUIRE(fx::load_effect(game.path(), "builtin:smoke").ok());
}

TEST_CASE("Effect file: precise errors keep the previous value", "[effects]") {
    const auto r = fx::parse_effect(R"({
      "emitters": [ { "name": "e",
        "spawn": { "rate": "fast", "max_particles": 0, "burts": [] },
        "motion": { "lifetime": [3, 1] },
        "appearance": { "opacity": [[0, 1], [2, 0]], "color": [[0, "red"]] },
        "render": { "blend": "glowy" },
        "collision": { "splash_emitter": "nothing" } } ],
      "colour": 1 })",
                                    "effects/bad.json", {});
    REQUIRE(r.ok());  // errors in values do not stop the load
    REQUIRE(has_message(r.errors, "effects/bad.json: emitters[0].spawn.rate: expected a number of "
                                  "particles per second, got the string \"fast\"; keeping 10"));
    REQUIRE(has_message(r.errors, "emitters[0].spawn.max_particles: expected a whole number in [1, 262144]"));
    REQUIRE(has_message(r.errors, "emitters[0].motion.lifetime: the range [3, 1] has min above max"));
    REQUIRE(has_message(r.errors, "emitters[0].appearance.opacity[1][0]: expected a number in [0, 1] (age 0 = birth"));
    REQUIRE(has_message(r.errors, "emitters[0].appearance.color[0][1]: expected a color"));
    REQUIRE(has_message(r.errors, "emitters[0].render.blend: expected one of \"additive\", \"alpha\", \"premultiplied\", got the string \"glowy\"; keeping \"additive\""));
    REQUIRE(has_message(r.errors, "emitters[0].collision.splash_emitter: no emitter of this effect is named \"nothing\""));
    REQUIRE(has_message(r.warnings, "effects/bad.json: emitters[0].spawn.burts: unknown key, ignored (known keys: rate, bursts"));
    REQUIRE(has_message(r.warnings, "effects/bad.json: colour: unknown key, ignored"));
    REQUIRE(r.effect->emitters[0].spawn.rate == 10.0f);
    REQUIRE(r.effect->emitters[0].spawn.max_particles == 1000);
}

TEST_CASE("Effect file: fatal errors", "[effects]") {
    const auto syntax = fx::parse_effect("{ \"emitters\": [ ", "effects/x.json", {});
    REQUIRE_FALSE(syntax.ok());
    REQUIRE(has_message(syntax.errors, "effects/x.json: line 1"));
    const auto not_object = fx::parse_effect("[1]", "effects/x.json", {});
    REQUIRE_FALSE(not_object.ok());
    REQUIRE(has_message(not_object.errors, "the top level must be an object"));
    const auto too_many = fx::parse_effect(
        R"({ "emitters": [ {},{},{},{},{},{},{},{},{} ] })", "effects/x.json", {});
    REQUIRE(too_many.ok());
    REQUIRE(too_many.effect->emitters.size() == fx::kMaxEmittersPerEffect);
    REQUIRE(has_message(too_many.errors, "emitters[8]: an effect has at most 8 emitters"));
}

TEST_CASE("Effect file: the splash emitter can be named", "[effects]") {
    const auto rain = fx::parse_effect(R"({ "extends": "builtin:rain",
      "emitters": [ { "name": "drops", "collision": { "splash_emitter": "splashes", "splash_count": 4 } } ] })",
                                       "effects/r.json", {});
    REQUIRE(rain.errors.empty());
    const fx::EmitterDesc* drops = find_emitter(*rain.effect, "drops");
    REQUIRE(drops->collision.splash_emitter == 1);
    REQUIRE(drops->collision.splash_count == 4);
}

TEST_CASE("Effect file: loop override", "[effects]") {
    const fx::EffectDesc sparks = *fx::builtin_effect("sparks");
    REQUIRE(fx::effect_total_duration(sparks) == std::numeric_limits<float>::infinity());
    const fx::EffectDesc once = fx::with_loop_override(sparks, false);
    REQUIRE_FALSE(once.emitters[0].spawn.loop);
    REQUIRE(once.emitters[0].spawn.bursts[0].cycles == 1);
    const float duration = fx::effect_total_duration(once);
    REQUIRE(duration > 0.5f);
    REQUIRE(duration < 5.0f);
    REQUIRE(fx::with_loop_override(*fx::builtin_effect("magic_impact"), true).emitters[0].spawn.loop);
}

TEST_CASE("Asset manager: effects load, share and hot reload", "[effects][assets]") {
    test::TempGameFolder game;
    game.write("effects/a.json", R"({ "emitters": [ { "name": "e", "spawn": { "rate": 11 } } ] })");
    AssetManager assets;
    assets.set_game_folder(game.path());  // no job system: loads run inline

    std::string error;
    const EffectHandle h = assets.acquire_effect("effects/a.json", error);
    REQUIRE(h.valid());
    REQUIRE(assets.acquire_effect("effects/./a.json", error) == h);  // shared
    const AssetSlot* s = assets.effect(h);
    REQUIRE(s != nullptr);
    REQUIRE(s->version == 1);
    REQUIRE(s->effect->emitters[0].spawn.rate == 11.0f);
    REQUIRE(assets.find_effect("effects/a.json") == h);

    game.write("effects/a.json", R"({ "emitters": [ { "name": "e", "spawn": { "rate": 22 } } ] })");
    REQUIRE(assets.reload_effects() == 1);
    REQUIRE(assets.effect(h)->version == 2);
    REQUIRE(assets.effect(h)->effect->emitters[0].spawn.rate == 22.0f);

    // A broken file keeps the previous version.
    game.write("effects/a.json", "{ not json");
    assets.reload_effects();
    REQUIRE(assets.effect(h)->version == 2);
    REQUIRE(assets.effect(h)->failed);
    REQUIRE(assets.effect(h)->effect->emitters[0].spawn.rate == 22.0f);

    const EffectHandle b = assets.acquire_effect("builtin:fire", error);
    REQUIRE(b.valid());
    REQUIRE(assets.effect(b)->effect->emitters.size() > 1);
    REQUIRE(assets.reload_effects() == 1);  // built-ins do not reload

    REQUIRE_FALSE(assets.acquire_effect("builtin:lava", error).valid());
    REQUIRE_THAT(error, Catch::Matchers::ContainsSubstring("there is no built-in effect \"lava\""));
    REQUIRE_FALSE(assets.acquire_effect("effects/none.json", error).valid());
    REQUIRE_THAT(error, Catch::Matchers::ContainsSubstring("file not found"));
    REQUIRE_FALSE(assets.acquire_effect("../x.json", error).valid());
}

// Every example effect in docs/effects.md (a fence marked "json effect") must load cleanly.
TEST_CASE("docs/effects.md: the example effects load with no errors or warnings", "[effects][docs]") {
    std::ifstream in(std::filesystem::path(ENGINE_SOURCE_DIR) / "docs" / "effects.md");
    REQUIRE(in);
    std::string line, block;
    bool inside = false;
    int count = 0;
    while (std::getline(in, line)) {
        if (!inside && line == "```json effect") {
            inside = true;
            block.clear();
        } else if (inside && line == "```") {
            inside = false;
            const auto r = fx::parse_effect(block, "docs/effects.md example " + std::to_string(++count), {});
            INFO(block);
            for (const auto& e : r.errors) INFO(e);
            for (const auto& w : r.warnings) INFO(w);
            REQUIRE(r.ok());
            REQUIRE(r.errors.empty());
            REQUIRE(r.warnings.empty());
        } else if (inside) {
            block += line + "\n";
        }
    }
    REQUIRE(count >= 8);
}

TEST_CASE("Effect file: mesh emitters, emit_from and collision shapes", "[effects]") {
    const auto r = fx::parse_effect(R"({ "emitters": [
        { "name": "surface", "shape": { "type": "mesh", "mesh": "Body", "normal_offset": 0.05 } },
        { "name": "from", "shape": { "type": "sphere" }, "emit_from": { "mesh": "Head", "normal_offset": 0.02 } },
        { "name": "plain", "emit_from": "mesh" },
        { "name": "back", "shape": { "type": "mesh" }, "emit_from": "shape",
          "collision": { "mode": "none", "shapes": true, "bounce": 0.6, "friction": 0.1 } },
        { "name": "bad", "emit_from": 3 } ] })",
                                    "effects/mesh.json", {});
    REQUIRE(r.ok());
    const fx::EffectDesc& d = *r.effect;
    const fx::EmitterDesc* surface = find_emitter(d, "surface");
    REQUIRE(surface->shape.type == fx::EmitterShape::Mesh);
    REQUIRE(surface->shape.mesh_name == "Body");
    REQUIRE(surface->shape.normal_offset == 0.05f);
    const fx::EmitterDesc* from = find_emitter(d, "from");
    REQUIRE(from->shape.type == fx::EmitterShape::Mesh);
    REQUIRE(from->shape.mesh_name == "Head");
    REQUIRE(from->shape.normal_offset == 0.02f);
    REQUIRE(find_emitter(d, "plain")->shape.type == fx::EmitterShape::Mesh);
    REQUIRE(find_emitter(d, "plain")->shape.mesh_name.empty());
    const fx::EmitterDesc* back = find_emitter(d, "back");
    REQUIRE(back->shape.type != fx::EmitterShape::Mesh);
    REQUIRE(back->collision.shapes);
    REQUIRE(back->collision.mode == fx::CollisionMode::None);
    REQUIRE(back->collision.bounce == 0.6f);
    REQUIRE_FALSE(find_emitter(d, "surface")->collision.shapes);
    REQUIRE(r.errors.size() == 1);  // "bad": emit_from must be "mesh", "shape" or an object
    REQUIRE(has_message(r.errors, "emitters[4].emit_from"));
}

TEST_CASE("Effect file: a custom flipbook image from the game folder", "[effects]") {
    test::TempGameFolder game;
    // A 4 x 2 atlas of 8 x 8 frames: each frame a different gray.
    std::vector<std::uint8_t> px(32 * 16 * 4);
    for (std::uint32_t y = 0; y < 16; ++y) {
        for (std::uint32_t x = 0; x < 32; ++x) {
            const std::uint8_t v = static_cast<std::uint8_t>(((y / 8) * 4 + x / 8) * 30);
            std::uint8_t* p = &px[(y * 32 + x) * 4];
            p[0] = p[1] = p[2] = v;
            p[3] = 255;
        }
    }
    std::string error;
    std::filesystem::create_directories(game.path() / "effects/textures");
    REQUIRE(write_png_rgba8(game.path() / "effects/textures/atlas.png", 32, 16, px.data(), 32 * 4, error));
    game.write("effects/custom.json", R"({ "emitters": [ { "name": "a",
        "render": { "texture": "effects/textures/atlas.png",
                    "flipbook": { "columns": 4, "rows": 2, "frame_rate": 8 } } },
        { "name": "b", "render": { "texture": "effects/textures/atlas.png" } } ] })");
    game.write("effects/missing.json", R"({ "emitters": [ { "render": { "texture": "effects/textures/nope.png" } } ] })");

    const auto r = fx::load_effect(game.path(), "effects/custom.json");
    REQUIRE(r.ok());
    REQUIRE(r.errors.empty());
    const fx::EmitterDesc* a = find_emitter(*r.effect, "a");
    REQUIRE(a->render.custom_texture);
    REQUIRE(a->render.custom_texture->width == 32);
    REQUIRE(a->render.custom_texture->height == 16);
    REQUIRE(a->render.custom_texture->rgba.size() == 32 * 16 * 4);
    REQUIRE(a->render.custom_texture->rgba[(8 * 32 + 8) * 4] == 150);  // frame 5
    REQUIRE(a->render.flipbook.columns == 4);
    REQUIRE(a->render.flipbook.rows == 2);
    REQUIRE(a->render.flipbook.frame_count == 8);
    REQUIRE(a->render.flipbook.frame_rate == 8.0f);
    // Both emitters share one decoded image (one layer of the GPU array).
    REQUIRE(find_emitter(*r.effect, "b")->render.custom_texture == a->render.custom_texture);

    // A missing file: an error, and the emitter keeps a built-in texture.
    const auto m = fx::load_effect(game.path(), "effects/missing.json");
    REQUIRE(m.ok());
    REQUIRE(has_message(m.errors, "nope.png"));
    REQUIRE_FALSE(m.effect->emitters[0].render.custom_texture);
}

// ---- write_effect ---------------------------------------------------------------------------------
namespace {

// The first difference between two descriptions ("" when they are the same), field by field, so a
// field write_effect forgets is caught (comparing the written text twice would not catch it).
std::string effect_difference(const fx::EffectDesc& a, const fx::EffectDesc& b) {
    std::string diff;
    auto check = [&](bool same, const std::string& what) {
        if (!same && diff.empty()) diff = what;
    };
    auto curve = [&](const fx::Curve& x, const fx::Curve& y, const std::string& what) {
        bool same = x.count == y.count;
        for (std::uint32_t i = 0; same && i < x.count; ++i) same = x.keys[i].t == y.keys[i].t && x.keys[i].value == y.keys[i].value;
        check(same, what);
    };
    auto gradient = [&](const fx::Gradient& x, const fx::Gradient& y, const std::string& what) {
        bool same = x.count == y.count;
        for (std::uint32_t i = 0; same && i < x.count; ++i) same = x.keys[i].t == y.keys[i].t && x.keys[i].color == y.keys[i].color;
        check(same, what);
    };
    check(a.name == b.name, "name");
    check(a.light.enabled == b.light.enabled && a.light.color == b.light.color && a.light.intensity == b.light.intensity &&
              a.light.radius == b.light.radius && a.light.flicker == b.light.flicker &&
              a.light.flicker_speed == b.light.flicker_speed && a.light.offset == b.light.offset,
          "light");
    check(a.emitters.size() == b.emitters.size(), "emitter count");
    for (std::size_t i = 0; diff.empty() && i < a.emitters.size(); ++i) {
        const fx::EmitterDesc& x = a.emitters[i];
        const fx::EmitterDesc& y = b.emitters[i];
        const std::string e = "emitters[" + std::to_string(i) + "] (" + x.name + ").";
        check(x.name == y.name, e + "name");
        check(x.local_space == y.local_space, e + "local_space");
        const fx::ShapeDesc &s = x.shape, &t = y.shape;
        check(s.type == t.type && s.radius == t.radius && s.thickness == t.thickness && s.angle_degrees == t.angle_degrees &&
                  s.box_half_extents == t.box_half_extents && s.offset == t.offset && s.mesh_name == t.mesh_name &&
                  s.normal_offset == t.normal_offset,
              e + "shape");
        const fx::SpawnDesc &p = x.spawn, &q = y.spawn;
        check(p.rate == q.rate && p.duration == q.duration && p.loop == q.loop && p.start_delay == q.start_delay &&
                  p.max_particles == q.max_particles && p.bursts.size() == q.bursts.size(),
              e + "spawn");
        for (std::size_t k = 0; k < std::min(p.bursts.size(), q.bursts.size()); ++k) {
            const fx::BurstDesc &u = p.bursts[k], &v = q.bursts[k];
            check(u.time == v.time && u.count == v.count && u.cycles == v.cycles && u.interval == v.interval, e + "spawn.bursts");
        }
        const fx::MotionDesc &m = x.motion, &n = y.motion;
        check(m.lifetime_min == n.lifetime_min && m.lifetime_max == n.lifetime_max && m.speed_min == n.speed_min &&
                  m.speed_max == n.speed_max && m.velocity == n.velocity && m.inherit_velocity == n.inherit_velocity &&
                  m.gravity == n.gravity && m.acceleration == n.acceleration && m.drag == n.drag && m.wind == n.wind &&
                  m.turbulence == n.turbulence && m.turbulence_frequency == n.turbulence_frequency &&
                  m.turbulence_speed == n.turbulence_speed,
              e + "motion");
        const fx::AppearanceDesc &ap = x.appearance, &aq = y.appearance;
        check(ap.size_min == aq.size_min && ap.size_max == aq.size_max && ap.rotation_min == aq.rotation_min &&
                  ap.rotation_max == aq.rotation_max && ap.spin_min == aq.spin_min && ap.spin_max == aq.spin_max &&
                  ap.emissive_intensity == aq.emissive_intensity && ap.emission == aq.emission &&
                  ap.color_variation == aq.color_variation,
              e + "appearance");
        gradient(ap.color, aq.color, e + "appearance.color");
        curve(ap.opacity, aq.opacity, e + "appearance.opacity");
        curve(ap.size, aq.size, e + "appearance.size_over_life");
        curve(ap.rotation, aq.rotation, e + "appearance.rotation_over_life");
        curve(ap.emissive, aq.emissive, e + "appearance.emissive");
        const fx::RenderDesc &r = x.render, &w = y.render;
        check(r.mode == w.mode && r.blend == w.blend && r.texture == w.texture && r.stretch == w.stretch &&
                  r.soft_fade == w.soft_fade && r.camera_fade == w.camera_fade && r.lighting == w.lighting &&
                  r.lit_wrap == w.lit_wrap && r.lit_translucency == w.lit_translucency && r.distortion == w.distortion &&
                  r.sort == w.sort && r.draw_order == w.draw_order,
              e + "render");
        check((r.custom_texture == nullptr) == (w.custom_texture == nullptr) &&
                  (!r.custom_texture || r.custom_texture->path == w.custom_texture->path),
              e + "render.texture (custom)");
        const fx::FlipbookDesc &f = r.flipbook, &g = w.flipbook;
        check(f.columns == g.columns && f.rows == g.rows && f.frame_count == g.frame_count && f.frame_rate == g.frame_rate &&
                  f.random_start == g.random_start && f.blend_frames == g.blend_frames,
              e + "render.flipbook");
        check(x.ribbon.points_per_second == y.ribbon.points_per_second && x.ribbon.width == y.ribbon.width &&
                  x.ribbon.lifetime == y.ribbon.lifetime && x.ribbon.min_distance == y.ribbon.min_distance,
              e + "ribbon");
        const fx::CollisionDesc &c = x.collision, &d = y.collision;
        check(c.mode == d.mode && c.bounce == d.bounce && c.friction == d.friction && c.kill == d.kill &&
                  c.splash_emitter == d.splash_emitter && c.splash_count == d.splash_count && c.shapes == d.shapes,
              e + "collision");
        check(x.camera_volume.enabled == y.camera_volume.enabled && x.camera_volume.half_extents == y.camera_volume.half_extents &&
                  x.camera_volume.height_offset == y.camera_volume.height_offset,
              e + "camera_volume");
    }
    return diff;
}

fx::EffectDesc round_trip(const fx::EffectDesc& d, std::vector<std::string>* problems = nullptr) {
    const std::string text = fx::write_effect(d);
    const auto r = fx::parse_effect(text, "effects/written.json", {});
    INFO(text);
    REQUIRE(r.ok());
    if (problems) {
        problems->insert(problems->end(), r.errors.begin(), r.errors.end());
        problems->insert(problems->end(), r.warnings.begin(), r.warnings.end());
    } else {
        REQUIRE(r.errors.empty());
        REQUIRE(r.warnings.empty());
    }
    return *r.effect;
}

}  // namespace

TEST_CASE("Effect file: write_effect reads back every built-in effect unchanged", "[effects]") {
    for (std::string_view name : fx::builtin_effect_names()) {
        INFO(name);
        const fx::EffectDesc original = *fx::builtin_effect(name);
        const fx::EffectDesc back = round_trip(original);
        REQUIRE(effect_difference(original, back).empty());
        // Writing again gives the same text.
        REQUIRE(fx::write_effect(back) == fx::write_effect(original));
    }
}

TEST_CASE("Effect file: write_effect reads back the example effects unchanged", "[effects]") {
    const std::filesystem::path root = std::filesystem::path(ENGINE_SOURCE_DIR) / "examples";
    std::size_t files = 0;
    for (const auto& game : std::filesystem::directory_iterator(root)) {
        const std::filesystem::path dir = game.path() / "effects";
        if (!std::filesystem::is_directory(dir)) continue;
        for (const auto& f : std::filesystem::directory_iterator(dir)) {
            if (f.path().extension() != ".json") continue;
            const std::string rel = "effects/" + f.path().filename().string();
            INFO(f.path().string());
            // Parsed without reading the textures' pixels (the written file names them by path).
            std::ifstream in(f.path());
            const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            const auto r = fx::parse_effect(text, rel, game.path());
            REQUIRE(r.ok());
            const fx::EffectDesc back = round_trip(*r.effect);
            REQUIRE(effect_difference(*r.effect, back).empty());
            ++files;
        }
    }
    REQUIRE(files > 0);
}

TEST_CASE("Effect file: write_effect covers every field", "[effects]") {
    fx::EffectDesc d;
    d.name = "everything";
    d.light.enabled = true;
    d.light.color = {0.2f, 0.4f, 1.0f};
    d.light.intensity = 12.5f;
    d.light.radius = 3.0f;
    d.light.flicker = 0.1f;
    d.light.flicker_speed = 4.0f;
    d.light.offset = {0.0f, 1.0f, 0.0f};
    fx::EmitterDesc a;
    a.name = "a";
    a.local_space = true;
    a.shape = {fx::EmitterShape::Box, 0.3f, 0.5f, 40.0f, {1.0f, 2.0f, 3.0f}, {0.1f, 0.2f, 0.3f}, "", 0.01f};
    a.spawn.rate = 0.0f;
    a.spawn.bursts = {{0.0f, 30, 1, 1.0f}, {0.5f, 5, 0, 0.25f}};
    a.spawn.duration = 2.0f;
    a.spawn.loop = false;
    a.spawn.start_delay = 0.1f;
    a.spawn.max_particles = 64;
    a.motion = {0.5f, 0.75f, -1.0f, 3.0f, {0, 1, 0}, 0.5f, -0.2f, {1, 0, 0}, 0.3f, 0.4f, 1.5f, 2.0f, 0.7f};
    a.appearance.size_min = a.appearance.size_max = 0.25f;
    a.appearance.rotation_min = -30.0f;
    a.appearance.rotation_max = 30.0f;
    a.appearance.spin_min = -90.0f;
    a.appearance.spin_max = 90.0f;
    a.appearance.color = fx::Gradient::from({{0.0f, {2.0f, 1.0f, 0.5f}}, {1.0f, {0.0f, 0.0f, 0.0f}}});
    a.appearance.opacity = fx::Curve::from({{0.0f, 0.0f}, {0.1f, 1.0f}, {1.0f, 0.0f}});
    a.appearance.size = fx::Curve::constant(2.0f);
    a.appearance.rotation = fx::Curve::from({{0.0f, 0.0f}, {1.0f, 180.0f}});
    a.appearance.emissive = fx::Curve::from({{0.5f, 3.0f}});  // one key not at 0: written as a list
    a.appearance.emissive_intensity = 4.0f;
    a.appearance.emission = 0.5f;
    a.appearance.color_variation = 0.2f;
    a.render.mode = fx::RenderMode::Stretched;
    a.render.blend = fx::BlendMode::Premultiplied;
    a.render.texture = fx::BuiltinTexture::Smoke;
    a.render.flipbook = {4, 4, 12, 24.0f, true, false};
    a.render.stretch = 0.1f;
    a.render.soft_fade = 0.0f;
    a.render.camera_fade = 1.0f;
    a.render.lighting = fx::LightingMode::Lit;
    a.render.lit_wrap = 0.2f;
    a.render.lit_translucency = 0.6f;
    a.render.distortion = 1.5f;
    a.render.sort = false;
    a.render.draw_order = 3;
    a.ribbon = {30.0f, 0.2f, 1.0f, 0.05f};
    a.collision = {fx::CollisionMode::HeightMap, 0.1f, 0.9f, true, 1, 3, true};
    a.camera_volume = {true, {4.0f, 5.0f, 6.0f}, 2.0f};
    fx::EmitterDesc b;
    b.name = "b";
    b.shape.type = fx::EmitterShape::Mesh;
    b.shape.mesh_name = "Body";
    b.shape.normal_offset = 0.05f;
    b.shape.box_half_extents = glm::vec3(2.0f);
    b.render.texture = fx::BuiltinTexture::Trail;
    auto tex = std::make_shared<fx::TextureImage>();
    tex->path = "effects/textures/atlas.png";
    b.render.custom_texture = tex;
    b.camera_volume.enabled = false;
    b.camera_volume.height_offset = 9.0f;  // off but changed: written with "enabled": false
    d.emitters = {a, b};
    fx::EffectDesc back = round_trip(d);
    // The custom texture is a path; the built-in under it is not written (it is not used).
    back.emitters[1].render.texture = fx::BuiltinTexture::Trail;
    REQUIRE(effect_difference(d, back).empty());
    REQUIRE(back.emitters[0].collision.splash_emitter == 1);
    REQUIRE(fx::write_effect(d).find("\"splash_emitter\": \"b\"") != std::string::npos);  // by name
}

TEST_CASE("Effect file: write_effect keeps the file short", "[effects]") {
    fx::EffectDesc d;
    d.name = "small";
    fx::EmitterDesc e;
    e.name = "puff";
    e.spawn.rate = 25.0f;
    e.motion.acceleration = {0.0f, 1.6f, 0.0f};
    d.emitters.push_back(e);
    const std::string text = fx::write_effect(d);
    INFO(text);
    // Defaults are left out; whole numbers are integers; short lists stay on one line.
    REQUIRE(text.find("max_particles") == std::string::npos);
    REQUIRE(text.find("\"rate\": 25 ") != std::string::npos);
    REQUIRE(text.find("[0, 1.6, 0]") != std::string::npos);
    REQUIRE(text.find("light") == std::string::npos);
    REQUIRE(round_trip(d).emitters[0].spawn.rate == 25.0f);
}
