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
