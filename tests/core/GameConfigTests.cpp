#include <catch2/catch_test_macros.hpp>
#include <string>

#include "core/GameConfig.h"

using namespace engine;

TEST_CASE("Reads name, window title and size", "[gameconfig]") {
    const auto r = parse_game_config(R"({
        "name": "Hello",
        "start_scene": "scenes/main.json",
        "window": { "title": "Hello Engine", "width": 1600, "height": 900 },
        "render": { "anti_aliasing": "upscaler", "render_scale": 0.5, "vsync": false, "lod_bias": 1.5 }
    })");
    REQUIRE(r.ok());
    REQUIRE(r.warnings.empty());
    REQUIRE(r.config.name == "Hello");
    REQUIRE(r.config.window_title == "Hello Engine");
    REQUIRE(r.config.window_width == 1600);
    REQUIRE(r.config.window_height == 900);
    REQUIRE(r.name_from_file);
    REQUIRE(r.title_from_file);
    REQUIRE(r.size_from_file);
    REQUIRE(r.config.start_scene == "scenes/main.json");
    REQUIRE(r.config.anti_aliasing == GameConfig::AntiAliasing::Upscaler);
    REQUIRE(r.config.render_scale == 0.5f);
    REQUIRE(r.config.lod_bias == 1.5f);
    REQUIRE_FALSE(r.config.vsync);
    REQUIRE(r.config.show_debug_overlay);
}

TEST_CASE("render.show_debug_overlay: default, value and bad value", "[gameconfig]") {
    auto r = parse_game_config("{}");
    REQUIRE(r.config.show_debug_overlay);
    r = parse_game_config(R"({ "render": { "show_debug_overlay": false } })");
    REQUIRE(r.ok());
    REQUIRE(r.warnings.empty());
    REQUIRE_FALSE(r.config.show_debug_overlay);
    r = parse_game_config(R"({ "render": { "show_debug_overlay": "no" } })");
    REQUIRE(r.warnings.size() == 1);
    REQUIRE(r.warnings[0].starts_with("render.show_debug_overlay: "));
    REQUIRE(r.config.show_debug_overlay);
}

TEST_CASE("Missing fields fall back to defaults; the title falls back to the name", "[gameconfig]") {
    const GameConfig defaults;
    auto r = parse_game_config("{}");
    REQUIRE(r.ok());
    REQUIRE(r.config.window_title == defaults.window_title);
    REQUIRE(r.config.window_width == defaults.window_width);
    REQUIRE_FALSE(r.title_from_file);

    r = parse_game_config(R"({"name": "Only Name"})");
    REQUIRE(r.config.window_title == "Only Name");
    REQUIRE(r.title_from_file);
    REQUIRE_FALSE(r.size_from_file);
}

TEST_CASE("Bad values warn and use defaults", "[gameconfig]") {
    const GameConfig defaults;
    auto r = parse_game_config(R"({"window": {"width": 10.5, "height": 720}})");
    REQUIRE(r.ok());
    REQUIRE_FALSE(r.size_from_file);
    REQUIRE(r.config.window_width == defaults.window_width);
    REQUIRE(r.warnings.size() == 2);  // bad width + incomplete pair

    r = parse_game_config(R"({"window": {"width": 100000, "height": 720}})");
    REQUIRE_FALSE(r.size_from_file);

    r = parse_game_config(R"({"name": 3, "window": "big"})");
    REQUIRE(r.ok());
    REQUIRE(r.config.name == defaults.name);
    REQUIRE(r.warnings.size() == 2);
}

TEST_CASE("String escapes are decoded", "[gameconfig]") {
    const auto r = parse_game_config(R"({"name": "a\"b\\cé😀"})");
    REQUIRE(r.ok());
    REQUIRE(r.config.name == "a\"b\\c\xC3\xA9\xF0\x9F\x98\x80");
}

TEST_CASE("Invalid JSON is reported with a position", "[gameconfig]") {
    for (const char* bad : {"", "{", R"({"name": })", R"({"name": "x",})", R"({name: "x"})", "[1, 2]",
                            R"({"a": 01})", R"({"a": tru})", R"({"a": "x"} extra)", R"({"a": "\ud800"})"}) {
        const auto r = parse_game_config(bad);
        INFO(bad);
        REQUIRE_FALSE(r.ok());
        REQUIRE(r.config.name == GameConfig{}.name);
    }
    const auto r = parse_game_config("{\n  \"name\": ,\n}");
    REQUIRE(r.error.starts_with("line 2"));
}

TEST_CASE("Render settings: defaults, values and bad values", "[gameconfig]") {
    auto r = parse_game_config("{}");
    REQUIRE(r.config.anti_aliasing == GameConfig::AntiAliasing::Default);
    REQUIRE_FALSE(r.config.render_scale.has_value());
    REQUIRE(r.config.vsync);
    REQUIRE(r.config.start_scene.empty());

    r = parse_game_config(R"({ "render": { "anti_aliasing": "taa" } })");
    REQUIRE(r.warnings.empty());
    REQUIRE(r.config.anti_aliasing == GameConfig::AntiAliasing::Taa);
    r = parse_game_config(R"({ "render": { "anti_aliasing": "off" } })");
    REQUIRE(r.config.anti_aliasing == GameConfig::AntiAliasing::Off);

    r = parse_game_config(R"({ "render": { "anti_aliasing": "fxaa", "render_scale": 2, "vsync": "yes" } })");
    REQUIRE(r.ok());
    REQUIRE(r.warnings.size() == 3);
    REQUIRE(r.warnings[0].starts_with("render.anti_aliasing: "));
    REQUIRE(r.warnings[1].starts_with("render.render_scale: "));
    REQUIRE(r.warnings[2].starts_with("render.vsync: "));
    REQUIRE(r.config.anti_aliasing == GameConfig::AntiAliasing::Default);
    REQUIRE_FALSE(r.config.render_scale.has_value());
    REQUIRE(r.config.vsync);

    r = parse_game_config(R"({ "render": 1, "start_scene": "" })");
    REQUIRE(r.warnings.size() == 2);
    REQUIRE(r.config.start_scene.empty());
}

TEST_CASE("Unknown keys warn with their key path", "[gameconfig]") {
    const auto r = parse_game_config(R"({ "nmae": "x", "window": { "titel": "y" } })");
    REQUIRE(r.ok());
    REQUIRE(r.warnings.size() == 2);
    REQUIRE(r.warnings[0].starts_with("nmae: unknown key"));
    REQUIRE(r.warnings[1].starts_with("window.titel: unknown key"));
}

TEST_CASE("Removed Phase 2-3 keys warn and are ignored", "[gameconfig]") {
    const auto r = parse_game_config(
        R"({ "preview_model": "a.glb", "environment": "b.hdr", "environment_rotation": 3, "camera": {} })");
    REQUIRE(r.ok());
    REQUIRE(r.warnings.size() == 4);
    for (const auto& w : r.warnings) REQUIRE(w.find("removed") != std::string::npos);
}

TEST_CASE("render.present_rate and render.taa_render_scale", "[gameconfig]") {
    auto r = parse_game_config("{}");
    REQUIRE(r.config.present_rate == GameConfig::PresentRate::Default);
    REQUIRE_FALSE(r.config.taa_render_scale.has_value());

    r = parse_game_config(R"({ "render": { "present_rate": "auto", "taa_render_scale": 0.8 } })");
    REQUIRE(r.warnings.empty());
    REQUIRE(r.config.present_rate == GameConfig::PresentRate::Auto);
    REQUIRE(r.config.taa_render_scale == 0.8f);

    r = parse_game_config(R"({ "render": { "present_rate": "display" } })");
    REQUIRE(r.config.present_rate == GameConfig::PresentRate::Display);

    r = parse_game_config(R"({ "render": { "present_rate": 60 } })");
    REQUIRE(r.warnings.empty());
    REQUIRE(r.config.present_rate == GameConfig::PresentRate::Fixed);
    REQUIRE(r.config.present_fixed_hz == 60.0);

    r = parse_game_config(R"({ "render": { "present_rate": "fast", "taa_render_scale": 0.2 } })");
    REQUIRE(r.warnings.size() == 2);
    REQUIRE(r.config.present_rate == GameConfig::PresentRate::Default);
    REQUIRE_FALSE(r.config.taa_render_scale.has_value());
}

TEST_CASE("render.quality picks the render quality preset", "[gameconfig]") {
    auto r = parse_game_config(R"({ "render": {} })");
    REQUIRE(r.config.quality == GameConfig::Quality::Default);
    r = parse_game_config(R"({ "render": { "quality": "low" } })");
    REQUIRE(r.warnings.empty());
    REQUIRE(r.config.quality == GameConfig::Quality::Low);
    r = parse_game_config(R"({ "render": { "quality": "high" } })");
    REQUIRE(r.config.quality == GameConfig::Quality::High);
    r = parse_game_config(R"({ "render": { "quality": "ultra" } })");
    REQUIRE(r.config.quality == GameConfig::Quality::Default);
    REQUIRE(r.warnings.size() == 1);
}
