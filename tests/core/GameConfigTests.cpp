#include <catch2/catch_test_macros.hpp>
#include <array>

#include "core/GameConfig.h"

using namespace engine;

TEST_CASE("Reads name, window title and size", "[gameconfig]") {
    const auto r = parse_game_config(R"({
        "name": "Hello",
        "start_scene": "scenes/main.json",
        "window": { "title": "Hello Engine", "width": 1600, "height": 900 },
        "settings": { "vsync": true, "list": [1, 2.5, -3e2, null, "x"] }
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

TEST_CASE("preview_model is read as a string (temporary Phase 2 key)", "[gameconfig]") {
    auto r = parse_game_config(R"({ "preview_model": "assets/Bottle/Bottle.glb" })");
    REQUIRE(r.ok());
    REQUIRE(r.warnings.empty());
    REQUIRE(r.config.preview_model == "assets/Bottle/Bottle.glb");

    r = parse_game_config(R"({ "preview_model": 3 })");
    REQUIRE(r.ok());
    REQUIRE(r.warnings.size() == 1);
    REQUIRE(r.config.preview_model.empty());

    r = parse_game_config("{}");
    REQUIRE(r.config.preview_model.empty());
}

TEST_CASE("environment is read as a string (temporary Phase 3 key)", "[gameconfig]") {
    auto r = parse_game_config(R"({ "environment": "assets/sky.hdr" })");
    REQUIRE(r.ok());
    REQUIRE(r.warnings.empty());
    REQUIRE(r.config.environment == "assets/sky.hdr");

    r = parse_game_config(R"({ "environment": "a.hdr", "environment_rotation": -75.5 })");
    REQUIRE(r.warnings.empty());
    REQUIRE(r.config.environment_rotation_degrees == -75.5f);
    r = parse_game_config(R"({ "environment_rotation": "x" })");
    REQUIRE(r.warnings.size() == 1);
    REQUIRE(r.config.environment_rotation_degrees == 0.0f);

    r = parse_game_config(R"({ "environment": "" })");
    REQUIRE(r.ok());
    REQUIRE(r.warnings.size() == 1);
    REQUIRE(r.config.environment.empty());
}

TEST_CASE("camera position, target and exposure (temporary Phase 3 key)", "[gameconfig]") {
    auto r = parse_game_config(R"({ "camera": { "position": [1, 2.5, -3], "target": [0, 1, 0], "exposure": -1.5 } })");
    REQUIRE(r.ok());
    REQUIRE(r.warnings.empty());
    REQUIRE(r.config.camera.has_value());
    REQUIRE(r.config.camera->position == std::array<float, 3>{1.0f, 2.5f, -3.0f});
    REQUIRE(r.config.camera->target == std::array<float, 3>{0.0f, 1.0f, 0.0f});
    REQUIRE(r.config.exposure_ev == -1.5f);

    // Exposure alone is fine; position without target is not.
    r = parse_game_config(R"({ "camera": { "exposure": 2 } })");
    REQUIRE(r.warnings.empty());
    REQUIRE_FALSE(r.config.camera.has_value());
    REQUIRE(r.config.exposure_ev == 2.0f);

    r = parse_game_config(R"({ "camera": { "position": [1, 2, 3] } })");
    REQUIRE(r.warnings.size() == 1);
    REQUIRE_FALSE(r.config.camera.has_value());

    r = parse_game_config(R"({ "camera": { "position": [1, 2], "target": [0, 0, 0], "exposure": "x" } })");
    REQUIRE(r.warnings.size() == 2);
    REQUIRE_FALSE(r.config.camera.has_value());
    REQUIRE_FALSE(r.config.exposure_ev.has_value());

    r = parse_game_config(R"({ "camera": { "position": [1, 1, 1], "target": [1, 1, 1] } })");
    REQUIRE(r.warnings.size() == 1);
    REQUIRE_FALSE(r.config.camera.has_value());

    r = parse_game_config(R"({ "camera": 5 })");
    REQUIRE(r.warnings.size() == 1);
}
