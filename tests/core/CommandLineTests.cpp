#include <catch2/catch_test_macros.hpp>

#include <array>

#include "core/CommandLine.h"

using namespace engine;

template <std::size_t N>
static CommandLineResult parse(const std::array<const char*, N>& args) {
    return parse_command_line(static_cast<int>(N), args.data());
}

TEST_CASE("No arguments means defaults", "[cli]") {
    const auto r = parse(std::array{"engine"});
    REQUIRE(r.ok());
    REQUIRE(r.options.game_folder.empty());
    REQUIRE(r.options.max_frames == 0);
    REQUIRE_FALSE(r.options.log_level.has_value());
}

TEST_CASE("Game folder and --frames in either order and form", "[cli]") {
    auto r = parse(std::array{"engine", "examples/hello", "--frames", "120"});
    REQUIRE(r.ok());
    REQUIRE(r.options.game_folder == "examples/hello");
    REQUIRE(r.options.max_frames == 120);

    r = parse(std::array{"engine", "--frames=5", "game"});
    REQUIRE(r.ok());
    REQUIRE(r.options.max_frames == 5);
    REQUIRE(r.options.game_folder == "game");
}

TEST_CASE("Bad command lines are rejected with a message", "[cli]") {
    REQUIRE_FALSE(parse(std::array{"engine", "--frames"}).ok());
    REQUIRE_FALSE(parse(std::array{"engine", "--frames", "abc"}).ok());
    REQUIRE_FALSE(parse(std::array{"engine", "--frames", "0"}).ok());
    REQUIRE_FALSE(parse(std::array{"engine", "--frames", "-3"}).ok());
    REQUIRE_FALSE(parse(std::array{"engine", "--bogus"}).ok());
    REQUIRE_FALSE(parse(std::array{"engine", "a", "b"}).ok());
    REQUIRE_FALSE(parse(std::array{"engine", "--log-level", "loud"}).ok());
}

TEST_CASE("Log level and help options", "[cli]") {
    auto r = parse(std::array{"engine", "--log-level", "debug"});
    REQUIRE(r.ok());
    REQUIRE(r.options.log_level == log::Level::Debug);
    r = parse(std::array{"engine", "-h"});
    REQUIRE(r.ok());
    REQUIRE(r.options.show_help);
}

TEST_CASE("Screenshot option takes a path and needs --frames", "[cli]") {
    auto r = parse(std::array{"engine", "game", "--frames", "10", "--screenshot", "out.png"});
    REQUIRE(r.ok());
    REQUIRE(r.options.screenshot_path == "out.png");
    REQUIRE(r.options.max_frames == 10);

    r = parse(std::array{"engine", "--screenshot=shot.png", "--frames=3"});
    REQUIRE(r.ok());
    REQUIRE(r.options.screenshot_path == "shot.png");

    REQUIRE_FALSE(parse(std::array{"engine", "--screenshot", "out.png"}).ok());
    REQUIRE_FALSE(parse(std::array{"engine", "--frames", "3", "--screenshot"}).ok());
}

TEST_CASE("The no-frame-limit flag takes no value and is in the usage text", "[cli]") {
    auto r = parse(std::array{"engine", "game", "--no-frame-limit", "--frames", "30"});
    REQUIRE(r.ok());
    REQUIRE(r.options.no_frame_limit);
    REQUIRE(r.options.max_frames == 30);
    REQUIRE_FALSE(parse(std::array{"engine", "game"}).options.no_frame_limit);
    REQUIRE_FALSE(parse(std::array{"engine", "--no-frame-limit=1"}).ok());
    REQUIRE(command_line_usage().find("--no-frame-limit") != std::string_view::npos);
}
