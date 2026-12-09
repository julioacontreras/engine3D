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

TEST_CASE("Backend option selects metal or vulkan", "[cli]") {
    auto r = parse(std::array{"engine", "game", "--backend", "vulkan"});
    REQUIRE(r.ok());
    REQUIRE(r.options.backend == "vulkan");
    r = parse(std::array{"engine", "--backend=metal"});
    REQUIRE(r.ok());
    REQUIRE(r.options.backend == "metal");
    REQUIRE(parse(std::array{"engine"}).options.backend.empty());  // ENGINE_BACKEND or the platform default
    REQUIRE_FALSE(parse(std::array{"engine", "--backend", "d3d12"}).ok());
    REQUIRE_FALSE(parse(std::array{"engine", "--backend"}).ok());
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

TEST_CASE("Run modes: --frames alone opens a quiet window, interactive runs do not", "[cli]") {
    auto r = parse(std::array{"engine", "game"});
    REQUIRE(r.ok());
    REQUIRE_FALSE(r.options.quiet_window());
    REQUIRE_FALSE(r.options.headless);
    REQUIRE(r.options.effective_fixed_dt() == 0.0);

    r = parse(std::array{"engine", "game", "--frames", "10"});
    REQUIRE(r.ok());
    REQUIRE(r.options.quiet_window());

    r = parse(std::array{"engine", "game", "--background"});
    REQUIRE(r.ok());
    REQUIRE(r.options.quiet_window());

    r = parse(std::array{"engine", "game", "--frames", "10", "--foreground"});
    REQUIRE(r.ok());
    REQUIRE_FALSE(r.options.quiet_window());

    REQUIRE_FALSE(parse(std::array{"engine", "--background", "--foreground"}).ok());
    REQUIRE_FALSE(parse(std::array{"engine", "--background=1"}).ok());
}

TEST_CASE("Headless runs: defaults, --size and the fixed time step", "[cli]") {
    auto r = parse(std::array{"engine", "game", "--headless", "--frames", "120", "--screenshot", "a.png"});
    REQUIRE(r.ok());
    REQUIRE(r.options.headless);
    REQUIRE_FALSE(r.options.quiet_window());
    REQUIRE(r.options.headless_width() == 2560);
    REQUIRE(r.options.headless_height() == 1440);
    REQUIRE(r.options.effective_fixed_dt() == 1.0 / 60.0);

    r = parse(std::array{"engine", "--headless", "--frames=5", "--size", "1920x1080", "--fixed-dt", "1/30"});
    REQUIRE(r.ok());
    REQUIRE(r.options.headless_width() == 1920);
    REQUIRE(r.options.headless_height() == 1080);
    REQUIRE(r.options.effective_fixed_dt() == 1.0 / 30.0);

    r = parse(std::array{"engine", "--headless", "--frames=5", "--size=640x360"});
    REQUIRE(r.ok());
    REQUIRE(r.options.headless_width() == 640);

    REQUIRE_FALSE(parse(std::array{"engine", "--headless"}).ok());  // needs --frames
    REQUIRE_FALSE(parse(std::array{"engine", "--headless", "--frames", "5", "--background"}).ok());
    REQUIRE_FALSE(parse(std::array{"engine", "--frames", "5", "--size", "800x600"}).ok());  // needs --headless
    REQUIRE_FALSE(parse(std::array{"engine", "--headless", "--frames", "5", "--size", "800"}).ok());
    REQUIRE_FALSE(parse(std::array{"engine", "--headless", "--frames", "5", "--size", "8x8"}).ok());
    REQUIRE_FALSE(parse(std::array{"engine", "--headless", "--frames", "5", "--size", "axb"}).ok());
    REQUIRE_FALSE(parse(std::array{"engine", "--headless=yes", "--frames", "5"}).ok());
    REQUIRE(command_line_usage().find("--headless") != std::string_view::npos);
}

TEST_CASE("The fixed-dt option accepts fractions, seconds and milliseconds", "[cli]") {
    REQUIRE(parse_frame_duration("1/60") == 1.0 / 60.0);
    REQUIRE(parse_frame_duration("0.02") == 0.02);
    REQUIRE(parse_frame_duration("16.6ms") == 16.6 / 1000.0);
    REQUIRE_FALSE(parse_frame_duration("0").has_value());
    REQUIRE_FALSE(parse_frame_duration("-1").has_value());
    REQUIRE_FALSE(parse_frame_duration("1/0").has_value());
    REQUIRE_FALSE(parse_frame_duration("1").has_value());  // more than 0.25 s
    REQUIRE_FALSE(parse_frame_duration("abc").has_value());
    REQUIRE_FALSE(parse_frame_duration("").has_value());

    auto r = parse(std::array{"engine", "game", "--frames", "3", "--fixed-dt", "0.01"});
    REQUIRE(r.ok());
    REQUIRE(r.options.effective_fixed_dt() == 0.01);  // with a window too
    REQUIRE_FALSE(parse(std::array{"engine", "--fixed-dt", "fast"}).ok());
}
