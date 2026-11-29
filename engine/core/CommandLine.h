#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "core/Log.h"

namespace engine {

// Parsed command line of the `engine` executable:
//
//   engine [game-folder] [--frames N] [--screenshot PATH.png] [--log-level LEVEL] [--no-frame-limit] [--help]
struct CommandLineOptions {
    std::string game_folder;            // empty = run with defaults
    std::uint64_t max_frames = 0;       // 0 = run until the window closes
    std::string screenshot_path;        // non-empty: save the last frame as PNG (needs --frames)
    std::optional<log::Level> log_level;
    bool no_frame_limit = false;        // measurements: no frame limiter and no vsync
    bool show_help = false;
};

struct CommandLineResult {
    CommandLineOptions options;
    std::string error;  // empty on success
    bool ok() const { return error.empty(); }
};

CommandLineResult parse_command_line(int argc, const char* const* argv);

std::string_view command_line_usage();

}  // namespace engine
