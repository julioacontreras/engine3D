#include "core/CommandLine.h"

#include <charconv>
#include <format>

namespace engine {
namespace {

std::optional<log::Level> parse_level(std::string_view s) {
    if (s == "trace") return log::Level::Trace;
    if (s == "debug") return log::Level::Debug;
    if (s == "info") return log::Level::Info;
    if (s == "warn") return log::Level::Warn;
    if (s == "error") return log::Level::Error;
    if (s == "critical") return log::Level::Critical;
    if (s == "off") return log::Level::Off;
    return std::nullopt;
}

// Splits "--name=value" into name and value; plain "--name" yields no value.
struct Flag {
    std::string_view name;
    std::optional<std::string_view> value;
};

Flag split_flag(std::string_view arg) {
    const auto eq = arg.find('=');
    if (eq == std::string_view::npos) return {arg, std::nullopt};
    return {arg.substr(0, eq), arg.substr(eq + 1)};
}

}  // namespace

CommandLineResult parse_command_line(int argc, const char* const* argv) {
    CommandLineResult result;
    CommandLineOptions& opt = result.options;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            opt.show_help = true;
            continue;
        }
        if (arg.starts_with("--")) {
            Flag flag = split_flag(arg);
            auto take_value = [&]() -> std::optional<std::string_view> {
                if (flag.value) return flag.value;
                if (i + 1 < argc) return std::string_view{argv[++i]};
                return std::nullopt;
            };
            if (flag.name == "--frames") {
                const auto value = take_value();
                if (!value) {
                    result.error = "--frames needs a value";
                    return result;
                }
                std::uint64_t n = 0;
                const auto [ptr, ec] = std::from_chars(value->data(), value->data() + value->size(), n);
                if (ec != std::errc{} || ptr != value->data() + value->size() || n == 0) {
                    result.error = std::format("--frames expects a positive integer, got '{}'", *value);
                    return result;
                }
                opt.max_frames = n;
            } else if (flag.name == "--screenshot") {
                const auto value = take_value();
                if (!value || value->empty()) {
                    result.error = "--screenshot needs a file path";
                    return result;
                }
                opt.screenshot_path = std::string(*value);
            } else if (flag.name == "--no-frame-limit") {
                if (flag.value) {
                    result.error = "--no-frame-limit takes no value";
                    return result;
                }
                opt.no_frame_limit = true;
            } else if (flag.name == "--log-level") {
                const auto value = take_value();
                const auto level = value ? parse_level(*value) : std::nullopt;
                if (!level) {
                    result.error = "--log-level expects one of trace, debug, info, warn, error, critical, off";
                    return result;
                }
                opt.log_level = level;
            } else {
                result.error = std::format("unknown option '{}'", arg);
                return result;
            }
            continue;
        }
        if (!opt.game_folder.empty()) {
            result.error = std::format("only one game folder can be given (got '{}' and '{}')", opt.game_folder, arg);
            return result;
        }
        opt.game_folder = std::string(arg);
    }
    if (!opt.screenshot_path.empty() && opt.max_frames == 0 && !opt.show_help) {
        result.error = "--screenshot needs --frames N (the last of the N frames is saved)";
    }
    return result;
}

std::string_view command_line_usage() {
    return "usage: engine [game-folder] [options]\n"
           "  game-folder          folder with game.json (defaults are used if omitted)\n"
           "  --frames N           run N frames, then exit with code 0\n"
           "  --screenshot PATH    with --frames: save the last frame (with the debug overlay) as PNG\n"
           "  --log-level LEVEL    trace, debug, info, warn, error, critical or off\n"
           "  --no-frame-limit     for measurements: turn off the frame limiter and vsync (frames run as fast as possible)\n"
           "  -h, --help           show this help\n";
}

}  // namespace engine
