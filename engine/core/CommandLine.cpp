#include "core/CommandLine.h"

#include <charconv>
#include <cmath>
#include <cstdlib>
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

// A finite non-negative decimal number covering all of `s` ("60", "0.0166", "1e-2").
std::optional<double> parse_number(std::string_view s) {
    if (s.empty() || s.size() > 31 || s.front() == '-' || s.front() == '+') return std::nullopt;
    char buf[32];
    s.copy(buf, s.size());
    buf[s.size()] = '\0';
    char* end = nullptr;
    const double v = std::strtod(buf, &end);
    if (end != buf + s.size() || !std::isfinite(v)) return std::nullopt;
    return v;
}

std::optional<std::uint32_t> parse_u32(std::string_view s) {
    std::uint32_t n = 0;
    const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), n);
    if (s.empty() || ec != std::errc{} || ptr != s.data() + s.size()) return std::nullopt;
    return n;
}

}  // namespace

std::optional<double> parse_frame_duration(std::string_view text) {
    std::optional<double> seconds;
    if (const auto slash = text.find('/'); slash != std::string_view::npos) {
        const auto num = parse_number(text.substr(0, slash));
        const auto den = parse_number(text.substr(slash + 1));
        if (num && den && *den > 0.0) seconds = *num / *den;
    } else if (text.ends_with("ms")) {
        if (const auto ms = parse_number(text.substr(0, text.size() - 2))) seconds = *ms / 1000.0;
    } else {
        seconds = parse_number(text);
    }
    if (!seconds || !(*seconds > 0.0) || *seconds > 0.25) return std::nullopt;
    return seconds;
}

std::optional<std::pair<std::uint32_t, std::uint32_t>> parse_size(std::string_view text) {
    const auto x = text.find('x');
    if (x == std::string_view::npos) return std::nullopt;
    const auto w = parse_u32(text.substr(0, x));
    const auto h = parse_u32(text.substr(x + 1));
    constexpr std::uint32_t kMin = 16, kMax = 16384;
    if (!w || !h || *w < kMin || *h < kMin || *w > kMax || *h > kMax) return std::nullopt;
    return std::pair{*w, *h};
}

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
            } else if (flag.name == "--mute") {
                if (flag.value) {
                    result.error = "--mute takes no value";
                    return result;
                }
                opt.mute = true;
            } else if (flag.name == "--headless" || flag.name == "--background" || flag.name == "--foreground") {
                if (flag.value) {
                    result.error = std::format("{} takes no value", flag.name);
                    return result;
                }
                if (flag.name == "--headless") opt.headless = true;
                if (flag.name == "--background") opt.background = true;
                if (flag.name == "--foreground") opt.foreground = true;
            } else if (flag.name == "--size") {
                const auto value = take_value();
                const auto size = value ? parse_size(*value) : std::nullopt;
                if (!size) {
                    result.error = "--size expects WIDTHxHEIGHT in pixels, e.g. 2560x1440 (16 to 16384 each)";
                    return result;
                }
                opt.width = size->first;
                opt.height = size->second;
            } else if (flag.name == "--fixed-dt") {
                const auto value = take_value();
                const auto dt = value ? parse_frame_duration(*value) : std::nullopt;
                if (!dt) {
                    result.error = "--fixed-dt expects seconds per frame, e.g. 1/60, 0.02 or 16.6ms (at most 0.25 s)";
                    return result;
                }
                opt.fixed_dt = *dt;
            } else if (flag.name == "--scene") {
                const auto value = take_value();
                if (!value || value->empty()) {
                    result.error = "--scene needs a scene file in the game, e.g. scenes/main.json";
                    return result;
                }
                opt.scene = std::string(*value);
            } else if (flag.name == "--editor") {
                opt.editor = true;
            } else if (flag.name == "--bake-lighting") {
                opt.bake_lighting = true;
            } else if (flag.name == "--quality") {
                const auto value = take_value();
                if (!value || (*value != "low" && *value != "medium" && *value != "high")) {
                    result.error = "--quality expects low, medium or high";
                    return result;
                }
                opt.quality = std::string(*value);
            } else if (flag.name == "--backend") {
                const auto value = take_value();
                if (!value || (*value != "metal" && *value != "vulkan")) {
                    result.error = "--backend expects metal or vulkan";
                    return result;
                }
                opt.backend = std::string(*value);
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
    if (opt.show_help) return result;
    if (opt.editor && opt.bake_lighting) {
        result.error = "--editor and --bake-lighting exclude each other";
        return result;
    }
    if (opt.bake_lighting) {
        // A bake is a headless run that ends when the bake is written.
        if (opt.background || opt.foreground) {
            result.error = "--bake-lighting runs headless: --background and --foreground do not apply";
            return result;
        }
        if (opt.game_folder.empty()) {
            result.error = "--bake-lighting needs a game folder";
            return result;
        }
        opt.headless = true;
        if (opt.max_frames == 0) opt.max_frames = 1;
    }
    if (!opt.screenshot_path.empty() && opt.max_frames == 0) {
        result.error = "--screenshot needs --frames N (the last of the N frames is saved)";
    } else if (opt.headless && opt.max_frames == 0) {
        result.error = "--headless needs --frames N (nothing can close a run without a window)";
    } else if (opt.width != 0 && !opt.headless) {
        result.error = "--size needs --headless (a window's size comes from game.json)";
    } else if (opt.headless && (opt.background || opt.foreground)) {
        result.error = "--headless opens no window: --background and --foreground do not apply";
    } else if (opt.background && opt.foreground) {
        result.error = "--background and --foreground exclude each other";
    }
    return result;
}

std::string_view command_line_usage() {
    return "usage: engine [simulation-folder] [options]\n"
           "  simulation-folder    folder with game.json (defaults are used if omitted)\n"
           "  --frames N           run N frames, then exit with code 0\n"
           "  --screenshot PATH    with --frames: save the last frame (with the debug overlay) as PNG\n"
           "  --headless           no window (needs --frames): render offscreen on the GPU, for automated checks\n"
           "  --size WxH           with --headless: output size in pixels (default 2560x1440)\n"
           "  --fixed-dt DT        game time per frame (1/60, 0.02 or 16.6ms); default 1/60 with --headless\n"
           "  --background         quiet window: no focus, behind other windows, mouse never captured, input\n"
           "                       ignored (the default with --frames when not --headless)\n"
           "  --foreground         with --frames: a normal window that takes focus (frame-pacing measurements)\n"
           "  --log-level LEVEL    trace, debug, info, warn, error, critical or off\n"
           "  --no-frame-limit     for measurements: turn off the frame limiter and vsync (frames run as fast as possible)\n"
           "  --mute               no sound: no audio device is opened (sounds still run silently); headless and\n"
           "                       quiet-window (--frames) runs are always muted\n"
           "  --scene PATH         start with this scene (game-relative) instead of game.json's start_scene\n"
           "  --editor             open the editor: a chat with Claude Code next to the running game (docs/editor.md)\n"
           "  --bake-lighting      bake the scene's lightmaps and light probes into the game folder, headless,\n"
           "                       then exit (docs/making-a-simulation.md, \"Baked lighting\")\n"
           "  --quality Q          with --bake-lighting: low, medium (default) or high\n"
           "  --backend B          rendering backend: metal (default on macOS) or vulkan (default elsewhere;\n"
           "                       MoltenVK on macOS). ENGINE_BACKEND=metal|vulkan does the same\n"
           "  -h, --help           show this help\n";
}

}  // namespace engine
