#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "core/Log.h"

namespace engine {

// Parsed command line of the `engine` executable:
//
//   engine [simulation-folder] [--frames N] [--screenshot PATH.png] [--headless [--size WxH]]
//          [--background | --foreground] [--fixed-dt DT] [--log-level LEVEL] [--no-frame-limit]
//          [--scene PATH] [--editor] [--bake-lighting [--quality low|medium|high]] [--mute]
//          [--backend metal|vulkan] [--help]
//
// Sound: interactive and --foreground runs open the audio device; --headless and quiet-window
// runs (and --mute) do not: their sounds play silently (audio/AudioEngine.h, "No device").
//
// --bake-lighting (Phase 10b): bake the start scene's (or --scene's) lightmaps and light probes
// headless, write them into the game folder and exit (engine/rendering/README.md "Baked lightmaps").
//
// Window modes (see Application.h):
// - interactive: no --frames. A normal window that takes focus.
// - background (quiet window): --frames without --headless, or --background. The window
//   opens without activating the app or taking focus, behind other windows; the mouse is
//   never captured and input is ignored. --foreground restores the interactive behaviour
//   for --frames runs (frame-pacing measurements that need an active window).
// - headless: --headless (needs --frames). No window: the renderer draws into an offscreen
//   target of --size pixels, and game time advances --fixed-dt (default 1/60 s) per frame.
struct CommandLineOptions {
    static constexpr std::uint32_t kDefaultHeadlessWidth = 2560;
    static constexpr std::uint32_t kDefaultHeadlessHeight = 1440;
    static constexpr double kDefaultHeadlessFixedDt = 1.0 / 60.0;

    std::string game_folder;            // empty = run with defaults
    std::uint64_t max_frames = 0;       // 0 = run until the window closes
    std::string screenshot_path;        // non-empty: save the last frame as PNG (needs --frames)
    std::optional<log::Level> log_level;
    bool no_frame_limit = false;        // measurements: no frame limiter and no vsync
    bool headless = false;              // --headless: no window, offscreen rendering
    bool background = false;            // --background given explicitly
    bool foreground = false;            // --foreground given explicitly
    std::uint32_t width = 0;            // --size (headless only); 0 = default
    std::uint32_t height = 0;
    double fixed_dt = 0.0;              // --fixed-dt in seconds; 0 = not given
    std::string scene;                  // --scene: start with this scene instead of game.json's
    bool editor = false;                // --editor: the chat + game window (engine/editor)
    bool bake_lighting = false;         // --bake-lighting: bake and exit (implies --headless)
    std::string quality = "medium";     // --quality for the bake: low, medium, high
    std::string backend;                // --backend: "metal" or "vulkan"; empty = ENGINE_BACKEND or the platform's
    bool mute = false;                  // --mute: no audio device
    bool show_help = false;

    // The resolved run mode (after the defaults above are applied).
    bool quiet_window() const { return !headless && !foreground && (background || max_frames > 0); }
    // Whether the run opens the audio device.
    bool audio_device() const { return !mute && !headless && !bake_lighting && !quiet_window(); }
    std::uint32_t headless_width() const { return width != 0 ? width : kDefaultHeadlessWidth; }
    std::uint32_t headless_height() const { return height != 0 ? height : kDefaultHeadlessHeight; }
    // Seconds of game time per frame; 0 = measured wall-clock time (the default with a window).
    double effective_fixed_dt() const {
        if (fixed_dt > 0.0) return fixed_dt;
        return headless ? kDefaultHeadlessFixedDt : 0.0;
    }
};

struct CommandLineResult {
    CommandLineOptions options;
    std::string error;  // empty on success
    bool ok() const { return error.empty(); }
};

CommandLineResult parse_command_line(int argc, const char* const* argv);

std::string_view command_line_usage();

// "1/60", "0.0166" or "16.6ms": seconds per frame in (0, 0.25]. nullopt if malformed.
std::optional<double> parse_frame_duration(std::string_view text);

// "2560x1440": both sides in [16, 16384]. nullopt if malformed.
std::optional<std::pair<std::uint32_t, std::uint32_t>> parse_size(std::string_view text);

}  // namespace engine
