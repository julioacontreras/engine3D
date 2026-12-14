#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

#include "core/EditorHooks.h"
#include "core/EventDispatcher.h"
#include "core/GameConfig.h"
#include "core/JobSystem.h"
#include "core/Time.h"
#include "platform/Input.h"
#include "platform/Platform.h"
#include "platform/Window.h"
#include "rendering/DebugOverlay.h"  // GameUiAssets (no ImGui types)
#include "rendering/RenderWorld.h"

namespace engine {

class GameSession;
class Renderer;

struct ApplicationConfig {
    std::string game_folder;       // path to the game; empty = run with defaults
    std::uint64_t max_frames = 0;  // 0 = run until quit; N = run N frames, then exit 0
    std::string screenshot_path;   // with max_frames: save the last frame as PNG
    bool enable_renderer = true;   // false = window only (Phase 1 behaviour)
    bool exit_on_escape = true;    // development convenience; games will turn it off
    // Frame limiter target in Hz. 0 = the refresh rate of the window's display;
    // negative = unlimited (--no-frame-limit; this also turns vsync off). Without a negative
    // value the limiter is only used when no renderer paces frames: with the renderer
    // (vsync present), the limiter is turned off.
    double frame_rate_limit = 0.0;
    // Run mode (see "Run modes" below). main() picks Background for --frames runs.
    RunMode run_mode = RunMode::Interactive;
    std::uint32_t headless_width = 2560;   // Headless: offscreen output size in pixels
    std::uint32_t headless_height = 1440;
    // Game time per frame in seconds; 0 = measured wall-clock time. Headless runs use 1/60.
    double fixed_dt = 0.0;
    std::string start_scene;       // non-empty: replaces main.json's start_scene (--scene)
    // --bake-lighting (Phase 10b): after the start scene runs a few hundred frames (the light
    // probes converge), bake its lightmaps into the game folder and exit (runtime/LightBake.h).
    bool bake_lighting = false;
    std::string bake_quality = "medium";
    // Rendering backend: "metal", "vulkan", or empty for ENGINE_BACKEND / the platform default
    // (Metal on Apple, Vulkan elsewhere). --backend sets it.
    std::string backend;
    // Open the audio output device (interactive and --foreground runs; never headless, quiet-window
    // or --mute runs, whose sounds run silently).
    bool audio_device = false;
    // --editor: the editor's UI (chat and game panel); not owned. Needs a window and renderer.
    // The window opens at least 1600x900 points, Escape no longer quits, text input is on,
    // and the game gets its own filtered Input (see EditorHooks).
    EditorHooks* editor = nullptr;
    std::string editor_font_dir;  // folder with Inter-Regular.ttf and Inter-SemiBold.ttf (editor, game UI)
};

// Engine lifecycle: init() brings up the platform and the window, run() executes
// the main loop until quit, shutdown() tears everything down in reverse order.
// shutdown() is safe to call after a failed init() and is also run by the destructor.
//
// Startup: the window is created hidden. The renderer initializes, the start scene is
// parsed and its assets load on the job system while run() pumps OS events (the app stays
// responsive) without drawing. Once the scene is active and uploaded, the window is shown
// and its activation (about 30-50 ms of Cocoa work on macOS, measured) is absorbed before
// the first timed frame, so gameplay never starts with a hitch.
//
// Run modes (platform/Platform.h RunMode):
// - Interactive: the behaviour above; the window takes focus and the startup phase waits
//   for it (focus gain has its own Cocoa costs).
// - Background (quiet window, the default for --frames runs): the app does not activate,
//   the window opens behind the other windows and never takes focus, input is ignored,
//   input.set_mouse_captured() does nothing, and the startup phase does not wait for focus.
// - Headless (--headless): no window. The renderer draws into an offscreen swapchain of
//   headless_width x headless_height; nothing paces frames but the GPU (3 frames in flight).
//   Display defaults: 60 Hz for the hitch threshold, scale 2 for the overlay.
// With fixed_dt (default 1/60 s when headless) every frame advances game time by exactly
// fixed_dt, so N frames always simulate the same N fixed steps.
//
// One frame of run():
//   1. timer.tick          (delta, clamped against hitches)
//   2. input.begin_frame   (clear per-frame edges)
//   3. platform.pump_events (OS events -> Input -> EventDispatcher listeners)
//   4. quit checks         (window close, OS quit, Escape)
//   5. main-thread tasks   (callbacks that jobs posted with JobSystem::post_to_main)
//      scene changes       (finished asset loads, hot reload; a loaded scene's GPU upload
//                           starts, then advances a few ms per frame (Renderer::
//                           update_scene_upload); the swap happens at the frame boundary
//                           after the GPU finished it; reads no files except the small
//                           scene JSON)
//   6. fixed steps         (FixedTimestep at 60 Hz: scripts' on_fixed_update)
//   7. update              (scripts' on_update, deferred destruction, world transforms)
//   8. render              (RenderWorld from the scene; waits for a frame slot and a
//                           drawable; presents with vsync)
//   9. frame limiter       (only without a renderer: sleep until the next frame deadline)
//  10. frame statistics    (logged once per second, with GPU time)
// The loop body does not allocate in steady state (Lua scripts may, inside the Lua heap);
// the per-second log line, scene loads and hot reloads do.
class Application {
public:
    Application();
    ~Application();
    Application(const Application&) = delete;
    Application& operator=(const Application&) = delete;

    bool init(const ApplicationConfig& config);
    int run();  // returns the process exit code
    void shutdown();

    // Ends the loop after the current frame.
    void request_quit() { quit_requested_ = true; }

    Window& window() { return window_; }  // not open in Headless mode
    Renderer* renderer() { return renderer_.get(); }  // nullptr when disabled
    GameSession* session() { return session_.get(); }
    Input& input() { return input_; }
    const Input& input() const { return input_; }
    EventDispatcher& events() { return events_; }
    JobSystem& jobs() { return jobs_; }
    const FrameTimer& time() const { return timer_; }
    const GameConfig& game_config() const { return game_config_; }
    const std::filesystem::path& game_folder() const { return game_folder_; }  // empty if none

private:
    static constexpr std::uint64_t kBakeWarmupFrames = 240;  // --bake-lighting: frames before the bake
    bool load_game_config();
    bool headless() const { return config_.run_mode == RunMode::Headless; }
    void subscribe_core_events();
    void pace_frame();
    bool init_renderer();
    // The game UI's fonts and images from main.json "ui" (empty without that section).
    GameUiAssets game_ui_assets() const;
    void run_startup_phase();
    void upload_scene_assets();  // blocking (startup phase)
    void begin_scene_upload();   // asynchronous (main loop)
    void poll_scene_upload();

    ApplicationConfig config_;
    GameConfig game_config_;
    std::filesystem::path game_folder_;

    // Declaration order is destruction order in reverse: the window must go before
    // the platform session that created it.
    Platform platform_;
    Window window_;
    Input input_;
    Input game_input_;  // --editor: input_ as the game sees it (empty without focus on the game panel)
    EventDispatcher events_;
    FrameTimer timer_;
    FrameStats stats_;
    FixedTimestep fixed_{1.0 / 60.0};

    JobSystem jobs_;  // workers stop (after draining) in shutdown(), after the session
    std::unique_ptr<GameSession> session_;  // the scene, its scripts and assets
    RenderWorld render_world_;              // rebuilt every frame, capacity kept

    // Destroyed first (declared last): GPU resources go before the window and platform.
    std::unique_ptr<Renderer> renderer_;

    std::int64_t frame_period_ns_ = 0;  // 0 = no limiter
    std::int64_t hitch_threshold_ns_ = 0;  // frames slower than this are logged as hitches
    std::int64_t next_frame_ns_ = 0;
    std::uint64_t clamped_frames_ = 0;
    bool upload_in_flight_ = false;     // the renderer is uploading render_assets()
    std::uint64_t upload_serial_ = 0;   // GameSession::render_assets_serial() of that upload
    bool initialized_ = false;
    bool quit_requested_ = false;
    bool editor_attached_ = false;
    // Where the last iteration of the main loop spent its time (hitch reports).
    struct FrameBreakdown {
        std::int64_t events_ns = 0;
        std::int64_t scene_ns = 0;  // includes fixed_ns
        std::int64_t fixed_ns = 0;  // fixed steps: scripts' on_fixed_update and physics
        std::uint32_t fixed_steps = 0;
        std::int64_t render_ns = 0;
    };
    FrameBreakdown last_breakdown_;
};

}  // namespace engine
