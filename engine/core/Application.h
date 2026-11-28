#pragma once

#include <cstdint>
#include <filesystem>
#include <string>

#include "core/EventDispatcher.h"
#include "core/GameConfig.h"
#include "core/Time.h"
#include "platform/Input.h"
#include "platform/Platform.h"
#include "platform/Window.h"

namespace engine {

struct ApplicationConfig {
    std::string game_folder;       // path to the game; empty = run with defaults
    std::uint64_t max_frames = 0;  // 0 = run until quit; N = run N frames, then exit 0
    bool exit_on_escape = true;    // development convenience; games will turn it off
    // Frame limiter target in Hz. 0 = the refresh rate of the window's display;
    // negative = unlimited. Needed while nothing presents with vsync (Phase 1);
    // once the renderer paces frames on present, it sets this to a negative value.
    double frame_rate_limit = 0.0;
};

// Engine lifecycle: init() brings up the platform and the window, run() executes
// the main loop until quit, shutdown() tears everything down in reverse order.
// shutdown() is safe to call after a failed init() and is also run by the destructor.
//
// One frame of run():
//   1. timer.tick          (delta, clamped against hitches)
//   2. input.begin_frame   (clear per-frame edges)
//   3. platform.pump_events (OS events -> Input -> EventDispatcher listeners)
//   4. quit checks         (window close, OS quit, Escape)
//   5. frame limiter       (sleep until the next frame deadline)
//   6. frame statistics    (logged once per second)
// Later phases insert the fixed-step simulation, the variable update and rendering
// between 4 and 5. The loop body does not allocate; the per-second log line does.
class Application {
public:
    Application() = default;
    ~Application();
    Application(const Application&) = delete;
    Application& operator=(const Application&) = delete;

    bool init(const ApplicationConfig& config);
    int run();  // returns the process exit code
    void shutdown();

    // Ends the loop after the current frame.
    void request_quit() { quit_requested_ = true; }

    Window& window() { return window_; }
    Input& input() { return input_; }
    const Input& input() const { return input_; }
    EventDispatcher& events() { return events_; }
    const FrameTimer& time() const { return timer_; }
    const GameConfig& game_config() const { return game_config_; }
    const std::filesystem::path& game_folder() const { return game_folder_; }  // empty if none

private:
    bool load_game_config();
    void subscribe_core_events();
    void pace_frame();

    ApplicationConfig config_;
    GameConfig game_config_;
    std::filesystem::path game_folder_;

    // Declaration order is destruction order in reverse: the window must go before
    // the platform session that created it.
    Platform platform_;
    Window window_;
    Input input_;
    EventDispatcher events_;
    FrameTimer timer_;
    FrameStats stats_;

    std::int64_t frame_period_ns_ = 0;  // 0 = no limiter
    std::int64_t next_frame_ns_ = 0;
    std::uint64_t clamped_frames_ = 0;
    bool initialized_ = false;
    bool quit_requested_ = false;
};

}  // namespace engine
