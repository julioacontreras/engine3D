#include "core/Application.h"

#include <algorithm>
#include <utility>

#include "core/Log.h"
#include "core/Profiler.h"
#include "platform/Events.h"
#include "platform/FileSystem.h"
#include "rendering/Renderer.h"
#include "runtime/GameSession.h"

namespace engine {

Application::Application() = default;
Application::~Application() { shutdown(); }

bool Application::init(const ApplicationConfig& config) {
    if (initialized_) return true;
    config_ = config;

    if (!load_game_config()) return false;
    if (!platform_.init()) return false;

    WindowDesc desc;
    desc.title = game_config_.window_title;
    desc.width = game_config_.window_width;
    desc.height = game_config_.window_height;
    if (!window_.create(desc)) {
        platform_.shutdown();
        return false;
    }

    session_ = std::make_unique<GameSession>();
    {
        GameSessionDesc sd;
        sd.game_folder = game_folder_;
        sd.start_scene = game_config_.start_scene;
        sd.input = &input_;
        sd.set_mouse_captured = [this](bool on) { return window_.set_relative_mouse_mode(on); };
        sd.fixed_step_seconds = fixed_.step_seconds();
        session_->init(sd);
    }

#if !defined(__APPLE__)
    if (config_.enable_renderer) {
        // Only the Metal backend exists so far; the Vulkan backend is a parallel track.
        ENGINE_LOG_WARN("No rendering backend on this platform yet; running without a renderer");
        config_.enable_renderer = false;
    }
#endif
    if (config_.enable_renderer && !init_renderer()) {
        window_.destroy();
        platform_.shutdown();
        return false;
    }

    {
        // A hitch is a frame longer than two refresh periods, but never less than 1.5x the
        // 60 Hz target: the OS may present below the display's nominal rate (for example
        // a 120 Hz ProMotion panel in Low Power Mode runs at 60 Hz).
        const double refresh = window_.refresh_rate() > 0.0f ? window_.refresh_rate() : 60.0;
        hitch_threshold_ns_ = std::max(static_cast<std::int64_t>(2e9 / refresh), std::int64_t{25'000'000});
    }
    if (renderer_ && renderer_->paces_frames()) {
        frame_period_ns_ = 0;
        ENGINE_LOG_INFO("Frame limiter off: presentation is paced by the display (vsync)");
    } else if (config_.frame_rate_limit < 0.0) {
        frame_period_ns_ = 0;
        ENGINE_LOG_INFO("Frame limiter off");
    } else {
        double hz = config_.frame_rate_limit;
        if (hz == 0.0) hz = window_.refresh_rate();
        if (hz <= 0.0) hz = 60.0;  // display did not report a rate
        frame_period_ns_ = static_cast<std::int64_t>(1e9 / hz);
        hitch_threshold_ns_ = 2 * frame_period_ns_;
        ENGINE_LOG_INFO("Frame limiter: {:.1f} Hz ({:.3f} ms per frame)", hz, ns_to_ms(frame_period_ns_));
    }

    subscribe_core_events();
    initialized_ = true;
    if (config_.max_frames > 0) ENGINE_LOG_INFO("Running {} frames, then exiting", config_.max_frames);
    return true;
}

bool Application::init_renderer() {
    RendererDesc desc;
    desc.scene = session_->render_assets();
    switch (game_config_.anti_aliasing) {
        case GameConfig::AntiAliasing::Default: desc.anti_aliasing = AntiAliasing::Auto; break;
        case GameConfig::AntiAliasing::Taa: desc.anti_aliasing = AntiAliasing::Taa; break;
        case GameConfig::AntiAliasing::Upscaler: desc.anti_aliasing = AntiAliasing::TemporalUpscaler; break;
        case GameConfig::AntiAliasing::Off: desc.anti_aliasing = AntiAliasing::Off; break;
    }
    if (game_config_.render_scale) desc.render_scale = *game_config_.render_scale;
    // ENGINE_AA, ENGINE_RENDER_SCALE and ENGINE_VSYNC still override these (Renderer::init).
    desc.vsync = game_config_.vsync && config_.frame_rate_limit >= 0.0;  // --no-frame-limit turns vsync off too
    desc.show_debug_overlay = game_config_.show_debug_overlay;  // ENGINE_DEBUG_OVERLAY still overrides (Renderer::init)
    desc.allow_screenshots = !config_.screenshot_path.empty();
    renderer_ = std::make_unique<Renderer>();
    if (!renderer_->init(window_, desc)) {
        ENGINE_LOG_ERROR("Renderer initialization failed");
        renderer_.reset();
        return false;
    }
    return true;
}

bool Application::load_game_config() {
    if (config_.game_folder.empty()) {
        ENGINE_LOG_INFO("No game folder given; using default settings");
    } else {
        std::string error;
        auto folder = fs::resolve_directory(config_.game_folder, error);
        if (!folder) {
            ENGINE_LOG_ERROR("Game folder: {}", error);
            return false;
        }
        game_folder_ = *folder;
        ENGINE_LOG_INFO("Game folder: {}", game_folder_.string());

        const auto manifest = game_folder_ / "game.json";
        if (!fs::is_regular_file(manifest)) {
            ENGINE_LOG_WARN("No game.json in the game folder; using default settings");
        } else if (auto text = fs::read_text_file(manifest, error); !text) {
            ENGINE_LOG_WARN("game.json: {}; using default settings", error);
        } else {
            GameConfigResult result = parse_game_config(*text);
            if (!result.ok()) {
                ENGINE_LOG_WARN("game.json is not valid JSON ({}); using default settings", result.error);
            } else {
                for (const auto& w : result.warnings) ENGINE_LOG_WARN("game.json: {}", w);
                game_config_ = std::move(result.config);
                ENGINE_LOG_INFO("Game '{}' ({})", game_config_.name,
                                result.name_from_file ? "from game.json" : "default name");
                ENGINE_LOG_INFO("Window settings: title '{}' ({}), size {}x{} ({})", game_config_.window_title,
                                result.title_from_file ? "from game.json" : "default", game_config_.window_width,
                                game_config_.window_height, result.size_from_file ? "from game.json" : "default");
                return true;
            }
        }
    }
    ENGINE_LOG_INFO("Window settings: title '{}', size {}x{} (defaults)", game_config_.window_title,
                    game_config_.window_width, game_config_.window_height);
    return true;
}

void Application::subscribe_core_events() {
    events_.subscribe<WindowCloseRequestedEvent>([this](const WindowCloseRequestedEvent&) {
        ENGINE_LOG_INFO("Window close requested");
        request_quit();
    });
    events_.subscribe<QuitRequestedEvent>([this](const QuitRequestedEvent&) {
        ENGINE_LOG_INFO("Quit requested by the OS");
        request_quit();
    });
    events_.subscribe<WindowResizedEvent>([this](const WindowResizedEvent& e) {
        ENGINE_LOG_DEBUG("Window resized: {}x{} points, {}x{} pixels", e.width, e.height, e.pixel_width,
                         e.pixel_height);
        if (renderer_ && e.width > 0 && e.pixel_width > 0) {
            renderer_->resize(static_cast<std::uint32_t>(e.pixel_width), static_cast<std::uint32_t>(e.pixel_height),
                              static_cast<float>(e.pixel_width) / static_cast<float>(e.width));
        }
    });
    events_.subscribe<WindowDisplayScaleChangedEvent>([](const WindowDisplayScaleChangedEvent& e) {
        ENGINE_LOG_DEBUG("Display scale changed: {:.2f}", e.scale);
    });
    events_.subscribe<WindowMinimizedChangedEvent>([](const WindowMinimizedChangedEvent& e) {
        ENGINE_LOG_DEBUG("Window {}", e.minimized ? "minimized" : "restored");
    });
}

void Application::pace_frame() {
    if (frame_period_ns_ <= 0) return;
    const std::int64_t now = Clock::now_ns();
    next_frame_ns_ += frame_period_ns_;
    // More than a frame behind (a hitch): resynchronize instead of running a burst of
    // short frames to catch up, which would look worse than the hitch itself.
    if (next_frame_ns_ < now - frame_period_ns_) next_frame_ns_ = now;
    if (next_frame_ns_ > now) Platform::sleep_precise(next_frame_ns_ - now);
}

int Application::run() {
    if (!initialized_) {
        ENGINE_LOG_ERROR("Application::run called before a successful init");
        return 1;
    }
    quit_requested_ = false;
    const std::int64_t start = Clock::now_ns();
    timer_.reset(start);
    next_frame_ns_ = start;

    while (!quit_requested_) {
        timer_.tick(Clock::now_ns());
        // Frame 1's delta only measures the gap since reset(); keep it out of the stats.
        if (timer_.frame_count() > 1) {
            if (timer_.was_clamped()) ++clamped_frames_;
            // Hitch report: a frame that took more than two display refresh periods.
            if (hitch_threshold_ns_ > 0 && timer_.raw_delta_ns() > hitch_threshold_ns_) {
                ENGINE_LOG_DEBUG("Hitch: frame {} took {:.2f} ms", timer_.frame_count(),
                                 ns_to_ms(timer_.raw_delta_ns()));
            }
            if (stats_.add(timer_.raw_delta_ns())) {
                const FrameStatsReport& r = stats_.last_report();
                ENGINE_LOG_INFO("Frame time: avg {:.2f} ms, best {:.2f} ms, worst {:.2f} ms, {:.1f} fps ({} frames)",
                                r.average_ms, r.best_ms, r.worst_ms, r.fps, r.frames);
                if (renderer_) {
                    const GpuTimeSummary g = renderer_->take_gpu_summary();
                    if (g.frames > 0) {
                        ENGINE_LOG_INFO("GPU time: avg {:.2f} ms, worst {:.2f} ms ({} frames)", g.average_ms,
                                        g.worst_ms, g.frames);
                    }
                }
            }
        }

        {
            ENGINE_PROFILE_SCOPE("Events and input");
            input_.begin_frame();
            platform_.pump_events(window_, input_, events_);
        }
        if (config_.exit_on_escape && input_.key_pressed(Key::Escape)) {
            ENGINE_LOG_INFO("Escape pressed; quitting");
            request_quit();
        }

        {
            ENGINE_PROFILE_SCOPE("Scene and scripts");
            // Between frames: hot reload and scene switches (not steady state: may load files).
            if (session_->apply_pending() && renderer_) renderer_->load_scene_assets(session_->render_assets());
            const std::uint32_t steps = fixed_.advance(timer_.delta_ns());
            for (std::uint32_t i = 0; i < steps; ++i) session_->fixed_update(fixed_.step_seconds());
            session_->update(timer_.delta_seconds());
            session_->build_render_world(render_world_);
        }

        const bool last_frame = config_.max_frames > 0 && timer_.frame_count() >= config_.max_frames;
        if (renderer_) {
            if (window_.is_minimized()) {
                // Nothing to present to; do not spin.
                Platform::sleep_precise(hitch_threshold_ns_ > 0 ? hitch_threshold_ns_ / 2 : 16'000'000);
            } else {
                if (last_frame && !config_.screenshot_path.empty()) {
                    renderer_->request_screenshot(config_.screenshot_path);
                }
                const float frame_ms = timer_.frame_count() > 1 ? static_cast<float>(ns_to_ms(timer_.raw_delta_ns()))
                                                                : -1.0f;
                renderer_->render(render_world_, input_, static_cast<float>(timer_.delta_seconds()), frame_ms);
            }
        }
        ENGINE_PROFILE_FRAME();

        if (last_frame) break;
        pace_frame();
    }

    const FrameStatsReport total = stats_.lifetime();
    ENGINE_LOG_INFO("Main loop ended after {} frames ({:.2f} s). Frame time: avg {:.2f} ms, best {:.2f} ms, "
                    "worst {:.2f} ms; {} frames clamped",
                    timer_.frame_count(), ns_to_seconds(Clock::now_ns() - start), total.average_ms, total.best_ms,
                    total.worst_ms, clamped_frames_);
    if (!config_.screenshot_path.empty() && (!renderer_ || !renderer_->screenshot_saved())) {
        ENGINE_LOG_ERROR("The requested screenshot was not saved");
        return 1;
    }
    return 0;
}

void Application::shutdown() {
    if (!initialized_ && !window_.is_open() && !platform_.is_initialized()) return;
    renderer_.reset();  // GPU resources and the swapchain go before the window
    if (session_) session_->shutdown();  // scripts' on_destroy, then the scene
    session_.reset();
    window_.destroy();
    platform_.shutdown();
    if (initialized_) ENGINE_LOG_INFO("Engine shut down");
    initialized_ = false;
}

}  // namespace engine
