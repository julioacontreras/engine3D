#include "core/Application.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <utility>

#include "core/Log.h"
#include "core/Profiler.h"
#include "platform/Events.h"
#include "platform/FileSystem.h"
#include "rendering/Renderer.h"
#include "runtime/GameSession.h"
#include "runtime/LightBake.h"

namespace engine {
namespace {
constexpr std::uint64_t kStartupFramesLogged = 12;
}  // namespace

Application::Application() = default;
Application::~Application() { shutdown(); }

bool Application::init(const ApplicationConfig& config) {
    if (initialized_) return true;
    config_ = config;

    if (!load_game_config()) return false;
    // The rendering backend decides the window's kind (Metal or Vulkan), so it is resolved
    // first: --backend, else ENGINE_BACKEND, else the platform default.
    const bool backend_requested = !config_.backend.empty() || std::getenv("ENGINE_BACKEND") != nullptr;
    const rhi::Backend backend = rhi::resolve_backend(rhi::parse_backend(config_.backend));
    config_.backend = std::string(rhi::backend_name(backend));
    if (config_.enable_renderer && !rhi::backend_available(backend)) {
        if (backend_requested) {
            ENGINE_LOG_ERROR("The {} rendering backend is not available in this build", config_.backend);
            return false;
        }
        // E.g. Linux built without Vulkan (ENGINE_ENABLE_VULKAN=OFF).
        ENGINE_LOG_WARN("No rendering backend in this build; running without a renderer");
        config_.enable_renderer = false;
    }
    if (!platform_.init(config_.run_mode)) return false;

    if (headless()) {
        ENGINE_LOG_INFO("Headless run: no window; rendering offscreen at {}x{} pixels", config_.headless_width,
                        config_.headless_height);
    } else {
        WindowDesc desc;
        desc.title = game_config_.window_title;
        desc.width = game_config_.window_width;
        desc.height = game_config_.window_height;
        if (config_.editor != nullptr) {
            desc.width = std::max(desc.width, 1600);  // room for the chat next to the game
            desc.height = std::max(desc.height, 900);
        }
        desc.hidden = true;  // shown by run() once the first scene can be drawn
        desc.quiet = config_.run_mode == RunMode::Background;
        desc.vulkan = config_.enable_renderer && backend == rhi::Backend::Vulkan;
        if (!window_.create(desc)) {
            platform_.shutdown();
            return false;
        }
        if (desc.quiet) ENGINE_LOG_INFO("Quiet window: no focus, behind other windows, input ignored");
    }
    if (config_.fixed_dt > 0.0) {
        timer_.set_fixed_delta_ns(seconds_to_ns(config_.fixed_dt));
        ENGINE_LOG_INFO("Fixed game time step: {:.4f} ms per frame (simulated time, not wall-clock)",
                        config_.fixed_dt * 1000.0);
    }

    jobs_.init();

    // The renderer first (without scene content): the asset pipeline needs its texture
    // format, and the scene's assets load while the main loop already runs.
    if (config_.enable_renderer && !init_renderer()) {
        jobs_.shutdown();
        window_.destroy();
        platform_.shutdown();
        return false;
    }

    session_ = std::make_unique<GameSession>();
    {
        GameSessionDesc sd;
        sd.game_folder = game_folder_;
        sd.start_scene = config_.start_scene.empty() ? game_config_.start_scene : config_.start_scene;
        sd.input = config_.editor != nullptr ? &game_input_ : &input_;
        if (config_.run_mode == RunMode::Interactive) {
            sd.set_mouse_captured = [this](bool on) { return window_.set_relative_mouse_mode(on); };
        } else {
            // Automated runs never take the user's mouse. Reported as done, so scripts take
            // the same path as in an interactive run.
            sd.set_mouse_captured = [](bool) { return true; };
        }
        sd.fixed_step_seconds = fixed_.step_seconds();
        sd.jobs = &jobs_;
        sd.swap_after_upload = true;  // the swap waits for the renderer's asynchronous upload
        if (renderer_) sd.transcode_target = renderer_->texture_transcode_target();
        sd.audio = game_config_.audio;
        sd.audio_device = config_.audio_device;
        for (const GameConfig::UiFont& f : game_config_.ui_fonts) sd.ui_fonts.push_back(f.name);
        sd.request_quit = [this] {
            ENGINE_LOG_INFO("game.quit(): quitting");
            request_quit();
        };
        session_->init(sd);
    }

    if (config_.editor != nullptr && renderer_) {
        EditorHooks* editor = config_.editor;
        config_.exit_on_escape = false;
        if (!headless()) window_.set_text_input(true);
        renderer_->set_game_input(&game_input_);
        renderer_->set_ui_callback([editor] { editor->build_ui(); });
        editor->attach(*this);
        editor_attached_ = true;
    }

    {
        // A hitch is a frame longer than two refresh periods, but never less than 1.5x the
        // 60 Hz target: the OS may present below the display's nominal rate (for example
        // a 120 Hz ProMotion panel in Low Power Mode runs at 60 Hz).
        const double refresh = window_.refresh_rate() > 0.0f ? window_.refresh_rate() : 60.0;
        hitch_threshold_ns_ = std::max(static_cast<std::int64_t>(2e9 / refresh), std::int64_t{25'000'000});
    }
    if (headless()) {
        frame_period_ns_ = 0;
        // Development override: pace headless frames like a display would (the GPU idles
        // between frames, as in a window at 60 Hz), to measure GPU time at that cadence.
        if (const char* hz = std::getenv("ENGINE_HEADLESS_HZ"); hz != nullptr && std::atof(hz) > 0.0) {
            frame_period_ns_ = static_cast<std::int64_t>(1e9 / std::atof(hz));
            ENGINE_LOG_INFO("ENGINE_HEADLESS_HZ={} (development override): headless frames paced at {:.3f} ms", hz,
                            ns_to_ms(frame_period_ns_));
        } else {
            ENGINE_LOG_INFO("Frame limiter off: headless frames run as fast as the GPU allows (3 frames in flight)");
        }
    } else if (renderer_ && renderer_->paces_frames()) {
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
    if (config_.bake_lighting) {
        // The scene runs this long before the bake: the light probe volume converges (at four
        // times its budget) and the reflection probes are captured.
        config_.max_frames = std::max<std::uint64_t>(config_.max_frames, kBakeWarmupFrames);
        ENGINE_LOG_INFO("Baking lighting ({} quality) after {} frames", config_.bake_quality, config_.max_frames);
    } else if (config_.max_frames > 0) {
        ENGINE_LOG_INFO("Running {} frames, then exiting", config_.max_frames);
    }
    return true;
}

bool Application::init_renderer() {
    RendererDesc desc;  // desc.scene stays empty: scene content arrives through load_scene_assets
    switch (game_config_.anti_aliasing) {
        case GameConfig::AntiAliasing::Default: desc.anti_aliasing = AntiAliasing::Auto; break;
        case GameConfig::AntiAliasing::Taa: desc.anti_aliasing = AntiAliasing::Taa; break;
        case GameConfig::AntiAliasing::Upscaler: desc.anti_aliasing = AntiAliasing::TemporalUpscaler; break;
        case GameConfig::AntiAliasing::Off: desc.anti_aliasing = AntiAliasing::Off; break;
    }
    switch (game_config_.quality) {
        case GameConfig::Quality::Default:
        case GameConfig::Quality::Medium: desc.quality = RenderQuality::Medium; break;
        case GameConfig::Quality::Low: desc.quality = RenderQuality::Low; break;
        case GameConfig::Quality::High: desc.quality = RenderQuality::High; break;
    }
    if (game_config_.render_scale) desc.render_scale = *game_config_.render_scale;
    desc.lod_bias = game_config_.lod_bias;
    desc.lod_crossfade = game_config_.lod_crossfade;
    desc.taa_render_scale = game_config_.taa_render_scale;
    switch (game_config_.present_rate) {
        case GameConfig::PresentRate::Default: break;  // the renderer's default (auto)
        case GameConfig::PresentRate::Auto: desc.present_rate = PresentRateMode::Auto; break;
        case GameConfig::PresentRate::Display: desc.present_rate = PresentRateMode::Display; break;
        case GameConfig::PresentRate::Fixed:
            desc.present_rate = PresentRateMode::Fixed;
            desc.present_fixed_hz = game_config_.present_fixed_hz;
            break;
    }
    // ENGINE_AA, ENGINE_RENDER_SCALE and ENGINE_VSYNC still override these (Renderer::init).
    desc.vsync = game_config_.vsync && config_.frame_rate_limit >= 0.0;  // --no-frame-limit turns vsync off too
    desc.show_debug_overlay = game_config_.show_debug_overlay;  // ENGINE_DEBUG_OVERLAY still overrides (Renderer::init)
    desc.allow_screenshots = !config_.screenshot_path.empty();
    desc.backend = rhi::parse_backend(config_.backend);  // resolved by init()
    desc.bake_lighting = config_.bake_lighting;
    if (config_.editor != nullptr) {
        // Inter for the editor's UI: regular (index 2) and semibold (index 3) at 15 points.
        const std::filesystem::path fonts = config_.editor_font_dir;
        desc.ui_fonts = {{fonts / "Inter-Regular.ttf", 15.0f}, {fonts / "Inter-SemiBold.ttf", 15.0f}};
        desc.ui_keyboard = true;
        desc.show_debug_overlay = false;
    }
    desc.game_ui = game_ui_assets();
    desc.offscreen_width = config_.headless_width;
    desc.offscreen_height = config_.headless_height;
    // Headless pixels per point: lay out the overlay and HUD as in the default 1280-point-wide
    // window (2560 px -> scale 2, as on a Retina display; 1280 px -> scale 1).
    desc.offscreen_scale = std::clamp(static_cast<float>(config_.headless_width) / 1280.0f, 1.0f, 4.0f);
    renderer_ = std::make_unique<Renderer>();
    if (!(headless() ? renderer_->init_headless(desc) : renderer_->init(window_, desc))) {
        ENGINE_LOG_ERROR("Renderer initialization failed");
        renderer_.reset();
        return false;
    }
    return true;
}

GameUiAssets Application::game_ui_assets() const {
    GameUiAssets out;
    if (!game_config_.ui) return out;  // no "ui" in main.json: ui.* uses the overlay's font
    const std::filesystem::path inter = config_.editor_font_dir;
    out.fonts.push_back({"default", inter / "Inter-Regular.ttf", {}});
    out.fonts.push_back({"bold", inter / "Inter-SemiBold.ttf", {}});
    for (const GameConfig::UiFont& f : game_config_.ui_fonts) {
        out.fonts.push_back({f.name, game_folder_ / f.file, f.sizes});
    }
    // Images: every PNG and JPEG under the folders, keyed by their path in the game.
    constexpr std::size_t kMaxImages = 1024;
    for (const std::string& folder : game_config_.ui_image_folders) {
        std::error_code ec;
        const std::filesystem::path root = game_folder_ / folder;
        if (!std::filesystem::is_directory(root, ec)) {
            ENGINE_LOG_WARN("main.json ui.images: no folder {}", root.string());
            continue;
        }
        std::vector<std::filesystem::path> files;
        for (auto it = std::filesystem::recursive_directory_iterator(root, ec);
             !ec && it != std::filesystem::recursive_directory_iterator(); it.increment(ec)) {
            if (!it->is_regular_file(ec)) continue;
            std::string ext = it->path().extension().string();
            std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return std::tolower(c); });
            if (ext == ".png" || ext == ".jpg" || ext == ".jpeg") files.push_back(it->path());
        }
        std::sort(files.begin(), files.end());
        for (const auto& path : files) {
            if (out.images.size() >= kMaxImages) {
                ENGINE_LOG_WARN("main.json ui.images: more than {} images; the rest are not loaded", kMaxImages);
                break;
            }
            out.images.push_back({std::filesystem::relative(path, game_folder_, ec).generic_string(), path});
        }
    }
    return out;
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

        const auto manifest = manifest_path(game_folder_);
        if (!fs::is_regular_file(manifest)) {
            ENGINE_LOG_WARN("No main.json in the game folder; using default settings");
        } else if (auto text = fs::read_text_file(manifest, error); !text) {
            ENGINE_LOG_WARN("main.json: {}; using default settings", error);
        } else {
            GameConfigResult result = parse_game_config(*text);
            if (!result.ok()) {
                ENGINE_LOG_WARN("main.json is not valid JSON ({}); using default settings", result.error);
            } else {
                for (const auto& w : result.warnings) ENGINE_LOG_WARN("main.json: {}", w);
                game_config_ = std::move(result.config);
                ENGINE_LOG_INFO("Game '{}' ({})", game_config_.name,
                                result.name_from_file ? "from main.json" : "default name");
                ENGINE_LOG_INFO("Window settings: title '{}' ({}), size {}x{} ({})", game_config_.window_title,
                                result.title_from_file ? "from main.json" : "default", game_config_.window_width,
                                game_config_.window_height, result.size_from_file ? "from main.json" : "default");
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

void Application::upload_scene_assets() {
    if (renderer_) {
        const std::int64_t t0 = Clock::now_ns();
        renderer_->load_scene_assets(session_->render_assets());
        ENGINE_LOG_INFO("Renderer upload of the scene's assets: {:.1f} ms on the main thread",
                        ns_to_ms(Clock::now_ns() - t0));
        session_->render_assets_uploaded(
            [this](std::uint32_t id, std::uint64_t version) { return renderer_->has_model(id, version); });
        return;
    }
    session_->render_assets_uploaded();
}

void Application::begin_scene_upload() {
    if (!renderer_) {
        session_->render_assets_uploaded();
        return;
    }
    renderer_->begin_scene_upload(session_->render_assets());
    upload_serial_ = session_->render_assets_serial();
    upload_in_flight_ = true;
}

void Application::poll_scene_upload() {
    if (!upload_in_flight_ || !renderer_->update_scene_upload()) return;
    upload_in_flight_ = false;
    if (session_->render_assets_serial() != upload_serial_) {
        // The scene it was for was replaced by a newer request; that one's upload follows
        // (and reuses what this one uploaded).
        ENGINE_LOG_DEBUG("Scene upload finished for a request that was replaced; not swapping");
        return;
    }
    renderer_->commit_scene_upload();
    // Swaps the scene in (this frame draws it) and records which models the renderer holds.
    session_->render_assets_uploaded(
        [this](std::uint32_t id, std::uint64_t version) { return renderer_->has_model(id, version); });
}

void Application::run_startup_phase() {
    // Loading the start scene: the window is hidden, the loop only keeps the app responsive.
    const std::int64_t start = Clock::now_ns();
    bool uploaded = false;
    while (!quit_requested_) {
        input_.begin_frame();
        platform_.pump_events(window_, input_, events_);
        jobs_.run_main_thread_tasks();
        if (session_->apply_pending()) {
            upload_scene_assets();
            uploaded = true;
        }
        if (session_->has_started()) break;
        Platform::sleep_precise(2'000'000);
    }
    if (!uploaded) upload_scene_assets();  // the empty fallback scene, or nothing loaded
    const std::int64_t loaded = Clock::now_ns();
    if (headless()) {
        input_.begin_frame();
        ENGINE_LOG_INFO("Startup: start scene ready {:.1f} ms after run() (headless)", ns_to_ms(loaded - start));
        return;
    }
    // A quiet window never gets focus, and behind other windows macOS may never report it
    // exposed: wait only for a few quick pumps, kQuietSettleNs at least.
    const bool quiet = config_.run_mode == RunMode::Background;
    constexpr std::int64_t kQuietSettleNs = 100'000'000;

    // Show the window and let the OS finish putting it on screen before the first timed
    // frame. On macOS the event pump blocks for tens of milliseconds at a time while the
    // window server orders the window in, activates the app and reports the window
    // exposed (measured: 50-90 ms stalls, sometimes several, spread over the first
    // pumps). Inside the main loop each of those is a dropped frame, so pump here until
    // the window is exposed and focused and the pump has been quick a few times in a row
    // (at most kSettleTimeoutNs: a window launched in the background never gets focus).
    window_.show();
    constexpr std::int64_t kSettleTimeoutNs = 900'000'000;
    constexpr std::int64_t kQuickPumpNs = 1'000'000;
    constexpr int kQuickPumpsNeeded = 3;
    constexpr std::int64_t kAfterFocusNs = 300'000'000;
    int quick_pumps = 0;
    std::int64_t focus_ns = 0;
    std::int64_t now = Clock::now_ns();
    while (!quit_requested_ && now - loaded < kSettleTimeoutNs) {
        input_.begin_frame();
        platform_.pump_events(window_, input_, events_);
        const std::int64_t after = Clock::now_ns();
        quick_pumps = after - now < kQuickPumpNs ? quick_pumps + 1 : 0;
        // Focus too: gaining it re-applies relative mouse mode and makes SDL read the
        // pasteboard (measured 25-50 ms of window server and pasteboard round trips), and
        // about 150-250 ms later a run-loop timer activates the text input (TSM) document,
        // another 10-26 ms in the pump. So wait kAfterFocusNs past the focus gain as well.
        const bool focused = window_.has_focus();
        if (focused && focus_ns == 0) focus_ns = after;
        if (quiet ? (after - loaded >= kQuietSettleNs && quick_pumps >= kQuickPumpsNeeded)
                  : (platform_.window_exposed() && focused && after - focus_ns >= kAfterFocusNs &&
                     quick_pumps >= kQuickPumpsNeeded)) {
            break;
        }
        Platform::sleep_precise(2'000'000);
        now = Clock::now_ns();
    }
    input_.begin_frame();
    ENGINE_LOG_INFO("Startup: start scene ready {:.1f} ms after run(); window shown in {:.1f} ms{}",
                    ns_to_ms(loaded - start), ns_to_ms(Clock::now_ns() - loaded),
                    quiet                        ? " (quiet window, behind other windows)"
                    : platform_.window_exposed() ? (window_.has_focus() ? "" : " (without focus)")
                                                 : " (not reported exposed yet)");
}

int Application::run() {
    if (!initialized_) {
        ENGINE_LOG_ERROR("Application::run called before a successful init");
        return 1;
    }
    quit_requested_ = false;
    run_startup_phase();
    const std::int64_t start = Clock::now_ns();
    timer_.reset(start);
    next_frame_ns_ = start;

    while (!quit_requested_) {
        // Game time follows the present cadence chosen by the renderer (vsync, adaptive
        // present rate): frames that arrive close to it advance by exactly one period.
        if (renderer_) timer_.set_cadence_ns(seconds_to_ns(renderer_->present_period_seconds()));
        timer_.tick(Clock::now_ns());
        // Frame 1's delta only measures the gap since reset(); keep it out of the stats.
        if (timer_.frame_count() > 1) {
            if (timer_.was_clamped()) ++clamped_frames_;
            // Hitch report: a frame that took more than two display refresh periods.
            // The interval ends now, so it holds the previous iteration's work: report where
            // that went (the rest is waiting in the frame limiter or for the display).
            if (hitch_threshold_ns_ > 0 && timer_.raw_delta_ns() > hitch_threshold_ns_) {
                const FrameBreakdown& b = last_breakdown_;
                ENGINE_LOG_DEBUG("Hitch: frame {} took {:.2f} ms (events {:.2f}, scene {:.2f} with {} physics steps "
                                 "{:.2f}, render {:.2f} ms)",
                                 timer_.frame_count(), ns_to_ms(timer_.raw_delta_ns()), ns_to_ms(b.events_ns),
                                 ns_to_ms(b.scene_ns), b.fixed_steps, ns_to_ms(b.fixed_ns), ns_to_ms(b.render_ns));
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

        const std::int64_t t_events = Clock::now_ns();
        {
            ENGINE_PROFILE_SCOPE("Events and input");
            input_.begin_frame();
            platform_.pump_events(window_, input_, events_);
            if (editor_attached_) {
                // The UI always sees the raw input; the game only while its panel has focus.
                game_input_ = input_;
                if (config_.editor->game_focused()) {
                    game_input_.offset_mouse(config_.editor->game_origin());
                } else {
                    game_input_.suppress();
                }
                if (config_.editor->quit_requested()) request_quit();
            }
        }
        if (config_.exit_on_escape && game_config_.quit_on_escape && input_.key_pressed(Key::Escape)) {
            ENGINE_LOG_INFO("Escape pressed; quitting");
            request_quit();
        }

        const std::int64_t t_scene = Clock::now_ns();
        {
            ENGINE_PROFILE_SCOPE("Scene and scripts");
            // Callbacks from jobs, then scene changes: finished loads and hot reload start an
            // asynchronous GPU upload; the swap happens once the GPU has finished it.
            jobs_.run_main_thread_tasks();
            if (session_->apply_pending()) begin_scene_upload();
            poll_scene_upload();
            const std::int64_t t_fixed = Clock::now_ns();
            const std::uint32_t steps = fixed_.advance(timer_.delta_ns());
            for (std::uint32_t i = 0; i < steps; ++i) session_->fixed_update(fixed_.step_seconds());
            last_breakdown_.fixed_steps = steps;
            last_breakdown_.fixed_ns = Clock::now_ns() - t_fixed;
            if (renderer_) {
                float w = 0.0f, h = 0.0f;
                renderer_->game_view_points(w, h);
                if (w > 0.0f && h > 0.0f) session_->set_ui_viewport(w, h);
            }
            session_->update(timer_.delta_seconds(), fixed_.alpha());  // alpha: physics interpolation
            session_->build_render_world(render_world_);
            render_world_.skinning = &session_->skinning_frame();
        }

        const bool last_frame = config_.max_frames > 0 && timer_.frame_count() >= config_.max_frames;
        const std::int64_t t_render = Clock::now_ns();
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
        const std::int64_t t_end = Clock::now_ns();
        last_breakdown_.events_ns = t_scene - t_events;
        last_breakdown_.scene_ns = t_render - t_scene;
        last_breakdown_.render_ns = t_end - t_render;
        if (timer_.frame_count() <= kStartupFramesLogged) {
            // Startup diagnostics: the first frames are where window activation and first
            // presents show up. Interval = since the previous frame's start.
            ENGINE_LOG_DEBUG("Startup frame {}: interval {:.2f} ms (game {:.2f} ms); events {:.2f} ms, scene {:.2f} ms, "
                             "render {:.2f} ms",
                             timer_.frame_count(), ns_to_ms(timer_.raw_delta_ns()), ns_to_ms(timer_.delta_ns()),
                             ns_to_ms(t_scene - t_events),
                             ns_to_ms(t_render - t_scene), ns_to_ms(t_end - t_render));
        }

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
    if (config_.bake_lighting) {
        if (!renderer_ || !session_) return 1;
        return bake_lighting(*session_, *renderer_, game_folder_, config_.bake_quality) ? 0 : 1;
    }
    return 0;
}

void Application::shutdown() {
    if (!initialized_ && !window_.is_open() && !platform_.is_initialized()) return;
    if (editor_attached_) {
        config_.editor->detach();
        editor_attached_ = false;
    }
    if (renderer_) renderer_->set_ui_callback({});
    renderer_.reset();  // GPU resources and the swapchain go before the window
    if (session_) session_->shutdown();  // scripts' on_destroy, then the scene
    session_.reset();
    jobs_.shutdown();  // runs (cancelled) loads to their end; their tasks own their data
    window_.destroy();
    platform_.shutdown();
    if (initialized_) ENGINE_LOG_INFO("Engine shut down");
    initialized_ = false;
}

}  // namespace engine
