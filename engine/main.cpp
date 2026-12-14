#include <chrono>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <optional>

#include "core/Application.h"
#include "core/CommandLine.h"
#include "core/Log.h"
#include "editor/Editor.h"
#include "editor/ProjectContext.h"
#include "editor/ProjectList.h"

// The engine runtime: `engine [simulation-folder] [--frames N] [--screenshot PATH] [--headless [--size WxH]]
// [--background | --foreground] [--editor] [--fixed-dt DT] [--log-level LEVEL] [--no-frame-limit] [--mute]`.
// Exit codes: 0 success, 1 startup failure, 2 bad command line.
int main(int argc, char** argv) {
    engine::log::init();

    const engine::CommandLineResult cl = engine::parse_command_line(argc, argv);
    if (!cl.ok()) {
        ENGINE_LOG_ERROR("{}", cl.error);
        std::fputs(engine::command_line_usage().data(), stderr);
        engine::log::shutdown();
        return 2;
    }
    if (cl.options.show_help) {
        std::fputs(engine::command_line_usage().data(), stdout);
        engine::log::shutdown();
        return 0;
    }
    if (cl.options.log_level) engine::log::set_level(*cl.options.log_level);

    engine::ApplicationConfig config;
    config.game_folder = cl.options.game_folder;
    config.max_frames = cl.options.max_frames;
    config.screenshot_path = cl.options.screenshot_path;
    if (cl.options.no_frame_limit) config.frame_rate_limit = -1.0;
    if (cl.options.headless) {
        config.run_mode = engine::RunMode::Headless;
        config.headless_width = cl.options.headless_width();
        config.headless_height = cl.options.headless_height();
    } else if (cl.options.quiet_window()) {
        config.run_mode = engine::RunMode::Background;
    }
    config.fixed_dt = cl.options.effective_fixed_dt();
    config.start_scene = cl.options.scene;
    config.bake_lighting = cl.options.bake_lighting;
    config.bake_quality = cl.options.quality;
    config.backend = cl.options.backend;
    config.audio_device = cl.options.audio_device();

    // Inter: the editor's UI, and the game UI's built-in "default" and "bold" fonts.
    config.editor_font_dir = engine::editor::find_font_dir().string();

    // --editor: the chat + game window (engine/editor). The Application only sees the hooks.
    // Without a game folder the editor opens on its start page; picking a project there (or
    // "Projects..." in the editor) closes the run and the loop starts the next one.
    int exit_code = 1;
    std::optional<std::filesystem::path> next_project;
    for (;;) {
        std::unique_ptr<engine::EditorHooks> editor;
        if (cl.options.editor) {
            if (!config.game_folder.empty()) {
                // The editor starts from an empty project: a folder that is not a game yet gets the
                // bare files (game.json, an empty scene), before the runtime reads game.json.
                std::string error;
                if (engine::editor::ensure_empty_project(config.game_folder, &error)) {
                    ENGINE_LOG_INFO("Editor: created an empty project in {}", config.game_folder);
                } else if (!error.empty()) {
                    ENGINE_LOG_WARN("Editor: could not create the empty project: {}", error);
                }
                const auto now = std::chrono::system_clock::now().time_since_epoch();
                engine::editor::remember_project(engine::editor::projects_root(), config.game_folder,
                                                 std::chrono::duration_cast<std::chrono::seconds>(now).count());
            }
            engine::editor::EditorOptions options;
            next_project.reset();
            options.open_project = [&next_project](const std::filesystem::path& folder) { next_project = folder; };
            editor = engine::editor::create_editor(options);
            config.editor = editor.get();
        }
        {
            engine::Application app;
            exit_code = app.init(config) ? app.run() : 1;
            app.shutdown();
        }
        config.editor = nullptr;
        // A run closed to open another project ended early on purpose (a missing --screenshot of it is no failure).
        if (!cl.options.editor || !next_project) break;
        config.game_folder = next_project->string();
        config.start_scene.clear();  // --scene belonged to the first project
    }

    engine::log::shutdown();
    return exit_code;
}
