#pragma once

// The running game: the current scene, its assets, its Lua scripts, scene switching and
// hot reloading. Owned by the Application, which calls it at fixed points of the frame:
//
//   apply_pending()      between frames: hot reload and scene switches (may load files)
//   fixed_update(step)   once per FixedTimestep step: on_fixed_update
//   update(dt)           on_start for new instances, on_update, deferred destruction,
//                        world transforms
//   build_render_world() fills the per-frame RenderWorld (no allocation in steady state)
//
// A scene that fails to load is reported in the log; at startup the game then runs an
// empty scene, on a hot reload or switch the current scene stays. Fixing the file
// reloads it.

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "assets/AssetManager.h"
#include "platform/FileWatcher.h"
#include "rendering/RenderWorld.h"
#include "scene/Scene.h"
#include "scripting/ScriptHost.h"

namespace engine {

class Input;

struct GameSessionDesc {
    std::filesystem::path game_folder;  // absolute; empty = no game (empty scene, no scripts)
    std::string start_scene;            // relative to the game folder; empty = empty scene
    const Input* input = nullptr;
    std::function<bool(bool)> set_mouse_captured;
    double fixed_step_seconds = 1.0 / 60.0;
    bool hot_reload = true;  // watch scenes/ and scripts/ for changes
};

class GameSession {
public:
    GameSession();
    ~GameSession();
    GameSession(const GameSession&) = delete;
    GameSession& operator=(const GameSession&) = delete;

    bool init(const GameSessionDesc& desc);
    void shutdown();

    // Between frames: applies file changes (hot reload) and a requested scene switch.
    // Returns true if the scene was replaced: the renderer must then load render_assets().
    bool apply_pending();
    void fixed_update(double step_seconds);
    void update(double dt_seconds);
    void build_render_world(RenderWorld& out) const;

    // Models and environment of the current scene, for Renderer::load_scene_assets.
    SceneRenderAssets render_assets() const;

    // Loads `path` (relative to the game folder) now. Returns false (and keeps the current
    // scene) if it cannot be loaded. Use request_scene() during a frame.
    bool load_scene(const std::string& path);
    // Switches to `path` at the next apply_pending().
    void request_scene(const std::string& path) { requested_scene_ = path; }

    Scene& scene() { return *scene_; }
    const Scene& scene() const { return *scene_; }
    ScriptHost& scripts() { return scripts_; }
    AssetManager& assets() { return assets_; }
    const std::string& scene_path() const { return scene_path_; }
    const ScriptTime& time() const { return time_; }

private:
    // Acquires the asset handles of every MeshRenderer of `scene` (errors are logged).
    void acquire_assets(Scene& scene, std::string_view file);
    void acquire_assets(Scene& scene, entt::entity e, std::string_view file);
    void release_assets(Scene& scene);
    void start_scripts();
    void handle_file_changes();

    GameSessionDesc desc_;
    std::unique_ptr<Scene> scene_;
    std::string scene_path_;  // game-relative; empty = no scene file
    AssetManager assets_;
    ScriptHost scripts_;
    ScriptTime time_;
    std::string requested_scene_;
    std::string overlay_text_;  // hud.text, cleared every frame

    FileWatcher watcher_;
    std::vector<std::filesystem::path> changed_files_;  // reused
    bool reload_scene_ = false;
};

}  // namespace engine
