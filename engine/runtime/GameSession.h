#pragma once

// The running game: the current scene, its assets, its Lua scripts, scene switching and
// hot reloading. Owned by the Application, which calls it at fixed points of the frame:
//
//   apply_pending()      between frames: collects finished asset loads, hot reload, scene
//                        switches; true = the renderer must upload render_assets()
//   fixed_update(step)   once per FixedTimestep step: on_fixed_update, the physics step,
//                        then the physics callbacks (on_collision, on_trigger_enter, ...)
//   update(dt, alpha)    physics interpolation (alpha = FixedTimestep::alpha()), on_start
//                        for new instances, on_update, deferred destruction, animation
//                        (then on_animation_event), world transforms
//   build_render_world() fills the per-frame RenderWorld and the SkinningFrame (no
//                        allocation in steady state)
//
// Asynchronous scene loading (Phase 5). A switch (scene.load, a hot reload, the start
// scene) goes through three steps, none of which blocks the frame:
//   1. parse: the JSON file is read and parsed into a new, inactive Scene (main thread,
//      between frames; scene files are small: about a millisecond for the samples);
//   2. load: the new scene's assets are acquired. Those already alive are shared (no
//      reload); the others load on the job system's workers (AssetManager);
//   3. swap: once every asset of the new scene has loaded (or failed for good), the
//      scene is swapped in at a frame boundary: the old scene's scripts get on_destroy,
//      its asset references are released, the new scene's scripts start.
// With GameSessionDesc::swap_after_upload (the Application), step 3 waits for the
// renderer: once the assets have loaded, apply_pending() returns true and render_assets()
// describes the *pending* scene; the swap happens in render_assets_uploaded(), which the
// application calls when the renderer's asynchronous GPU upload has finished. Until the
// swap the old scene keeps running and rendering. The swap is all at once,
// not progressive: scripts' on_start sees a complete scene, nothing pops in, and one
// renderer upload per switch is easier to schedule than many. scene.loading() and
// scene.load_progress() report the load for loading screens. A newer request replaces
// a pending one.
//
// A scene that fails to parse is reported in the log; at startup the game then runs an
// empty scene, on a hot reload or switch the current scene stays. Fixing the file
// reloads it. Assets that fail to load are logged and their instances are not drawn.
//
// Physics (Phase 7): each active scene has a ScenePhysics (engine/physics/). Model
// colliders ("collider": { "mesh": true }) are cooked on the workers between steps 2
// and 3 above (CollisionMeshCache), so the swap also waits for them. U toggles the
// physics debug view: physics_debug_lines() then holds the wireframes for the renderer.
//
// Animation (Phase 8): SceneAnimation binds the scene's animator components when the scene
// starts and evaluates them every update (on the job system when there are many).
// build_render_world() also fills skinning_frame(): the joint palettes of the skinned
// instances, parallel to RenderWorld::meshes (animation/SkinningFrame.h). State machine
// files (animations/*.json) load with the scene and hot-reload like effects.

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "animation/SceneAnimation.h"
#include "animation/SkinningFrame.h"
#include "assets/AssetManager.h"
#include "audio/AudioEngine.h"
#include "audio/SceneAudio.h"
#include "ecs/PropertyValue.h"
#include "physics/CollisionMeshCache.h"
#include "physics/DebugLines.h"
#include "platform/FileWatcher.h"
#include "rendering/RenderWorld.h"
#include "runtime/RainOcclusion.h"
#include "runtime/SceneDestruction.h"
#include "runtime/SceneFluid.h"
#include "runtime/EffectColliders.h"
#include "runtime/SceneLightmaps.h"
#include "runtime/SceneTerrain.h"
#include "runtime/TerrainErosionRunner.h"
#include "runtime/SceneVegetation.h"
#include "runtime/VegetationColliderPool.h"
#include "scene/Scene.h"
#include "scripting/ScriptHost.h"
#include "simulation/OceanWaves.h"
#include "simulation/ShallowWater.h"
#include "simulation/WaterControl.h"
#include "simulation/WeatherThunder.h"
#include "simulation/Wind.h"
#include "ui/UiContext.h"

namespace engine {

class Input;
class JobSystem;
class ScenePhysics;

struct GameSessionDesc {
    std::filesystem::path game_folder;  // absolute; empty = no game (empty scene, no scripts)
    std::string start_scene;            // relative to the game folder; empty = empty scene
    const Input* input = nullptr;
    std::function<bool(bool)> set_mouse_captured;
    double fixed_step_seconds = 1.0 / 60.0;
    bool hot_reload = true;  // watch scenes/, scripts/ and assets/ for changes
    // Asset loads run here (Background priority). Null: they run inline (tests), so a
    // scene switch completes within one apply_pending().
    JobSystem* jobs = nullptr;
    TranscodeTarget transcode_target = TranscodeTarget::RGBA8;  // from the renderer's device
    // The swap of a loaded scene waits for render_assets_uploaded() (asynchronous GPU
    // upload). False: it happens in apply_pending() (tests, tools without a renderer).
    bool swap_after_upload = false;
    // Audio (plan 3.9): bus volumes and voice count (main.json "audio"); whether to open the
    // output device (false: sounds run silently, as in headless runs and tests).
    audio::AudioSettings audio;
    bool audio_device = false;
    // Game UI (Lua ui.*): the game's own font names (main.json ui.fonts), which follow the
    // built-in "default" and "bold" in the renderer's order (GameUiAssets::fonts); and
    // game.quit(). Null request_quit = game.quit is unavailable.
    std::vector<std::string> ui_fonts;
    std::function<void()> request_quit;
};

class GameSession {
public:
    GameSession();
    ~GameSession();
    GameSession(const GameSession&) = delete;
    GameSession& operator=(const GameSession&) = delete;

    // Starts loading the start scene (with a job system it becomes active in a later
    // apply_pending(); see has_started()).
    bool init(const GameSessionDesc& desc);
    void shutdown();

    // Between frames: collects finished asset loads, applies file changes (hot reload)
    // and swaps in a scene whose assets are ready (or, with swap_after_upload, hands it to
    // the renderer). Returns true if the renderer must upload render_assets() (new scene,
    // or a hot-reloaded asset of the current one); call render_assets_uploaded() once that
    // upload is done. Returns true once per request (render_assets_serial() changes).
    bool apply_pending();
    void fixed_update(double step_seconds);
    // The editor's Scene tab (docs/scene-editor.md): while paused nothing simulates (scripts,
    // physics, animation, weather, effects' spawning; sounds pause), so objects stay where they
    // are put. update() still destroys entities marked by Scene::destroy() and recomputes the
    // transforms, so edits show; loads and hot reload carry on. A scene switched to while paused
    // starts its scripts once the pause ends.
    void set_paused(bool paused);
    bool paused() const { return paused_; }
    // `alpha`: how far the frame is between the last two fixed steps (FixedTimestep::alpha()).
    void update(double dt_seconds, double alpha = 1.0);
    // Also fills the particle effect instances (the one-shot emit counts of e:emit are
    // consumed) and skinning_frame().
    void build_render_world(RenderWorld& out) const;
    // Whether an effect in use names the image `rel` (game-relative) as its flipbook.
    bool effects_use_image(std::string_view rel) const;
    // The bodies and characters at the waterline near `eye` (RenderOcean::wakes).
    std::span<const RenderOceanWake> ocean_wake_sources(const glm::vec3& eye) const;
    // Joint palettes of the frame built by the last build_render_world(): meshes[i] belongs
    // to RenderWorld::meshes[i] (animation/SkinningFrame.h). Valid until the next build.
    const anim::SkinningFrame& skinning_frame() const { return skinning_; }

    // Models and environment with their decoded CPU data, for the renderer's upload: of
    // the pending scene while it waits for its upload (swap_after_upload), else of the
    // current scene.
    SceneRenderAssets render_assets() const;
    // Changes whenever render_assets() describes something new to upload, and when a
    // scene waiting for its upload is dropped (a newer request): an upload that finishes
    // under an older serial is stale and must not be reported.
    std::uint64_t render_assets_serial() const { return serial_; }
    // The renderer has uploaded render_assets(): swaps in the pending scene that waited
    // for it (swap_after_upload), records which models are now on the GPU
    // (AssetManager::mark_uploaded) and drops the CPU copies of the uploaded data.
    // `resident(id, version)`: whether the renderer holds that model (Renderer::has_model; a
    // failed upload is not resident). Empty (tests, tools without a renderer): every model of
    // the request counts as uploaded.
    void render_assets_uploaded(const std::function<bool(std::uint32_t, std::uint64_t)>& resident = {});

    // Loads `path` (relative to the game folder) and waits for its assets (tests and
    // tools; blocks). Returns false (and keeps the current scene) if it cannot be parsed.
    bool load_scene(const std::string& path, PropertyValue data = {});
    // Switches to `path` once it has loaded (parsed at the next apply_pending()). `data`
    // is handed to the new scene's scripts (scene.data()).
    void request_scene(const std::string& path, PropertyValue data = {});

    // False until the start scene (or the empty fallback) became active.
    bool has_started() const { return started_; }
    // A scene is loading in the background (the current one keeps running).
    bool loading() const { return pending_ != nullptr || !requested_scene_.empty(); }
    float load_progress() const;  // 0..1 of the pending load; 1 when nothing loads
    const std::string& loading_path() const;

    Scene& scene() { return *scene_; }
    const Scene& scene() const { return *scene_; }
    ScriptHost& scripts() { return scripts_; }
    AssetManager& assets() { return assets_; }
    const std::string& scene_path() const { return scene_path_; }
    const ScriptTime& time() const { return time_; }
    const PropertyValue& scene_data() const { return scene_data_; }
    ScenePhysics* physics() { return physics_.get(); }  // null before the first scene starts
    SceneAnimation& animation() { return animation_; }
    // Audio (plan 3.9): the engine (device, clip cache, voices; lives as long as the session) and
    // the running scene's sources and listener (audio/SceneAudio.h).
    audio::AudioEngine& audio() { return audio_; }
    audio::SceneAudio& scene_audio() { return scene_audio_; }
    // The running scene's terrain (heights, physics shape); null when it has none.
    const SceneTerrain::Build* terrain() const { return terrain_.active(); }
    // The running scene's ocean waves on the CPU (buoyancy, Lua); null when it has no ocean.
    ocean::OceanWaves* ocean() { return has_ocean_ ? &ocean_ : nullptr; }
    // The running scene's terrain water (lakes, rivers: the `water` component); null when it has
    // none. Stepped at the fixed steps (before physics); Lua (water.*) changes it through
    // water_control().
    water::ShallowWater* water() { return has_water_ ? &water_ : nullptr; }
    const water::ShallowWater* water() const { return has_water_ ? &water_ : nullptr; }
    const water::WaterControl& water_control() const { return water_control_; }
    // The bodies, characters and script ripples at the terrain water's surface near `eye`
    // (RenderWater::wakes): the nearest first-come up to the array's size.
    std::span<const RenderOceanWake> water_wake_sources(const glm::vec3& eye) const;
    // The running scene's wind (Phase 9c): its `wind` component (or environment.wind), as
    // scripts changed it, and where its gusts are now.
    const wind::WindDesc& wind() const { return wind_; }
    const wind::WindPhase& wind_phase() const { return wind_phase_; }
    // The running scene's weather (Phase 9c); null when it has no `weather` component.
    const weather::WeatherSystem* weather() const { return has_weather_ ? &weather_ : nullptr; }
    weather::WeatherSystem* weather() { return has_weather_ ? &weather_ : nullptr; }
    const RainOcclusion& rain_occlusion() const { return rain_occlusion_; }
    // Run-time erosion (README "Run-time erosion"): terrain.erode requests.
    const TerrainErosionRunner& terrain_erosion() const { return terrain_erosion_; }
    const VegetationColliderPool& trunk_pool() const { return trunk_pool_; }
    // How far the cloud field has drifted downwind (x, z metres, wrapped); clouds on/off.
    glm::dvec2 cloud_drift() const { return cloud_drift_; }
    bool has_clouds() const { return has_clouds_; }
    // The running scene's particle fluid (Phase 9d); null when it has none.
    fluid::FluidController* fluid() { return fluid_.controller(); }
    const SceneFluid& scene_fluid() const { return fluid_; }  // the water surface bodies float on
    // Light probes at run time (Phase 10a): what scripts set with light_probes.* and
    // reflection_probe.*, handed to the renderer every frame.
    const probes::ProbeControl& probe_control() const { return probe_control_; }

    // Baked lightmaps (Phase 10b): the running scene's static instances (whole models and
    // mesh_renderer.mesh parts: what a bake lightmaps), its main terrain (null heights without
    // one), its `lightmaps` settings (null without the component) and the bake's folder
    // (game-relative: lightmaps.path, or baked/<scene file name>).
    struct LightmapInstance {
        std::string entity;
        std::string model;
        glm::mat4 world{1.0f};
        std::int32_t mesh_index = -1;  // MeshRenderer::mesh_index (-1: whole model, or by name)
        std::string mesh_name;
    };
    std::vector<LightmapInstance> lightmap_instances() const;
    struct LightmapTerrain {
        std::string entity;
        std::shared_ptr<const terrain::TerrainHeightfield> heights;
        glm::vec3 origin{0.0f};
    };
    LightmapTerrain lightmap_terrain() const;
    const SceneLightmaps& scene_lightmaps() const { return lightmaps_; }
    lightmap::LightmapControl& lightmap_control() { return lightmap_control_; }
    const lightmap::LightmapSettings* lightmap_settings() const;
    std::string lightmap_folder() const;
    // Destruction (Phase 11): the destructible entities' pieces, pools and fractures.
    SceneDestruction& destruction() { return destruction_; }
    const SceneDestruction& destruction() const { return destruction_; }
    // The running scene's scattered vegetation; null when it has none.
    const SceneVegetation::Build* vegetation() const { return vegetation_.active(); }

    // The game UI (Lua ui.*) lays itself out in a viewport of this size in points (the renderer's
    // game view; 1280 x 720 until set).
    void set_ui_viewport(float width, float height) {
        ui_view_w_ = width;
        ui_view_h_ = height;
    }
    const ui::UiContext& ui() const { return ui_; }

    // Physics debug view (U): wireframes of the bodies near the camera, rebuilt every
    // update while it is on; empty while it is off.
    bool physics_debug_view() const { return physics_debug_view_; }
    void set_physics_debug_view(bool on) { physics_debug_view_ = on; }
    const DebugLineList& physics_debug_lines() const { return physics_debug_lines_; }

private:
    // A parsed scene waiting for its assets.
    struct Pending {
        std::string path;
        std::unique_ptr<Scene> scene;
        EnvironmentHandle environment;
        std::vector<EffectHandle> preload_effects;  // Scene::preload_effects, resolved
        std::vector<audio::ClipHandle> preload_sounds;  // Scene::preload_sounds, resolved
        PropertyValue data;
        std::int64_t start_ns = 0;
        std::size_t error_count = 0;
        bool uploading = false;  // loaded; waiting for render_assets_uploaded()
        std::vector<std::pair<std::uint32_t, std::uint64_t>> versions;  // what was handed out
    };

    bool begin_load(const std::string& path, PropertyValue data);
    void activate_pending();
    void drop_pending();
    std::vector<ModelHandle> pending_models() const;
    bool pending_sounds_settled() const;
    std::vector<AnimationGraphHandle> pending_graphs() const;
    void dispatch_animation_events();
    // Root motion (docs/animation.md "Root motion"): moves each animator's entity, or the
    // character controller of it or of an ancestor, by what its root bone moved this frame.
    void apply_root_motion(float dt);
    // The entity whose physics body or character is `e`'s own (e or an ancestor), or null.
    entt::entity physics_owner(entt::entity e) const;
    // Acquires the asset handles of every MeshRenderer of `scene` (errors are logged).
    void acquire_assets(Scene& scene, std::string_view file);
    void acquire_assets(Scene& scene, entt::entity e, std::string_view file);
    void release_assets(Scene& scene);
    // Particle effects (Phase 6c): the `particles` components' and the scene's preload_effects
    // are acquired with the scene, so every effect is uploaded with it.
    void acquire_effects(Scene& scene, std::string_view file, std::vector<EffectHandle>& preload);
    void release_effects(Scene& scene, std::vector<EffectHandle>& preload);
    std::vector<EffectHandle> effects_of(const Scene& scene, const std::vector<EffectHandle>& preload) const;
    // The description an instance uses: the effect's, with the component's loop override applied
    // (cached per effect version).
    std::shared_ptr<const fx::EffectDesc> effect_desc(EffectHandle h, Particles::LoopOverride loop) const;
    void update_effects(double dt);
    void read_scene_wind();
    // The `clouds` and `weather` components of the running scene (Phase 9c).
    void read_scene_weather();
    // Every frame: the weather's blends, the wind it drives, the clouds' drift.
    void update_weather(double dt);
    // The `light_probes` and `reflection_probe` components of the running scene (Phase 10a).
    void read_scene_probes();
    // Run-time exposure control (Lua exposure.*) back to the scene's settings.
    void read_scene_exposure();
    // Starts (or checks) the pending scene's vegetation scatter; true when it is ready.
    bool prepare_vegetation();
    // The ocean follows the scene's wind when its file gave none (Ocean::wind_from_scene).
    void apply_wind_to_ocean();
    // The terrain water's detail waves follow the scene's wind (WaterControl::wind_from_scene).
    void apply_wind_to_water();
    EnvironmentHandle acquire_environment(const Scene& scene, std::string_view file);
    void start_scripts();
    void start_physics();
    void start_ocean();
    void start_water();
    // The terrain water's bed at world (x, z): the highest terrain there (holes excluded), or
    // kDryBed outside every terrain, so no water ever stands there.
    float water_bed(float x, float z) const;
    void dispatch_physics_events();
    void update_physics_debug_lines();
    void handle_file_changes();
    // An asset of the current scene has a new version (hot reload, or a run-time model that
    // finished). `models_only`: every change is a generated model (destruction's run-time pieces).
    bool current_assets_changed(bool& models_only);
    std::vector<std::pair<std::uint32_t, std::uint64_t>> asset_versions(const Scene& scene,
                                                                        EnvironmentHandle environment,
                                                                        const std::vector<EffectHandle>& preload) const;

    GameSessionDesc desc_;
    std::unique_ptr<Scene> scene_;
    std::string scene_path_;  // game-relative; empty = no scene file
    PropertyValue scene_data_;  // scene.load data the current scene started with
    EnvironmentHandle environment_;
    std::vector<EffectHandle> preload_effects_;  // the current scene's Scene::preload_effects
    // The wind (Phase 9c): the `wind` component (or environment.wind) as scripts change it
    // (wind.*, scene.set_wind), and its gusts' phase, advanced every update.
    wind::WindDesc wind_;
    wind::WindPhase wind_phase_;
    bool ocean_follows_wind_ = false;
    // Clouds and weather (Phase 9c): the scene's layer, its drift, the weather's state machine.
    bool has_clouds_ = false;
    clouds::CloudsDesc clouds_desc_;
    glm::dvec2 cloud_drift_{0.0};
    bool has_weather_ = false;
    weather::WeatherSystem weather_;
    // Thunder (README "Weather"): the weather component's clip, and the flashes waiting for
    // their sound to arrive (played through the audio engine when due).
    std::string thunder_clip_;
    float thunder_volume_ = 1.0f;
    std::uint64_t thunder_flashes_ = 0;  // weather_.flash_count() already scheduled
    weather::ThunderScheduler thunder_;
    void update_thunder(double dt);
    // Rain occlusion (README "Weather"): shelters around the camera, cast while it is wet.
    RainOcclusion rain_occlusion_;
    void update_rain_occlusion();
    // Run-time erosion (README "Run-time erosion"): the requests, and per terrain slot the last
    // edits for the renderer. terrain_index_: slot -> dense index (Lua's terrains, the renderer's
    // terrain and more_terrains), ~0 = not used.
    TerrainErosionRunner terrain_erosion_;
    // mesh_renderer entities drawn by the vegetation's static layers (sorted entt ids).
    std::vector<std::uint32_t> impostor_entities_;
    std::array<RenderTerrainLive, terrain::kMaxTerrains> terrain_live_{};
    std::array<std::size_t, terrain::kMaxTerrains> terrain_index_{};
    void update_terrain_erosion();
    // Pooled tree colliders (vegetation.trunks.pool): bodies that follow cameras and characters.
    VegetationColliderPool trunk_pool_;
    void update_trunk_pool();
    // Light probes (Phase 10a): run-time control and the reflection probes in renderer order.
    probes::ProbeControl probe_control_;
    bool has_light_probes_ = false;
    // Baked lightmaps (Phase 10b): the scene's bake and its run-time control (Lua lightmaps.*).
    SceneLightmaps lightmaps_;
    lightmap::LightmapControl lightmap_control_;
    // Exposure (Lua exposure.*): run-time control, the scene's automatic exposure setting, and
    // what the renderer measured (written through RenderWorld::exposure.feedback).
    exposure::ExposureControl exposure_control_;
    bool scene_auto_exposure_ = true;
    mutable exposure::ExposureFeedback exposure_feedback_;
    std::vector<entt::entity> reflection_probe_entities_;
    struct EffectVariant {
        std::uint32_t slot = 0;
        std::uint64_t version = 0;
        Particles::LoopOverride loop = Particles::LoopOverride::Effect;
        std::shared_ptr<const fx::EffectDesc> desc;
    };
    mutable std::vector<EffectVariant> effect_variants_;
    AssetManager assets_;
    audio::AudioEngine audio_;        // shared across scenes (clip cache)
    audio::SceneAudio scene_audio_;   // the running scene's sources
    ScriptHost scripts_;
    ScriptTime time_;
    std::string requested_scene_;
    PropertyValue requested_data_;
    std::unique_ptr<Pending> pending_;
    std::string overlay_text_;  // hud.text, cleared every frame
    ui::UiContext ui_;           // ui.*, a new frame every update
    float ui_view_w_ = 1280.0f, ui_view_h_ = 720.0f;
    bool mouse_captured_ = false;  // input.set_mouse_captured, across scenes
    bool started_ = false;
    // Versions of the current scene's assets last handed to the renderer (asset hot reload).
    std::vector<std::pair<std::uint32_t, std::uint64_t>> requested_versions_;
    std::uint64_t serial_ = 0;
    // The last request only changed the current scene's model list (SceneRenderAssets::models_only).
    bool models_only_request_ = false;

    FileWatcher watcher_;
    FileWatcher asset_watcher_;
    std::vector<std::filesystem::path> changed_files_;  // reused
    bool reload_scene_ = false;

    CollisionMeshCache collision_meshes_;  // shared across scenes
    SceneTerrain terrain_;                 // the terrain's heights and physics height field (Phase 9a)
    SceneVegetation vegetation_;           // the scattered vegetation layers (Phase 9c)
    SceneFluid fluid_;                     // the particle fluid (Phase 9d)
    mutable EffectColliders effect_colliders_;  // shapes particles collide with (filled by build_render_world)
    SceneDestruction destruction_;         // destructible entities (Phase 11)
    float alpha_ = 1.0f;                   // the last update's fixed-step alpha (fluid drawing)
    std::unique_ptr<ScenePhysics> physics_;
    // The ocean (Phase 9b): its CPU waves, configured from the scene's `ocean` component when
    // the scene starts; scripts may change the wind (ocean.set_wind). Evaluated lazily at the
    // physics steps' time (buoyancy); Lua and the renderer's underwater test read the same
    // waves (at most one fixed step old).
    mutable ocean::OceanWaves ocean_;
    mutable std::array<RenderOceanWake, 32> ocean_wakes_{};  // filled by build_render_world (no allocation)
    bool has_ocean_ = false;
    ocean::OceanDesc ocean_desc_;
    std::uint64_t ocean_generation_ = 0;
    double physics_time_ = 0.0;  // seconds of fixed steps since the scene started
    // The terrain water (lakes, reservoirs, rivers): the CPU simulation, configured from the
    // scene's `water` component when the scene starts and stepped at every fixed step before
    // physics (bodies float on it, so it is deterministic with --fixed-dt). Lua changes it
    // (water.*) directly and through water_control_ (rain, look, wind, ripples).
    water::ShallowWater water_;
    water::WaterControl water_control_;
    bool has_water_ = false;
    water::WaterDesc water_desc_;  // the component's (sources and drains relative, as in the file)
    std::uint64_t water_generation_ = 0;
    bool scene_wind_found_ = false;  // the scene has a `wind` component (the water may follow it)
    // The terrains the water's bed is sampled from (slot order, as SceneTerrain::active_all), kept
    // here so a run-time erosion can update one and refresh the bed under it.
    struct WaterBedTerrain {
        std::shared_ptr<const terrain::TerrainHeightfield> heights;
        glm::vec3 origin{0.0f};
    };
    std::array<WaterBedTerrain, terrain::kMaxTerrains> water_beds_{};
    mutable std::array<RenderOceanWake, 64> water_wakes_{};  // filled by build_render_world (no allocation)
    SceneAnimation animation_;
    mutable anim::SkinningFrame skinning_;  // filled by build_render_world()
    DebugLineList physics_debug_lines_;
    bool physics_debug_view_ = false;
    bool paused_ = false;  // set_paused()
    // Destroys the entities marked by Scene::destroy() (scripts, physics, audio, assets).
    void flush_destroyed_entities();
};

}  // namespace engine
