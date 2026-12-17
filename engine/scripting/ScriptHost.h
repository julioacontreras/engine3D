#pragma once

// Lua scripting host: one sandboxed Lua 5.4 state per scene (sol2 bindings). Runs the
// Script components' callbacks:
//
//   on_start(self)            once, before the instance's first update (and after a hot reload)
//   on_fixed_update(self, dt) every fixed simulation step (FixedTimestep), dt = step length
//   on_update(self, dt)       every frame, dt = the frame's (clamped) delta
//   on_destroy(self)          when the entity is destroyed or the scene unloads
//   on_collision(self, other, info), on_collision_end(self, other),
//   on_trigger_enter(self, other), on_trigger_exit(self, other)
//                             physics events, after the fixed step that produced them
//   on_animation_event(self, event, clip)
//                             the entity's animator: "loop" or "end" of the current clip
//
// Every callback is optional. `self` is a table per instance: self.entity (the entity),
// self.id (its id) and the script's properties from the scene file (self.speed, ...);
// scripts may store their own state in it.
//
// Error policy: a Lua error never reaches the engine. It is logged with file:line and a
// traceback, and that one instance is disabled until its script is reloaded. A callback
// that runs too long (an endless loop) is stopped by an instruction budget the same way.
//
// Sandbox: no io, os.execute and friends, loadfile, dofile, load, string.dump, debug or
// package. require() loads modules from the game's scripts/ folder only. The API is
// listed in engine/scripting/README.md.
//
// Lua and sol2 types stay inside engine/scripting/ (pimpl).

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <entt/entity/fwd.hpp>
#include <glm/glm.hpp>

#include "ecs/PropertyValue.h"
#include "rendering/ExposureDesc.h"  // plain data (exposure control)
#include "rendering/LightmapDesc.h"  // plain data (lightmap control)
#include "rendering/ProbeDesc.h"  // plain data (light probe control)
#include "simulation/TerrainDesc.h"  // plain data (kMaxTerrains)
#include "simulation/Weather.h"
#include "simulation/Wind.h"

namespace engine {

class AssetManager;
class Input;
class Scene;
class ScenePhysics;
namespace terrain {
struct TerrainHeightfield;
}
namespace ocean {
class OceanWaves;
struct OceanLook;
}
namespace water {
struct WaterControl;
}
namespace fracture {
class DestructionControl;
}
namespace fluid {
class FluidController;
}
namespace audio {
class SceneAudio;
}
namespace ui {
class UiContext;
}

// Clock values the `time` API returns; the owner updates them each frame.
struct ScriptTime {
    double delta = 0.0;        // this frame's delta (s), clamped
    double fixed_delta = 0.0;  // fixed step length (s)
    double elapsed = 0.0;      // time since the scene started (s), sum of clamped deltas
    std::uint64_t frame = 0;   // frames since the scene started
};

// Services the scripting API uses. Pointers are borrowed and must outlive the host;
// any of them may be null (the API then reports "not available" or neutral values).
struct ScriptContext {
    std::filesystem::path game_folder;  // scripts and require() resolve inside it
    const Input* input = nullptr;
    const ScriptTime* time = nullptr;
    AssetManager* assets = nullptr;  // scene.spawn with a mesh_renderer uses already loaded models only
    // scene.load(path[, data]): the owner loads the scene in the background and switches
    // at a frame boundary; `data` (a copy of a plain Lua table, or null) is handed to the
    // new scene. Null = unavailable.
    std::function<void(const std::string& path, PropertyValue data)> request_scene_load;
    // scene.data(): what the scene.load call that started this scene passed. Null = none.
    const PropertyValue* scene_data = nullptr;
    // scene.loading() and scene.load_progress() (0..1). Null = never loading.
    std::function<bool()> scene_loading;
    std::function<float()> scene_load_progress;
    // input.set_mouse_captured(on): hides the cursor and reports relative motion (mouse
    // look). Returns whether it worked. Null = unavailable.
    std::function<bool(bool)> set_mouse_captured;
    // hud.text(...) appends lines here; the owner clears it every frame and shows it.
    std::string* overlay_text = nullptr;
    // ui.* (the game UI, engine/ui/UiContext.h): owned by the session, which begins and ends
    // its frame around on_update. Null = unavailable (ui.* calls do nothing).
    ui::UiContext* ui = nullptr;
    // game.quit(): the game ends after this frame. Null = unavailable (game.quit logs a warning).
    std::function<void()> request_quit;
    // physics.* and the entity physics methods. Null = unavailable (they report an error).
    ScenePhysics* physics = nullptr;
    // terrain.* (Phase 9a): the scene's terrain heights and the world position of their local
    // (0, 0, 0). Null = the scene has no terrain (terrain.height returns nil).
    const terrain::TerrainHeightfield* terrain = nullptr;
    glm::vec3 terrain_origin{0.0f};
    // Every terrain of the scene (several terrains; file order, the first is `terrain` above):
    // terrain.height and the other queries look at all of them; their entity ids pick one.
    struct TerrainRef {
        const terrain::TerrainHeightfield* heights = nullptr;
        glm::vec3 origin{0.0f};
        std::string id;
    };
    std::array<TerrainRef, terrain::kMaxTerrains> terrains{};
    // terrain.erode (README "Run-time erosion"): queues an erosion of a disc of terrain `index`
    // (in `terrains`); returns the request id, or 0 and `error`. terrain.erosion_pending: requests
    // not finished. Null = unavailable.
    struct TerrainErode {
        std::size_t index = 0;
        glm::vec2 center{0.0f};  // world x, z
        float radius = 32.0f;    // m
        std::uint32_t droplets = 0;
        terrain::TerrainErosion params;  // thermal_iterations = passes; droplets_per_km2 unused
        std::uint32_t seed = 0;
    };
    std::function<std::uint64_t(const TerrainErode&, std::string&)> terrain_erode;
    std::function<std::size_t()> terrain_erosion_pending;
    // ocean.* (Phase 9b): the scene's ocean waves on the CPU (ocean.height, ocean.set_wind).
    // Null = the scene has no ocean (ocean.height returns nil).
    ocean::OceanWaves* ocean = nullptr;
    // ocean.set_look: the ocean's look the session hands the renderer (RenderOcean::desc.look).
    ocean::OceanLook* ocean_look = nullptr;
    // water.* (terrain water; simulation/WaterControl.h): owned by the session. Null, or a null
    // `sim` inside = the scene has no water (the queries return nil, the setters false).
    water::WaterControl* water = nullptr;
    // Called for entities created by scene.spawn (for example to resolve their assets).
    std::function<void(entt::entity)> on_spawned;
    // effects.* and scene.set_wind. `effect_available(reference, error)`: whether the scene
    // loaded the effect (effects load with the scene); false sets `error`. Null = every effect
    // is accepted (tests without a session).
    // wind.* and scene.set_wind (Phase 9c): the scene's wind, owned by the session and read by
    // the renderer (particles, vegetation) and the ocean; `wind_phase` where its gusts are now
    // (wind.at). Null = unavailable.
    wind::WindDesc* wind = nullptr;
    const wind::WindPhase* wind_phase = nullptr;
    // weather.* (Phase 9c): the scene's weather, owned by the session (it applies the values to
    // the wind, the renderer and the rain and snow). Null = the scene has no weather component.
    weather::WeatherSystem* weather = nullptr;
    // fluid.* (Phase 9d): the scene's particle fluid, owned by the session (the renderer
    // simulates it). Null = the scene has no fluid component.
    fluid::FluidController* fluid = nullptr;
    // light_probes.* and reflection_probe.* (Phase 10a): the probes' run-time control, owned by
    // the session (the renderer reads it every frame); whether the scene has a probe volume; its
    // reflection probes in the order the renderer has them. Null control = unavailable.
    probes::ProbeControl* probe_control = nullptr;
    bool light_probe_volume = false;
    std::vector<entt::entity> reflection_probes;
    // exposure.*: the exposure's run-time control and what the renderer measured, owned by the
    // session; whether the scene's automatic exposure is on. Null control = unavailable.
    exposure::ExposureControl* exposure_control = nullptr;
    const exposure::ExposureFeedback* exposure_feedback = nullptr;
    bool scene_auto_exposure = true;
    // lightmaps.* (Phase 10b): the bake's run-time control, owned by the session; whether the scene
    // runs with a bake. Null control = unavailable.
    lightmap::LightmapControl* lightmap_control = nullptr;
    bool lightmaps_baked = false;
    // destructible.* and e:fracture (Phase 11): the destruction system, owned by the session.
    // Null = unavailable.
    fracture::DestructionControl* destruction = nullptr;
    std::function<bool(const std::string& reference, std::string& error)> effect_available;
    // audio.* and the entity sound methods (plan 3.9): the running scene's audio, owned by the
    // session. Null = unavailable (audio.available() is false; the other functions report it).
    audio::SceneAudio* audio = nullptr;
    // Instruction budget per callback (endless-loop protection); 0 = unlimited.
    std::uint64_t instruction_budget = 200'000'000;
};

class ScriptHost {
public:
    ScriptHost();
    ~ScriptHost();
    ScriptHost(const ScriptHost&) = delete;
    ScriptHost& operator=(const ScriptHost&) = delete;

    // Creates the Lua state for `scene` and queues every Script component for start.
    bool init(Scene& scene, ScriptContext context);
    // Runs on_destroy for every live instance and closes the Lua state.
    void shutdown();
    bool initialized() const { return impl_ != nullptr; }

    // Creates instances for queued Script components (scene load, scene.spawn) and runs
    // their on_start. Cheap when nothing is queued.
    void start_pending();
    void fixed_update(double dt);
    void update(double dt);

    // Physics callbacks of `self`'s script (nothing happens if it has none, or no such
    // callback). `point` is on self's surface, `normal` points from self to other,
    // `speed` is the approach speed along it (m/s).
    struct Collision {
        glm::vec3 point{0.0f};
        glm::vec3 normal{0.0f};
        float speed = 0.0f;
    };
    void on_collision(entt::entity self, entt::entity other, const Collision& info);
    void on_collision_end(entt::entity self, entt::entity other);
    void on_trigger(entt::entity self, entt::entity other, bool enter);
    // Animation: `event` is "loop" or "end", `clip` the clip's name.
    void on_animation_event(entt::entity self, std::string_view event, std::string_view clip);

    // The entity is about to be destroyed: runs its on_destroy and frees the instance.
    void on_entity_destroyed(entt::entity e);
    // Queues an entity's Script component for start (after it was added from C++).
    void queue_start(entt::entity e);
    // Run-time terrain edits: terrain `index` (ScriptContext::terrains) has new heights.
    void set_terrain_heights(std::size_t index, const terrain::TerrainHeightfield* heights);

    // Hot reload: re-reads `game_path` (for example "scripts/rotate.lua"), rebuilds every
    // instance that uses it (or every instance, if it is a module loaded by require) and
    // runs on_start again; entity state (transforms, components) is kept. Returns the
    // number of instances reloaded.
    std::size_t reload_script(std::string_view game_path);

    // Runs a chunk in a fresh sandboxed environment (tests, debugging). Returns false and
    // sets `error` on a Lua error.
    bool run_string(std::string_view code, std::string_view chunk_name, std::string* error = nullptr);

    std::size_t instance_count() const;  // live instances
    std::size_t disabled_count() const;  // instances disabled by an error
    std::size_t error_count() const;     // errors logged since init

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine
