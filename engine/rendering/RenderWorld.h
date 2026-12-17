#pragma once

// What the scene hands to the renderer. Plain data: no ECS, Lua or JSON types, so the
// renderer does not depend on the scene runtime (and tests can build a RenderWorld by hand).
//
// Two kinds of handoff:
// - SceneRenderAssets, when a scene becomes active (or an asset was hot-reloaded): the
//   models and the environment the scene uses, already decoded on the CPU by the asset
//   pipeline (assets/AssetManager.h, on worker threads). The renderer uploads new data
//   and reuses its GPU copies of the rest; it reads no files. Data pointers may be null
//   for assets the renderer already holds at that version (the CPU copy is dropped after
//   the upload).
// - RenderWorld, every frame: what to draw this frame. Built by the scene runtime into
//   vectors that keep their capacity, so building it does not allocate in steady state.
//
// Conventions: world matrices map model space to world space (right-handed, +Y up,
// metres). Cameras and lights look along their local -Z axis. Angles are radians here.

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <glm/glm.hpp>

#include "physics/DebugLines.h"  // plain data (no physics-library types)
#include "rendering/ExposureDesc.h"    // plain data (automatic exposure)
#include "rendering/LightmapDesc.h"    // plain data (baked lightmaps)
#include "rendering/ParticleEffect.h"  // plain data (effect descriptions)
#include "rendering/ProbeDesc.h"       // plain data (light probes)
#include "simulation/CloudsDesc.h"      // plain data (cloud layer)
#include "simulation/FluidController.h"  // plain data (fluid frame, feedback)
#include "simulation/OceanDesc.h"       // plain data (ocean parameters)
#include "simulation/TerrainDesc.h"     // plain data (terrain parameters)
#include "simulation/VegetationDesc.h"  // plain data (vegetation layers)
#include "simulation/WaterDesc.h"       // plain data (terrain water)
#include "simulation/Wind.h"            // plain data (wind field)

namespace engine {

namespace ui {
struct UiFrame;  // ui/UiFrame.h
}
namespace anim {
struct SkinningFrame;  // animation/SkinningFrame.h
}

struct ModelData;        // assets/GltfLoader.h
namespace terrain {
struct TerrainHeightfield;  // simulation/TerrainHeightfield.h
}
struct EnvironmentData;  // assets/EnvironmentImage.h

// Index of a model in SceneRenderAssets::models (the AssetManager's handle index).
using RenderModelId = std::uint32_t;
inline constexpr RenderModelId kInvalidRenderModel = ~0u;

struct RenderModelAsset {
    RenderModelId id = kInvalidRenderModel;
    std::filesystem::path path;  // absolute path to the .gltf / .glb file (identity, labels)
    std::uint64_t version = 0;   // the GPU copy stays valid while (path, version) is unchanged;
                                 // 0 = the file failed to load (nothing to draw)
    // Decoded CPU data to upload. Null when the renderer should already hold this
    // (path, version); a model it does not hold and has no data for is not drawn.
    std::shared_ptr<const ModelData> data;
};

// Sky model of a scene (scene format: environment.sky).
enum class RenderSky : std::uint8_t {
    Hdri,        // the environment image (or the built-in sky): background and lighting
    Atmosphere,  // physically based atmosphere lit by the sun; optionally blended with the image
};

// Height fog in a froxel volume, lit by the sun (shadowed) and the sky (scene format:
// environment.fog). Density 0 = no fog.
struct RenderFog {
    float density = 0.0f;         // extinction at the base height, 1/m
    float anisotropy = 0.6f;      // Henyey-Greenstein g: > 0 scatters forward (bright toward the sun)
    float height = 0.0f;          // base height (m): full density below
    float height_falloff = 0.0f;  // 1/m: density *= exp(-falloff * (y - height)) above it
    glm::vec3 albedo{1.0f};       // scattering color
    float ambient = 1.0f;         // scale on sky light in the fog
    float range = 0.0f;           // m covered by the volume; 0 = from the scene's size
};

struct RenderEnvironment {
    std::filesystem::path hdri;     // absolute path to an equirectangular .hdr; empty = built-in sky
    float rotation_degrees = 0.0f;  // about +Y; rotates lighting, reflections and background
    float exposure_ev = 0.0f;       // exposure offset in stops on top of the automatic base
    exposure::AutoExposureDesc auto_exposure;  // eye adaptation (README "Automatic exposure")
    RenderSky sky = RenderSky::Hdri;
    float hdri_blend = 0.0f;        // Atmosphere: weight of the environment image (0 = none)
    RenderFog fog;
    // Direction the scene's first directional light travels when the scene starts (the
    // procedural sky's first IBL is built for it during the upload); none = the image's sun.
    bool has_sun_direction = false;
    glm::vec3 sun_direction{0.0f, -1.0f, 0.0f};
    std::uint64_t version = 0;      // asset version: a hot-reloaded file has a new one
    // Decoded, rotated, sun extracted (asset pipeline). Null when the renderer already
    // holds (hdri, rotation); otherwise null means the built-in sky, made by the renderer.
    std::shared_ptr<const EnvironmentData> data;
};

// A particle effect the scene may spawn (Phase 6c; README "Particles"). Every effect a
// scene's instances reference must be listed here: effects are uploaded with the scene,
// so spawning an instance at runtime costs nothing (no pipeline, buffer or texture is made).
struct RenderEffectAsset {
    fx::EffectId id = fx::kInvalidEffect;  // what RenderEffectInstance::effect refers to
    std::string name;            // file path or built-in name (identity, labels)
    std::uint64_t version = 0;   // a changed description (hot reload) has a new version
    std::shared_ptr<const fx::EffectDesc> desc;  // null = not loaded (instances are skipped)
};

// The scene's terrain (Phase 9a; README "Terrain"). At most one per scene. The renderer keeps
// its GPU heights while `version` is unchanged; a new version regenerates them (procedural:
// on the GPU from desc.shape, the same function as the CPU heights; heightmap file: uploaded
// from `data`). The material, origin and LOD settings apply at every commit.
struct RenderTerrain {
    bool enabled = false;
    terrain::TerrainDesc desc;
    glm::vec3 origin{0.0f};     // world position of local (0, 0, 0): the -x / -z corner at height 0
    std::uint64_t version = 0;  // changes when the heights change
    // CPU heights (shared with physics and Lua): LOD node bounds, and the heights of
    // file-based terrains. Kept alive by the renderer while it draws them.
    std::shared_ptr<const terrain::TerrainHeightfield> data;
};

// Run-time terrain edits (README "Run-time erosion"): a terrain whose heights changed while the
// scene runs (Lua terrain.erode). `data` is the current CPU copy (version `version`); `edits`
// are the last ones, oldest first: each says which samples changed between `previous` and
// `version` (x0, y0, x1, y1; x1 and y1 excluded). The renderer patches its GPU heights and
// normals in the rectangles since the version it has (all of them if it missed one).
struct RenderTerrainEdit {
    std::uint64_t previous = 0, version = 0;
    glm::uvec4 rect{0u};
};
inline constexpr std::uint32_t kRenderTerrainEdits = 16;
struct RenderTerrainLive {
    std::uint64_t version = 0;  // 0 = no run-time edit since the scene's upload
    std::shared_ptr<const terrain::TerrainHeightfield> data;
    std::array<RenderTerrainEdit, kRenderTerrainEdits> edits{};
    std::uint32_t edit_count = 0;
};

// Something moving through the ocean's surface (a floating body, a wading character).
struct RenderOceanWake {
    glm::vec3 position{0.0f};  // world, at the waterline
    float radius = 0.5f;       // m
    glm::vec3 velocity{0.0f};  // m/s, relative to the water (terrain water: minus its current)
    float strength = 1.0f;
};

// The scene's ocean (Phase 9b; README "Ocean"), every frame: at most one per scene. The
// renderer simulates the waves on the GPU at `time` from desc.waves (the same spectrum as the
// session's CPU waves), so a wind that scripts change applies on the next frame.
struct RenderOcean {
    bool enabled = false;
    ocean::OceanDesc desc;
    float sea_level = 0.0f;   // world height of the calm surface
    double time = 0.0;        // wave clock (s): the scene's game time
    // Changes when another ocean starts (scene switch): foam and motion history restart.
    std::uint64_t generation = 0;
    // The camera is below the surface (the session's CPU height at the camera): the view
    // gets the underwater tint.
    bool camera_underwater = false;
    // Bodies and characters moving through the surface near the camera: they push the local
    // wave simulation (wakes, ripples). Points into the session's fixed array.
    std::span<const RenderOceanWake> wakes;
};

// A whirlpool over an open drain (water::ShallowWater::vortex_height): a Rankine vortex of
// circulation `circulation` (m^2/s; positive = counter-clockwise seen from above).
struct RenderWaterVortex {
    glm::vec2 center{0.0f};   // world x, z
    float circulation = 0.0f;
    float core_radius = 3.0f;
    float max_funnel = 4.0f;  // m
};

inline constexpr std::uint32_t kRenderWaterVortices = water::kMaxDrains;

// The scene's terrain water (water::ShallowWater), every frame: at most one per scene. The
// grids are the simulation's own (cell-centred, row-major i + j * cells_x, valid until the next
// simulation step); the renderer uploads them when `revision` changes. The surface is
// bed + depth (+ the vortices' funnels); a cell is dry when depth <= min_depth.
struct RenderWater {
    bool enabled = false;
    water::WaterDesc desc;          // look, detail waves (the wind scripts set), quality
    glm::vec2 origin{0.0f};         // world x, z of the grid's corner
    float cell_size = 2.0f;
    std::uint32_t cells_x = 0, cells_z = 0;
    float min_depth = 0.002f;
    std::span<const float> depth;           // m
    std::span<const float> bed;             // world y
    std::span<const glm::vec2> velocity;    // m/s (x, z)
    std::span<const float> wetness;         // 0..1
    std::uint64_t revision = 0;
    double time = 0.0;                      // detail-wave and flow-map clock (game time)
    // Changes when another water starts (scene switch): history restarts.
    std::uint64_t generation = 0;
    bool camera_underwater = false;
    std::array<RenderWaterVortex, kRenderWaterVortices> vortices{};
    std::uint32_t vortex_count = 0;
    // Bodies, characters and script ripples (water.ripple) moving through the surface near
    // the camera: they push the local wave simulation. Points into the session's fixed array.
    std::span<const RenderOceanWake> wakes;
};

// The scene's vegetation (Phase 9c; README "Vegetation"): grass settings and the scattered
// model layers. Instances are world-space and immutable; the renderer uploads them while
// `version` is new (a new scatter) and applies the other settings at every commit.
struct RenderVegetationLayer {
    vegetation::ModelLayer desc;
    RenderModelId model = kInvalidRenderModel;  // SceneRenderAssets::models id; invalid = not drawn
    std::shared_ptr<const std::vector<vegetation::Instance>> instances;
};

struct RenderVegetation {
    bool enabled = false;
    vegetation::GrassDesc grass;
    std::vector<RenderVegetationLayer> layers;
    std::uint64_t version = 0;  // changes when the instances change
    // Clearance for the grass (the scatter's own rules handle the layers).
    bool has_sea = false;
    float sea_level = 0.0f;
};

// The scene's particle fluid (Phase 9d; README "Fluid"): at most one per scene. The renderer
// creates the particle pool and grid for it at the commit (sized by desc.max_particles and the
// domain) and simulates and draws it every frame from RenderWorld::fluid.
struct RenderFluidAsset {
    bool enabled = false;
    fluid::FluidDesc desc;
    glm::vec3 origin{0.0f};  // world position of the fluid entity (the domain is desc.bounds_* from it)
    // Ground under the domain (the terrain's heights), empty without a terrain.
    std::shared_ptr<const fluid::GroundGrid> ground;
};

// The fluid this frame: the controller's queued work (FluidController::take_frame), the
// physics bodies the water collides with, and where to write what the GPU counted.
struct RenderFluid {
    bool enabled = false;
    std::uint64_t generation = 0;  // changes when another fluid starts: the pool restarts
    // The running description (scripts change emitter rates and drains; the renderer reads
    // drains, look and solver settings). Owned by the session; valid until the next frame.
    const fluid::FluidDesc* desc = nullptr;
    glm::vec3 origin{0.0f};
    fluid::FluidFrame frame;
    std::span<const fluid::CollisionShape> shapes;  // world space, <= fluid::kMaxShapes
    // Where between the last two fixed steps this frame is drawn (0..1): particles are drawn
    // between their previous and current positions, so 60 Hz steps look smooth at 120 Hz.
    float alpha = 1.0f;
    // The renderer writes its GPU counts here (read back a few frames late). Owned by the session.
    fluid::FluidFeedback* feedback = nullptr;
};

// The scene's light probes (Phase 10a; README "Light probes"): an irradiance volume (the first
// `light_probes` component) and local reflection probes (`reflection_probe` components, file
// order). Set up at the commit; RenderWorld::probe_control changes them at run time.
struct RenderReflectionProbe {
    probes::ReflectionProbeDesc desc;
    glm::vec3 position{0.0f};  // capture point and box centre (world)
};

struct RenderProbeVolume {
    probes::LightProbeVolumeDesc desc;
    glm::vec3 center{0.0f};
};

struct RenderLightProbes {
    bool volume = false;
    probes::LightProbeVolumeDesc desc;
    glm::vec3 center{0.0f};  // world centre of the volume's box (unused when automatic)
    // Further volumes (the next `light_probes` components in file order, up to
    // probes::kMaxProbeVolumes in all), blended with the first by priority.
    std::vector<RenderProbeVolume> more_volumes;
    std::vector<RenderReflectionProbe> reflection_probes;
};

// The scene's baked lightmaps (Phase 10b; README "Baked lightmaps"): the bake the session loaded
// (assets/LightmapFile.h) for its `lightmaps` component. The renderer uploads the pages with the
// scene and keeps them while `version` is unchanged; RenderMeshInstance::lightmap picks an instance's
// record. Its baked probe volume replaces the volume's updates when the grid matches.
struct RenderLightmaps {
    bool enabled = false;
    lightmap::LightmapSettings settings;
    std::shared_ptr<const lightmap::LightmapBundle> bundle;
    std::uint64_t version = 0;
};

struct SceneRenderAssets {
    std::vector<RenderModelAsset> models;  // each model once, however many entities use it
    RenderEnvironment environment;
    std::vector<RenderEffectAsset> effects;  // each effect once
    RenderTerrain terrain;
    // Several terrains (README "Several terrains"): the scene's other terrains, drawn like
    // `terrain` (which stays the main one: grass, ocean shore, fluid ground). At most
    // terrain::kMaxTerrains - 1.
    std::vector<RenderTerrain> more_terrains;
    RenderVegetation vegetation;
    RenderFluidAsset fluid;
    // The scene has a cloud layer (a `clouds` or `weather` component; README "Volumetric
    // clouds"): the cloud passes are part of its frame graph from the commit, so turning the
    // clouds on and off during play (RenderWorld::clouds) never rebuilds the graph.
    bool clouds = false;
    clouds::Quality cloud_quality = clouds::Quality::Medium;  // resolution of the cloud targets
    // The scene has a `weather` component: the fog volume stays in the frame graph even when
    // the scene's own fog is off, so the weather can bring fog in without a rebuild.
    bool weather = false;
    // Light probes (Phase 10a).
    RenderLightProbes probes;
    // Baked lightmaps (Phase 10b).
    RenderLightmaps lightmaps;
    // Models added or released while the scene runs (Phase 11 run-time fracture; README
    // "Models added while a scene runs"). True when this request is the committed scene with
    // only its model list changed (no scene switch, no other asset changed): the renderer
    // uploads the new models on the background queue and swaps them in without resetting
    // the temporal histories, the exposure, the probes or the sky's IBL; models no longer
    // listed are released. Renderer::has_model() then reports them resident. The renderer
    // checks the environment and lightmaps are the committed ones and falls back to a full
    // commit (logged) when they are not.
    bool models_only = false;
    // Room for what the scene may add while it runs (models_only requests): draw batches
    // (generated model chunks x parts x levels of detail) and drawn objects (pieces visible
    // at once). Reserved at the upload on top of the committed scene and a default headroom
    // (README "Destruction"), so a model added mid-scene never grows a buffer in the frame loop.
    std::uint32_t reserve_batches = 0;
    std::uint32_t reserve_objects = 0;
};

// The wind (Phase 9c) for this frame: the scene's wind field and where its gusts and swirls
// are (simulation/Wind.h). The renderer sways vegetation with it (shaders/include/wind.slang).
struct RenderWind {
    wind::WindDesc desc;
    wind::WindPhase phase;
};

// The cloud layer this frame (Phase 9c; README "Volumetric clouds"). Drawn only when the
// committed scene has clouds (SceneRenderAssets::clouds).
struct RenderClouds {
    bool enabled = false;
    clouds::CloudsDesc desc;     // the weather's coverage, density and darkness already applied
    // Metres the field has drifted downwind (x, z), wrapped to +-kTilePeriod x size / 2 (the
    // noise repeats there). The shapes also evolve with the renderer's clock (desc.evolution).
    glm::vec2 offset{0.0f};
};

// What the weather (Phase 9c) does to the rest of the frame. Neutral values when inactive.
// Rain occlusion (README "Weather"): the highest surface the rain falls on, on a grid around
// the camera (runtime/RainOcclusion.h); wet surfaces below it stay dry.
inline constexpr std::uint32_t kRainOcclusionCells = 48;
struct RenderRainOcclusion {
    bool enabled = false;
    glm::vec2 corner{0.0f};  // world x, z of the first cell's corner
    float cell = 1.5f;       // m
    float base = 0.0f;       // heights are relative to this (m)
    // Half floats, row-major (x fastest); -inf = open sky.
    std::array<std::uint16_t, kRainOcclusionCells * kRainOcclusionCells> heights{};
};

struct RenderWeather {
    bool active = false;
    float sun = 1.0f;          // multiplier on the sun's direct light
    float sky = 1.0f;          // multiplier on the sky's light (IBL, background)
    float exposure_ev = 0.0f;  // added to the scene's exposure
    float fog_density = 0.0f;  // 1/m added to the scene's height fog
    float wetness = 0.0f;      // wet surfaces (0..1): darker, glossier on upward faces, puddles
    float snow_cover = 0.0f;   // snow on upward faces (0..1)
    float lightning = 0.0f;    // flash brightness this frame (0..~1.5)
    glm::vec2 lightning_position{0.0f};  // world x, z of the strokes
    RenderRainOcclusion rain_occlusion;
};

// One drawn instance of a model (MeshRenderer + Transform).
struct RenderMeshInstance {
    RenderModelId model = kInvalidRenderModel;
    std::int32_t mesh_index = -1;  // glTF mesh index; -1 = the whole model (or mesh_name)
    // glTF mesh name, used when mesh_index is -1; empty = the whole model. Points into the
    // scene runtime's component data; valid until the next frame is built.
    std::string_view mesh_name;
    glm::mat4 world{1.0f};
    glm::mat4 previous_world{1.0f};  // last frame's world matrix (motion vectors)
    std::uint32_t entity = 0;        // opaque id for debugging and picking
    bool casts_shadows = true;
    // README "Virtual geometry": its dense static parts may be drawn as GPU-selected clusters
    // (mesh_renderer.virtual_geometry); false = always from their LOD levels.
    bool virtual_geometry = true;
    // Static geometry (Phase 10a): no moving body, character or animator. Light probes and
    // reflection probes trace rays against these instances only.
    bool static_geometry = false;
    // Baked lightmaps (Phase 10b): the instance's record in SceneRenderAssets::lightmaps (the session
    // matched the entity, its model and its transform); -1 = not lightmapped.
    std::int32_t lightmap = -1;
};

struct RenderCamera {
    glm::mat4 world{1.0f};  // camera to world, without scale; looks along -Z
    float fov_y_radians = 0.785398f;
    float near_plane = 0.05f;
    float far_plane = 0.0f;  // 0 = infinite
};

enum class RenderLightType : std::uint8_t { Directional, Point, Spot };

struct RenderLight {
    RenderLightType type = RenderLightType::Point;
    glm::vec3 position{0.0f};
    glm::vec3 direction{0.0f, 0.0f, -1.0f};  // direction the light travels (normalized)
    glm::vec3 color{1.0f};
    float intensity = 1.0f;  // lux for directional lights, candela for point and spot lights
    float range = 0.0f;      // 0 = infinite
    float inner_cone_radians = 0.0f;
    float outer_cone_radians = 0.785398f;
    bool casts_shadows = true;
    std::uint32_t id = 0;  // stable while the light exists (its entity): keeps its shadow (README "Local light shadows")
};

// One playing particle effect this frame (a `particles` component, or an effect spawned
// from Lua). The renderer keeps the GPU state of an instance (its particles, spawn clock)
// by `id`: keep the id stable while the instance lives. An instance that disappears from
// the list stops spawning; its particles live out their lifetimes.
struct RenderEffectInstance {
    std::uint64_t id = 0;  // stable and unique per instance (entity id, Lua handle); 0 = invalid
    fx::EffectId effect = fx::kInvalidEffect;  // SceneRenderAssets::effects id
    glm::mat4 world{1.0f};  // emitter transform; its scale scales shapes, speeds and sizes
    bool playing = true;     // false: no new particles (existing ones finish)
    // Restarts the effect's timeline (bursts fire again) when it changes, and when
    // `playing` goes from false to true.
    std::uint32_t play_generation = 0;
    float rate_scale = 1.0f;    // multiplies every emitter's rate (rain/snow intensity)
    glm::vec4 tint{1.0f};       // rgb multiplies the color, a the opacity
    float intensity = 1.0f;     // multiplies emissive intensity and the effect's light
    std::uint32_t emit = 0;     // extra particles this frame on every non-ribbon emitter (e:emit(n))
    // Mesh emitters (fx::EmitterShape::Mesh): index into RenderWorld::meshes of the mesh instance
    // they emit from (~0 = none: mesh emitters spawn nothing).
    std::uint32_t emit_mesh = ~0u;
};

struct RenderWorld {
    std::vector<RenderMeshInstance> meshes;
    std::vector<RenderLight> lights;
    // Grass interaction (README "Grass interaction"): what pushes the grass over this frame,
    // xyz centre at the ground (world), w radius (m): characters and moving bodies near the camera.
    std::vector<glm::vec4> grass_benders;
    bool has_camera = false;  // false = the renderer keeps its own (orbit) camera
    RenderCamera camera;
    // Text that scripts put on screen this frame (hud.text); lines separated by '\n'.
    // Points into the scene runtime's buffer; valid until the next frame is built.
    std::string_view overlay_text;
    // The game UI of this frame (Lua ui.*), drawn under the HUD text. Owned by the session;
    // valid until the next frame is built. Null = none.
    const ui::UiFrame* ui = nullptr;
    // Physics debug view (U): world-space line segments drawn over the scene after tone
    // mapping, colors 0xAABBGGRR display sRGB. Points into the scene runtime's list; valid
    // until the next frame is built. `physics_debug_view` shows the "Physics view (U)"
    // label even when there are no lines; `debug_lines_truncated`: the producer dropped lines.
    std::span<const DebugLine> debug_lines;
    bool physics_debug_view = false;
    bool debug_lines_truncated = false;
    // Shown under the label: the color legend (static text, DebugLineList::legend) and what
    // the producer's last build drew.
    std::string_view debug_lines_legend;
    DebugLineStats debug_line_stats;
    // Particle effects (Phase 6c). `wind`: world-space wind velocity (m/s) that particles
    // follow by their emitters' `wind` factor: the scene's wind field at the camera (Phase 9c).
    std::vector<RenderEffectInstance> effects;
    glm::vec3 wind{0.0f};
    // Simple physics shapes near the camera that particles with collision.shapes collide with
    // (at most fx::kMaxColliderShapes, nearest first). Owned by the session; valid until the next frame.
    std::span<const fx::ColliderShape> effect_colliders;
    // The wind field (Phase 9c): vegetation sways with it.
    RenderWind wind_field;
    // Skeletal animation (Phase 8): this frame's joint palettes, parallel to `meshes`
    // (animation/SkinningFrame.h). Null = nothing is skinned (characters draw in bind pose).
    // Owned by the scene runtime; valid until the next frame is built.
    const anim::SkinningFrame* skinning = nullptr;
    // The ocean (Phase 9b); disabled when the scene has none.
    RenderOcean ocean;
    RenderWater water;
    // Clouds and weather (Phase 9c).
    RenderClouds clouds;
    RenderWeather weather;
    // The particle fluid (Phase 9d); disabled when the scene has none.
    RenderFluid fluid;
    // Run-time terrain edits: [0] SceneRenderAssets::terrain, [k] more_terrains[k - 1].
    std::array<RenderTerrainLive, terrain::kMaxTerrains> terrain_live{};
    // Light probes at run time (Phase 10a): Lua's light_probes.* and reflection_probe.*.
    probes::ProbeControl probe_control;
    // Exposure at run time: Lua's exposure.* (automatic exposure on or off, an offset), and
    // where the renderer reports what the automatic exposure measured.
    exposure::ExposureControl exposure;
    // Baked lightmaps at run time (Lua lightmaps.*).
    lightmap::LightmapControl lightmaps;

    void clear() {  // keeps capacity
        meshes.clear();
        lights.clear();
        grass_benders.clear();
        has_camera = false;
        overlay_text = {};
        ui = nullptr;
        debug_lines = {};
        physics_debug_view = false;
        debug_lines_truncated = false;
        debug_lines_legend = {};
        debug_line_stats = {};
        effects.clear();
        wind = glm::vec3(0.0f);
        effect_colliders = {};
        wind_field = {};
        skinning = nullptr;
        ocean.enabled = false;
        ocean.camera_underwater = false;
        // Spans point into the session's grids: drop them with the flag (keeps generation and
        // revision so a scene that keeps its water does not re-upload).
        water.enabled = false;
        water.camera_underwater = false;
        water.depth = {};
        water.bed = {};
        water.velocity = {};
        water.wetness = {};
        water.wakes = {};
        water.vortex_count = 0;
        clouds.enabled = false;
        weather = {};
        fluid = {};
        probe_control = {};
        exposure = {};
        lightmaps = {};
    }
};

}  // namespace engine
