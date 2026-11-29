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

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include <glm/glm.hpp>

#include "physics/DebugLines.h"  // plain data (no physics-library types)

namespace engine {

struct ModelData;        // assets/GltfLoader.h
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

struct SceneRenderAssets {
    std::vector<RenderModelAsset> models;  // each model once, however many entities use it
    RenderEnvironment environment;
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
};

struct RenderWorld {
    std::vector<RenderMeshInstance> meshes;
    std::vector<RenderLight> lights;
    bool has_camera = false;  // false = the renderer keeps its own (orbit) camera
    RenderCamera camera;
    // Text that scripts put on screen this frame (hud.text); lines separated by '\n'.
    // Points into the scene runtime's buffer; valid until the next frame is built.
    std::string_view overlay_text;
    // Physics debug view (F3): world-space line segments drawn over the scene after tone
    // mapping, colors 0xAABBGGRR display sRGB. Points into the scene runtime's list; valid
    // until the next frame is built. `physics_debug_view` shows the "Physics view (F3)"
    // label even when there are no lines; `debug_lines_truncated`: the producer dropped lines.
    std::span<const DebugLine> debug_lines;
    bool physics_debug_view = false;
    bool debug_lines_truncated = false;

    void clear() {  // keeps capacity
        meshes.clear();
        lights.clear();
        has_camera = false;
        overlay_text = {};
        debug_lines = {};
        physics_debug_view = false;
        debug_lines_truncated = false;
    }
};

}  // namespace engine
