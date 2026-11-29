#pragma once

// What the scene hands to the renderer. Plain data: no ECS, Lua or JSON types, so the
// renderer does not depend on the scene runtime (and tests can build a RenderWorld by hand).
//
// Two kinds of handoff:
// - SceneRenderAssets, once per scene load (outside the frame loop): the models and the
//   environment the scene uses. The renderer loads or reuses GPU resources for them here;
//   this is the only place where it may load files or allocate for scene content.
// - RenderWorld, every frame: what to draw this frame. Built by the scene runtime into
//   vectors that keep their capacity, so building it does not allocate in steady state.
//
// Conventions: world matrices map model space to world space (right-handed, +Y up,
// metres). Cameras and lights look along their local -Z axis. Angles are radians here.

#include <cstdint>
#include <filesystem>
#include <string_view>
#include <vector>

#include <glm/glm.hpp>

namespace engine {

// Index of a model in SceneRenderAssets::models (the AssetManager's handle index).
using RenderModelId = std::uint32_t;
inline constexpr RenderModelId kInvalidRenderModel = ~0u;

struct RenderModelAsset {
    RenderModelId id = kInvalidRenderModel;
    std::filesystem::path path;  // absolute path to the .gltf / .glb file
};

struct RenderEnvironment {
    std::filesystem::path hdri;     // absolute path to an equirectangular .hdr; empty = built-in sky
    float rotation_degrees = 0.0f;  // about +Y; rotates lighting, reflections and background
    float exposure_ev = 0.0f;       // exposure offset in stops on top of the automatic base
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

    void clear() {  // keeps capacity
        meshes.clear();
        lights.clear();
        has_camera = false;
        overlay_text = {};
    }
};

}  // namespace engine
