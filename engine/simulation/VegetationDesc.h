#pragma once

// Vegetation on a terrain (Phase 9c): plain data shared by the scene format (the `vegetation`
// component), the CPU scatter (simulation/VegetationScatter.h) and the renderer
// (rendering/VegetationRenderer.h). No GPU, Lua or JSON types. See docs/scene-format.md
// ("vegetation") and engine/rendering/README.md ("Vegetation").
//
// Two kinds of vegetation:
//   - grass: blades generated on the GPU every frame in tiles around the camera (nothing is
//     stored), on the terrain's grass (or other) layers, thinning out and shrinking with
//     distance until the terrain's own grass texture takes over;
//   - model layers: any glTF model (trees, bushes, rocks, ruins) scattered over the whole
//     terrain when the scene loads, by density rules (slope, height, terrain material layer,
//     clearance above the beach and the sea). Drawn with GPU culling, mesh LODs and, far away,
//     octahedral impostors baked from the model at load.

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include <glm/glm.hpp>

namespace engine::vegetation {

// Terrain material layers a layer may grow on (bit mask).
enum Surface : std::uint32_t {
    kGrass = 1u << 0,
    kDirt = 1u << 1,
    kRock = 1u << 2,
    kSnow = 1u << 3,
    kAllSurfaces = 0xFu,
};

// Largest number of model layers per scene, and of instances per layer.
inline constexpr std::uint32_t kMaxLayers = 16;
inline constexpr std::uint32_t kMaxInstancesPerLayer = 1u << 18;  // 262144
inline constexpr std::uint32_t kMaxInstances = 1u << 20;          // all layers together

struct GrassDesc {
    bool enabled = false;
    float density = 60.0f;          // blades per square metre near the camera (1..200)
    float height = 0.45f;           // mean blade height (m)
    float height_variation = 0.45f;  // share of the height that varies per blade (0..1)
    float width = 0.035f;           // blade width at its base (m)
    float distance = 70.0f;         // drawn up to this distance (m, 10..250); thins out over the last half
    float shadow_distance = 20.0f;  // casts into the nearest sun cascades up to this distance (m, 0..100; 0 = no)
    float bend = 0.35f;             // how much blades curve over at rest (0..1)
    float sway = 1.0f;              // response to the wind (0..3)
    glm::vec3 color{1.0f};          // multiplies the terrain's grass color at the blade's root
    glm::vec3 tip_color{1.15f, 1.1f, 0.8f};  // multiplies it again toward the tip (sun-bleached)
    std::uint32_t surfaces = kGrass;  // terrain layers it grows on
    float max_slope = 38.0f;        // degrees
    float min_height = -1.0e9f;     // metres above the terrain's base (local height)
    float max_height = 1.0e9f;
    float water_margin = 0.6f;      // metres above the sea level and the beach line kept bare
    friend bool operator==(const GrassDesc&, const GrassDesc&) = default;
};

struct ImpostorDesc {
    bool enabled = true;
    // Distance (m) where the impostor has fully replaced the mesh; 0 = from the model's size
    // (12 times its height, at least 40 m). The cross-fade runs over the last 15%. Shadows use
    // the impostor from 40% of this distance.
    float distance = 0.0f;
    std::uint32_t frames = 8;        // views per side of the octahedral grid (4..16): frames^2 views
    std::uint32_t resolution = 128;  // texels per view (32..512)
    bool hemisphere = true;          // views from above only (ground objects); false = whole sphere
    friend bool operator==(const ImpostorDesc&, const ImpostorDesc&) = default;
};

// A solid trunk (or core) per instance: an upright capsule in model units (times the
// instance's scale), standing on the instance's origin. Characters and bodies collide with
// it; leaves and branches stay passable. radius 0 = no collider (grass, ferns).
struct TrunkCollider {
    float radius = 0.0f;  // model units
    float height = 0.0f;  // model units, caps included; 0 = 8 times the radius
    friend bool operator==(const TrunkCollider&, const TrunkCollider&) = default;
};

struct ModelLayer {
    std::string name;                // for logs and Lua
    std::string model;               // glTF path in the game folder
    float density = 0.002f;          // instances per square metre where the rules allow (0..10)
    float spacing = 0.0f;            // metres between candidates (the scatter cell); 0 = 1 / sqrt(density)
    glm::vec2 scale{0.8f, 1.2f};     // uniform scale range
    glm::vec2 slope{0.0f, 30.0f};    // allowed ground slope, degrees
    glm::vec2 height{-1.0e9f, 1.0e9f};  // allowed local height (metres above the terrain's base)
    std::uint32_t surfaces = kGrass | kDirt;  // terrain layers it grows on
    float water_margin = 1.0f;       // metres above the sea level and the beach line kept bare
    float cluster = 0.5f;            // 0 = even spread, 1 = in groves and clearings
    float cluster_size = 120.0f;     // metres across a grove
    float align = 0.0f;              // 0 = upright, 1 = tilted with the ground's normal
    float sink = 0.15f;              // metres pushed into the ground (times the scale)
    float sway = 1.0f;               // response to the wind (0 for rocks; 0..3)
    bool casts_shadows = true;
    float max_distance = 0.0f;       // metres beyond which instances are not drawn; 0 = no limit
    float lod_bias = 0.0f;           // added to the game's lod_bias for this layer
    ImpostorDesc impostor;
    TrunkCollider collider;          // physics (none by default)
    std::uint32_t seed = 0;          // mixed with the vegetation seed
    friend bool operator==(const ModelLayer&, const ModelLayer&) = default;
};

// Trunk colliders as a pool near the player (README "Vegetation", "Tree colliders"): instead of
// every trunk of the terrain cooked into static tiles at load, `budget` capsule bodies follow
// the cameras and characters, each on one of the nearest trunks within `distance`.
struct TrunkPool {
    bool enabled = false;
    std::uint32_t budget = 64;   // bodies (1..1024)
    float distance = 40.0f;      // m around each camera and character (1..1000)
    friend bool operator==(const TrunkPool&, const TrunkPool&) = default;
};

struct VegetationDesc {
    GrassDesc grass;
    std::vector<ModelLayer> layers;
    std::uint32_t seed = 1;
    TrunkPool trunks;
    friend bool operator==(const VegetationDesc&, const VegetationDesc&) = default;
};

// One scattered model instance (world space). 32 bytes, the GPU layout of
// VegetationInstance in shaders/include/vegetation_common.slang.
struct Instance {
    glm::vec3 position{0.0f};  // world position of the model's origin
    float scale = 1.0f;
    float yaw = 0.0f;          // radians about the (tilted) up axis
    float tilt_x = 0.0f;       // up axis = normalize(tilt_x, 1, tilt_z) (ground alignment)
    float tilt_z = 0.0f;
    std::uint32_t seed = 0;    // per-instance variation (color, sway phase)
    friend bool operator==(const Instance&, const Instance&) = default;
};
static_assert(sizeof(Instance) == 32);

// Parses a surface name ("grass", "dirt", "rock", "snow"); 0 when unknown.
std::uint32_t surface_from_name(std::string_view name);
const char* surface_name(std::uint32_t bit);

}  // namespace engine::vegetation
