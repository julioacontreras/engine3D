#pragma once

// Parameters of a procedural (or file-based) terrain: plain data shared by the scene format
// (the `terrain` component), the CPU heightfield (physics, Lua queries), and the renderer.
// No GPU, Jolt, Lua or JSON types. See docs/scene-format.md ("terrain") and
// engine/rendering/README.md ("Terrain").
//
// Coordinates: the terrain is a square of `size` x `size` metres centred on its entity in
// x and z; heights are added to the entity's y. "Local" coordinates run from (0, 0) at the
// -x / -z corner to (size, size); sample (i, j) sits at local (i, j) * spacing, with
// spacing = size / resolution.

#include <cstdint>
#include <string>

#include <glm/glm.hpp>

namespace engine::terrain {

inline constexpr std::uint32_t kMinResolution = 256;
inline constexpr std::uint32_t kMaxResolution = 8192;
// Grid cells per side of the renderer's smallest LOD node (the CDLOD grid): resolutions are
// powers of two of at least this many cells.
inline constexpr std::uint32_t kNodeCells = 64;

// Everything that changes the heights. Two terrains with equal shapes have equal heights
// (CPU and GPU), so the session and the renderer keep their data while it is unchanged.
struct TerrainShape {
    float size = 2048.0f;             // metres per side
    std::uint32_t resolution = 2048;  // grid cells per side (power of two in [256, 8192]); samples = resolution + 1
    float height = 300.0f;            // vertical scale in metres: heights span about [0, height]
    std::uint32_t seed = 1;
    // Procedural shape (ignored with a heightmap):
    float feature_size = 1500.0f;  // wavelength of the largest hills, metres
    std::uint32_t octaves = 9;     // detail octaves of the base fBm (1..12)
    float lacunarity = 2.0f;       // frequency step per octave (1.5..3)
    float gain = 0.5f;             // amplitude step per octave (0.2..0.8)
    float ridges = 0.45f;          // weight of the ridged mountains (0..1)
    float warp = 0.35f;            // domain warp strength, in units of feature_size (0..2)
    float erosion = 0.55f;         // slope damping of the detail octaves: smoother valleys, sharper ridges (0..1)
    float valley_shape = 1.35f;    // exponent on the normalized height: >1 widens flat valley floors (0.5..3)
    // Mountains along the edges: the fraction of the size, from each edge, over which the
    // ground rises into a rim (0 = none, up to 0.4), so the world's edge is a ridge, not a cliff.
    float border = 0.0f;
    // Island (Phase 9b): the fraction of the half size, from the edges inward, over which the
    // ground sinks to the terrain's base (0 = none, up to 1), so the terrain ends under the sea
    // instead of at a cliff. The inside keeps at least 20% of `height` (no inland ground near
    // the base, which a sea plane would flood): place the entity about 10% of `height` below
    // the sea level and the coast follows the falloff. Not combined with `border`.
    float island = 0.0f;
    // A 16-bit grayscale PNG (or .r16 raw) in the game folder, resampled to the grid; empty
    // = procedural. Black = 0, white = `height`.
    std::string heightmap;
    // Absolute path of `heightmap`, resolved by the session (empty when procedural).
    std::string heightmap_file;
    std::uint64_t heightmap_stamp = 0;  // file time of heightmap_file (a changed file regenerates)

    std::uint32_t samples() const { return resolution + 1; }
    float spacing() const { return size / static_cast<float>(resolution); }
    bool procedural() const { return heightmap.empty(); }
    friend bool operator==(const TerrainShape&, const TerrainShape&) = default;
};

// Surface appearance: changes nothing in the heights (no regeneration when it changes).
// Slopes and heights decide which of four layers shows: grass, dirt, rock and snow.
struct TerrainMaterial {
    float snow_height = 0.72f;   // fraction of `height` above which snow lies (0..1, > 1 = no snow)
    float snow_blend = 0.06f;    // width of the snow line, fraction of `height`
    float rock_slope = 34.0f;    // degrees above which rock shows
    float rock_blend = 8.0f;     // degrees of transition around rock_slope
    float dirt_amount = 0.35f;   // patches of dirt in the grass (0..1)
    float texture_scale = 1.0f;  // multiplies the size of the texture repeat (0.25..4)
    // Beach (Phase 9b): below this height (metres above the terrain's base, wobbling by about a
    // metre) the ground is the dirt layer (sand and pebbles: use dirt_tint), also under water.
    // 0 = no beach.
    float beach_height = 0.0f;
    glm::vec3 grass_tint{1.0f};  // linear multipliers of each layer's color
    glm::vec3 dirt_tint{1.0f};
    glm::vec3 rock_tint{1.0f};
    glm::vec3 snow_tint{1.0f};
    friend bool operator==(const TerrainMaterial&, const TerrainMaterial&) = default;
};

struct TerrainDesc {
    TerrainShape shape;
    TerrainMaterial material;
    bool casts_shadows = true;
    float lod_distance = 2.0f;  // node split distance in node sizes (1.5..4): higher = more triangles
    friend bool operator==(const TerrainDesc&, const TerrainDesc&) = default;
};

bool is_power_of_two(std::uint32_t v);

}  // namespace engine::terrain
