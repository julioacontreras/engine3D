#pragma once

// Light probe math (Phase 10a), pure and unit tested (tests/rendering/ProbeGridTests.cpp). The
// shaders mirror it in shaders/include/probe_common.slang: grid placement and indexing, the
// probe atlas layout, the octahedral mapping of probe texels and its border rule, the ray
// directions, the update schedule and the reflection probes' box projection and blend.

#include <array>
#include <cstdint>
#include <span>

#include <glm/glm.hpp>

#include "rendering/ProbeDesc.h"

namespace engine::probes {

// ---- Grid -------------------------------------------------------------------------------------
// counts.x * counts.y * counts.z probes; probe (x, y, z) sits at origin + (x, y, z) * spacing
// (before its relocation offset). Index = x + counts.x * (y + counts.y * z).
struct GridLayout {
    glm::vec3 origin{0.0f};
    glm::vec3 spacing{1.0f};
    glm::uvec3 counts{0u};
    std::uint32_t count() const { return counts.x * counts.y * counts.z; }
    glm::vec3 extent_min() const { return origin; }
    glm::vec3 extent_max() const { return origin + spacing * glm::vec3(glm::max(counts, glm::uvec3(1u)) - 1u); }
};

// Probes covering [min, max] at most `spacing` apart (at least 2 per axis, the box's corners
// included; the spacing shrinks to fit the box exactly). If that would pass `max_probes`, the
// spacing grows by a common factor until it fits. An empty or inverted box gives no probes.
GridLayout make_grid(const glm::vec3& min, const glm::vec3& max, const glm::vec3& spacing, std::uint32_t max_probes);

std::uint32_t probe_index(const GridLayout& g, const glm::uvec3& c);
glm::uvec3 probe_coord(const GridLayout& g, std::uint32_t index);
glm::vec3 probe_position(const GridLayout& g, const glm::uvec3& c);

// The cell around a point: its lowest probe (clamped so that base + 1 stays in the grid) and
// the trilinear weights toward base + 1 (each in [0, 1]).
struct Cell {
    glm::uvec3 base{0u};
    glm::vec3 alpha{0.0f};
};
Cell cell_of(const GridLayout& g, const glm::vec3& p);

// Weight of the volume at a point: 1 inside the grid's extent, falling to 0 `fade` metres
// outside it (the edge probes light the surfaces just past them).
float volume_weight(const GridLayout& g, const glm::vec3& p, float fade);

// ---- Atlas --------------------------------------------------------------------------------------
// One RGBA16F texture holds every probe: irradiance tiles of (kIrradianceTexels + 2)^2 texels at
// the top, distance-moment tiles of (kDepthTexels + 2)^2 below them, then one data texel per
// probe (relocation offset, state). Tiles are laid out in rows of `columns` probes; the
// 1-texel border of each tile repeats the octahedral neighbours so bilinear filtering is right.
inline constexpr std::uint32_t kIrradianceTexels = 6;
inline constexpr std::uint32_t kDepthTexels = 14;
inline constexpr std::uint32_t kIrradianceTile = kIrradianceTexels + 2;
inline constexpr std::uint32_t kDepthTile = kDepthTexels + 2;

struct AtlasLayout {
    std::uint32_t columns = 0;  // probes per tile row
    std::uint32_t rows = 0;     // tile rows
    std::uint32_t width = 0;    // texels: columns * kDepthTile
    std::uint32_t height = 0;
    std::uint32_t depth_y = 0;  // first texel row of the distance tiles
    std::uint32_t data_y = 0;   // first texel row of the probe data texels (width per row)
};
AtlasLayout make_atlas(std::uint32_t probe_count);
glm::uvec2 irradiance_tile(const AtlasLayout& a, std::uint32_t probe);  // top-left texel (border included)
glm::uvec2 depth_tile(const AtlasLayout& a, std::uint32_t probe);
glm::uvec2 data_texel(const AtlasLayout& a, std::uint32_t probe);

// ---- Octahedral mapping -----------------------------------------------------------------------
// Unit vector <-> [-1, 1]^2 (the +Z hemisphere in the centre diamond).
glm::vec2 oct_encode(const glm::vec3& n);
glm::vec3 oct_decode(const glm::vec2& e);
// Direction of interior texel (i, j) of an n x n octahedral tile (texel centres).
glm::vec3 oct_texel_direction(std::uint32_t i, std::uint32_t j, std::uint32_t n);
// Border texels (tile coordinates, 0 .. n + 1) that repeat interior texel (i, j): 0 to 3 of
// them (edge texels have one, the four corner texels two more for the tile's corners).
std::uint32_t border_copies(std::uint32_t i, std::uint32_t j, std::uint32_t n, std::array<glm::uvec2, 3>& out);

// ---- Rays ------------------------------------------------------------------------------------
// Direction i of n on the sphere (spherical Fibonacci: evenly spread for any n).
glm::vec3 spherical_fibonacci(std::uint32_t i, std::uint32_t n);
// A random rotation from two uniform numbers in [0, 1) and a third for the angle (Shoemake's
// uniform random quaternion; rows of a 3x3 matrix). Rays rotate every update so probes see
// new directions.
glm::mat3 random_rotation(float u1, float u2, float u3);

// ---- Update schedule --------------------------------------------------------------------------
// Round-robin over the probes: each frame the next `budget` probes (wrapping), so every probe
// is updated once every ceil(count / budget) frames.
struct UpdateRange {
    std::uint32_t first = 0;
    std::uint32_t count = 0;
};
class UpdateSchedule {
public:
    void reset(std::uint32_t probe_count) {
        total_ = probe_count;
        next_ = 0;
    }
    UpdateRange next(std::uint32_t budget);
    std::uint32_t total() const { return total_; }
    // Frames for one full sweep at `budget` probes per frame.
    std::uint32_t frames_per_sweep(std::uint32_t budget) const;

private:
    std::uint32_t total_ = 0;
    std::uint32_t next_ = 0;
};

// The automatic budget: every probe at least every `sweep_frames` frames, at least `minimum`
// per frame, never more than the probes there are.
std::uint32_t automatic_budget(std::uint32_t probe_count, std::uint32_t rays_per_probe);

// ---- Reflection probes ----------------------------------------------------------------------------
// Influence of a box probe at a point: 1 deeper than `fade` inside the box, 0 outside, linear
// in between (the distance to the nearest face).
float box_influence(const glm::vec3& p, const glm::vec3& box_min, const glm::vec3& box_max, float fade);
// Parallax-corrected lookup direction: where the reflection ray from `p` along `r` leaves the
// box, seen from the capture point. `p` must be inside the box (otherwise `r` is returned).
glm::vec3 box_project(const glm::vec3& p, const glm::vec3& r, const glm::vec3& box_min, const glm::vec3& box_max,
                      const glm::vec3& capture);

struct BlendProbe {
    glm::vec3 box_min{0.0f}, box_max{0.0f};
    float fade = 1.0f;
    std::int32_t priority = 0;
};
// Order in which the lit passes blend probes: higher priority first, then the smaller box
// (the more local probe); returns indices into `probes`.
void blend_order(std::span<const BlendProbe> probes, std::span<std::uint32_t> order);
// Weights the lit passes give each probe at `p` (in `order`): each takes its influence of what
// the probes before it left; the sky gets the rest (returned).
float blend_weights(std::span<const BlendProbe> probes, std::span<const std::uint32_t> order, const glm::vec3& p,
                    std::span<float> weights);

// ---- Several irradiance volumes ------------------------------------------------------------------
// Volumes share one atlas (each from its first probe, `base`) and blend like the reflection probes:
// higher priority first, then the smaller grid (the denser, more local volume). Each takes its
// volume_weight of what the volumes before it left; a volume without a usable probe at the point
// (`usable` false) takes nothing and leaves it to the next. The sky gets the rest (returned).
// Mirrors sampleProbeVolumes in probe_common.slang.
struct BlendVolume {
    GridLayout grid;
    float fade = 1.0f;
    std::int32_t priority = 0;
    bool usable = true;
};
void volume_blend_order(std::span<const BlendVolume> volumes, std::span<std::uint32_t> order);
float volume_blend_weights(std::span<const BlendVolume> volumes, std::span<const std::uint32_t> order,
                           const glm::vec3& p, std::span<float> weights);

// ---- Volumes that follow a point (README "Light probes", "Volumes that follow") ----------------
// A following volume keeps its counts and spacing and sits on the world lattice of its spacing:
// its probe (0, 0, 0) is at lattice cell `anchor` (origin = anchor x spacing). Lattice cell w is
// always stored in atlas slot (w mod counts), whatever the anchor: a probe that stays inside the
// moving grid keeps its slot and what it learned (a toroidal grid, no copies). The shaders get the
// scroll (anchor mod counts) and map logical probe coordinates to slots with it (probe_common.slang
// probeSlot / probeLogicalCoord).

// The anchor that centres the grid on `target`. With a previous anchor (`have_previous`), an axis
// moves only when the target is more than (0.5 + hysteresis) cells from the grid's centre on it, so
// a target that hovers on a cell boundary does not move the grid back and forth.
glm::ivec3 follow_anchor(const glm::vec3& target, const glm::vec3& spacing, const glm::uvec3& counts,
                         const glm::ivec3& previous, bool have_previous, float hysteresis = 0.25f);
glm::uvec3 scroll_of(const glm::ivec3& anchor, const glm::uvec3& counts);  // anchor mod counts, per axis
glm::uvec3 storage_coord(const glm::uvec3& scroll, const glm::uvec3& counts, const glm::uvec3& logical);
glm::uvec3 logical_coord(const glm::uvec3& scroll, const glm::uvec3& counts, const glm::uvec3& storage);

// Lattice layers that entered the grid along one axis: lattice coordinates [first, first + layers)
// on `axis`, the whole grid on the two others.
struct Slab {
    std::uint32_t axis = 0;
    std::int32_t first = 0;
    std::uint32_t layers = 0;
};
// The layers that enter when the anchor moves from `from` to `to`: one slab per axis that moved (0 to
// 3), or `everything` when some axis moved by its count or more (no probe stays).
struct EnteringLayers {
    std::array<Slab, 3> slabs{};
    std::uint32_t count = 0;
    bool everything = false;
};
EnteringLayers entering_layers(const glm::ivec3& from, const glm::ivec3& to, const glm::uvec3& counts);
// Probes of a slab still inside the grid at `anchor` (0 when it has left), and the logical coordinate
// of its i-th probe (i < slab_probes; layer-major, then the lower and the higher of the two other axes).
// Mirrors slabProbe in probe_common.slang.
std::uint32_t slab_probes(const Slab& s, const glm::ivec3& anchor, const glm::uvec3& counts);
glm::uvec3 slab_probe(const Slab& s, const glm::ivec3& anchor, const glm::uvec3& counts, std::uint32_t i);

}  // namespace engine::probes
