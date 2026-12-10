#pragma once

// Instanced, GPU-driven draw preparation (Phase 6b): level-of-detail selection, the
// grouping of cull objects into instanced batches, and the Hi-Z footprint math the
// occlusion culling shader mirrors. Pure C++ and glm, header-only, unit tested
// (tests/rendering/DrawBatchingTests.cpp). See engine/rendering/README.md "GPU-driven
// rendering".
//
// Vocabulary:
// - instance: one RenderMeshInstance (one world matrix, one InstanceData on the GPU).
// - cull object: one draw item (glTF primitive) of one instance: its world bounds, the
//   instance and the batch it is drawn in. Culled and LOD-selected individually.
// - batch: (model, draw item, LOD). Every cull object in a batch shares vertex and index
//   buffers, index range, material and pipeline, so the batch is one instanced draw whose
//   instances read their InstanceData through a list of visible entries.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#include <vector>

#include <glm/glm.hpp>

namespace engine {

inline constexpr std::uint32_t kMaxDrawLods = 4;

// ---- Level of detail ------------------------------------------------------------------------
// Selection by projected geometric error: a level is good enough when its simplification
// error (model units, from meshoptimizer) times the instance's scale, projected at the
// object's distance, covers at most `threshold` output pixels. The coarsest such level is
// used. Hysteresis keeps a level until the error leaves a band around the threshold, so an
// object at a boundary distance does not flip levels from frame to frame:
//   - refine immediately when the current level's error exceeds the threshold;
//   - coarsen only to a level whose error is below threshold * (1 - hysteresis).

// Pixels per world unit at distance 1 for a perspective projection: viewport height /
// (2 tan(fov_y / 2)).
inline float lod_projection_scale(float fov_y_radians, float viewport_height_pixels) {
    return viewport_height_pixels / (2.0f * std::tan(0.5f * fov_y_radians));
}

// Threshold in output pixels for a LOD bias: 2^bias pixels (bias 0 = one pixel, +1 =
// coarser levels at half the distance, -1 = finer).
inline float lod_threshold_pixels(float bias) { return std::exp2(bias); }

// Largest axis scale of a model matrix (column lengths).
inline float max_axis_scale(const glm::mat4& m) {
    return std::sqrt(std::max({glm::dot(glm::vec3(m[0]), glm::vec3(m[0])), glm::dot(glm::vec3(m[1]), glm::vec3(m[1])),
                               glm::dot(glm::vec3(m[2]), glm::vec3(m[2]))}));
}

// Distance from `p` to the box (0 inside).
inline float distance_to_box(const glm::vec3& p, const glm::vec3& bmin, const glm::vec3& bmax) {
    const glm::vec3 d = glm::max(glm::max(bmin - p, p - bmax), glm::vec3(0.0f));
    return glm::length(d);
}

// `errors[0..count)`: each level's model-space error, non-decreasing (errors[0] = 0).
// `pixels_per_unit`: projection scale * instance scale / distance (infinite or huge when
// the camera is inside the bounds: level 0). Returns the level to draw.
inline std::uint32_t select_lod(std::span<const float> errors, float pixels_per_unit, float threshold_pixels,
                                std::uint32_t current, float hysteresis) {
    const auto count = static_cast<std::uint32_t>(errors.size());
    if (count <= 1) return 0;
    current = std::min(current, count - 1);
    std::uint32_t fine = 0;    // coarsest level within the threshold
    std::uint32_t coarse = 0;  // coarsest level within the tightened threshold
    const float tight = threshold_pixels * (1.0f - hysteresis);
    for (std::uint32_t l = 1; l < count; ++l) {
        const float px = errors[l] * pixels_per_unit;
        if (px <= threshold_pixels) fine = l;
        if (px <= tight) coarse = l;
    }
    if (current > fine) return fine;      // too coarse now: refine
    if (current < coarse) return coarse;  // well within the band: coarsen
    return current;
}

// ---- Batches --------------------------------------------------------------------------------
// Per frame: count the cull objects of each batch, then lay the batches out contiguously in
// a fixed order (pipeline, model, material: fewest state changes when recording). Each
// batch gets a range [first, first + count) of the visible-entry list; the GPU (or the CPU
// fallback) writes the entries of the batch's visible objects at the start of the range and
// the instanced draw reads them via its first instance. Storage keeps its capacity: no
// allocation in steady state.
class BatchTable {
public:
    // `batch_count`: number of batch ids (fixed per loaded scene).
    void begin(std::uint32_t batch_count) {
        counts_.assign(batch_count, 0u);  // keeps capacity
        first_.assign(batch_count, 0u);
        active_.clear();
        total_ = 0;
    }
    // Capacity for `batch_count` ids, so a later begin() with up to that many allocates nothing.
    void reserve(std::uint32_t batch_count) {
        counts_.reserve(batch_count);
        first_.reserve(batch_count);
        active_.reserve(batch_count);
    }
    void add(std::uint32_t batch) { ++counts_[batch]; }
    // Assigns ranges in `order` (a permutation of every batch id, or a subset that contains
    // every batch that was added to). Batches with no object are left out of active().
    void finish(std::span<const std::uint32_t> order) {
        std::uint32_t offset = 0;
        for (const std::uint32_t b : order) {
            if (counts_[b] == 0) continue;
            first_[b] = offset;
            offset += counts_[b];
            active_.push_back(b);
        }
        total_ = offset;
    }
    std::uint32_t count(std::uint32_t batch) const { return counts_[batch]; }
    std::uint32_t first(std::uint32_t batch) const { return first_[batch]; }
    std::uint32_t total() const { return total_; }  // objects in all batches
    std::span<const std::uint32_t> active() const { return active_; }
    std::uint32_t batch_count() const { return static_cast<std::uint32_t>(counts_.size()); }

private:
    std::vector<std::uint32_t> counts_, first_, active_;
    std::uint32_t total_ = 0;
};

// A visible-list entry: instance index (low 24 bits) and LOD (bits 24..25, for the LOD
// debug view; levels are below kMaxDrawLods). Bits 26..30 carry the LOD cross-fade
// (LodCrossFade.h), bit 31 the cull object's shadow flag. Same packing in
// shaders/include/instancing.slang.
inline constexpr std::uint32_t kEntryInstanceMask = 0xFFFFFFu;
inline std::uint32_t pack_draw_entry(std::uint32_t instance, std::uint32_t lod) {
    return (instance & kEntryInstanceMask) | ((lod & 0x3u) << 24);
}

// Shadow casters use their own level per cascade: the coarsest level whose error stays
// below `fraction` of the cascade's texel (the shadow map cannot resolve finer detail),
// but never finer than the camera's level (so a caster never has more detail in the
// shadow than on screen). Shadow-map texels have a fixed world size per cascade, so this
// does not change with distance and needs no hysteresis.
inline std::uint32_t shadow_lod(std::span<const float> errors, float instance_scale, float texel_world,
                                float fraction, std::uint32_t camera_lod) {
    std::uint32_t l = 0;
    for (std::uint32_t i = 1; i < errors.size(); ++i) {
        if (errors[i] * instance_scale <= fraction * texel_world) l = i;
    }
    return std::max(l, camera_lod);
}

// Batch word of a GPU cull object (gpu_cull.slang): the draw item's level-0 batch id
// (bits 0..21), the camera's level (bits 22..23) and each cascade's level (2 bits per
// cascade from bit 24). Batch id of a level = level-0 id + level.
inline constexpr std::uint32_t kMaxBatchIds = 1u << 22;
inline std::uint32_t pack_cull_batch(std::uint32_t base_batch, std::uint32_t camera_lod,
                                     const std::array<std::uint8_t, 4>& cascade_lods) {
    std::uint32_t w = (base_batch & (kMaxBatchIds - 1)) | ((camera_lod & 3u) << 22);
    for (std::uint32_t c = 0; c < 4; ++c) w |= (cascade_lods[c] & 3u) << (24 + 2 * c);
    return w;
}

// ---- Hi-Z footprint (occlusion culling) --------------------------------------------------------
// The Hi-Z pyramid is built from the depth buffer (width x height pixels): level m has
// max(1, floor(size / 2^(m+1))) texels per axis and each texel holds the minimum reverse-Z
// depth (the farthest surface) of the pixels it covers. Texel j of level m covers pixels
// [j * 2^(m+1), (j + 1) * 2^(m+1)), and the last texel of an axis also covers the rest of
// the axis (the reduction folds the odd remainder into it), so pixel p maps to texel
// min(p >> (m + 1), size_m - 1) and every pixel is covered at every level.

inline std::uint32_t hiz_level_size(std::uint32_t pixels, std::uint32_t level) {
    return std::max(1u, pixels >> (level + 1));
}

inline std::uint32_t hiz_level_count(std::uint32_t width, std::uint32_t height, std::uint32_t max_levels) {
    std::uint32_t levels = 1;
    while (levels < max_levels && (hiz_level_size(width, levels - 1) > 1 || hiz_level_size(height, levels - 1) > 1)) {
        ++levels;
    }
    return levels;
}

// Lowest level at which the pixel rectangle [x0, x1] x [y0, y1] (inclusive) touches at
// most 2 x 2 texels. May return >= level_count: the rectangle is too large to test.
inline std::uint32_t hiz_level_for_rect(std::uint32_t x0, std::uint32_t y0, std::uint32_t x1, std::uint32_t y1) {
    std::uint32_t level = 0;
    while (((x1 >> (level + 1)) - (x0 >> (level + 1))) > 1 || ((y1 >> (level + 1)) - (y0 >> (level + 1))) > 1) {
        ++level;
    }
    return level;
}

}  // namespace engine
