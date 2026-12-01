#pragma once

// GPU skinning helpers (Phase 8; README "Skinning"): what the renderer records about a skinned
// model at upload, and the per-frame checks that decide whether an instance is skinned.
// Header-only, no device: unit tested in tests/rendering/DrawBatchingTests.cpp.
//
// The skinned vertices of a model: the vertex range spanned by its skinned primitives
// (ModelPrimitive::skin >= 0). Vertices of unskinned primitives inside that range have zero
// weights and pass through the skinning pass unchanged (their node transforms are already
// baked in), so one range per model is enough.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "animation/SkinningFrame.h"
#include "assets/GltfLoader.h"

namespace engine {

// Bytes per skinned vertex in the per-frame skinned vertex buffer: three float4
// (position + previous x, previous yz + normal xy, normal z + tangent xyz).
inline constexpr std::size_t kSkinnedVertexBytes = 48;
// Skinned vertex buffer capacities are rounded up to a multiple of this many vertices.
inline constexpr std::uint32_t kSkinnedVertexGranule = 16;

struct SkinnedVertexRange {
    std::uint32_t first = 0;         // first vertex of the model's skinned range
    std::uint32_t end = 0;           // one past the last
    std::uint32_t palette_size = 0;  // largest joint index with a non-zero weight, plus one
    std::uint32_t count() const { return end - first; }
    bool valid() const { return end > first && palette_size > 0; }
};

// The range of a model's vertices that the skinning pass transforms. Empty (invalid) when the
// model has no skinning data (no skin, or loaded without animations).
inline SkinnedVertexRange skinned_vertex_range(const ModelData& model) {
    SkinnedVertexRange r;
    if (model.skin_vertices.empty() || model.skin_vertices.size() != model.vertices.size()) return r;
    std::uint32_t lo = std::numeric_limits<std::uint32_t>::max(), hi = 0;
    for (const ModelPrimitive& p : model.primitives) {
        if (!p.skinned()) continue;
        const std::size_t first = p.first_index;
        const std::size_t last = std::min<std::size_t>(first + p.index_count, model.indices.size());
        for (std::size_t i = first; i < last; ++i) {
            const std::uint32_t v = model.indices[i];
            if (v >= model.vertices.size()) continue;
            lo = std::min(lo, v);
            hi = std::max(hi, v + 1);
        }
    }
    if (hi <= lo) return r;
    std::uint32_t palette = 0;
    for (std::uint32_t v = lo; v < hi; ++v) {
        const SkinVertex& s = model.skin_vertices[v];
        for (int k = 0; k < 4; ++k) {
            if (s.weights[k] > 0.0f) palette = std::max<std::uint32_t>(palette, std::uint32_t{s.joints[k]} + 1u);
        }
    }
    r.first = lo;
    r.end = hi;
    r.palette_size = palette;
    return r;
}

// Whether this frame's skinning range can skin a GPU mesh whose weights reference
// `gpu_palette_size` entries. False after a hot reload while the GPU copy is an older version
// with a larger palette (SkinningFrame.h: never read past `count`): the instance is then drawn
// unskinned until the sizes agree. Also checks that both palettes hold the range.
inline bool skin_range_usable(const anim::SkinRange& range, const anim::SkinningFrame& frame,
                              std::uint32_t gpu_palette_size) {
    if (range.count == 0 || gpu_palette_size == 0 || gpu_palette_size > range.count) return false;
    const std::size_t end = std::size_t{range.offset} + range.count;
    return end <= frame.matrices.size() && end <= frame.previous_matrices.size();
}

// Vertex capacity rounded up to the region granule.
inline std::uint32_t skinned_capacity_for(std::size_t vertices) {
    const std::size_t g = kSkinnedVertexGranule;
    const std::size_t n = std::max<std::size_t>((vertices + g - 1) / g * g, g);
    return static_cast<std::uint32_t>(std::min<std::size_t>(n, std::numeric_limits<std::uint32_t>::max() / 2));
}

}  // namespace engine
