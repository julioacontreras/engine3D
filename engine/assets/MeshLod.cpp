#include "assets/MeshLod.h"

#include <algorithm>
#include <cstddef>
#include <vector>

#include <glm/glm.hpp>
#include <meshoptimizer.h>

#include "assets/GltfLoader.h"

namespace engine {
namespace {

// Per primitive work, done in parallel: each primitive owns a disjoint vertex range and a
// disjoint range of LOD 0 indices, so both are rewritten in place; coarser levels go into
// `extra` and are appended serially afterwards.
struct PrimitiveLods {
    std::array<std::vector<std::uint32_t>, kMaxModelLods> extra;  // levels 1.. (absolute vertex indices)
    std::array<float, kMaxModelLods> error{};
    std::uint32_t count = 1;
};

// Simplification attributes of a skinned primitive's vertices: normal (3), uv (2), and where its
// joints are (3): the weighted mean of the bind-space centres of the joints it follows (each
// joint's centre is the weighted mean of the vertices it moves), divided by the mesh scale.
// Vertices that follow different joints are far apart in that space, so simplification keeps
// them apart even where they touch in the bind pose (lips, fingers, the inside of a knee).
constexpr std::size_t kSkinnedAttributes = 8;
std::vector<float> skinned_attributes(const ModelData& model, std::uint32_t vmin, std::size_t vertex_count, float scale) {
    std::uint32_t joints = 0;
    for (std::size_t v = 0; v < vertex_count; ++v) {
        const SkinVertex& s = model.skin_vertices[vmin + v];
        for (int k = 0; k < 4; ++k) joints = std::max<std::uint32_t>(joints, std::uint32_t{s.joints[static_cast<std::size_t>(k)]} + 1u);
    }
    std::vector<glm::vec4> centre(joints, glm::vec4(0.0f));  // xyz sum, w weight
    for (std::size_t v = 0; v < vertex_count; ++v) {
        const SkinVertex& s = model.skin_vertices[vmin + v];
        for (int k = 0; k < 4; ++k) {
            const float w = s.weights[k];
            if (w > 0.0f) centre[s.joints[static_cast<std::size_t>(k)]] += glm::vec4(model.vertices[vmin + v].position * w, w);
        }
    }
    const float inv_scale = scale > 0.0f ? 1.0f / scale : 1.0f;
    std::vector<float> out(vertex_count * kSkinnedAttributes);
    for (std::size_t v = 0; v < vertex_count; ++v) {
        const MeshVertex& mv = model.vertices[vmin + v];
        const SkinVertex& s = model.skin_vertices[vmin + v];
        glm::vec3 where(0.0f);
        for (int k = 0; k < 4; ++k) {
            const glm::vec4 c = centre[s.joints[static_cast<std::size_t>(k)]];
            if (s.weights[k] > 0.0f && c.w > 0.0f) where += s.weights[k] * glm::vec3(c) / c.w;
        }
        float* a = out.data() + v * kSkinnedAttributes;
        a[0] = mv.normal.x;
        a[1] = mv.normal.y;
        a[2] = mv.normal.z;
        a[3] = mv.uv.x;
        a[4] = mv.uv.y;
        a[5] = where.x * inv_scale;
        a[6] = where.y * inv_scale;
        a[7] = where.z * inv_scale;
    }
    return out;
}

void process_primitive(ModelData& model, ModelPrimitive& p, const LodOptions& options, PrimitiveLods& out) {
    if (p.index_count < 3) return;
    std::uint32_t* lod0 = model.indices.data() + p.first_index;
    std::uint32_t vmin = ~0u, vmax = 0;
    for (std::uint32_t i = 0; i < p.index_count; ++i) {
        vmin = std::min(vmin, lod0[i]);
        vmax = std::max(vmax, lod0[i]);
    }
    const std::size_t vertex_count = std::size_t{vmax} - vmin + 1;
    MeshVertex* vertices = model.vertices.data() + vmin;

    // Local (range-relative) indices.
    std::vector<std::uint32_t> local(lod0, lod0 + p.index_count);
    for (std::uint32_t& i : local) i -= vmin;
    meshopt_optimizeVertexCache(local.data(), local.data(), local.size(), vertex_count);

    std::array<std::vector<std::uint32_t>, kMaxModelLods> levels;
    levels[0] = local;
    const std::uint32_t max_lods = std::clamp(options.max_lods, 1u, kMaxModelLods);
    // Skinned primitives: the joints a vertex follows count too (skinned_attributes), so that
    // simplification does not merge vertices that move apart when the character moves. The
    // error measured is that of the bind pose.
    const bool skinned = p.skinned() && model.skin_vertices.size() == model.vertices.size();
    if (p.index_count / 3 >= options.min_triangles && max_lods > 1) {
        const float* positions = &vertices[0].position.x;
        const float scale = meshopt_simplifyScale(positions, vertex_count, sizeof(MeshVertex));
        // Attributes after the position: normal (3), tangent (4), uv (2). Normals and UVs
        // count; tangents follow the normals.
        const float* attributes = &vertices[0].normal.x;
        std::size_t attribute_stride = sizeof(MeshVertex);
        std::size_t attribute_count = 9;
        float weights[9] = {0.5f, 0.5f, 0.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.5f, 0.5f};
        std::vector<float> skin_attributes;
        if (skinned) {
            skin_attributes = skinned_attributes(model, vmin, vertex_count, scale);
            attributes = skin_attributes.data();
            attribute_stride = kSkinnedAttributes * sizeof(float);
            attribute_count = kSkinnedAttributes;
            const float w[kSkinnedAttributes] = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 1.0f, 1.0f, 1.0f};
            std::copy(w, w + kSkinnedAttributes, weights);
        }
        std::vector<std::uint32_t> scratch(local.size());
        std::size_t previous = local.size();
        float previous_error = 0.0f;
        for (std::uint32_t l = 1; l < max_lods; ++l) {
            const auto target = static_cast<std::size_t>(static_cast<float>(previous) * options.reduction) / 3 * 3;
            if (target < 3) break;
            float error = 0.0f;
            const std::size_t n = meshopt_simplifyWithAttributes(
                scratch.data(), local.data(), local.size(), positions, vertex_count, sizeof(MeshVertex), attributes,
                attribute_stride, weights, attribute_count, nullptr, target, options.max_relative_error,
                meshopt_SimplifyLockBorder | meshopt_SimplifyErrorClamped, &error);
            if (n < 3 || static_cast<float>(n) > static_cast<float>(previous) * options.min_reduction) break;
            std::vector<std::uint32_t> level(scratch.begin(), scratch.begin() + static_cast<std::ptrdiff_t>(n));
            meshopt_optimizeVertexCache(level.data(), level.data(), level.size(), vertex_count);
            levels[l] = std::move(level);
            // Errors only grow with the level, so selection can stop at the first level
            // that is too coarse.
            previous_error = std::max(previous_error, error * scale);
            out.error[l] = previous_error;
            out.count = l + 1;
            previous = n;
        }
    }

    // Vertex fetch order over every level, when the range has no unused vertex (a remap
    // would otherwise shrink the range, and other primitives' indices point past it).
    if (options.optimize_vertex_order) {
        std::vector<std::uint32_t> all;
        for (std::uint32_t l = 0; l < out.count; ++l) all.insert(all.end(), levels[l].begin(), levels[l].end());
        std::vector<std::uint32_t> remap(vertex_count);
        const std::size_t unique = meshopt_optimizeVertexFetchRemap(remap.data(), all.data(), all.size(), vertex_count);
        if (unique == vertex_count) {
            std::vector<MeshVertex> reordered(vertex_count);
            meshopt_remapVertexBuffer(reordered.data(), vertices, vertex_count, sizeof(MeshVertex), remap.data());
            std::copy(reordered.begin(), reordered.end(), vertices);
            if (!model.skin_vertices.empty()) {
                SkinVertex* skin = model.skin_vertices.data() + vmin;
                std::vector<SkinVertex> reordered_skin(vertex_count);
                meshopt_remapVertexBuffer(reordered_skin.data(), skin, vertex_count, sizeof(SkinVertex), remap.data());
                std::copy(reordered_skin.begin(), reordered_skin.end(), skin);
            }
            if (!model.morph_vertices.empty()) {  // morph targets follow their vertices (the deltas stay)
                MorphVertex* morph = model.morph_vertices.data() + vmin;
                std::vector<MorphVertex> reordered_morph(vertex_count);
                meshopt_remapVertexBuffer(reordered_morph.data(), morph, vertex_count, sizeof(MorphVertex), remap.data());
                std::copy(reordered_morph.begin(), reordered_morph.end(), morph);
            }
            if (!model.uv2.empty()) {  // lightmap UVs (Phase 10b) follow their vertices
                glm::vec2* uv2 = model.uv2.data() + vmin;
                std::vector<glm::vec2> reordered_uv2(vertex_count);
                meshopt_remapVertexBuffer(reordered_uv2.data(), uv2, vertex_count, sizeof(glm::vec2), remap.data());
                std::copy(reordered_uv2.begin(), reordered_uv2.end(), uv2);
            }
            for (std::uint32_t l = 0; l < out.count; ++l) {
                meshopt_remapIndexBuffer(levels[l].data(), levels[l].data(), levels[l].size(), remap.data());
            }
        }
    }

    for (std::uint32_t i = 0; i < p.index_count; ++i) lod0[i] = levels[0][i] + vmin;
    for (std::uint32_t l = 1; l < out.count; ++l) {
        out.extra[l] = std::move(levels[l]);
        for (std::uint32_t& i : out.extra[l]) i += vmin;
    }
}

}  // namespace

LodStats generate_model_lods(
    ModelData& model, const LodOptions& options,
    const std::function<void(std::uint32_t count, const std::function<void(std::uint32_t)>& body)>& parallel_for) {
    const auto count = static_cast<std::uint32_t>(model.primitives.size());
    std::vector<PrimitiveLods> results(count);
    const std::function<void(std::uint32_t)> body = [&](std::uint32_t i) {
        process_primitive(model, model.primitives[i], options, results[i]);
    };
    if (parallel_for) {
        parallel_for(count, body);
    } else {
        for (std::uint32_t i = 0; i < count; ++i) body(i);
    }

    LodStats stats;
    std::size_t extra = 0;
    for (const PrimitiveLods& r : results) {
        for (std::uint32_t l = 1; l < r.count; ++l) extra += r.extra[l].size();
    }
    model.indices.reserve(model.indices.size() + extra);
    for (std::uint32_t i = 0; i < count; ++i) {
        ModelPrimitive& p = model.primitives[i];
        PrimitiveLods& r = results[i];
        p.lods[0] = ModelLod{p.first_index, p.index_count, 0.0f};
        p.lod_count = r.count;
        for (std::uint32_t l = 1; l < r.count; ++l) {
            p.lods[l] = ModelLod{static_cast<std::uint32_t>(model.indices.size()),
                                 static_cast<std::uint32_t>(r.extra[l].size()), r.error[l]};
            model.indices.insert(model.indices.end(), r.extra[l].begin(), r.extra[l].end());
            stats.lod_triangles += r.extra[l].size() / 3;
        }
        if (r.count > 1) ++stats.primitives_with_lods;
    }
    return stats;
}

}  // namespace engine
