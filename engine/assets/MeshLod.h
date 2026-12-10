#pragma once

// Level-of-detail generation and vertex order optimization for loaded models
// (meshoptimizer, MIT). Runs at asset load time on worker threads (the asset pipeline
// passes the job system's parallel_for), never in the frame loop.
//
// Per primitive (ModelPrimitive), in place on ModelData:
// 1. LOD 0 indices are reordered for the post-transform vertex cache
//    (meshopt_optimizeVertexCache).
// 2. Up to kMaxModelLods - 1 coarser index lists are simplified from LOD 0
//    (meshopt_simplifyWithAttributes: position plus normal and UV error, for skinned primitives
//    also where the joints a vertex follows are (so vertices that move apart stay apart), borders
//    locked so
//    neighbouring primitives keep sharing their edges), each about half the triangles of
//    the previous one. A level that removes less than a fifth of the triangles of the
//    previous level is not kept (the primitive has fewer levels). Each level is
//    cache-optimized and appended to ModelData::indices; its geometric error (model-space
//    units, the largest distance between the simplified and the original surface, as
//    meshoptimizer measures it) is kept for screen-space LOD selection.
// 3. The primitive's vertices are reordered for vertex fetch locality across all its
//    levels (meshopt_optimizeVertexFetchRemap) when every vertex of its range is used;
//    ModelData::skin_vertices, morph_vertices and uv2 are reordered with them. Simplification
//    only drops vertices, never makes new ones, so every kept vertex keeps its exact skin weights
//    and morph deltas.
//
// ModelPrimitive::first_index / index_count keep describing LOD 0, so code that wants the
// full-detail mesh (collision) is unaffected; the LODs are in ModelPrimitive::lods.

#include <cstdint>
#include <functional>

namespace engine {

struct ModelData;

struct LodOptions {
    std::uint32_t max_lods = 4;        // including LOD 0; at most kMaxModelLods
    float reduction = 0.5f;            // target triangle ratio between consecutive levels
    float min_reduction = 0.8f;        // keep a level only below this ratio of the previous one
    float max_relative_error = 0.05f;  // stop simplifying past this error (fraction of the mesh extent)
    std::uint32_t min_triangles = 64;  // primitives smaller than this get no LODs
    bool optimize_vertex_order = true;
};

struct LodStats {
    std::uint32_t primitives_with_lods = 0;
    std::uint64_t lod_triangles = 0;  // triangles added in LOD 1+ index lists
};

// Generates the LODs of every primitive of `model` (see above). `parallel_for` as in
// GltfLoadOptions (null = serial).
LodStats generate_model_lods(
    ModelData& model, const LodOptions& options,
    const std::function<void(std::uint32_t count, const std::function<void(std::uint32_t)>& body)>& parallel_for);

}  // namespace engine
