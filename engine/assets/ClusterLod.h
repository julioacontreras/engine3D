#pragma once

// Virtual geometry (README "Virtual geometry"): the cluster level-of-detail DAG of a model's
// dense static primitives, built at asset load on worker threads and cached on disk.
//
// Per eligible primitive (unskinned, no morph targets, at least `min_triangles` triangles), the
// full-detail triangles are split into clusters of at most 128 triangles; neighbouring clusters
// are grouped, each group is simplified to about half its triangles with its outer border locked,
// and the result is split into new clusters; this repeats until one cluster is left (clusterlod.h,
// meshoptimizer's reference builder, vendored in third_party/meshoptimizer_clusterlod). Grouping
// changes from level to level, so a border locked at one level is simplified at the next.
//
// Every cluster indexes ModelData::vertices directly (simplification only drops vertices), so the
// model's vertex buffer, its lightmap UVs, ray tracing, physics and particles are unchanged:
// clusters are one more index list over the same vertices.
//
// Selection (per frame on the GPU, shaders/include/vgeo_common.slang): a cluster is drawn when the
// error of the group it was simplified from (`lod_error`, 0 for full detail) projects to at most
// the pixel threshold while the error of the group it belongs to (`parent_error`) projects to more.
// Errors grow and spheres enclose each other from a cluster to its group, so exactly one cluster
// covers every part of the surface at any threshold and from any viewpoint: the cut is watertight.
//
// A bounding volume hierarchy over the groups (one tree per DAG level; clodBuildHierarchy) lets the
// GPU skip whole subtrees whose largest error is already below the threshold.
//
// The result is cached in `<game>/baked/clusters/<model path, '/' -> '_'>.vgeo`, keyed by a hash of
// the final geometry (after lightmap UVs and LOD vertex reordering) and the build options.

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <glm/glm.hpp>

namespace engine {

struct ModelData;

inline constexpr std::uint32_t kClusterMaxTriangles = 128;
// Errors of terminal groups (never simplified further): always "too coarse" for any threshold.
inline constexpr float kClusterTerminalError = 1e30f;

// GPU layout (shaders/include/vgeo_common.slang VgCluster): 64 bytes.
struct VirtualCluster {
    glm::vec4 cull_sphere{0.0f};    // model space: centre, radius (culling)
    glm::vec4 lod_sphere{0.0f};     // the sphere of the group this cluster was simplified from
    glm::vec4 parent_sphere{0.0f};  // the sphere of the group this cluster belongs to
    float lod_error = 0.0f;         // model units; 0 = full detail
    float parent_error = 0.0f;      // model units; kClusterTerminalError = never coarsened
    std::uint32_t first_index = 0;  // into VirtualGeometryData::indices
    std::uint32_t packed = 0;       // triangles (bits 0..7) | DAG depth << 8 | primitive << 16
    std::uint32_t triangles() const { return packed & 0xFFu; }
    std::uint32_t depth() const { return (packed >> 8) & 0xFFu; }
    std::uint32_t primitive() const { return packed >> 16; }
};
static_assert(sizeof(VirtualCluster) == 64);

// A node of the group hierarchy (vgeo_common.slang VgNode): 32 bytes.
struct VirtualNode {
    glm::vec4 sphere{0.0f};   // encloses every group below it
    float error = 0.0f;       // the largest group error below it
    std::uint32_t first = 0;  // leaf: first cluster of its group; inner: first child node (both model-wide)
    std::uint32_t count = 0;  // leaf: clusters of the group; inner: child nodes
    std::uint32_t flags = 0;  // bit 0: leaf
    bool leaf() const { return (flags & 1u) != 0; }
};
static_assert(sizeof(VirtualNode) == 32);

// The clusters and hierarchy of one ModelPrimitive.
struct VirtualPrimitive {
    std::uint32_t primitive = 0;  // index into ModelData::primitives
    std::uint32_t first_cluster = 0, cluster_count = 0;
    std::uint32_t first_node = 0;   // the level roots are first_node .. first_node + level_count
    std::uint32_t node_count = 0;
    std::uint32_t level_count = 0;  // DAG levels (one hierarchy tree each)
    std::uint32_t tree_depth = 0;   // node levels of the deepest tree (traversal steps)
    std::uint32_t leaf_triangles = 0;  // full-detail triangles
};

struct VirtualGeometryData {
    std::vector<VirtualCluster> clusters;
    std::vector<VirtualNode> nodes;
    std::vector<std::uint32_t> indices;  // into ModelData::vertices, 3 per triangle
    std::vector<VirtualPrimitive> primitives;
    std::uint32_t tree_depth = 0;  // max over primitives
    std::uint64_t key = 0;         // virtual_geometry_key() it was built for

    // The record of `primitive` (ModelData::primitives index), or null when it is not virtual.
    const VirtualPrimitive* find(std::uint32_t primitive) const;
    std::size_t byte_size() const;
};

enum class VirtualGeometryMode : std::uint8_t {
    Off,   // never
    Auto,  // eligible primitives with at least `min_triangles`
    On,    // every eligible primitive
};

struct VirtualGeometryOptions {
    VirtualGeometryMode mode = VirtualGeometryMode::Auto;
    std::uint32_t min_triangles = 8192;
};

// Unskinned, without morph targets, and large enough for `options`.
bool virtual_primitive_eligible(const ModelData& model, std::uint32_t primitive, const VirtualGeometryOptions& options);

// What a cache file must match: the final geometry (vertex positions, level-0 indices, the
// primitives' ranges), the builder version and the options.
std::uint64_t virtual_geometry_key(const ModelData& model, const VirtualGeometryOptions& options);

// Builds the clusters of every eligible primitive (null when none is). `parallel_for` as in
// GltfLoadOptions (null = serial); the result does not depend on it.
std::shared_ptr<VirtualGeometryData> build_virtual_geometry(
    const ModelData& model, const VirtualGeometryOptions& options,
    const std::function<void(std::uint32_t count, const std::function<void(std::uint32_t)>& body)>& parallel_for);

// Every cluster selected at a uniform model-space error threshold (the cut a distant orthographic
// view would draw): their triangles, as indices into the model's vertices. For tests and tools.
std::vector<std::uint32_t> virtual_geometry_cut(const VirtualGeometryData& data, const VirtualPrimitive& p, float threshold);
// The same with a perspective camera (model space): projected errors in pixels for a viewport
// `height_px` tall with vertical field of view `fov_y` radians, at most `pixels`.
std::vector<std::uint32_t> virtual_geometry_cut_perspective(const VirtualGeometryData& data, const VirtualPrimitive& p,
                                                            const glm::vec3& camera, float fov_y, float height_px,
                                                            float pixels);

std::filesystem::path virtual_geometry_file_path(const std::filesystem::path& game_folder, std::string_view model_key);
bool write_virtual_geometry_file(const std::filesystem::path& path, const VirtualGeometryData& data, std::string& error);
// False with `error` when the file is missing, damaged, of another version or for another `key`.
bool read_virtual_geometry_file(const std::filesystem::path& path, std::uint64_t key, VirtualGeometryData& out,
                                std::string& error);

}  // namespace engine
