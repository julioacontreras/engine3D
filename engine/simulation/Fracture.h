#pragma once

// Voronoi fracture of a closed triangle mesh (Phase 11; FractureDesc.h is the data contract).
//
// voronoi() scatters `chunks` sites inside the mesh (deterministic from the seed; optionally
// denser around an impact point) and clips the mesh against each site's Voronoi cell, one
// bisector plane at a time, nearest neighbour first. Every cut closes the piece again with a
// flat cap (the interior face): its own planar UVs, the plane's normal and the interior material
// slot. The result is one closed mesh per non-empty cell with its centroid, volume, bounds and a
// small point set for a convex hull collider.
//
// Robustness: vertices are classified strictly (outside = above the plane), so the cut is
// topologically consistent whatever the numbers: every crossed edge gets one cut point shared by
// the two triangles around it, the cut points form closed loops, and the caps triangulate those
// loops (ear clipping in the plane, holes bridged to their outer loop). A closed input therefore
// always gives closed chunks; a cap may contain thin or overlapping triangles in degenerate cases,
// never a crack.
//
// Requirements on the input: indexed triangles, closed and manifold once positions are welded
// (each edge shared by exactly two triangles with opposite winding), consistently wound. An
// inside-out mesh (negative volume) is flipped. Anything else is rejected with an error string.
//
// Pure CPU, allocates, no engine dependencies beyond glm: run it on a worker (runtime/
// SceneDestruction.h precomputes at load). Deterministic: the same input and parameters give the
// same chunks bit for bit (whatever `parallel_for` does).

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include <glm/glm.hpp>

#include "simulation/FractureDesc.h"  // kMinChunks, kMaxChunks

namespace engine::fracture {

// Same layout as the renderer's MeshVertex (assets/GltfLoader.h), without the dependency.
struct Vertex {
    glm::vec3 position{0.0f};
    glm::vec3 normal{0.0f, 1.0f, 0.0f};
    glm::vec4 tangent{1.0f, 0.0f, 0.0f, 1.0f};  // xyz tangent, w bitangent sign (glTF convention)
    glm::vec2 uv{0.0f};
};

struct SourceMesh {
    std::vector<Vertex> vertices;
    std::vector<std::uint32_t> indices;    // 3 per triangle, counter-clockwise seen from outside
    std::vector<std::uint32_t> materials;  // one per triangle; empty = every triangle uses slot 0
};

// A range of Chunk::indices drawn with one material slot.
struct Submesh {
    std::uint32_t material = 0;
    std::uint32_t first_index = 0;
    std::uint32_t index_count = 0;
};

struct Chunk {
    std::vector<Vertex> vertices;          // positions in the input's space
    std::vector<std::uint32_t> indices;    // grouped by material, in submesh order
    std::vector<Submesh> submeshes;        // ascending material slot
    glm::vec3 site{0.0f};                  // the Voronoi site of the cell
    glm::vec3 centroid{0.0f};              // centre of volume
    float volume = 0.0f;
    glm::vec3 bounds_min{0.0f}, bounds_max{0.0f};
    // Points whose convex hull approximates the chunk (at most kMaxHullPoints): the chunk's own
    // vertices when there are few, else its support points along fixed directions.
    std::vector<glm::vec3> hull_points;
    std::uint32_t interior_triangles = 0;  // triangles of the cut faces
};

inline constexpr std::uint32_t kMaxHullPoints = 162;

struct VoronoiParams {
    std::uint32_t chunks = 16;   // sites: kMinChunks..kMaxChunks (else an error)
    std::uint32_t seed = 1;
    std::uint32_t interior_material = 0;  // material slot of the cut faces
    float interior_uv_scale = 1.0f;       // UV units per unit of length on the cut faces
    // Impact fracture: a share of the sites cluster within `impact_radius` of `impact_point`
    // (smaller pieces where the hit was). Radius 0 = 25% of the bounds' diagonal.
    bool has_impact = false;
    glm::vec3 impact_point{0.0f};
    float impact_radius = 0.0f;
    float impact_share = 0.6f;
    std::uint32_t max_triangles = 1u << 21;  // inputs larger than this are rejected
    // Runs body(i) for i in [0, count), possibly in parallel (JobSystem::parallel_for); null = serial.
    std::function<void(std::uint32_t count, const std::function<void(std::uint32_t)>& body)> parallel_for;
};

struct Result {
    std::vector<Chunk> chunks;  // one per non-empty cell, in site order
    float input_volume = 0.0f;
    bool flipped = false;            // the input was inside out and was turned around
    std::uint32_t sites_in_bounds = 0;  // sites that had to fall back to the bounds (not inside the mesh)
};

// Fractures `mesh`. False + `error` for an invalid input (wrong chunk count, no triangles, bad
// indices, non-finite positions, open or non-manifold surface, zero volume).
bool voronoi(const SourceMesh& mesh, const VoronoiParams& params, Result& out, std::string& error);

// Helpers (also used by the tests).
// Signed volume of a closed triangle mesh (positive when wound counter-clockwise from outside).
double mesh_volume(const std::vector<Vertex>& vertices, const std::vector<std::uint32_t>& indices);
// Edges (between exactly equal positions) that are not shared by exactly one triangle in each
// direction: 0 for a closed, consistently wound manifold surface.
std::uint32_t open_edge_count(const std::vector<Vertex>& vertices, const std::vector<std::uint32_t>& indices);

}  // namespace engine::fracture
