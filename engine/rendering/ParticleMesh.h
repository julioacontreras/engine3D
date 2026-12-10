#pragma once

// Mesh-surface emission (README "Particles", "Mesh emitters"): the per-model emission table
// the GPU samples (particle_sim.slang, particleEmitMesh) and the CPU mirror of its sampling.
// No GPU types: built at model upload, unit tested in tests/rendering/ParticleMeshTests.cpp.
//
// Table: every level-0 triangle of the model, grouped by glTF mesh (mesh 0's triangles first),
// each with its three vertex indices and the running sum of the triangle areas up to and
// including it. A sample picks u in [0, 1), finds the first triangle of the range whose sum
// passes u x the range's area (binary search: area-weighted), then a uniform point inside it
// (square-root barycentrics). A mesh_renderer that draws one glTF mesh samples that mesh's range.

#include <cmath>
#include <cstdint>
#include <span>
#include <vector>

#include <glm/glm.hpp>

namespace engine {

struct ModelData;  // assets/GltfLoader.h

namespace fx {

// 16 bytes, mirrored in particle_sim.slang (EmissionTriangle).
struct EmissionTriangle {
    std::uint32_t i0 = 0, i1 = 0, i2 = 0;
    float cdf = 0.0f;  // sum of the areas (model space, m^2) of the table's triangles up to this one
};
static_assert(sizeof(EmissionTriangle) == 16);

struct EmissionTable {
    std::vector<EmissionTriangle> triangles;
    std::vector<glm::uvec2> mesh_ranges;  // per glTF mesh: first triangle, count (0 = no triangles)
    float total_area = 0.0f;
};

// Models with more level-0 triangles than this get no table (no mesh emission; logged).
inline constexpr std::size_t kMaxEmissionTriangles = 1u << 21;

// Builds the table from the model's level-0 primitives (vertex positions as loaded: node
// transforms baked in, skinned primitives in bind space). Degenerate triangles get zero area
// (never picked).
EmissionTable build_emission_table(const ModelData& model);

// Index of the triangle that `u` in [0, 1) picks among triangles [first, first + count).
// Returns first when the range has no area. Same search as the GPU.
std::uint32_t sample_emission_triangle(std::span<const EmissionTriangle> table, std::uint32_t first, std::uint32_t count,
                                       float u);

// Uniform barycentric coordinates inside a triangle from two uniforms in [0, 1).
inline glm::vec3 sample_barycentric(float u1, float u2) {
    const float r = std::sqrt(u1);
    return {1.0f - r, r * (1.0f - u2), r * u2};
}

}  // namespace fx
}  // namespace engine
