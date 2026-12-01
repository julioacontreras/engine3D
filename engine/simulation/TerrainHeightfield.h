#pragma once

// The terrain's heights on the CPU: built once per terrain shape (procedural, by the same
// height function as the GPU generator, or resampled from a 16-bit heightmap file), then
// shared read-only by physics (Jolt height field), the Lua queries (terrain.height,
// terrain.normal) and the renderer (LOD node bounds; the heights texture of file-based
// terrains). See TerrainDesc.h for the coordinate convention.
//
// Surfaces: the grid's cells are split into two triangles along the diagonal from sample
// (i, j) to (i + 1, j + 1), the same split as Jolt's HeightFieldShape and the renderer's
// finest level, so height_at() is the ground a physics character stands on. normal_at()
// is the smooth normal (bilinear blend of per-sample central-difference normals), the one
// the renderer shades with.
//
// Thread safety: build_heightfield() runs on any thread (with a JobSystem it splits rows
// across workers); a built heightfield is immutable.

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <glm/glm.hpp>

#include "simulation/TerrainDesc.h"

namespace engine {

class JobSystem;

namespace terrain {

struct TerrainHeightfield {
    TerrainShape shape;         // what it was built from
    std::uint32_t samples = 0;  // per side (resolution + 1)
    float spacing = 1.0f;       // metres between samples
    float size = 0.0f;          // metres per side
    std::vector<float> heights;  // samples^2, row-major: heights[j * samples + i], i along +x, j along +z
    float min_height = 0.0f, max_height = 0.0f;
    // Min / max height of every node of the LOD quadtree: level 0 = nodes of kNodeCells cells
    // (the finest), each next level doubles the node size up to one node for the whole terrain.
    struct NodeLevel {
        std::uint32_t nodes = 0;          // per side
        std::vector<glm::vec2> min_max;   // nodes^2, row-major like `heights`
    };
    std::vector<NodeLevel> node_levels;
    double build_ms = 0.0;
    std::string warning;  // non-fatal problems while building (8-bit heightmap, resampling)

    float sample(std::uint32_t i, std::uint32_t j) const { return heights[std::size_t{j} * samples + i]; }
    // Normal of sample (i, j) from central differences (one-sided at the border).
    glm::vec3 sample_normal(std::uint32_t i, std::uint32_t j) const;
    // Local coordinates (0..size); outside the square the border value is used.
    float height_at(float x, float z) const;
    glm::vec3 normal_at(float x, float z) const;
    bool contains(float x, float z) const { return x >= 0.0f && z >= 0.0f && x <= size && z <= size; }
};

// Checks the shape's values (resolution a power of two in range, positive sizes). False + a
// message naming what is wrong.
bool validate_shape(const TerrainShape& shape, std::string& error);

// Builds the heights of `shape`: procedural, or from shape.heightmap_file (16-bit PNG, or a
// raw little-endian .r16 square). `jobs` (optional) splits the rows across workers
// (Background priority). Returns null and sets `error` on failure.
std::shared_ptr<const TerrainHeightfield> build_heightfield(const TerrainShape& shape, JobSystem* jobs,
                                                            std::string& error);

}  // namespace terrain
}  // namespace engine
