#include "rendering/ParticleMesh.h"

#include <algorithm>
#include <cmath>

#include "assets/GltfLoader.h"

namespace engine::fx {

EmissionTable build_emission_table(const ModelData& model) {
    EmissionTable t;
    std::uint32_t meshes = 0;
    std::size_t total = 0;
    for (const ModelPrimitive& p : model.primitives) {
        meshes = std::max(meshes, p.mesh + 1);
        total += p.index_count / 3;
    }
    t.mesh_ranges.assign(meshes, glm::uvec2(0u));
    if (total == 0 || total > kMaxEmissionTriangles) return t;
    t.triangles.reserve(total);
    double sum = 0.0;
    const std::size_t vertex_count = model.vertices.size();
    for (std::uint32_t m = 0; m < meshes; ++m) {
        t.mesh_ranges[m].x = static_cast<std::uint32_t>(t.triangles.size());
        for (const ModelPrimitive& p : model.primitives) {
            if (p.mesh != m) continue;
            const std::size_t end = std::min<std::size_t>(std::size_t{p.first_index} + p.index_count, model.indices.size());
            for (std::size_t i = p.first_index; i + 2 < end; i += 3) {
                EmissionTriangle tri;
                tri.i0 = model.indices[i];
                tri.i1 = model.indices[i + 1];
                tri.i2 = model.indices[i + 2];
                double area = 0.0;
                if (tri.i0 < vertex_count && tri.i1 < vertex_count && tri.i2 < vertex_count) {
                    const glm::vec3 a = model.vertices[tri.i0].position;
                    const glm::vec3 b = model.vertices[tri.i1].position;
                    const glm::vec3 c = model.vertices[tri.i2].position;
                    area = 0.5 * static_cast<double>(glm::length(glm::cross(b - a, c - a)));
                    if (!std::isfinite(area)) area = 0.0;
                } else {
                    tri.i0 = tri.i1 = tri.i2 = 0;
                }
                sum += area;
                tri.cdf = static_cast<float>(sum);
                t.triangles.push_back(tri);
            }
        }
        t.mesh_ranges[m].y = static_cast<std::uint32_t>(t.triangles.size()) - t.mesh_ranges[m].x;
    }
    t.total_area = static_cast<float>(sum);
    return t;
}

std::uint32_t sample_emission_triangle(std::span<const EmissionTriangle> table, std::uint32_t first, std::uint32_t count,
                                       float u) {
    if (count == 0 || std::size_t{first} + count > table.size()) return first;
    const float before = first > 0 ? table[first - 1].cdf : 0.0f;
    const float area = table[first + count - 1].cdf - before;
    if (!(area > 0.0f)) return first;
    // Below the range's total (u = 1 or rounding would pick trailing zero-area triangles).
    const float last = table[first + count - 1].cdf;
    const float target = std::min(before + std::clamp(u, 0.0f, 1.0f) * area, std::nextafter(last, before));
    // First index in [first, first + count) whose running sum is above the target.
    std::uint32_t lo = first, hi = first + count - 1;
    while (lo < hi) {
        const std::uint32_t mid = lo + (hi - lo) / 2;
        if (table[mid].cdf > target) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    return lo;
}

}  // namespace engine::fx
