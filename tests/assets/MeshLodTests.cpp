#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <tuple>
#include <vector>

#include "assets/GltfLoader.h"
#include "assets/MeshLod.h"

using namespace engine;

namespace {

// A UV sphere (welded except the seam) appended to `model` as one primitive.
void add_sphere(ModelData& model, std::uint32_t rings, std::uint32_t segments, glm::vec3 center, float radius) {
    const auto base = static_cast<std::uint32_t>(model.vertices.size());
    for (std::uint32_t r = 0; r <= rings; ++r) {
        const float v = static_cast<float>(r) / static_cast<float>(rings);
        const float phi = v * 3.14159265f;
        for (std::uint32_t s = 0; s <= segments; ++s) {
            const float u = static_cast<float>(s) / static_cast<float>(segments);
            const float theta = u * 6.2831853f;
            const glm::vec3 n(std::sin(phi) * std::cos(theta), std::cos(phi), std::sin(phi) * std::sin(theta));
            model.vertices.push_back(MeshVertex{center + n * radius, n, glm::vec4(1, 0, 0, 1), glm::vec2(u, v)});
        }
    }
    ModelPrimitive p;
    p.first_index = static_cast<std::uint32_t>(model.indices.size());
    for (std::uint32_t r = 0; r < rings; ++r) {
        for (std::uint32_t s = 0; s < segments; ++s) {
            const std::uint32_t a = base + r * (segments + 1) + s, b = a + segments + 1;
            model.indices.insert(model.indices.end(), {a, b, a + 1, a + 1, b, b + 1});
        }
    }
    p.index_count = static_cast<std::uint32_t>(model.indices.size()) - p.first_index;
    p.bounds_min = center - glm::vec3(radius);
    p.bounds_max = center + glm::vec3(radius);
    p.lods[0] = ModelLod{p.first_index, p.index_count, 0.0f};
    model.primitives.push_back(p);
}

using Tri = std::array<std::tuple<float, float, float>, 3>;

// Triangles as position triples, rotated so the smallest vertex comes first (order of
// vertices and triangles may change; the surface may not).
std::vector<Tri> triangles(const ModelData& m, std::uint32_t first, std::uint32_t count) {
    std::vector<Tri> out;
    for (std::uint32_t i = first; i < first + count; i += 3) {
        Tri t;
        for (int k = 0; k < 3; ++k) {
            const glm::vec3 p = m.vertices[m.indices[i + k]].position;
            t[k] = {p.x, p.y, p.z};
        }
        while (!(t[0] <= t[1] && t[0] <= t[2])) std::rotate(t.begin(), t.begin() + 1, t.end());
        out.push_back(t);
    }
    std::sort(out.begin(), out.end());
    return out;
}

}  // namespace

TEST_CASE("generated LODs are coarser, their errors grow, and LOD 0 keeps its surface", "[assets][lod]") {
    ModelData model;
    add_sphere(model, 32, 64, glm::vec3(0.0f), 1.0f);
    add_sphere(model, 3, 4, glm::vec3(5.0f, 0.0f, 0.0f), 1.0f);  // too small for LODs
    const ModelData original = model;
    const LodStats stats = generate_model_lods(model, LodOptions{}, nullptr);

    REQUIRE(stats.primitives_with_lods == 1);
    const ModelPrimitive& p = model.primitives[0];
    REQUIRE(p.lod_count >= 3);
    REQUIRE(p.lods[0].first_index == p.first_index);
    REQUIRE(p.lods[0].index_count == p.index_count);
    for (std::uint32_t l = 1; l < p.lod_count; ++l) {
        REQUIRE(p.lods[l].index_count % 3 == 0);
        REQUIRE(static_cast<float>(p.lods[l].index_count) <= 0.8f * static_cast<float>(p.lods[l - 1].index_count));
        REQUIRE(p.lods[l].error >= p.lods[l - 1].error);
        REQUIRE(p.lods[l].error > 0.0f);
        REQUIRE(p.lods[l].error < 0.2f);  // a few percent of the radius, not a collapse
        REQUIRE(p.lods[l].first_index + p.lods[l].index_count <= model.indices.size());
    }
    // Every index of every level stays inside the primitive's own vertex range.
    std::uint32_t vmin = ~0u, vmax = 0;
    for (std::uint32_t i = 0; i < original.primitives[0].index_count; ++i) {
        vmin = std::min(vmin, original.indices[i]);
        vmax = std::max(vmax, original.indices[i]);
    }
    for (std::uint32_t l = 0; l < p.lod_count; ++l) {
        for (std::uint32_t i = p.lods[l].first_index; i < p.lods[l].first_index + p.lods[l].index_count; ++i) {
            REQUIRE(model.indices[i] >= vmin);
            REQUIRE(model.indices[i] <= vmax);
        }
    }
    // Reordering (vertex cache, vertex fetch) keeps LOD 0's triangles.
    REQUIRE(triangles(model, p.first_index, p.index_count) ==
            triangles(original, original.primitives[0].first_index, original.primitives[0].index_count));
    // The small primitive is untouched apart from its order.
    REQUIRE(model.primitives[1].lod_count == 1);
    REQUIRE(triangles(model, model.primitives[1].first_index, model.primitives[1].index_count) ==
            triangles(original, original.primitives[1].first_index, original.primitives[1].index_count));
    REQUIRE(model.vertices.size() == original.vertices.size());
}

TEST_CASE("LOD generation in parallel gives the same result as serial", "[assets][lod]") {
    ModelData a;
    for (int i = 0; i < 6; ++i) add_sphere(a, 16 + i * 4, 32, glm::vec3(static_cast<float>(i) * 3.0f, 0, 0), 1.0f);
    ModelData b = a;
    generate_model_lods(a, LodOptions{}, nullptr);
    generate_model_lods(b, LodOptions{}, [](std::uint32_t count, const std::function<void(std::uint32_t)>& body) {
        for (std::uint32_t i = count; i-- > 0;) body(i);  // another order
    });
    REQUIRE(a.indices == b.indices);
    for (std::size_t i = 0; i < a.primitives.size(); ++i) {
        REQUIRE(a.primitives[i].lod_count == b.primitives[i].lod_count);
    }
}
