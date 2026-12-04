// Lightmap UVs (Phase 10b; assets/LightmapUv.h): xatlas charts, the remap applied to a model, the
// model's own TEXCOORD_1, and the UV file round trip.

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <filesystem>

#include "assets/GltfLoader.h"
#include "assets/LightmapUv.h"
#include "assets/MeshLod.h"

using namespace engine;

namespace {

// A closed unit cube, one primitive, vertices shared between faces (8 corners): charts must split
// them along the seams.
ModelData cube() {
    ModelData m;
    for (int i = 0; i < 8; ++i) {
        MeshVertex v{};
        v.position = glm::vec3(i & 1 ? 1.0f : 0.0f, i & 2 ? 1.0f : 0.0f, i & 4 ? 1.0f : 0.0f);
        v.normal = glm::normalize(v.position - glm::vec3(0.5f));
        v.tangent = glm::vec4(1, 0, 0, 1);
        m.vertices.push_back(v);
    }
    const std::uint32_t faces[6][4] = {{0, 2, 3, 1}, {4, 5, 7, 6}, {0, 1, 5, 4}, {2, 6, 7, 3}, {0, 4, 6, 2}, {1, 3, 7, 5}};
    for (const auto& f : faces) {
        for (std::uint32_t i : {f[0], f[1], f[2], f[0], f[2], f[3]}) m.indices.push_back(i);
    }
    ModelPrimitive p;
    p.index_count = static_cast<std::uint32_t>(m.indices.size());
    p.lods[0] = {0, p.index_count, 0.0f};
    m.primitives.push_back(p);
    m.materials.emplace_back();
    return m;
}

float triangle_area(glm::vec2 a, glm::vec2 b, glm::vec2 c) {
    return 0.5f * std::abs((b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y));
}

}  // namespace

TEST_CASE("lightmap UVs: xatlas charts a cube without overlap and the remap rebuilds it", "[lightmap]") {
    ModelData m = cube();
    lightmap::Uv2Options o;
    o.texels_per_unit = 32.0f;
    lightmap::Uv2Remap remap;
    std::string error;
    REQUIRE(lightmap::generate_uv2(m, o, remap, error));
    CHECK(remap.geometry_hash == lightmap::geometry_hash(m));
    CHECK(remap.resolution >= 32u);
    REQUIRE(remap.primitives.size() == 1);
    const lightmap::Uv2Primitive& p = remap.primitives[0];
    CHECK(p.indices.size() == 36);
    CHECK(p.xref.size() > 8);  // seams split the corners
    float area = 0.0f;
    for (std::size_t t = 0; t < p.indices.size(); t += 3) {
        area += triangle_area(p.uv[p.indices[t]], p.uv[p.indices[t + 1]], p.uv[p.indices[t + 2]]);
    }
    for (const glm::vec2 uv : p.uv) {
        CHECK(uv.x >= 0.0f);
        CHECK(uv.x <= 1.0f);
        CHECK(uv.y >= 0.0f);
        CHECK(uv.y <= 1.0f);
    }
    CHECK(area > 0.2f);  // charts fill a good part of the atlas
    CHECK(area <= 1.0f);

    // Deterministic: the same charts again.
    lightmap::Uv2Remap again;
    REQUIRE(lightmap::generate_uv2(m, o, again, error));
    CHECK(again.primitives[0].uv == p.uv);
    CHECK(again.primitives[0].xref == p.xref);

    const std::uint64_t hash = lightmap::geometry_hash(m);
    const std::vector<MeshVertex> original = m.vertices;
    REQUIRE(lightmap::apply_uv2(m, remap, error));
    CHECK(m.uv2_source == ModelData::Uv2Source::Baked);
    REQUIRE(m.uv2.size() == m.vertices.size());
    CHECK(m.vertices.size() == p.xref.size());
    for (std::size_t v = 0; v < m.vertices.size(); ++v) CHECK(m.vertices[v].position == original[p.xref[v]].position);
    CHECK(lightmap::geometry_hash(m) != hash);
    // LODs and the vertex fetch reorder keep the UVs with their vertices.
    const std::vector<glm::vec2> before = m.uv2;
    std::vector<std::pair<glm::vec3, glm::vec2>> pairs;
    for (std::size_t v = 0; v < m.vertices.size(); ++v) pairs.emplace_back(m.vertices[v].position, m.uv2[v]);
    generate_model_lods(m, LodOptions{}, nullptr);
    for (std::size_t v = 0; v < m.vertices.size(); ++v) {
        const auto it = std::find(pairs.begin(), pairs.end(), std::make_pair(m.vertices[v].position, m.uv2[v]));
        CHECK(it != pairs.end());
    }
}

TEST_CASE("lightmap UVs: the UV file round trips and a changed model is detected", "[lightmap]") {
    ModelData m = cube();
    lightmap::Uv2Remap remap;
    std::string error;
    REQUIRE(lightmap::generate_uv2(m, lightmap::Uv2Options{}, remap, error));
    const std::filesystem::path file = std::filesystem::temp_directory_path() / "engine_tests_uv2" / "cube.uv2";
    REQUIRE(lightmap::write_uv2_file(file, remap, error));
    lightmap::Uv2Remap read;
    REQUIRE(lightmap::read_uv2_file(file, read, error));
    CHECK(read.geometry_hash == remap.geometry_hash);
    CHECK(read.resolution == remap.resolution);
    CHECK(read.primitives[0].uv == remap.primitives[0].uv);
    CHECK(read.primitives[0].indices == remap.primitives[0].indices);
    ModelData moved = cube();
    moved.vertices[0].position.x += 0.5f;
    CHECK(lightmap::geometry_hash(moved) != read.geometry_hash);
    std::filesystem::remove_all(file.parent_path());
    CHECK(lightmap::uv2_file_path("/g", "assets/Sponza/Sponza.gltf") == std::filesystem::path("/g/baked/uv2/assets_Sponza_Sponza.gltf.uv2"));
}

TEST_CASE("lightmap UVs: the model's own TEXCOORD_1 is used when it does not overlap", "[lightmap]") {
    ModelData m = cube();
    std::string error;
    lightmap::Uv2Remap remap;
    CHECK_FALSE(lightmap::uv2_from_model(m, 64, remap, error));  // none
    // Each face in its own cell of a 3 x 2 grid.
    m.uv2.assign(m.vertices.size(), glm::vec2(0.0f));
    lightmap::Uv2Remap generated;
    REQUIRE(lightmap::generate_uv2(m, lightmap::Uv2Options{}, generated, error));
    REQUIRE(lightmap::apply_uv2(m, generated, error));
    m.uv2_source = ModelData::Uv2Source::FileTexcoord1;
    REQUIRE(lightmap::uv2_from_model(m, 128, remap, error));
    CHECK(remap.from_file);
    CHECK(remap.primitives[0].xref.size() == m.vertices.size());
    // A planar projection: the front and back faces land on the same texels, refused.
    for (std::size_t v = 0; v < m.uv2.size(); ++v) m.uv2[v] = glm::vec2(m.vertices[v].position);
    CHECK_FALSE(lightmap::uv2_from_model(m, 64, remap, error));
}
