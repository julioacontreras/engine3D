#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <filesystem>

#include "assets/GltfLoader.h"

using namespace engine;

TEST_CASE("generate_tangents: glTF UV convention gives a bitangent along -v", "[tangents]") {
    // A quad in the XY plane facing +Z. u grows with +X, v grows with -Y (glTF: v down
    // the image), so the normal map's +Y (green, image up) is world +Y.
    std::vector<MeshVertex> v(4);
    const glm::vec3 n(0.0f, 0.0f, 1.0f);
    v[0] = {{0, 0, 0}, n, glm::vec4(0.0f), {0, 1}};
    v[1] = {{1, 0, 0}, n, glm::vec4(0.0f), {1, 1}};
    v[2] = {{1, 1, 0}, n, glm::vec4(0.0f), {1, 0}};
    v[3] = {{0, 1, 0}, n, glm::vec4(0.0f), {0, 0}};
    std::vector<std::uint32_t> idx = {0, 1, 2, 0, 2, 3};
    REQUIRE(generate_tangents(v, idx, 0));
    REQUIRE(v.size() == 4);  // welded back
    for (const MeshVertex& m : v) {
        REQUIRE(m.tangent.x == Catch::Approx(1.0f).margin(1e-4));
        const glm::vec3 b = glm::cross(m.normal, glm::vec3(m.tangent)) * m.tangent.w;
        REQUIRE(b.y == Catch::Approx(1.0f).margin(1e-4));
    }
}

TEST_CASE("generated tangents match the tangents baked into WaterBottle", "[tangents]") {
    const std::filesystem::path path =
        std::filesystem::path(ENGINE_SOURCE_DIR) / "examples/hello/assets/WaterBottle/WaterBottle.glb";
    GltfLoadOptions options;
    options.load_textures = false;
    options.generate_lods = false;  // compares the level-0 mesh only (LODs append index lists)
    ModelData baked;
    std::string error;
    REQUIRE(load_gltf_model(path, options, baked, error));
    // Regenerate on the same mesh and compare per triangle corner (welding may reorder).
    std::vector<MeshVertex> verts = baked.vertices;
    std::vector<std::uint32_t> idx = baked.indices;
    REQUIRE(generate_tangents(verts, idx, 0));
    REQUIRE(idx.size() == baked.indices.size());

    std::size_t agree = 0, sign_agree = 0;
    for (std::size_t i = 0; i < idx.size(); ++i) {
        const MeshVertex& a = baked.vertices[baked.indices[i]];
        const MeshVertex& b = verts[idx[i]];
        if (glm::dot(glm::vec3(a.tangent), glm::vec3(b.tangent)) > 0.9f) ++agree;
        if (a.tangent.w == b.tangent.w) ++sign_agree;
    }
    const double n = static_cast<double>(idx.size());
    INFO("direction agreement " << agree / n << ", sign agreement " << sign_agree / n);
    REQUIRE(agree / n > 0.95);
    REQUIRE(sign_agree / n > 0.99);
}
