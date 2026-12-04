// Generated models (Phase 11, assets/GeneratedModel.h): fracture chunks built from CPU mesh data,
// registered with the AssetManager and finished on the job system like a glTF load.

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <vector>

#include "TempGameFolder.h"
#include "assets/AssetManager.h"
#include "assets/GeneratedModel.h"
#include "assets/GltfLoader.h"
#include "core/JobSystem.h"

using namespace engine;

namespace {

constexpr const char* kTriangleGltf =
    R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0,"name":"Tri"}],)"
    R"("meshes":[{"name":"Tri","primitives":[{"attributes":{"POSITION":0},"indices":1}]}],)"
    R"("buffers":[{"byteLength":44,"uri":"data:application/octet-stream;base64,)"
    R"(AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAAAAABAAIAAAA="}],)"
    R"("bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":6}],)"
    R"("accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]},)"
    R"({"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"}]})";

// A box chunk: four side faces with `outside` material, top and bottom as interior faces (zero
// tangents: generated where the material has a normal map).
GeneratedMesh box_chunk(glm::vec3 center, float half, std::uint32_t outside) {
    GeneratedMesh m;
    m.pivot = center;
    GeneratedMeshPart side{outside, {}}, cut{kInteriorMaterial, {}};
    const glm::vec3 axes[3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (int a = 0; a < 3; ++a) {
        for (float sign : {-1.0f, 1.0f}) {
            const glm::vec3 n = axes[a] * sign;
            const glm::vec3 u = axes[(a + 1) % 3] * half, v = axes[(a + 2) % 3] * half * sign;
            const auto base = static_cast<std::uint32_t>(m.vertices.size());
            for (const glm::vec2 s : {glm::vec2(-1, -1), glm::vec2(1, -1), glm::vec2(1, 1), glm::vec2(-1, 1)}) {
                MeshVertex vx{};
                vx.position = center + n * half + u * s.x + v * s.y;
                vx.normal = n;
                vx.tangent = a == 1 ? glm::vec4(0.0f) : glm::vec4(glm::normalize(u), 1.0f);
                vx.uv = s * 0.5f + 0.5f;
                m.vertices.push_back(vx);
            }
            GeneratedMeshPart& part = a == 1 ? cut : side;
            for (std::uint32_t i : {0u, 1u, 2u, 0u, 2u, 3u}) part.indices.push_back(base + i);
        }
    }
    m.parts = {side, cut};
    return m;
}

// A source model: material 0 textured (a 2x2 RGBA8 sRGB texture, all (200, 100, 50)) with a
// normal map, material 1 "Stone" untextured.
ModelData textured_source() {
    ModelData src;
    TextureData t;
    t.format = rhi::Format::RGBA8Srgb;
    t.width = t.height = 2;
    t.mips.push_back(std::vector<std::uint8_t>(16));
    for (int i = 0; i < 4; ++i) {
        t.mips[0][i * 4 + 0] = 200;
        t.mips[0][i * 4 + 1] = 100;
        t.mips[0][i * 4 + 2] = 50;
        t.mips[0][i * 4 + 3] = 255;
    }
    src.textures.push_back(t);
    src.textures.push_back(t);  // stands in for a normal map
    ModelMaterial m0;
    m0.name = "Brick";
    m0.base_color = 0u;
    m0.normal = 1u;
    ModelMaterial m1;
    m1.name = "Stone";
    m1.base_color_factor = glm::vec4(0.3f, 0.3f, 0.35f, 1.0f);
    m1.roughness_factor = 0.7f;
    src.materials = {m0, m1};
    return src;
}

}  // namespace

TEST_CASE("A fractured model keeps the source materials and adds an interior one", "[assets][fracture]") {
    const ModelData src = textured_source();
    std::vector<GeneratedMesh> chunks;
    chunks.push_back(box_chunk(glm::vec3(-1, 0, 0), 0.5f, 0));
    chunks.push_back(box_chunk(glm::vec3(1, 2, 0), 0.25f, 1));
    ModelData out;
    std::string error, warning;
    REQUIRE(build_fracture_model(src, ModelHandle{7}, "", std::move(chunks), out, error, &warning));
    REQUIRE(warning.empty());
    REQUIRE(out.materials.size() == 3);
    REQUIRE(out.materials[0].base_color == std::optional<std::uint32_t>(0u));  // the source's texture slot
    REQUIRE(out.textures.empty());
    REQUIRE(out.texture_model == ModelHandle{7});
    // Interior: the first material's average colour (sRGB (200, 100, 50) in linear), darkened.
    const ModelMaterial& in = out.materials[2];
    REQUIRE_FALSE(in.base_color);
    REQUIRE(in.metallic_factor == 0.0f);
    const float r = std::pow((200.0f / 255.0f + 0.055f) / 1.055f, 2.4f) * 0.8f;
    REQUIRE(std::abs(in.base_color_factor.r - r) < 1e-3f);
    REQUIRE(in.base_color_factor.r > in.base_color_factor.g);
    REQUIRE(in.base_color_factor.g > in.base_color_factor.b);

    // One mesh per chunk at its pivot; one primitive per (chunk, part), each with its own vertices.
    REQUIRE(out.meshes.size() == 2);
    REQUIRE(out.meshes[0].name == "chunk_0");
    REQUIRE(out.meshes[1].first_node == 1);
    REQUIRE(glm::vec3(out.meshes[1].node_world[3]) == glm::vec3(1, 2, 0));
    REQUIRE(out.primitives.size() == 4);
    REQUIRE(out.primitives[1].material == 2);
    REQUIRE(out.primitives[3].mesh == 1);
    REQUIRE(out.primitives[0].index_count == 24);  // four side faces
    REQUIRE(out.vertices.size() >= 48);
    // The interior faces of chunk 0 had no tangents and material 0 has a normal map... but the
    // interior is untextured: tangents become a valid placeholder frame, none is (0, 0, 0, 0).
    for (const MeshVertex& v : out.vertices) REQUIRE(v.tangent != glm::vec4(0.0f));

    std::string finish_error;
    REQUIRE(finish_generated_model(out, true, nullptr, finish_error));
    REQUIRE(out.bounds_min == glm::vec3(-1.5f, -0.5f, -0.5f));
    REQUIRE(out.bounds_max == glm::vec3(1.25f, 2.25f, 0.5f));
    REQUIRE(out.primitives[2].bounds_min == glm::vec3(0.75f, 1.75f, -0.25f));
    REQUIRE(out.geometry_hash != 0);
}

TEST_CASE("A fractured model's interior can be a named source material", "[assets][fracture]") {
    const ModelData src = textured_source();
    std::vector<GeneratedMesh> chunks;
    chunks.push_back(box_chunk(glm::vec3(0), 0.5f, 0));
    ModelData out;
    std::string error, warning;
    REQUIRE(build_fracture_model(src, ModelHandle{1}, "Stone", std::move(chunks), out, error, &warning));
    REQUIRE(warning.empty());
    REQUIRE(out.materials[2].name == "Stone");
    REQUIRE(out.materials[2].roughness_factor == 0.7f);

    std::vector<GeneratedMesh> more;
    more.push_back(box_chunk(glm::vec3(0), 0.5f, 0));
    REQUIRE(build_fracture_model(src, ModelHandle{1}, "Marble", std::move(more), out, error, &warning));
    REQUIRE(warning.find("Marble") != std::string::npos);  // plain interior instead

    // A textured source needs its handle (the renderer shares its textures by it).
    std::vector<GeneratedMesh> again;
    again.push_back(box_chunk(glm::vec3(0), 0.5f, 0));
    REQUIRE_FALSE(build_fracture_model(src, ModelHandle{}, "", std::move(again), out, error));
}

TEST_CASE("Generated model data is checked", "[assets][fracture]") {
    ModelData out;
    std::string error;
    std::vector<GeneratedMesh> none;
    REQUIRE_FALSE(build_generated_model(std::move(none), {}, ModelHandle{}, out, error));

    std::vector<GeneratedMesh> bad_index;
    bad_index.push_back(box_chunk(glm::vec3(0), 0.5f, 0));
    bad_index[0].parts[1].material = 0;
    bad_index[0].parts[0].indices[0] = 999;
    REQUIRE_FALSE(build_generated_model(std::move(bad_index), {ModelMaterial{}}, ModelHandle{}, out, error));
    REQUIRE(error.find("out of range") != std::string::npos);

    std::vector<GeneratedMesh> bad_material;
    bad_material.push_back(box_chunk(glm::vec3(0), 0.5f, 3));
    bad_material[0].parts[1].material = 0;
    REQUIRE_FALSE(build_generated_model(std::move(bad_material), {ModelMaterial{}}, ModelHandle{}, out, error));

    // Textures without a texture model cannot resolve.
    ModelMaterial textured;
    textured.base_color = 0u;
    std::vector<GeneratedMesh> ok;
    ok.push_back(box_chunk(glm::vec3(0), 0.5f, 0));
    ok[0].parts[1].material = 0;
    REQUIRE_FALSE(build_generated_model(std::move(ok), {textured}, ModelHandle{}, out, error));
}

TEST_CASE("Generated models round-trip through the asset manager", "[assets][fracture][pipeline]") {
    test::TempGameFolder game;
    game.write("assets/tri.gltf", kTriangleGltf);
    JobSystem jobs;
    jobs.init({.worker_count = 2});
    AssetManager am;
    am.set_game_folder(game.path());
    am.set_job_system(&jobs);
    std::string error;
    const ModelHandle source = am.acquire_model("assets/tri.gltf", error);
    REQUIRE(source.valid());

    // The texture model must be loaded first.
    {
        ModelData early;
        std::vector<GeneratedMesh> chunks;
        chunks.push_back(box_chunk(glm::vec3(0), 0.5f, 0));
        chunks[0].parts[1].material = 0;
        REQUIRE(build_generated_model(std::move(chunks), {ModelMaterial{}}, source, early, error));
        if (!am.model(source)->settled()) {
            REQUIRE_FALSE(am.add_generated_model("early", std::move(early), error).valid());
        }
    }
    am.wait_all();
    REQUIRE(am.model(source)->version == 1);

    std::vector<GeneratedMesh> chunks;
    for (int i = 0; i < 32; ++i) chunks.push_back(box_chunk(glm::vec3(static_cast<float>(i), 0, 0), 0.4f, 0));
    ModelData data;
    REQUIRE(build_fracture_model(*am.model(source)->model, source, "", std::move(chunks), data, error));
    REQUIRE(data.texture_model == ModelHandle{});  // the triangle has no textures: nothing to share
    data.texture_model = source;                     // share anyway (the reference is what is tested)
    const ModelHandle g = am.add_generated_model("tri#fracture", std::move(data), error);
    REQUIRE(g.valid());
    REQUIRE(am.model(source)->references == 2);  // the generated model holds the texture model
    REQUIRE(am.find_generated_model("tri#fracture") == g);
    REQUIRE(am.generated_model_count() == 1);
    REQUIRE_FALSE(am.add_generated_model("tri#fracture", ModelData{}, error).valid());  // name taken
    REQUIRE(error.find("already registered") != std::string::npos);

    am.wait_all();
    const AssetSlot* slot = am.model(g);
    REQUIRE(slot != nullptr);
    REQUIRE(slot->generated);
    REQUIRE(slot->settled());
    REQUIRE_FALSE(slot->failed);
    REQUIRE(slot->version > 0);
    REQUIRE(slot->absolute == "generated:tri#fracture");
    REQUIRE(slot->model != nullptr);
    REQUIRE(slot->model->meshes.size() == 32);
    REQUIRE(slot->model->texture_model_path == am.model(source)->absolute);
    REQUIRE(slot->model->texture_model_version == 1);
    REQUIRE(slot->model->bounds_max.x > 30.0f);
    const std::uint64_t first_version = slot->version;
    REQUIRE_FALSE(am.reload("generated:tri#fracture"));  // never reloaded

    // Released and collected: the texture model's reference goes too.
    am.release_model(g);
    am.collect_unused();
    REQUIRE(am.model(g) == nullptr);
    REQUIRE(am.generated_model_count() == 0);
    REQUIRE(am.model(source)->references == 1);

    // The same name again (a scene reload) gets a version no earlier model had.
    std::vector<GeneratedMesh> again;
    again.push_back(box_chunk(glm::vec3(0), 0.5f, 0));
    again[0].parts[1].material = 0;
    ModelData data2;
    REQUIRE(build_generated_model(std::move(again), {ModelMaterial{}}, ModelHandle{}, data2, error));
    const ModelHandle g2 = am.add_generated_model("tri#fracture", std::move(data2), error);
    REQUIRE(g2.valid());
    am.wait_all();
    REQUIRE(am.model(g2)->version != first_version);
    REQUIRE(am.model(g2)->version > 0);

    am.release_model(g2);
    am.release_model(source);
    am.collect_unused();
    REQUIRE(am.live_count() == 0);
}

TEST_CASE("A broken generated model fails like a broken file", "[assets][fracture]") {
    AssetManager am;  // no job system: finished inline
    ModelData data;
    data.vertices.resize(3);
    data.indices = {0, 1, 5};
    ModelPrimitive p;
    p.index_count = 3;
    data.primitives.push_back(p);
    std::string error;
    const ModelHandle h = am.add_generated_model("broken", std::move(data), error);
    REQUIRE(h.valid());
    REQUIRE(am.model(h)->failed);
    REQUIRE(am.model(h)->settled());
    REQUIRE(am.model(h)->version == 0);
}

TEST_CASE("Large generated chunks get levels of detail", "[assets][fracture]") {
    // A bumpy 32 x 32 grid (2048 triangles): simplifiable, so finish_generated_model adds LODs.
    GeneratedMesh m;
    constexpr int n = 33;
    for (int z = 0; z < n; ++z) {
        for (int x = 0; x < n; ++x) {
            MeshVertex v{};
            const float fx = static_cast<float>(x) / (n - 1), fz = static_cast<float>(z) / (n - 1);
            v.position = glm::vec3(fx, 0.02f * std::sin(fx * 6.0f) * std::cos(fz * 5.0f), fz);
            v.normal = glm::vec3(0, 1, 0);
            v.tangent = glm::vec4(1, 0, 0, 1);
            v.uv = glm::vec2(fx, fz);
            m.vertices.push_back(v);
        }
    }
    GeneratedMeshPart part{0, {}};
    for (int z = 0; z + 1 < n; ++z) {
        for (int x = 0; x + 1 < n; ++x) {
            const auto i = static_cast<std::uint32_t>(z * n + x);
            for (std::uint32_t k : {i, i + n, i + 1, i + 1, i + n, i + n + 1}) part.indices.push_back(k);
        }
    }
    m.parts.push_back(part);
    std::vector<GeneratedMesh> meshes;
    meshes.push_back(std::move(m));
    ModelData out;
    std::string error;
    REQUIRE(build_generated_model(std::move(meshes), {ModelMaterial{}}, ModelHandle{}, out, error));
    REQUIRE(finish_generated_model(out, true, nullptr, error));
    REQUIRE(out.primitives[0].lod_count > 1);
    REQUIRE(out.primitives[0].lods[1].index_count < out.primitives[0].lods[0].index_count);
    REQUIRE(out.primitives[0].lods[1].error > 0.0f);
}
