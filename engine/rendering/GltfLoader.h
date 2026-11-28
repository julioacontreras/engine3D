#pragma once

// Minimal glTF 2.0 loader (fastgltf) for Phase 2: triangle meshes with positions, normals
// and UV0, indices, and each material's base color texture and factor. Node transforms
// are baked into the vertices (there is no scene graph before Phase 4). Load time only;
// blocking, allocates. Phase 5 replaces this with the asynchronous asset pipeline.

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include <glm/glm.hpp>

#include "rendering/Image.h"

namespace engine {

struct MeshVertex {
    glm::vec3 position;
    glm::vec3 normal;
    glm::vec2 uv;
};
static_assert(sizeof(MeshVertex) == 32);

struct ModelMaterial {
    glm::vec4 base_color_factor{1.0f};
    std::optional<std::uint32_t> base_color_image;  // index into ModelData::images
};

struct ModelPrimitive {
    std::uint32_t first_index = 0;
    std::uint32_t index_count = 0;
    std::uint32_t material = 0;  // index into ModelData::materials
};

struct ModelData {
    std::vector<MeshVertex> vertices;
    std::vector<std::uint32_t> indices;  // already offset into `vertices`
    std::vector<ModelPrimitive> primitives;
    std::vector<ModelMaterial> materials;  // always at least one (a default material)
    std::vector<ImageRgba8> images;        // base color images, with full mip chains (sRGB)
    glm::vec3 bounds_min{0.0f};
    glm::vec3 bounds_max{0.0f};
};

// Loads a .gltf or .glb file. Returns false and sets `error` on failure. Unsupported
// features (non-triangle primitives, missing normals) are skipped or filled in with a
// warning in the log.
bool load_gltf_model(const std::filesystem::path& path, ModelData& out, std::string& error);

}  // namespace engine
