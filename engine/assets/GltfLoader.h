#pragma once

// glTF 2.0 loader (fastgltf) for the Phase 3 renderer: triangle meshes with positions,
// normals, tangents and UV0; metallic-roughness PBR materials (base color, metallic-
// roughness, normal, occlusion, emissive, alpha mode, double-sided, emissive strength);
// textures from PNG/JPEG or KTX2 (KHR_texture_basisu); KHR_lights_punctual lights.
// Node transforms are baked into the vertices (no scene graph before Phase 4).
// Pure CPU work, blocking, allocates: the asset pipeline (assets/AssetManager.h) runs it
// on a worker thread and decodes the textures in parallel on the job system.
//
// Tangents: taken from the file when present. Otherwise generated with MikkTSpace
// (mikktspace.c, the reference implementation glTF names) on the unwelded triangles,
// then the vertices are welded again, so the result matches what glTF exporters bake.
// The bitangent sign is negated for glTF's UV convention (v grows downward), so the
// shader's bitangent = cross(N, T) * w always points along the normal map's +Y (green).
//
// Skins and animations (Phase 8): skinned primitives keep their vertices in bind space (glTF
// ignores the transform of a skinned mesh's node), with JOINTS_0 / WEIGHTS_0 in
// ModelData::skin_vertices; the skeleton, inverse bind matrices and animation clips
// (translation, rotation, scale; step, linear, cubic spline) become an anim::AnimationSet
// (animation/AnimationData.h). Skinned primitives get no simplified LODs (simplification
// does not know about joints).
//
// Missing normals: flat normals, as glTF specifies (the primitive is unwelded).
//
// TEXCOORD_1 (Phase 10b): kept as ModelData::uv2, the model's own lightmap UVs (no material
// samples it). Lightmap UVs that a bake generated (assets/LightmapUv.h, GltfLoadOptions::uv2_file)
// replace them and re-index the full-detail mesh before the LODs are made.
//
// Not supported yet (logged): materials sampling TEXCOORD_1, KHR_texture_transform, per-texture samplers
// (every texture uses trilinear + anisotropic repeat), the extensions beyond those above
// (transmission, clearcoat, ...), which render as plain metallic-roughness, JOINTS_1 /
// WEIGHTS_1 (more than four joints per vertex), morph targets, and animation of nodes that
// are not part of a skeleton.

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <glm/glm.hpp>

#include "assets/AssetHandle.h"
#include "assets/TextureLoader.h"

namespace engine {

namespace anim {
struct AnimationSet;  // animation/AnimationData.h
}

struct MeshVertex {
    glm::vec3 position;
    glm::vec3 normal;
    glm::vec4 tangent;  // xyz = tangent, w = bitangent sign (+-1)
    glm::vec2 uv;
};
static_assert(sizeof(MeshVertex) == 48);

// Skinning attributes of a vertex (ModelData::skin_vertices, parallel to `vertices`).
// `joints` index the model's palette (anim::AnimationSet::palette_joints: every skin's joints
// concatenated, already offset by the skin's first entry); `weights` sum to 1 for a skinned
// vertex and are all 0 for a vertex of an unskinned primitive.
struct SkinVertex {
    std::array<std::uint16_t, 4> joints{};
    glm::vec4 weights{0.0f};
};
static_assert(sizeof(SkinVertex) == 24);

enum class AlphaMode : std::uint8_t { Opaque, Mask, Blend };

struct ModelMaterial {
    glm::vec4 base_color_factor{1.0f};
    glm::vec3 emissive_factor{0.0f};  // already multiplied by KHR_materials_emissive_strength
    float metallic_factor = 1.0f;
    float roughness_factor = 1.0f;
    float normal_scale = 1.0f;
    float occlusion_strength = 1.0f;
    float alpha_cutoff = 0.5f;
    AlphaMode alpha_mode = AlphaMode::Opaque;
    bool double_sided = false;
    // Indices into ModelData::textures.
    std::optional<std::uint32_t> base_color;
    std::optional<std::uint32_t> metallic_roughness;
    std::optional<std::uint32_t> normal;
    std::optional<std::uint32_t> occlusion;
    std::optional<std::uint32_t> emissive;
    std::string name;
};

// One level of detail of a primitive: a range of ModelData::indices over the primitive's
// vertices (assets/MeshLod.h). Level 0 is the full mesh.
struct ModelLod {
    std::uint32_t first_index = 0;
    std::uint32_t index_count = 0;
    float error = 0.0f;  // geometric error in model-space units (0 for level 0)
};
inline constexpr std::uint32_t kMaxModelLods = 4;

struct ModelPrimitive {
    std::uint32_t first_index = 0;  // level 0 (full detail)
    std::uint32_t index_count = 0;
    std::uint32_t material = 0;  // index into ModelData::materials
    glm::vec3 bounds_min{0.0f};  // world space
    glm::vec3 bounds_max{0.0f};
    std::uint32_t mesh = 0;  // glTF mesh index
    std::uint32_t node = 0;  // glTF node index that instanced the mesh (its transform is baked in)
    // Levels of detail, finest first; lods[0] equals (first_index, index_count). Filled by
    // generate_model_lods() (GltfLoadOptions::generate_lods); otherwise one level.
    std::array<ModelLod, kMaxModelLods> lods{};
    std::uint32_t lod_count = 1;
    // glTF skin of the node that instanced the mesh; -1 = not skinned. A skinned
    // primitive's vertices are in bind space and its bounds are those of the bind pose.
    std::int32_t skin = -1;
    bool skinned() const { return skin >= 0; }
};

// A glTF mesh: its name and the first node of the default scene that uses it. The renderer
// draws a single mesh (mesh_renderer.mesh) from that node's primitives, with the node's
// transform removed again (inverse(node_world)), so the mesh sits at the entity's origin.
struct ModelMesh {
    std::string name;
    std::uint32_t first_node = ~0u;  // ~0u = no node of the default scene uses the mesh
    glm::mat4 node_world{1.0f};      // that node's world transform (baked into its vertices;
                                     // identity for a skinned mesh, whose node transform glTF ignores)
};

enum class ModelLightType : std::uint8_t { Directional, Point, Spot };

// KHR_lights_punctual light in world space. Intensity units as in the extension:
// candela for point and spot lights, lux for directional lights.
struct ModelLight {
    ModelLightType type = ModelLightType::Point;
    glm::vec3 position{0.0f};
    glm::vec3 direction{0.0f, 0.0f, -1.0f};  // the direction the light travels
    glm::vec3 color{1.0f};
    float intensity = 1.0f;
    float range = 0.0f;  // 0 = infinite
    float inner_cone = 0.0f;
    float outer_cone = 0.7853982f;
};

struct ModelData {
    std::vector<MeshVertex> vertices;
    // Empty unless the model has a skinned primitive; then one entry per vertex.
    std::vector<SkinVertex> skin_vertices;
    std::vector<std::uint32_t> indices;  // already offset into `vertices`
    std::vector<ModelPrimitive> primitives;
    std::vector<ModelMesh> meshes;  // one per glTF mesh, in file order
    std::vector<ModelMaterial> materials;  // always at least one (a default material)
    std::vector<TextureData> textures;     // decoded, ready to upload
    std::vector<ModelLight> lights;
    glm::vec3 bounds_min{0.0f};
    glm::vec3 bounds_max{0.0f};
    std::uint32_t generated_tangent_primitives = 0;
    // Lightmap UVs (Phase 10b; assets/LightmapUv.h): one per vertex, or empty. From TEXCOORD_1
    // (`uv2_source` FileTexcoord1, when every unskinned primitive has it) or from a bake's UV file
    // (Baked: the vertices and level-0 indices were rebuilt for it before the LODs).
    enum class Uv2Source : std::uint8_t { None, FileTexcoord1, Baked };
    std::vector<glm::vec2> uv2;
    Uv2Source uv2_source = Uv2Source::None;
    // Hash of the full-detail geometry as parsed (positions, indices, primitive ranges), before
    // lightmap UVs and LODs changed it: what a bake's UV file was made for.
    std::uint64_t geometry_hash = 0;
    // Skeleton, palette and clips; null unless the file has a skin. Shared: the asset
    // manager keeps it after the decoded mesh data is released (AssetSlot::animation).
    std::shared_ptr<const anim::AnimationSet> animation;
    // Generated models (assets/GeneratedModel.h; Phase 11 fracture chunks): the materials'
    // texture indices refer to the textures of this other model, which the renderer shares
    // instead of uploading copies (`textures` is then empty). Invalid for glTF files.
    // AssetManager::add_generated_model fills the path and version (the renderer's identity of
    // that model's upload).
    ModelHandle texture_model;
    std::filesystem::path texture_model_path;
    std::uint64_t texture_model_version = 0;
};

struct GltfLoadOptions {
    TranscodeTarget transcode_target = TranscodeTarget::RGBA8;  // for KTX2 / Basis textures
    bool force_generate_tangents = false;  // ignore file tangents (tests compare both paths)
    bool load_textures = true;
    bool load_animations = true;  // skins and clips (false: skinned meshes load in bind pose, without skin data)
    // Simplified levels of detail and vertex cache/fetch order (assets/MeshLod.h), on
    // `parallel_for` like the textures.
    bool generate_lods = true;
    // Lightmap UVs from a bake (assets/LightmapUv.h): applied when the file exists and was made
    // for this geometry (else logged and skipped). Empty = none.
    std::filesystem::path uv2_file;
    // Runs body(i) for i in [0, count), possibly in parallel, and returns when all are
    // done (the asset pipeline passes JobSystem::parallel_for). Null = serial.
    std::function<void(std::uint32_t count, const std::function<void(std::uint32_t)>& body)> parallel_for;
    // Progress for loading screens: `steps_total` is set once the file is parsed
    // (1 + textures to decode), `steps_done` counts finished steps. Optional.
    std::atomic<std::uint32_t>* steps_total = nullptr;
    std::atomic<std::uint32_t>* steps_done = nullptr;
    // Set to stop early (the remaining textures are skipped and load_gltf_model fails
    // with "cancelled"). Optional.
    const std::atomic<bool>* cancel = nullptr;
};

// Loads a .gltf or .glb file. Returns false and sets `error` on failure. Unsupported
// features are skipped or filled in with a warning in the log.
bool load_gltf_model(const std::filesystem::path& path, const GltfLoadOptions& options, ModelData& out,
                     std::string& error);

// MikkTSpace tangents for an indexed triangle list, in place (vertices may be added:
// the mesh is unwelded, processed and welded again). `indices` index `vertices`
// starting at `first_vertex`. `skin` (optional): the parallel skinning attributes, kept in
// step with `vertices`. Exposed for tests.
bool generate_tangents(std::vector<MeshVertex>& vertices, std::vector<std::uint32_t>& indices,
                       std::uint32_t first_vertex, std::vector<SkinVertex>* skin = nullptr,
                       std::vector<glm::vec2>* uv2 = nullptr);

}  // namespace engine
