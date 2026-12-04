#include "assets/GeneratedModel.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>

#include "assets/LightmapUv.h"
#include "assets/MeshLod.h"

namespace engine {
namespace {

float srgb_to_linear(float c) { return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f); }

// Average linear colour of a decoded RGBA8 texture (its smallest mip), or false.
bool average_color(const TextureData& t, glm::vec3& out) {
    const bool srgb = t.format == rhi::Format::RGBA8Srgb;
    if ((t.format != rhi::Format::RGBA8Unorm && !srgb) || t.mips.empty()) return false;
    // The last mip with data; every level's texels average to (about) the same colour.
    const std::vector<std::uint8_t>& mip = t.mips.back();
    if (mip.size() < 4) return false;
    glm::dvec3 sum(0.0);
    const std::size_t texels = mip.size() / 4;
    for (std::size_t i = 0; i < texels; ++i) {
        for (int c = 0; c < 3; ++c) {
            const float v = static_cast<float>(mip[i * 4 + static_cast<std::size_t>(c)]) / 255.0f;
            sum[c] += srgb ? srgb_to_linear(v) : v;
        }
    }
    out = glm::vec3(sum / static_cast<double>(texels));
    return true;
}

bool zero_tangent(const MeshVertex& v) { return v.tangent == glm::vec4(0.0f); }

}  // namespace

ModelMaterial fracture_interior_material(const ModelData& source, std::string_view name, bool* found) {
    if (found != nullptr) *found = false;
    if (!name.empty()) {
        for (const ModelMaterial& m : source.materials) {
            if (m.name != name) continue;
            if (found != nullptr) *found = true;
            ModelMaterial copy = m;
            copy.name = std::string(name);
            return copy;
        }
    }
    ModelMaterial interior;
    interior.name = "fracture interior";
    glm::vec3 color(0.45f);
    if (!source.materials.empty()) {
        const ModelMaterial& first = source.materials.front();
        glm::vec3 texture(1.0f);
        bool have_texture = false;
        if (first.base_color && *first.base_color < source.textures.size()) {
            have_texture = average_color(source.textures[*first.base_color], texture);
        }
        // A texture that is not decoded (released after its upload, or block-compressed) gives
        // no average: a mid grey stands in for it.
        color = glm::vec3(first.base_color_factor) * (have_texture || !first.base_color ? texture : glm::vec3(0.45f));
        interior.double_sided = first.double_sided;
    }
    // Fresh breaks are darker and rougher than the weathered outside; keep the hue.
    interior.base_color_factor = glm::vec4(glm::clamp(color * 0.8f, glm::vec3(0.02f), glm::vec3(0.9f)), 1.0f);
    interior.metallic_factor = 0.0f;
    interior.roughness_factor = 0.9f;
    interior.alpha_mode = AlphaMode::Opaque;
    return interior;
}

bool build_generated_model(std::vector<GeneratedMesh>&& meshes, std::vector<ModelMaterial> materials,
                           ModelHandle texture_model, ModelData& out, std::string& error) {
    out = ModelData{};
    if (meshes.empty()) {
        error = "a generated model needs at least one mesh";
        return false;
    }
    if (materials.empty()) materials.emplace_back();  // ModelData always has a material
    if (!texture_model.valid()) {
        for (const ModelMaterial& m : materials) {
            if (m.base_color || m.metallic_roughness || m.normal || m.occlusion || m.emissive) {
                error = std::format("material '{}' references a texture but the generated model has no texture model",
                                    m.name);
                return false;
            }
        }
    }
    out.materials = std::move(materials);
    out.texture_model = texture_model;
    out.meshes.reserve(meshes.size());
    std::size_t vertex_estimate = 0, index_estimate = 0;
    for (const GeneratedMesh& m : meshes) {
        vertex_estimate += m.vertices.size();
        for (const GeneratedMeshPart& p : m.parts) index_estimate += p.indices.size();
    }
    out.vertices.reserve(vertex_estimate + vertex_estimate / 4);
    out.indices.reserve(index_estimate);

    std::vector<std::uint32_t> remap;
    std::vector<std::uint32_t> part_indices;
    for (std::size_t k = 0; k < meshes.size(); ++k) {
        GeneratedMesh& mesh = meshes[k];
        ModelMesh& mm = out.meshes.emplace_back();
        mm.name = mesh.name.empty() ? std::format("chunk_{}", k) : std::move(mesh.name);
        mm.first_node = static_cast<std::uint32_t>(k);
        mm.node_world = glm::mat4(1.0f);
        mm.node_world[3] = glm::vec4(mesh.pivot, 1.0f);
        bool any = false;
        for (const GeneratedMeshPart& part : mesh.parts) {
            if (part.indices.empty()) continue;
            if (part.indices.size() % 3 != 0) {
                error = std::format("mesh '{}': a part's index count ({}) is not a multiple of 3", mm.name,
                                    part.indices.size());
                return false;
            }
            if (part.material >= out.materials.size()) {
                error = std::format("mesh '{}': material {} does not exist ({} materials)", mm.name, part.material,
                                    out.materials.size());
                return false;
            }
            // The part's own vertex range (assets/MeshLod.h needs disjoint ranges per primitive).
            remap.assign(mesh.vertices.size(), ~0u);
            const auto base = static_cast<std::uint32_t>(out.vertices.size());
            part_indices.clear();
            bool needs_tangents = false;
            for (std::uint32_t i : part.indices) {
                if (i >= mesh.vertices.size()) {
                    error = std::format("mesh '{}': index {} out of range ({} vertices)", mm.name, i,
                                        mesh.vertices.size());
                    return false;
                }
                if (remap[i] == ~0u) {
                    remap[i] = static_cast<std::uint32_t>(out.vertices.size());
                    out.vertices.push_back(mesh.vertices[i]);
                    needs_tangents = needs_tangents || zero_tangent(mesh.vertices[i]);
                }
                part_indices.push_back(remap[i]);
            }
            const ModelMaterial& material = out.materials[part.material];
            if (needs_tangents && material.normal) {
                if (!generate_tangents(out.vertices, part_indices, base)) {
                    error = std::format("mesh '{}': tangent generation failed", mm.name);
                    return false;
                }
                ++out.generated_tangent_primitives;
            }
            for (std::uint32_t v = base; v < out.vertices.size(); ++v) {
                // No normal map: the tangent is unused, but keep it a valid frame.
                if (zero_tangent(out.vertices[v])) out.vertices[v].tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
            }
            ModelPrimitive p;
            p.first_index = static_cast<std::uint32_t>(out.indices.size());
            p.index_count = static_cast<std::uint32_t>(part_indices.size());
            p.material = part.material;
            p.mesh = static_cast<std::uint32_t>(k);
            p.node = static_cast<std::uint32_t>(k);
            p.lods[0] = ModelLod{p.first_index, p.index_count, 0.0f};
            p.lod_count = 1;
            out.indices.insert(out.indices.end(), part_indices.begin(), part_indices.end());
            out.primitives.push_back(p);
            any = true;
        }
        if (!any) mm.first_node = ~0u;  // nothing to draw
        mesh.vertices = {};
        mesh.parts = {};
    }
    if (out.primitives.empty()) {
        error = "the generated model has no triangles";
        return false;
    }
    return true;
}

bool build_fracture_model(const ModelData& source, ModelHandle source_handle, std::string_view interior_material,
                          std::vector<GeneratedMesh>&& chunks, ModelData& out, std::string& error,
                          std::string* warning) {
    std::vector<ModelMaterial> materials = source.materials;
    if (materials.empty()) materials.emplace_back();
    bool found = false;
    const ModelMaterial interior = fracture_interior_material(source, interior_material, &found);
    const auto interior_index = static_cast<std::uint32_t>(materials.size());
    materials.push_back(interior);
    for (GeneratedMesh& c : chunks) {
        for (GeneratedMeshPart& p : c.parts) {
            if (p.material == kInteriorMaterial) p.material = interior_index;
            if (p.material > interior_index) {
                error = std::format("chunk part material {} is not a material of the source model ({} materials)",
                                    p.material, source.materials.size());
                return false;
            }
        }
    }
    // Source textures are shared on the GPU: without a valid source handle, materials that
    // reference textures could not resolve them.
    const bool textured = std::any_of(materials.begin(), materials.end(), [](const ModelMaterial& m) {
        return m.base_color || m.metallic_roughness || m.normal || m.occlusion || m.emissive;
    });
    if (textured && !source_handle.valid()) {
        error = "the source model has textures but no valid handle was given to share them";
        return false;
    }
    if (!build_generated_model(std::move(chunks), std::move(materials), textured ? source_handle : ModelHandle{}, out,
                               error)) {
        return false;
    }
    if (!interior_material.empty() && !found && warning != nullptr) {
        // Not an error: the plain interior is used. The caller logs it (it knows the entity).
        *warning = std::format("interior material '{}' is not a material of the source model; a plain colour is used",
                            interior_material);
    }
    return true;
}

bool finish_generated_model(
    ModelData& model, bool generate_lods,
    const std::function<void(std::uint32_t count, const std::function<void(std::uint32_t)>& body)>& parallel_for,
    std::string& error) {
    if (model.primitives.empty() || model.vertices.empty()) {
        error = "the generated model has no triangles";
        return false;
    }
    if (model.materials.empty()) model.materials.emplace_back();
    if (!model.skin_vertices.empty() || model.animation) {
        error = "generated models cannot be skinned";
        return false;
    }
    if (!model.uv2.empty() && model.uv2.size() != model.vertices.size()) model.uv2.clear();
    const auto vertex_count = static_cast<std::uint32_t>(model.vertices.size());
    for (const ModelMaterial& m : model.materials) {
        for (const std::optional<std::uint32_t>& t : {m.base_color, m.metallic_roughness, m.normal, m.occlusion, m.emissive}) {
            if (t && !model.texture_model.valid() && *t >= model.textures.size()) {
                error = std::format("material '{}' references texture {} ({} textures)", m.name, *t, model.textures.size());
                return false;
            }
        }
    }
    if (model.texture_model.valid() && !model.textures.empty()) {
        error = "a generated model that shares another model's textures cannot have textures of its own";
        return false;
    }
    glm::vec3 bmin(std::numeric_limits<float>::max()), bmax(std::numeric_limits<float>::lowest());
    for (ModelPrimitive& p : model.primitives) {
        if (p.index_count % 3 != 0 || std::size_t{p.first_index} + p.index_count > model.indices.size()) {
            error = std::format("primitive index range {}+{} is outside the {} indices", p.first_index, p.index_count,
                                model.indices.size());
            return false;
        }
        if (p.material >= model.materials.size()) {
            error = std::format("primitive material {} does not exist ({} materials)", p.material, model.materials.size());
            return false;
        }
        p.skin = -1;
        p.bounds_min = glm::vec3(std::numeric_limits<float>::max());
        p.bounds_max = glm::vec3(std::numeric_limits<float>::lowest());
        for (std::uint32_t i = p.first_index; i < p.first_index + p.index_count; ++i) {
            const std::uint32_t v = model.indices[i];
            if (v >= vertex_count) {
                error = std::format("index {} out of range ({} vertices)", v, vertex_count);
                return false;
            }
            p.bounds_min = glm::min(p.bounds_min, model.vertices[v].position);
            p.bounds_max = glm::max(p.bounds_max, model.vertices[v].position);
        }
        if (p.index_count == 0) p.bounds_min = p.bounds_max = glm::vec3(0.0f);
        bmin = glm::min(bmin, p.bounds_min);
        bmax = glm::max(bmax, p.bounds_max);
        p.lods = {};
        p.lods[0] = ModelLod{p.first_index, p.index_count, 0.0f};
        p.lod_count = 1;
    }
    for (std::size_t k = 0; k < model.meshes.size(); ++k) {
        const std::uint32_t node = model.meshes[k].first_node;
        if (node == ~0u) continue;
        const bool used = std::any_of(model.primitives.begin(), model.primitives.end(), [&](const ModelPrimitive& p) {
            return p.mesh == k && p.node == node;
        });
        if (!used) model.meshes[k].first_node = ~0u;
    }
    model.bounds_min = bmin;
    model.bounds_max = bmax;
    model.geometry_hash = lightmap::geometry_hash(model);
    if (generate_lods) generate_model_lods(model, LodOptions{}, parallel_for);
    return true;
}

}  // namespace engine
