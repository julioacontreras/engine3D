#include "assets/GltfLoader.h"
#include "assets/MeshLod.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <limits>
#include <map>
#include <span>
#include <unordered_map>
#include <variant>

#include <fastgltf/core.hpp>
#include <fastgltf/glm_element_traits.hpp>
#include <fastgltf/tools.hpp>
#include <mikktspace.h>

#include "core/Log.h"
#include "core/Profiler.h"

namespace engine {
namespace {

glm::mat4 to_glm(const fastgltf::math::fmat4x4& m) {
    glm::mat4 r;
    for (int c = 0; c < 4; ++c) {
        for (int row = 0; row < 4; ++row) r[c][row] = m[static_cast<std::size_t>(c)][static_cast<std::size_t>(row)];
    }
    return r;
}

// Returns the encoded bytes of an image (embedded buffer view, data URI or loaded file).
std::span<const std::byte> image_bytes(const fastgltf::Asset& asset, const fastgltf::Image& image) {
    std::span<const std::byte> result;
    std::visit(fastgltf::visitor{
                   [&](const fastgltf::sources::BufferView& view) {
                       const fastgltf::BufferView& bv = asset.bufferViews[view.bufferViewIndex];
                       const fastgltf::Buffer& buffer = asset.buffers[bv.bufferIndex];
                       std::visit(fastgltf::visitor{
                                      [&](const fastgltf::sources::Array& a) {
                                          result = std::span<const std::byte>(a.bytes.data() + bv.byteOffset,
                                                                              bv.byteLength);
                                      },
                                      [&](const fastgltf::sources::ByteView& b) {
                                          result = b.bytes.subspan(bv.byteOffset, bv.byteLength);
                                      },
                                      [](const auto&) {},
                                  },
                                  buffer.data);
                   },
                   [&](const fastgltf::sources::Array& a) {
                       result = std::span<const std::byte>(a.bytes.data(), a.bytes.size());
                   },
                   [&](const fastgltf::sources::ByteView& b) { result = b.bytes; },
                   [](const auto&) {},
               },
               image.data);
    return result;
}

// ---- MikkTSpace -------------------------------------------------------------------------

struct MikkMesh {
    std::vector<MeshVertex>* vertices;  // unwelded: 3 per face
};

MeshVertex& mikk_vertex(const SMikkTSpaceContext* ctx, int face, int vert) {
    auto* mesh = static_cast<MikkMesh*>(ctx->m_pUserData);
    return (*mesh->vertices)[static_cast<std::size_t>(face) * 3 + static_cast<std::size_t>(vert)];
}

int mikk_num_faces(const SMikkTSpaceContext* ctx) {
    return static_cast<int>(static_cast<MikkMesh*>(ctx->m_pUserData)->vertices->size() / 3);
}
int mikk_face_vertices(const SMikkTSpaceContext*, int) { return 3; }
void mikk_position(const SMikkTSpaceContext* ctx, float out[], int face, int vert) {
    std::memcpy(out, &mikk_vertex(ctx, face, vert).position, sizeof(float) * 3);
}
void mikk_normal(const SMikkTSpaceContext* ctx, float out[], int face, int vert) {
    std::memcpy(out, &mikk_vertex(ctx, face, vert).normal, sizeof(float) * 3);
}
void mikk_uv(const SMikkTSpaceContext* ctx, float out[], int face, int vert) {
    std::memcpy(out, &mikk_vertex(ctx, face, vert).uv, sizeof(float) * 2);
}
void mikk_set(const SMikkTSpaceContext* ctx, const float tangent[], float sign, int face, int vert) {
    // glTF UVs have v pointing down the image while MikkTSpace assumes v up: negate the
    // sign so that cross(N, T) * w points along the normal map's green (+Y) axis.
    mikk_vertex(ctx, face, vert).tangent = glm::vec4(tangent[0], tangent[1], tangent[2], -sign);
}

struct VertexKey {
    MeshVertex v;
    bool operator==(const VertexKey& o) const { return std::memcmp(&v, &o.v, sizeof(MeshVertex)) == 0; }
};
struct VertexKeyHash {
    std::size_t operator()(const VertexKey& k) const {
        const auto* p = reinterpret_cast<const std::uint32_t*>(&k.v);
        std::size_t h = 1469598103934665603ull;
        for (std::size_t i = 0; i < sizeof(MeshVertex) / 4; ++i) h = (h ^ p[i]) * 1099511628211ull;
        return h;
    }
};

}  // namespace

bool generate_tangents(std::vector<MeshVertex>& vertices, std::vector<std::uint32_t>& indices,
                       std::uint32_t first_vertex) {
    if (indices.size() % 3 != 0 || indices.empty()) return false;
    std::vector<MeshVertex> unwelded;
    unwelded.reserve(indices.size());
    for (std::uint32_t i : indices) {
        if (i < first_vertex || i >= vertices.size()) return false;
        unwelded.push_back(vertices[i]);
    }
    MikkMesh mesh{&unwelded};
    SMikkTSpaceInterface iface{};
    iface.m_getNumFaces = mikk_num_faces;
    iface.m_getNumVerticesOfFace = mikk_face_vertices;
    iface.m_getPosition = mikk_position;
    iface.m_getNormal = mikk_normal;
    iface.m_getTexCoord = mikk_uv;
    iface.m_setTSpaceBasic = mikk_set;
    SMikkTSpaceContext ctx{};
    ctx.m_pInterface = &iface;
    ctx.m_pUserData = &mesh;
    if (!genTangSpaceDefault(&ctx)) return false;

    // Weld identical vertices again.
    vertices.resize(first_vertex);
    std::unordered_map<VertexKey, std::uint32_t, VertexKeyHash> welded;
    welded.reserve(unwelded.size());
    for (std::size_t i = 0; i < unwelded.size(); ++i) {
        const auto [it, inserted] = welded.try_emplace(VertexKey{unwelded[i]}, static_cast<std::uint32_t>(vertices.size()));
        if (inserted) vertices.push_back(unwelded[i]);
        indices[i] = it->second;
    }
    return true;
}

bool load_gltf_model(const std::filesystem::path& path, const GltfLoadOptions& options, ModelData& out,
                     std::string& error) {
    ENGINE_PROFILE_FUNCTION();
    out = ModelData{};

    auto data = fastgltf::GltfDataBuffer::FromPath(path);
    if (data.error() != fastgltf::Error::None) {
        error = std::string(fastgltf::getErrorMessage(data.error()));
        return false;
    }
    fastgltf::Parser parser(fastgltf::Extensions::KHR_texture_basisu | fastgltf::Extensions::KHR_lights_punctual |
                            fastgltf::Extensions::KHR_materials_emissive_strength |
                            fastgltf::Extensions::KHR_materials_transmission |
                            fastgltf::Extensions::KHR_materials_volume);
    const auto gltf_options = fastgltf::Options::LoadExternalBuffers | fastgltf::Options::LoadExternalImages |
                              fastgltf::Options::GenerateMeshIndices;
    auto loaded = parser.loadGltf(data.get(), path.parent_path(), gltf_options);
    if (loaded.error() != fastgltf::Error::None) {
        error = std::string(fastgltf::getErrorMessage(loaded.error()));
        return false;
    }
    fastgltf::Asset& asset = loaded.get();

    // ---- Textures: one decode per (image, color space) actually used by a material -------
    struct TextureJob {
        std::size_t image = 0;
        bool srgb = false;
    };
    std::vector<TextureJob> jobs;
    std::map<std::pair<std::size_t, bool>, std::uint32_t> job_index;
    bool warned_texcoord = false;
    auto texture_slot = [&](const fastgltf::TextureInfo& info, bool srgb,
                            const std::string& material) -> std::optional<std::uint32_t> {
        if (!options.load_textures) return std::nullopt;
        if (info.texCoordIndex != 0 && !warned_texcoord) {
            warned_texcoord = true;
            ENGINE_LOG_WARN("glTF {}: material '{}' uses TEXCOORD_{}; only TEXCOORD_0 is supported", path.string(),
                            material, info.texCoordIndex);
        }
        if (info.textureIndex >= asset.textures.size()) return std::nullopt;
        const fastgltf::Texture& tex = asset.textures[info.textureIndex];
        // Prefer the KTX2 / Basis source when both exist.
        const auto image = tex.basisuImageIndex ? tex.basisuImageIndex : tex.imageIndex;
        if (!image || *image >= asset.images.size()) return std::nullopt;
        const auto key = std::make_pair(*image, srgb);
        if (auto it = job_index.find(key); it != job_index.end()) return it->second;
        const auto slot = static_cast<std::uint32_t>(jobs.size());
        jobs.push_back({*image, srgb});
        job_index.emplace(key, slot);
        return slot;
    };

    bool warned_blend = false, warned_ext = false;
    for (const fastgltf::Material& m : asset.materials) {
        ModelMaterial mat;
        mat.name = std::string(m.name);
        const auto& f = m.pbrData.baseColorFactor;
        mat.base_color_factor = glm::vec4(f[0], f[1], f[2], f[3]);
        mat.metallic_factor = m.pbrData.metallicFactor;
        mat.roughness_factor = m.pbrData.roughnessFactor;
        mat.emissive_factor =
            glm::vec3(m.emissiveFactor[0], m.emissiveFactor[1], m.emissiveFactor[2]) * m.emissiveStrength;
        mat.alpha_cutoff = m.alphaCutoff;
        mat.double_sided = m.doubleSided;
        switch (m.alphaMode) {
            case fastgltf::AlphaMode::Opaque: mat.alpha_mode = AlphaMode::Opaque; break;
            case fastgltf::AlphaMode::Mask: mat.alpha_mode = AlphaMode::Mask; break;
            case fastgltf::AlphaMode::Blend:
                mat.alpha_mode = AlphaMode::Blend;
                if (!warned_blend) {
                    warned_blend = true;
                    ENGINE_LOG_WARN("glTF {}: alpha mode BLEND is not supported yet; such materials are alpha-tested "
                                    "at 0.5 (material '{}')",
                                    path.string(), mat.name);
                }
                break;
        }
        if ((m.transmission.has_value() || m.volume.has_value()) && !warned_ext) {
            warned_ext = true;
            ENGINE_LOG_WARN("glTF {}: KHR_materials_transmission/volume are not supported yet; rendering material "
                            "'{}' as opaque metallic-roughness",
                            path.string(), mat.name);
        }
        if (m.pbrData.baseColorTexture) mat.base_color = texture_slot(*m.pbrData.baseColorTexture, true, mat.name);
        if (m.pbrData.metallicRoughnessTexture) {
            mat.metallic_roughness = texture_slot(*m.pbrData.metallicRoughnessTexture, false, mat.name);
        }
        if (m.normalTexture) {
            mat.normal = texture_slot(*m.normalTexture, false, mat.name);
            mat.normal_scale = m.normalTexture->scale;
        }
        if (m.occlusionTexture) {
            mat.occlusion = texture_slot(*m.occlusionTexture, false, mat.name);
            mat.occlusion_strength = m.occlusionTexture->strength;
        }
        if (m.emissiveTexture) mat.emissive = texture_slot(*m.emissiveTexture, true, mat.name);
        out.materials.push_back(std::move(mat));
    }
    const auto default_material = static_cast<std::uint32_t>(out.materials.size());
    out.materials.push_back(ModelMaterial{});
    out.materials.back().name = "default";

    // Decode in parallel (on the job system when the caller provides parallel_for).
    if (options.steps_total != nullptr) options.steps_total->store(static_cast<std::uint32_t>(jobs.size()) + 1);
    auto cancelled = [&] { return options.cancel != nullptr && options.cancel->load(std::memory_order_relaxed); };
    {
        ENGINE_PROFILE_SCOPE("Decode textures");
        out.textures.resize(jobs.size());
        std::vector<std::string> errors(jobs.size());
        const std::function<void(std::uint32_t)> decode_one = [&](std::uint32_t i) {
            if (!cancelled()) {
                const auto bytes = image_bytes(asset, asset.images[jobs[i].image]);
                if (bytes.empty()) {
                    errors[i] = "no data that can be decoded";
                } else if (!decode_texture(bytes, jobs[i].srgb, options.transcode_target, out.textures[i], errors[i])) {
                    out.textures[i] = TextureData{};
                }
            }
            if (options.steps_done != nullptr) options.steps_done->fetch_add(1, std::memory_order_relaxed);
        };
        const auto count = static_cast<std::uint32_t>(jobs.size());
        if (options.parallel_for) {
            options.parallel_for(count, decode_one);
        } else {
            for (std::uint32_t i = 0; i < count; ++i) decode_one(i);
        }
        if (cancelled()) {
            error = "cancelled";
            out = ModelData{};
            return false;
        }
        for (std::size_t i = 0; i < jobs.size(); ++i) {
            if (!errors[i].empty()) {
                ENGINE_LOG_WARN("glTF {}: image {} could not be decoded: {}", path.string(), jobs[i].image, errors[i]);
            }
        }
    }

    // ---- Meshes and lights -------------------------------------------------------------------
    glm::vec3 bmin(std::numeric_limits<float>::max()), bmax(std::numeric_limits<float>::lowest());
    const std::size_t scene = asset.defaultScene.value_or(0);
    if (scene >= asset.scenes.size()) {
        error = "the file has no scene";
        return false;
    }

    bool warned_missing_normals = false;
    std::vector<std::uint32_t> prim_indices;
    out.meshes.resize(asset.meshes.size());
    for (std::size_t i = 0; i < asset.meshes.size(); ++i) out.meshes[i].name = std::string(asset.meshes[i].name);
    fastgltf::iterateSceneNodes(asset, scene, fastgltf::math::fmat4x4(), [&](fastgltf::Node& node,
                                                                              const fastgltf::math::fmat4x4& m) {
        const glm::mat4 world = to_glm(m);
        if (node.lightIndex && *node.lightIndex < asset.lights.size()) {
            const fastgltf::Light& l = asset.lights[*node.lightIndex];
            ModelLight light;
            light.type = l.type == fastgltf::LightType::Directional ? ModelLightType::Directional
                         : l.type == fastgltf::LightType::Spot      ? ModelLightType::Spot
                                                                    : ModelLightType::Point;
            light.position = glm::vec3(world[3]);
            light.direction = glm::normalize(glm::vec3(world * glm::vec4(0.0f, 0.0f, -1.0f, 0.0f)));
            light.color = glm::vec3(l.color[0], l.color[1], l.color[2]);
            light.intensity = l.intensity;
            light.range = l.range ? static_cast<float>(*l.range) : 0.0f;
            light.inner_cone = l.innerConeAngle ? static_cast<float>(*l.innerConeAngle) : 0.0f;
            light.outer_cone = l.outerConeAngle ? static_cast<float>(*l.outerConeAngle) : 0.7853982f;
            out.lights.push_back(light);
        }
        if (!node.meshIndex) return;
        const auto node_index = static_cast<std::uint32_t>(&node - asset.nodes.data());
        ModelMesh& mesh_info = out.meshes[*node.meshIndex];
        if (mesh_info.first_node == ~0u) {
            mesh_info.first_node = node_index;
            mesh_info.node_world = world;
        }
        const glm::mat3 linear(world);
        const glm::mat3 normal_matrix = glm::transpose(glm::inverse(linear));
        const bool mirrored = glm::determinant(linear) < 0.0f;
        const fastgltf::Mesh& mesh = asset.meshes[*node.meshIndex];
        for (const fastgltf::Primitive& prim : mesh.primitives) {
            if (prim.type != fastgltf::PrimitiveType::Triangles) {
                ENGINE_LOG_WARN("glTF {}: skipping a non-triangle primitive in mesh '{}'", path.string(), mesh.name);
                continue;
            }
            const auto pos_attr = prim.findAttribute("POSITION");
            if (pos_attr == prim.attributes.end() || !prim.indicesAccessor) continue;
            const fastgltf::Accessor& pos_acc = asset.accessors[pos_attr->accessorIndex];
            const auto base = static_cast<std::uint32_t>(out.vertices.size());
            out.vertices.resize(base + pos_acc.count,
                                MeshVertex{glm::vec3(0.0f), glm::vec3(0.0f, 1.0f, 0.0f),
                                           glm::vec4(1.0f, 0.0f, 0.0f, 1.0f), glm::vec2(0.0f)});
            fastgltf::iterateAccessorWithIndex<glm::vec3>(asset, pos_acc, [&](glm::vec3 p, std::size_t i) {
                out.vertices[base + i].position = glm::vec3(world * glm::vec4(p, 1.0f));
            });
            if (const auto n = prim.findAttribute("NORMAL"); n != prim.attributes.end()) {
                fastgltf::iterateAccessorWithIndex<glm::vec3>(asset, asset.accessors[n->accessorIndex],
                                                              [&](glm::vec3 v, std::size_t i) {
                                                                  out.vertices[base + i].normal =
                                                                      glm::normalize(normal_matrix * v);
                                                              });
            } else if (!warned_missing_normals) {
                warned_missing_normals = true;
                ENGINE_LOG_WARN("glTF {}: a primitive has no normals; shading will be flat-up", path.string());
            }
            if (const auto t = prim.findAttribute("TEXCOORD_0"); t != prim.attributes.end()) {
                fastgltf::iterateAccessorWithIndex<glm::vec2>(asset, asset.accessors[t->accessorIndex],
                                                              [&](glm::vec2 uv, std::size_t i) {
                                                                  out.vertices[base + i].uv = uv;
                                                              });
            }
            bool has_tangents = false;
            if (const auto t = prim.findAttribute("TANGENT");
                t != prim.attributes.end() && !options.force_generate_tangents) {
                has_tangents = true;
                fastgltf::iterateAccessorWithIndex<glm::vec4>(
                    asset, asset.accessors[t->accessorIndex], [&](glm::vec4 v, std::size_t i) {
                        const glm::vec3 tw = linear * glm::vec3(v);
                        const float len = glm::length(tw);
                        // A mirroring transform flips the bitangent relative to cross(N, T).
                        out.vertices[base + i].tangent = glm::vec4(len > 0.0f ? tw / len : glm::vec3(1, 0, 0),
                                                                   (v.w < 0.0f ? -1.0f : 1.0f) * (mirrored ? -1.0f : 1.0f));
                    });
            }

            const fastgltf::Accessor& idx_acc = asset.accessors[*prim.indicesAccessor];
            prim_indices.clear();
            prim_indices.reserve(idx_acc.count);
            fastgltf::iterateAccessor<std::uint32_t>(asset, idx_acc,
                                                     [&](std::uint32_t index) { prim_indices.push_back(base + index); });
            // A negative-determinant transform mirrors the mesh and flips its winding.
            if (mirrored) {
                for (std::size_t i = 0; i + 2 < prim_indices.size(); i += 3) std::swap(prim_indices[i + 1], prim_indices[i + 2]);
            }
            const auto material = prim.materialIndex && *prim.materialIndex < asset.materials.size()
                                      ? static_cast<std::uint32_t>(*prim.materialIndex)
                                      : default_material;
            // Tangents only matter with a normal map; generate them where they are missing.
            if (!has_tangents && out.materials[material].normal) {
                if (generate_tangents(out.vertices, prim_indices, base)) {
                    ++out.generated_tangent_primitives;
                } else {
                    ENGINE_LOG_WARN("glTF {}: tangent generation failed for mesh '{}'", path.string(), mesh.name);
                }
            }

            ModelPrimitive p;
            p.first_index = static_cast<std::uint32_t>(out.indices.size());
            p.index_count = static_cast<std::uint32_t>(prim_indices.size());
            p.material = material;
            p.mesh = static_cast<std::uint32_t>(*node.meshIndex);
            p.node = node_index;
            p.bounds_min = glm::vec3(std::numeric_limits<float>::max());
            p.bounds_max = glm::vec3(std::numeric_limits<float>::lowest());
            for (std::uint32_t i : prim_indices) {
                p.bounds_min = glm::min(p.bounds_min, out.vertices[i].position);
                p.bounds_max = glm::max(p.bounds_max, out.vertices[i].position);
            }
            bmin = glm::min(bmin, p.bounds_min);
            bmax = glm::max(bmax, p.bounds_max);
            out.indices.insert(out.indices.end(), prim_indices.begin(), prim_indices.end());
            p.lods[0] = ModelLod{p.first_index, p.index_count, 0.0f};
            out.primitives.push_back(p);
        }
    });

    if (out.primitives.empty()) {
        error = "the file has no triangle meshes";
        return false;
    }
    out.bounds_min = bmin;
    out.bounds_max = bmax;
    LodStats lod_stats;
    if (options.generate_lods) {
        ENGINE_PROFILE_SCOPE("Generate LODs");
        lod_stats = generate_model_lods(out, LodOptions{}, options.parallel_for);
    }
    std::size_t texture_bytes = 0;
    for (const TextureData& t : out.textures) texture_bytes += t.byte_size();
    ENGINE_LOG_INFO("glTF {}: {} vertices, {} triangles, {} primitives, {} materials, {} textures ({:.1f} MB), "
                    "{} lights, tangents generated for {} primitives, LODs for {} primitives (+{} triangles)",
                    path.filename().string(), out.vertices.size(), out.indices.size() / 3 - lod_stats.lod_triangles,
                    out.primitives.size(),
                    out.materials.size() - 1, out.textures.size(), static_cast<double>(texture_bytes) / (1024.0 * 1024.0),
                    out.lights.size(), out.generated_tangent_primitives, lod_stats.primitives_with_lods,
                    lod_stats.lod_triangles);
    if (options.steps_done != nullptr) options.steps_done->fetch_add(1, std::memory_order_relaxed);
    return true;
}

}  // namespace engine
