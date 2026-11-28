#include "rendering/GltfLoader.h"

#include <algorithm>
#include <limits>
#include <span>
#include <variant>

#include <fastgltf/core.hpp>
#include <fastgltf/glm_element_traits.hpp>
#include <fastgltf/tools.hpp>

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

}  // namespace

bool load_gltf_model(const std::filesystem::path& path, ModelData& out, std::string& error) {
    ENGINE_PROFILE_FUNCTION();
    out = ModelData{};

    auto data = fastgltf::GltfDataBuffer::FromPath(path);
    if (data.error() != fastgltf::Error::None) {
        error = std::string(fastgltf::getErrorMessage(data.error()));
        return false;
    }
    fastgltf::Parser parser;
    const auto options = fastgltf::Options::LoadExternalBuffers | fastgltf::Options::LoadExternalImages |
                         fastgltf::Options::GenerateMeshIndices;
    auto loaded = parser.loadGltf(data.get(), path.parent_path(), options);
    if (loaded.error() != fastgltf::Error::None) {
        error = std::string(fastgltf::getErrorMessage(loaded.error()));
        return false;
    }
    fastgltf::Asset& asset = loaded.get();

    // Images used as base color, decoded once each.
    std::vector<std::optional<std::uint32_t>> image_slot(asset.images.size());
    auto base_color_image = [&](std::size_t texture_index) -> std::optional<std::uint32_t> {
        if (texture_index >= asset.textures.size() || !asset.textures[texture_index].imageIndex) return std::nullopt;
        const std::size_t img = *asset.textures[texture_index].imageIndex;
        if (img >= asset.images.size()) return std::nullopt;
        if (image_slot[img]) return image_slot[img];
        const auto bytes = image_bytes(asset, asset.images[img]);
        if (bytes.empty()) {
            ENGINE_LOG_WARN("glTF {}: image {} has no data that can be decoded", path.string(), img);
            return std::nullopt;
        }
        ImageRgba8 image;
        std::string decode_error;
        if (!decode_image_rgba8(bytes, image, decode_error)) {
            ENGINE_LOG_WARN("glTF {}: image {} could not be decoded: {}", path.string(), img, decode_error);
            return std::nullopt;
        }
        generate_mips(image, /*srgb=*/true);
        image_slot[img] = static_cast<std::uint32_t>(out.images.size());
        out.images.push_back(std::move(image));
        return image_slot[img];
    };

    for (const fastgltf::Material& m : asset.materials) {
        ModelMaterial mat;
        const auto& f = m.pbrData.baseColorFactor;
        mat.base_color_factor = glm::vec4(f[0], f[1], f[2], f[3]);
        if (m.pbrData.baseColorTexture) {
            if (m.pbrData.baseColorTexture->texCoordIndex != 0) {
                ENGINE_LOG_WARN("glTF {}: material '{}' uses TEXCOORD_{} for base color; only TEXCOORD_0 is "
                                "supported",
                                path.string(), m.name, m.pbrData.baseColorTexture->texCoordIndex);
            }
            mat.base_color_image = base_color_image(m.pbrData.baseColorTexture->textureIndex);
        }
        out.materials.push_back(mat);
    }
    const auto default_material = static_cast<std::uint32_t>(out.materials.size());
    out.materials.push_back(ModelMaterial{});

    glm::vec3 bmin(std::numeric_limits<float>::max()), bmax(std::numeric_limits<float>::lowest());
    const std::size_t scene = asset.defaultScene.value_or(0);
    if (scene >= asset.scenes.size()) {
        error = "the file has no scene";
        return false;
    }

    bool warned_missing_normals = false;
    fastgltf::iterateSceneNodes(asset, scene, fastgltf::math::fmat4x4(), [&](fastgltf::Node& node,
                                                                              const fastgltf::math::fmat4x4& m) {
        if (!node.meshIndex) return;
        const glm::mat4 world = to_glm(m);
        const glm::mat3 normal_matrix = glm::transpose(glm::inverse(glm::mat3(world)));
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
            out.vertices.resize(base + pos_acc.count, MeshVertex{glm::vec3(0.0f), glm::vec3(0.0f, 1.0f, 0.0f),
                                                                  glm::vec2(0.0f)});
            fastgltf::iterateAccessorWithIndex<glm::vec3>(asset, pos_acc, [&](glm::vec3 p, std::size_t i) {
                const glm::vec3 wp = glm::vec3(world * glm::vec4(p, 1.0f));
                out.vertices[base + i].position = wp;
                bmin = glm::min(bmin, wp);
                bmax = glm::max(bmax, wp);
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

            ModelPrimitive p;
            p.first_index = static_cast<std::uint32_t>(out.indices.size());
            const fastgltf::Accessor& idx_acc = asset.accessors[*prim.indicesAccessor];
            out.indices.reserve(out.indices.size() + idx_acc.count);
            fastgltf::iterateAccessor<std::uint32_t>(asset, idx_acc,
                                                     [&](std::uint32_t index) { out.indices.push_back(base + index); });
            p.index_count = static_cast<std::uint32_t>(idx_acc.count);
            p.material = prim.materialIndex && *prim.materialIndex < asset.materials.size()
                             ? static_cast<std::uint32_t>(*prim.materialIndex)
                             : default_material;
            // A negative-determinant transform mirrors the mesh and flips its winding.
            if (glm::determinant(glm::mat3(world)) < 0.0f) {
                for (std::uint32_t i = p.first_index; i + 2 < p.first_index + p.index_count; i += 3) {
                    std::swap(out.indices[i + 1], out.indices[i + 2]);
                }
            }
            out.primitives.push_back(p);
        }
    });

    if (out.primitives.empty()) {
        error = "the file has no triangle meshes";
        return false;
    }
    out.bounds_min = bmin;
    out.bounds_max = bmax;
    ENGINE_LOG_INFO("glTF {}: {} vertices, {} triangles, {} primitives, {} materials, {} base color textures",
                    path.filename().string(), out.vertices.size(), out.indices.size() / 3, out.primitives.size(),
                    out.materials.size() - 1, out.images.size());
    return true;
}

}  // namespace engine
