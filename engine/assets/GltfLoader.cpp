#include "assets/GltfLoader.h"
#include "assets/LightmapUv.h"
#include "assets/MeshLod.h"
#include "animation/AnimationData.h"
#include "animation/Pose.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <format>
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
#include "core/Time.h"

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

// A vertex, its skinning attributes and its lightmap UV (zero when the mesh has none), compared
// bytewise.
struct VertexKey {
    MeshVertex v;
    SkinVertex s;
    glm::vec2 uv2{0.0f};
    MorphVertex m;
    bool operator==(const VertexKey& o) const { return std::memcmp(this, &o, sizeof(VertexKey)) == 0; }
};
static_assert(sizeof(VertexKey) == sizeof(MeshVertex) + sizeof(SkinVertex) + sizeof(glm::vec2) + sizeof(MorphVertex));
struct VertexKeyHash {
    std::size_t operator()(const VertexKey& k) const {
        const auto* p = reinterpret_cast<const std::uint32_t*>(&k);
        std::size_t h = 1469598103934665603ull;
        for (std::size_t i = 0; i < sizeof(VertexKey) / 4; ++i) h = (h ^ p[i]) * 1099511628211ull;
        return h;
    }
};

// ---- Skins and animations -----------------------------------------------------------------

anim::JointPose node_pose(const fastgltf::Node& node) {
    anim::JointPose p;
    if (const auto* trs = std::get_if<fastgltf::TRS>(&node.transform)) {
        p.translation = glm::vec3(trs->translation[0], trs->translation[1], trs->translation[2]);
        p.rotation = glm::quat(trs->rotation[3], trs->rotation[0], trs->rotation[1], trs->rotation[2]);
        p.scale = glm::vec3(trs->scale[0], trs->scale[1], trs->scale[2]);
    } else if (const auto* m = std::get_if<fastgltf::math::nmat4x4>(&node.transform)) {
        fastgltf::math::nvec3 scale, translation;
        fastgltf::math::nquat rotation;
        fastgltf::math::decomposeTransformMatrix(*m, scale, rotation, translation);
        p.translation = glm::vec3(translation[0], translation[1], translation[2]);
        p.rotation = glm::quat(rotation[3], rotation[0], rotation[1], rotation[2]);
        p.scale = glm::vec3(scale[0], scale[1], scale[2]);
    }
    const float len = glm::length(p.rotation);
    p.rotation = len > 0.0f ? p.rotation / len : glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
    return p;
}

// What the meshes and clips need to know about the animation set: the skeleton index of each
// glTF node (-1 if it is not in the skeleton), the palette entry of each rigid node (-1), the
// morph group of each node (-1).
struct AnimationBuild {
    std::vector<std::int32_t> joint_of_node;
    std::vector<std::int32_t> rigid_entry_of_node;
    std::vector<std::int32_t> group_of_node;
};

// Builds the skeleton (every skin's joints, every animated node, every rigid node, and their
// ancestors, parents first), the palette (all skins' joints, skin after skin, with the inverse
// bind matrices; then one entry per rigid node) and the morph groups. Returns false when the
// file needs no animation set (no skin, no node animation, no morph target).
bool build_animation_set(const fastgltf::Asset& asset, std::size_t scene, anim::AnimationSet& set, AnimationBuild& b) {
    const std::size_t n = asset.nodes.size();
    std::vector<std::int32_t> parent(n, -1);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t c : asset.nodes[i].children) {
            if (c < n) parent[c] = static_cast<std::int32_t>(i);
        }
    }
    // Nodes of the default scene (the meshes drawn).
    std::vector<char> in_scene(n, 0);
    std::vector<std::size_t> stack(asset.scenes[scene].nodeIndices.begin(), asset.scenes[scene].nodeIndices.end());
    while (!stack.empty()) {
        const std::size_t x = stack.back();
        stack.pop_back();
        if (x >= n || in_scene[x]) continue;
        in_scene[x] = 1;
        for (std::size_t c : asset.nodes[x].children) stack.push_back(c);
    }
    // Nodes moved by an animation (translation, rotation, scale channels).
    std::vector<char> animated(n, 0);
    for (const fastgltf::Animation& a : asset.animations) {
        for (const fastgltf::AnimationChannel& ch : a.channels) {
            if (ch.path != fastgltf::AnimationPath::Weights && ch.nodeIndex && *ch.nodeIndex < n) animated[*ch.nodeIndex] = 1;
        }
    }
    const auto moved = [&](std::size_t node) {  // the node or an ancestor is animated
        std::size_t guard = 0;
        for (auto x = static_cast<std::int32_t>(node); x >= 0 && guard++ <= n; x = parent[static_cast<std::size_t>(x)]) {
            if (animated[static_cast<std::size_t>(x)]) return true;
        }
        return false;
    };
    const auto mesh_targets = [&](std::size_t node) -> std::size_t {
        const fastgltf::Node& nd = asset.nodes[node];
        if (!nd.meshIndex || *nd.meshIndex >= asset.meshes.size()) return 0;
        std::size_t t = 0;
        for (const fastgltf::Primitive& p : asset.meshes[*nd.meshIndex].primitives) t = std::max(t, p.targets.size());
        return t;
    };

    std::vector<char> required(n, 0);
    const auto require = [&](std::size_t node) {
        // The node and its ancestors (a cycle cannot occur in valid files; the walk stops at a
        // node already marked).
        for (auto x = static_cast<std::int32_t>(node); x >= 0 && static_cast<std::size_t>(x) < n && !required[static_cast<std::size_t>(x)];
             x = parent[static_cast<std::size_t>(x)]) {
            required[static_cast<std::size_t>(x)] = 1;
        }
    };
    for (const fastgltf::Skin& skin : asset.skins) {
        for (std::size_t j : skin.joints) {
            if (j < n) require(j);
        }
    }
    std::vector<std::uint32_t> rigid_nodes;
    std::vector<std::uint32_t> morph_nodes;
    for (std::size_t i = 0; i < n; ++i) {
        if (animated[i]) require(i);
        if (!in_scene[i] || !asset.nodes[i].meshIndex) continue;
        const bool skinned = asset.nodes[i].skinIndex.has_value() && *asset.nodes[i].skinIndex < asset.skins.size();
        const std::size_t targets = mesh_targets(i);
        if (targets > 0) morph_nodes.push_back(static_cast<std::uint32_t>(i));
        if (!skinned && (moved(i) || targets > 0)) {
            rigid_nodes.push_back(static_cast<std::uint32_t>(i));
            require(i);
        }
    }
    if (asset.skins.empty() && rigid_nodes.empty() && morph_nodes.empty() &&
        std::none_of(animated.begin(), animated.end(), [](char c) { return c != 0; })) {
        return false;
    }

    std::vector<std::uint32_t> depth(n, 0);
    std::vector<std::uint32_t> order;
    for (std::size_t i = 0; i < n; ++i) {
        if (!required[i]) continue;
        std::uint32_t d = 0;
        for (std::int32_t x = parent[i]; x >= 0 && d < n; x = parent[static_cast<std::size_t>(x)]) ++d;
        depth[i] = d;
        order.push_back(static_cast<std::uint32_t>(i));
    }
    std::stable_sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t c) { return depth[a] < depth[c]; });

    b.joint_of_node.assign(n, -1);
    b.rigid_entry_of_node.assign(n, -1);
    b.group_of_node.assign(n, -1);
    anim::Skeleton& sk = set.skeleton;
    for (std::uint32_t node : order) {
        b.joint_of_node[node] = static_cast<std::int32_t>(sk.parents.size());
        const std::int32_t p = parent[node];
        sk.parents.push_back(p >= 0 ? b.joint_of_node[static_cast<std::size_t>(p)] : -1);
        sk.names.emplace_back(asset.nodes[node].name);
        sk.rest.push_back(node_pose(asset.nodes[node]));
        sk.gltf_nodes.push_back(node);
    }

    for (const fastgltf::Skin& skin : asset.skins) {
        set.skin_offsets.push_back(set.palette_size());
        const std::size_t first = set.inverse_bind.size();
        for (std::size_t j : skin.joints) {
            set.palette_joints.push_back(j < n ? static_cast<std::uint32_t>(std::max(b.joint_of_node[j], 0)) : 0u);
            set.inverse_bind.emplace_back(1.0f);
        }
        if (skin.inverseBindMatrices && *skin.inverseBindMatrices < asset.accessors.size()) {
            const fastgltf::Accessor& acc = asset.accessors[*skin.inverseBindMatrices];
            fastgltf::iterateAccessorWithIndex<glm::mat4>(asset, acc, [&](const glm::mat4& m, std::size_t i) {
                if (i < skin.joints.size()) set.inverse_bind[first + i] = m;
            });
        }
    }
    // Rigid parts: the node's own entry, from its rest transform (the vertices are baked there).
    set.rigid_offset = set.palette_size();
    if (!rigid_nodes.empty()) {
        std::vector<glm::mat4> rest_model(sk.size());
        anim::local_to_model(sk, sk.rest, rest_model);
        for (std::uint32_t node : rigid_nodes) {
            const auto j = static_cast<std::uint32_t>(b.joint_of_node[node]);
            if (set.palette_size() >= 0xFFFFu) break;  // joints are 16-bit
            b.rigid_entry_of_node[node] = static_cast<std::int32_t>(set.palette_size());
            set.palette_joints.push_back(j);
            set.inverse_bind.push_back(glm::inverse(rest_model[j]));
        }
    }
    set.palette_bounds_min.assign(set.palette_size(), glm::vec3(std::numeric_limits<float>::max()));
    set.palette_bounds_max.assign(set.palette_size(), glm::vec3(std::numeric_limits<float>::lowest()));

    // Morph groups: one per node whose mesh has targets.
    for (std::uint32_t node : morph_nodes) {
        const fastgltf::Node& nd = asset.nodes[node];
        const fastgltf::Mesh& mesh = asset.meshes[*nd.meshIndex];
        anim::MorphGroup g;
        g.name = !nd.name.empty() ? std::string(nd.name)
                 : !mesh.name.empty() ? std::string(mesh.name)
                                      : std::format("morph_{}", set.morph_groups.size());
        g.node = node;
        g.first_weight = set.morph_weight_count;
        g.target_count = static_cast<std::uint32_t>(std::min<std::size_t>(mesh_targets(node), 255));
        const auto& defaults = !nd.weights.empty() ? nd.weights : mesh.weights;
        g.default_weights.assign(g.target_count, 0.0f);
        for (std::size_t t = 0; t < g.target_count && t < defaults.size(); ++t) {
            g.default_weights[t] = static_cast<float>(defaults[t]);
        }
        b.group_of_node[node] = static_cast<std::int32_t>(set.morph_groups.size());
        set.morph_weight_count += g.target_count;
        set.morph_groups.push_back(std::move(g));
    }
    return true;
}

// Every animation's channels that target a skeleton joint (translation, rotation, scale) or a
// node with morph targets (weights) become a clip.
void load_clips(const fastgltf::Asset& asset, const std::filesystem::path& path, const AnimationBuild& b,
                anim::AnimationSet& set) {
    std::size_t skipped_nodes = 0, skipped_weights = 0;
    for (std::size_t ai = 0; ai < asset.animations.size(); ++ai) {
        const fastgltf::Animation& a = asset.animations[ai];
        anim::AnimationClip clip;
        clip.name = a.name.empty() ? std::format("animation_{}", ai) : std::string(a.name);
        for (const fastgltf::AnimationChannel& ch : a.channels) {
            const bool weights = ch.path == fastgltf::AnimationPath::Weights;
            if (!ch.nodeIndex || *ch.nodeIndex >= b.joint_of_node.size()) {
                ++skipped_nodes;
                continue;
            }
            const std::int32_t target = weights ? b.group_of_node[*ch.nodeIndex] : b.joint_of_node[*ch.nodeIndex];
            if (target < 0) {
                ++(weights ? skipped_weights : skipped_nodes);
                continue;
            }
            if (ch.samplerIndex >= a.samplers.size()) continue;
            const fastgltf::AnimationSampler& sampler = a.samplers[ch.samplerIndex];
            if (sampler.inputAccessor >= asset.accessors.size() || sampler.outputAccessor >= asset.accessors.size()) continue;
            const fastgltf::Accessor& input = asset.accessors[sampler.inputAccessor];
            const fastgltf::Accessor& output = asset.accessors[sampler.outputAccessor];
            anim::AnimationChannel c;
            c.joint = static_cast<std::uint32_t>(target);
            c.path = weights                                            ? anim::ChannelPath::Weights
                     : ch.path == fastgltf::AnimationPath::Rotation ? anim::ChannelPath::Rotation
                     : ch.path == fastgltf::AnimationPath::Scale    ? anim::ChannelPath::Scale
                                                                    : anim::ChannelPath::Translation;
            c.interpolation = sampler.interpolation == fastgltf::AnimationInterpolation::Step ? anim::Interpolation::Step
                              : sampler.interpolation == fastgltf::AnimationInterpolation::CubicSpline
                                  ? anim::Interpolation::CubicSpline
                                  : anim::Interpolation::Linear;
            const std::size_t cf = c.interpolation == anim::Interpolation::CubicSpline ? 3 : 1;
            // Weights: one float per morph target per key (times 3 for cubic splines).
            const std::size_t file_targets = weights && input.count > 0 ? output.count / (input.count * cf) : 1;
            if (input.count == 0 || file_targets == 0 || output.count != input.count * cf * file_targets ||
                (!weights && file_targets != 1)) {
                ENGINE_LOG_WARN("glTF {}: animation '{}': a channel has {} keys but {} values; channel ignored",
                                path.string(), clip.name, input.count, output.count);
                continue;
            }
            c.first_key = static_cast<std::uint32_t>(clip.times.size());
            c.key_count = static_cast<std::uint32_t>(input.count);
            fastgltf::iterateAccessor<float>(asset, input, [&](float t) { clip.times.push_back(t); });
            if (weights) {
                // Kept per value slot: the group's target count (extra file targets dropped, missing ones 0).
                const std::size_t kept = set.morph_groups[static_cast<std::size_t>(target)].target_count;
                c.first_value = static_cast<std::uint32_t>(clip.weight_values.size());
                std::vector<float> raw;
                raw.reserve(output.count);
                fastgltf::iterateAccessor<float>(asset, output, [&](float v) { raw.push_back(v); });
                for (std::size_t slot = 0; slot < input.count * cf; ++slot) {
                    for (std::size_t t = 0; t < kept; ++t) {
                        clip.weight_values.push_back(t < file_targets ? raw[slot * file_targets + t] : 0.0f);
                    }
                }
            } else {
                c.first_value = static_cast<std::uint32_t>(clip.values.size());
                if (c.path == anim::ChannelPath::Rotation) {
                    fastgltf::iterateAccessor<glm::vec4>(asset, output, [&](glm::vec4 q) { clip.values.push_back(q); });
                } else {
                    fastgltf::iterateAccessor<glm::vec3>(asset, output, [&](glm::vec3 v) { clip.values.emplace_back(v, 0.0f); });
                }
            }
            // Keys must ascend (glTF requires it); clamp stray ones so sampling stays valid.
            float* keys = clip.times.data() + c.first_key;
            for (std::uint32_t k = 1; k < c.key_count; ++k) keys[k] = std::max(keys[k], keys[k - 1]);
            clip.duration = std::max(clip.duration, keys[c.key_count - 1]);
            (weights ? clip.weight_channels : clip.channels).push_back(c);
        }
        if (clip.channels.empty() && clip.weight_channels.empty()) {
            ENGINE_LOG_WARN("glTF {}: animation '{}' animates nothing the engine draws; ignored", path.string(), clip.name);
            continue;
        }
        set.clips.push_back(std::move(clip));
    }
    if (skipped_nodes > 0) {
        ENGINE_LOG_WARN("glTF {}: {} animation channels target nodes that move nothing drawn; ignored", path.string(),
                        skipped_nodes);
    }
    if (skipped_weights > 0) {
        ENGINE_LOG_WARN("glTF {}: {} morph weight channels target nodes without morph targets; ignored", path.string(),
                        skipped_weights);
    }
}

// Virtual geometry (assets/ClusterLod.h): from the cache file when it was made for this geometry
// and these options, else built here and written back.
void load_virtual_geometry(const std::filesystem::path& path, const GltfLoadOptions& options, ModelData& out) {
    const std::uint64_t key = virtual_geometry_key(out, options.virtual_geometry);
    if (!options.virtual_geometry_cache.empty()) {
        auto cached = std::make_shared<VirtualGeometryData>();
        std::string why;
        if (read_virtual_geometry_file(options.virtual_geometry_cache, key, *cached, why)) {
            ENGINE_LOG_INFO("glTF {}: virtual geometry from {} ({} primitives, {} clusters, {:.1f} MB)",
                            path.filename().string(), options.virtual_geometry_cache.filename().string(),
                            cached->primitives.size(), cached->clusters.size(),
                            static_cast<double>(cached->byte_size()) / (1024.0 * 1024.0));
            out.virtual_geometry = std::move(cached);
            return;
        }
        std::error_code ec;
        if (std::filesystem::exists(options.virtual_geometry_cache, ec)) {
            ENGINE_LOG_INFO("glTF {}: virtual geometry cache not used ({}); building it again", path.filename().string(), why);
        }
    }
    const std::int64_t start = Clock::now_ns();
    std::shared_ptr<VirtualGeometryData> built = build_virtual_geometry(out, options.virtual_geometry, options.parallel_for);
    if (!built) return;
    std::uint64_t leaf = 0;
    for (const VirtualPrimitive& p : built->primitives) leaf += p.leaf_triangles;
    ENGINE_LOG_INFO("glTF {}: virtual geometry built in {:.0f} ms: {} primitives, {} full-detail triangles, {} clusters, "
                    "{} hierarchy nodes (depth {}), {:.1f} MB",
                    path.filename().string(), static_cast<double>(Clock::now_ns() - start) / 1e6,
                    built->primitives.size(), leaf, built->clusters.size(), built->nodes.size(), built->tree_depth,
                    static_cast<double>(built->byte_size()) / (1024.0 * 1024.0));
    if (!options.virtual_geometry_cache.empty()) {
        std::string error;
        if (!write_virtual_geometry_file(options.virtual_geometry_cache, *built, error)) {
            ENGINE_LOG_WARN("glTF {}: virtual geometry cache not written: {}", path.filename().string(), error);
        }
    }
    out.virtual_geometry = std::move(built);
}

}  // namespace

bool generate_tangents(std::vector<MeshVertex>& vertices, std::vector<std::uint32_t>& indices,
                       std::uint32_t first_vertex, std::vector<SkinVertex>* skin, std::vector<glm::vec2>* uv2,
                       std::vector<MorphVertex>* morph) {
    if (indices.size() % 3 != 0 || indices.empty()) return false;
    if (skin != nullptr && skin->size() != vertices.size()) return false;
    if (uv2 != nullptr && uv2->size() != vertices.size()) return false;
    if (morph != nullptr && morph->size() != vertices.size()) return false;
    std::vector<MeshVertex> unwelded;
    std::vector<SkinVertex> unwelded_skin;
    std::vector<glm::vec2> unwelded_uv2;
    std::vector<MorphVertex> unwelded_morph;
    unwelded.reserve(indices.size());
    if (skin != nullptr) unwelded_skin.reserve(indices.size());
    if (uv2 != nullptr) unwelded_uv2.reserve(indices.size());
    if (morph != nullptr) unwelded_morph.reserve(indices.size());
    for (std::uint32_t i : indices) {
        if (i < first_vertex || i >= vertices.size()) return false;
        unwelded.push_back(vertices[i]);
        if (skin != nullptr) unwelded_skin.push_back((*skin)[i]);
        if (uv2 != nullptr) unwelded_uv2.push_back((*uv2)[i]);
        if (morph != nullptr) unwelded_morph.push_back((*morph)[i]);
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
    if (skin != nullptr) skin->resize(first_vertex);
    if (uv2 != nullptr) uv2->resize(first_vertex);
    if (morph != nullptr) morph->resize(first_vertex);
    std::unordered_map<VertexKey, std::uint32_t, VertexKeyHash> welded;
    welded.reserve(unwelded.size());
    for (std::size_t i = 0; i < unwelded.size(); ++i) {
        VertexKey key{unwelded[i], skin != nullptr ? unwelded_skin[i] : SkinVertex{},
                      uv2 != nullptr ? unwelded_uv2[i] : glm::vec2(0.0f),
                      morph != nullptr ? unwelded_morph[i] : MorphVertex{}};
        const auto [it, inserted] = welded.try_emplace(key, static_cast<std::uint32_t>(vertices.size()));
        if (inserted) {
            vertices.push_back(unwelded[i]);
            if (skin != nullptr) skin->push_back(key.s);
            if (uv2 != nullptr) uv2->push_back(key.uv2);
            if (morph != nullptr) morph->push_back(key.m);
        }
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

    // ---- Skins, animated nodes and morph targets (before the meshes: their vertices need the
    // palette entries and morph groups) ----------------------------------------------------------
    const bool has_skins = options.load_animations && !asset.skins.empty();
    std::shared_ptr<anim::AnimationSet> animation;
    AnimationBuild build;
    if (options.load_animations) {
        animation = std::make_shared<anim::AnimationSet>();
        if (!build_animation_set(asset, scene, *animation, build)) animation.reset();
    }
    const bool has_morphs = animation && !animation->morph_groups.empty();
    std::uint32_t rigid_primitives = 0, morph_primitives = 0;
    bool warned_joints1 = false, warned_unskinned = false, warned_targets = false;

    std::uint32_t flat_normal_primitives = 0;
    std::vector<std::uint32_t> prim_indices;
    std::vector<MeshVertex> flat_vertices;
    std::vector<SkinVertex> flat_skin;
    std::vector<glm::vec2> flat_uv2;
    std::vector<MorphVertex> flat_morph;
    // TEXCOORD_1 (lightmap UVs): primitives that have it, unskinned primitives in all.
    std::uint32_t uv2_primitives = 0, static_primitives = 0;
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
        // glTF: the transform of a skinned mesh's node is ignored; its vertices are in bind
        // space and the joints place them.
        const bool node_skinned = node.skinIndex.has_value() && *node.skinIndex < asset.skins.size();
        const std::int32_t skin_index = node_skinned && has_skins ? static_cast<std::int32_t>(*node.skinIndex) : -1;
        const glm::mat4 xf = node_skinned ? glm::mat4(1.0f) : world;
        ModelMesh& mesh_info = out.meshes[*node.meshIndex];
        if (mesh_info.first_node == ~0u) {
            mesh_info.first_node = node_index;
            mesh_info.node_world = xf;
        }
        const glm::mat3 linear(xf);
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
            if (animation) out.skin_vertices.resize(out.vertices.size());
            if (has_morphs) out.morph_vertices.resize(out.vertices.size());
            if (!out.uv2.empty()) out.uv2.resize(out.vertices.size(), glm::vec2(0.0f));
            fastgltf::iterateAccessorWithIndex<glm::vec3>(asset, pos_acc, [&](glm::vec3 p, std::size_t i) {
                out.vertices[base + i].position = glm::vec3(xf * glm::vec4(p, 1.0f));
            });
            std::int32_t prim_skin = -1;
            if (skin_index >= 0) {
                const auto j = prim.findAttribute("JOINTS_0");
                const auto w = prim.findAttribute("WEIGHTS_0");
                if (j == prim.attributes.end() || w == prim.attributes.end()) {
                    if (!warned_unskinned) {
                        warned_unskinned = true;
                        ENGINE_LOG_WARN("glTF {}: mesh '{}' is skinned but a primitive has no JOINTS_0 / WEIGHTS_0; it "
                                        "stays in its bind pose",
                                        path.string(), mesh.name);
                    }
                } else {
                    prim_skin = skin_index;
                    if (!warned_joints1 && prim.findAttribute("JOINTS_1") != prim.attributes.end()) {
                        warned_joints1 = true;
                        ENGINE_LOG_WARN("glTF {}: JOINTS_1 / WEIGHTS_1 (more than 4 joints per vertex) are not "
                                        "supported; the 4 joints of JOINTS_0 are used",
                                        path.string());
                    }
                    const auto skin_joints = static_cast<std::uint32_t>(asset.skins[static_cast<std::size_t>(skin_index)].joints.size());
                    const std::uint32_t offset = animation->skin_offsets[static_cast<std::size_t>(skin_index)];
                    fastgltf::iterateAccessorWithIndex<glm::u16vec4>(
                        asset, asset.accessors[j->accessorIndex], [&](glm::u16vec4 v, std::size_t i) {
                            if (i >= pos_acc.count) return;
                            for (int k = 0; k < 4; ++k) out.skin_vertices[base + i].joints[static_cast<std::size_t>(k)] = v[k];
                        });
                    fastgltf::iterateAccessorWithIndex<glm::vec4>(
                        asset, asset.accessors[w->accessorIndex], [&](glm::vec4 v, std::size_t i) {
                            if (i < pos_acc.count) out.skin_vertices[base + i].weights = v;
                        });
                    // Rebase into the palette; drop out-of-range joints; weights sum to 1.
                    for (std::size_t i = 0; i < pos_acc.count; ++i) {
                        SkinVertex& sv = out.skin_vertices[base + i];
                        float sum = 0.0f;
                        for (std::size_t k = 0; k < 4; ++k) {
                            float& wk = sv.weights[static_cast<int>(k)];
                            if (!(wk > 0.0f) || sv.joints[k] >= skin_joints) {
                                wk = 0.0f;
                                sv.joints[k] = 0;
                            }
                            sv.joints[k] = static_cast<std::uint16_t>(sv.joints[k] + offset);
                            sum += wk;
                        }
                        if (sum > 0.0f) {
                            sv.weights /= sum;
                        } else {
                            sv.joints = {static_cast<std::uint16_t>(offset), static_cast<std::uint16_t>(offset),
                                         static_cast<std::uint16_t>(offset), static_cast<std::uint16_t>(offset)};
                            sv.weights = glm::vec4(1.0f, 0.0f, 0.0f, 0.0f);
                        }
                    }
                }
            } else if (animation && build.rigid_entry_of_node[node_index] >= 0) {
                // A rigid part of an animated node (or a morphed mesh): one joint, weight 1.
                prim_skin = static_cast<std::int32_t>(asset.skins.size());
                const auto entry = static_cast<std::uint16_t>(build.rigid_entry_of_node[node_index]);
                for (std::size_t i = 0; i < pos_acc.count; ++i) {
                    out.skin_vertices[base + i] = SkinVertex{{entry, entry, entry, entry}, glm::vec4(1.0f, 0.0f, 0.0f, 0.0f)};
                }
                ++rigid_primitives;
            }
            // Morph targets: the deltas of every target, per vertex (in the vertices' space).
            std::int32_t prim_morph = -1;
            if (has_morphs && build.group_of_node[node_index] >= 0 && !prim.targets.empty()) {
                const anim::MorphGroup& g = animation->morph_groups[static_cast<std::size_t>(build.group_of_node[node_index])];
                std::size_t targets = std::min<std::size_t>(prim.targets.size(), g.target_count);
                if (prim.targets.size() > g.target_count && !warned_targets) {
                    warned_targets = true;
                    ENGINE_LOG_WARN("glTF {}: mesh '{}' has more morph targets than the engine supports (255); the first "
                                    "{} are used",
                                    path.string(), mesh.name, g.target_count);
                }
                prim_morph = build.group_of_node[node_index];
                const auto first_delta = static_cast<std::uint32_t>(out.morph_deltas.size());
                out.morph_deltas.resize(out.morph_deltas.size() + pos_acc.count * targets);
                const auto read_target = [&](std::size_t t, const char* name, auto&& store) {
                    const auto a = prim.findTargetAttribute(t, name);
                    if (a == prim.targets[t].end() || a->accessorIndex >= asset.accessors.size()) return;
                    fastgltf::iterateAccessorWithIndex<glm::vec3>(asset, asset.accessors[a->accessorIndex],
                                                                  [&](glm::vec3 v, std::size_t i) {
                                                                      if (i < pos_acc.count) {
                                                                          store(out.morph_deltas[first_delta + i * targets + t], v);
                                                                      }
                                                                  });
                };
                for (std::size_t t = 0; t < targets; ++t) {
                    read_target(t, "POSITION", [&](MorphDelta& d, glm::vec3 v) { d.position = glm::mat3(xf) * v; });
                    read_target(t, "NORMAL", [&](MorphDelta& d, glm::vec3 v) { d.normal = normal_matrix * v; });
                    read_target(t, "TANGENT", [&](MorphDelta& d, glm::vec3 v) { d.tangent = linear * v; });
                }
                for (std::size_t i = 0; i < pos_acc.count; ++i) {
                    out.morph_vertices[base + i] = MorphVertex{first_delta + static_cast<std::uint32_t>(i * targets),
                                                               static_cast<std::uint32_t>(targets) | (g.first_weight << 8)};
                }
                ++morph_primitives;
            }
            bool has_normals = false;
            if (const auto n = prim.findAttribute("NORMAL"); n != prim.attributes.end()) {
                has_normals = true;
                fastgltf::iterateAccessorWithIndex<glm::vec3>(asset, asset.accessors[n->accessorIndex],
                                                              [&](glm::vec3 v, std::size_t i) {
                                                                  out.vertices[base + i].normal =
                                                                      glm::normalize(normal_matrix * v);
                                                              });
            }
            if (const auto t = prim.findAttribute("TEXCOORD_0"); t != prim.attributes.end()) {
                fastgltf::iterateAccessorWithIndex<glm::vec2>(asset, asset.accessors[t->accessorIndex],
                                                              [&](glm::vec2 uv, std::size_t i) {
                                                                  out.vertices[base + i].uv = uv;
                                                              });
            }
            if (const auto t = prim.findAttribute("TEXCOORD_1"); t != prim.attributes.end()) {
                if (out.uv2.empty()) out.uv2.assign(out.vertices.size(), glm::vec2(0.0f));
                fastgltf::iterateAccessorWithIndex<glm::vec2>(asset, asset.accessors[t->accessorIndex],
                                                              [&](glm::vec2 uv, std::size_t i) {
                                                                  out.uv2[base + i] = uv;
                                                              });
                if (prim_skin < 0) ++uv2_primitives;
            }
            if (prim_skin < 0) ++static_primitives;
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
            // No normals: flat normals, as glTF specifies (every triangle gets its own vertices).
            if (!has_normals && prim_indices.size() >= 3 && prim_indices.size() % 3 == 0) {
                flat_vertices.clear();
                flat_skin.clear();
                flat_uv2.clear();
                flat_morph.clear();
                for (std::uint32_t i : prim_indices) {
                    flat_vertices.push_back(out.vertices[i]);
                    if (animation) flat_skin.push_back(out.skin_vertices[i]);
                    if (!out.uv2.empty()) flat_uv2.push_back(out.uv2[i]);
                    if (has_morphs) flat_morph.push_back(out.morph_vertices[i]);
                }
                for (std::size_t t = 0; t + 2 < flat_vertices.size(); t += 3) {
                    const glm::vec3 e1 = flat_vertices[t + 1].position - flat_vertices[t].position;
                    const glm::vec3 e2 = flat_vertices[t + 2].position - flat_vertices[t].position;
                    const glm::vec3 c = glm::cross(e1, e2);
                    const float len = glm::length(c);
                    const glm::vec3 n = len > 0.0f ? c / len : glm::vec3(0.0f, 1.0f, 0.0f);
                    for (std::size_t k = 0; k < 3; ++k) flat_vertices[t + k].normal = n;
                }
                out.vertices.resize(base);
                out.vertices.insert(out.vertices.end(), flat_vertices.begin(), flat_vertices.end());
                if (animation) {
                    out.skin_vertices.resize(base);
                    out.skin_vertices.insert(out.skin_vertices.end(), flat_skin.begin(), flat_skin.end());
                }
                if (has_morphs) {
                    out.morph_vertices.resize(base);
                    out.morph_vertices.insert(out.morph_vertices.end(), flat_morph.begin(), flat_morph.end());
                }
                if (!out.uv2.empty()) {
                    out.uv2.resize(base);
                    out.uv2.insert(out.uv2.end(), flat_uv2.begin(), flat_uv2.end());
                }
                for (std::size_t i = 0; i < prim_indices.size(); ++i) prim_indices[i] = base + static_cast<std::uint32_t>(i);
                ++flat_normal_primitives;
            }
            const auto material = prim.materialIndex && *prim.materialIndex < asset.materials.size()
                                      ? static_cast<std::uint32_t>(*prim.materialIndex)
                                      : default_material;
            // Tangents only matter with a normal map; generate them where they are missing.
            if (!has_tangents && out.materials[material].normal) {
                if (generate_tangents(out.vertices, prim_indices, base, animation ? &out.skin_vertices : nullptr,
                                      out.uv2.empty() ? nullptr : &out.uv2, has_morphs ? &out.morph_vertices : nullptr)) {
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
            p.skin = prim_skin;
            p.morph = prim_morph;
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
    if (flat_normal_primitives > 0) {
        ENGINE_LOG_INFO("glTF {}: {} primitives have no normals; flat normals generated", path.filename().string(),
                        flat_normal_primitives);
    }

    // ---- Animation: palette bounds and clips ----------------------------------------------
    if (animation) {
        for (const ModelPrimitive& p : out.primitives) {
            if (!p.skinned()) continue;
            for (std::uint32_t i = p.first_index; i < p.first_index + p.index_count; ++i) {
                const std::uint32_t v = out.indices[i];
                const SkinVertex& sv = out.skin_vertices[v];
                // Morph targets can move the vertex by up to the sum of its deltas (weights in [-1, 1]).
                glm::vec3 reach(0.0f);
                if (!out.morph_vertices.empty()) {
                    const MorphVertex& mv = out.morph_vertices[v];
                    for (std::uint32_t t = 0; t < mv.count(); ++t) reach += glm::abs(out.morph_deltas[mv.first + t].position);
                }
                for (std::size_t k = 0; k < 4; ++k) {
                    if (!(sv.weights[static_cast<int>(k)] > 0.0f) || sv.joints[k] >= animation->palette_size()) continue;
                    glm::vec3& lo = animation->palette_bounds_min[sv.joints[k]];
                    glm::vec3& hi = animation->palette_bounds_max[sv.joints[k]];
                    lo = glm::min(lo, out.vertices[v].position - reach);
                    hi = glm::max(hi, out.vertices[v].position + reach);
                }
            }
        }
        load_clips(asset, path, build, *animation);
        out.animation = animation;
    }
    // Lightmap UVs (Phase 10b): the file's TEXCOORD_1 when every unskinned primitive has it; a
    // bake's UV file (made for this geometry) replaces it and re-indexes the full-detail mesh.
    if (!out.uv2.empty()) out.uv2.resize(out.vertices.size(), glm::vec2(0.0f));
    if (!out.uv2.empty() && (uv2_primitives < static_primitives || static_primitives == 0)) {
        ENGINE_LOG_INFO("glTF {}: TEXCOORD_1 on {} of {} unskinned primitives; not used as lightmap UVs",
                        path.filename().string(), uv2_primitives, static_primitives);
        out.uv2.clear();
    }
    out.uv2_source = out.uv2.empty() ? ModelData::Uv2Source::None : ModelData::Uv2Source::FileTexcoord1;
    out.geometry_hash = lightmap::geometry_hash(out);
    if (!options.uv2_file.empty()) {
        std::error_code ec;
        if (std::filesystem::is_regular_file(options.uv2_file, ec)) {
            lightmap::Uv2Remap remap;
            std::string uv_error;
            if (!lightmap::read_uv2_file(options.uv2_file, remap, uv_error)) {
                ENGINE_LOG_WARN("glTF {}: lightmap UVs {} not used: {}", path.filename().string(),
                                options.uv2_file.filename().string(), uv_error);
            } else if (remap.geometry_hash != out.geometry_hash) {
                ENGINE_LOG_WARN("glTF {}: lightmap UVs {} were made for other geometry (the model changed since the "
                                "bake); not used: bake the lighting again",
                                path.filename().string(), options.uv2_file.filename().string());
            } else if (!lightmap::apply_uv2(out, remap, uv_error)) {
                ENGINE_LOG_WARN("glTF {}: lightmap UVs {} not used: {}", path.filename().string(),
                                options.uv2_file.filename().string(), uv_error);
            } else {
                ENGINE_LOG_INFO("glTF {}: lightmap UVs from {} ({} vertices after the UV seams)",
                                path.filename().string(), options.uv2_file.filename().string(), out.vertices.size());
            }
        }
    }
    LodStats lod_stats;
    if (options.generate_lods) {
        ENGINE_PROFILE_SCOPE("Generate LODs");
        lod_stats = generate_model_lods(out, LodOptions{}, options.parallel_for);
    }
    if (options.virtual_geometry.mode != VirtualGeometryMode::Off) {
        ENGINE_PROFILE_SCOPE("Virtual geometry");
        load_virtual_geometry(path, options, out);
    }
    std::size_t texture_bytes = 0;
    for (const TextureData& t : out.textures) texture_bytes += t.byte_size();
    if (out.animation) {
        std::string clips;
        for (const anim::AnimationClip& c : out.animation->clips) {
            clips += std::format("{}{} ({:.2f} s)", clips.empty() ? "" : ", ", c.name, c.duration);
        }
        ENGINE_LOG_INFO("glTF {}: {} skins, {} joints in the skeleton, palette of {} ({} rigid parts in {} primitives), "
                        "{} morph weights in {} primitives, clips: {}",
                        path.filename().string(), asset.skins.size(), out.animation->skeleton.size(),
                        out.animation->palette_size(), out.animation->palette_size() - out.animation->rigid_offset,
                        rigid_primitives, out.animation->morph_weight_count, morph_primitives,
                        clips.empty() ? "none" : clips);
    }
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
