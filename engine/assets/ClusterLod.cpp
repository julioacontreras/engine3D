#include "assets/ClusterLod.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <system_error>

#include <meshoptimizer.h>

#define CLUSTERLOD_IMPLEMENTATION
#include <clusterlod.h>

#include "assets/GltfLoader.h"

namespace engine {
namespace {

// Bump when the build or the file layout changes: old cache files are then rebuilt.
constexpr std::uint32_t kBuilderVersion = 1;
constexpr std::uint32_t kFileMagic = 0x4F454756u;  // "VGEO"
constexpr std::uint32_t kNodeWidth = 8;

// Simplification attributes: normal (3), tangent (4, weight 0), uv (2), read in place from
// MeshVertex (stride 48, starting at the normal); the same weights as the LODs (MeshLod.cpp).
constexpr std::size_t kAttributeCount = 9;
constexpr float kAttributeWeights[kAttributeCount] = {0.5f, 0.5f, 0.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.5f, 0.5f};
// Seams the permissive simplifier must keep: normals (hard edges) and uv (texture seams).
constexpr unsigned kProtectMask = (1u << 0) | (1u << 1) | (1u << 2) | (1u << 7) | (1u << 8);

float clamp_error(float e) { return std::isfinite(e) && e < kClusterTerminalError ? e : kClusterTerminalError; }

glm::vec4 sphere(const clodBounds& b) { return glm::vec4(b.center[0], b.center[1], b.center[2], b.radius); }

struct Hash {
    std::uint64_t h = 0x9E3779B97F4A7C15ull;
    void word(std::uint64_t v) {
        h ^= v + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
        h *= 0xBF58476D1CE4E5B9ull;
        h ^= h >> 31;
    }
    void bytes(const void* data, std::size_t n) {
        const auto* p = static_cast<const std::uint8_t*>(data);
        std::size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            std::uint64_t v;
            std::memcpy(&v, p + i, 8);
            word(v);
        }
        std::uint64_t tail = 0;
        if (i < n) std::memcpy(&tail, p + i, n - i);
        word(tail ^ (static_cast<std::uint64_t>(n) << 56));
    }
};

// One primitive's build, done in parallel; offsets are made model-wide afterwards.
struct PrimitiveResult {
    bool built = false;
    VirtualPrimitive prim;
    std::vector<VirtualCluster> clusters;
    std::vector<VirtualNode> nodes;  // child/cluster offsets local to this primitive
    std::vector<std::uint32_t> indices;  // absolute vertex indices
};

void build_primitive(const ModelData& model, std::uint32_t pi, PrimitiveResult& out) {
    const ModelPrimitive& p = model.primitives[pi];
    const std::uint32_t* lod0 = model.indices.data() + p.first_index;
    std::uint32_t vmin = ~0u, vmax = 0;
    for (std::uint32_t i = 0; i < p.index_count; ++i) {
        vmin = std::min(vmin, lod0[i]);
        vmax = std::max(vmax, lod0[i]);
    }
    const std::size_t vertex_count = std::size_t{vmax} - vmin + 1;
    std::vector<std::uint32_t> local(lod0, lod0 + p.index_count);
    for (std::uint32_t& i : local) i -= vmin;
    const MeshVertex* vertices = model.vertices.data() + vmin;

    clodMesh mesh{};
    mesh.indices = local.data();
    mesh.index_count = local.size();
    mesh.vertex_count = vertex_count;
    mesh.vertex_positions = &vertices[0].position.x;
    mesh.vertex_positions_stride = sizeof(MeshVertex);
    mesh.vertex_attributes = &vertices[0].normal.x;
    mesh.vertex_attributes_stride = sizeof(MeshVertex);
    mesh.attribute_weights = kAttributeWeights;
    mesh.attribute_count = kAttributeCount;
    mesh.attribute_protect_mask = kProtectMask;

    clodConfig config = clodDefaultConfig(kClusterMaxTriangles);
    config.optimize_bounds = true;  // tight culling spheres

    struct TempCluster {
        int refined = -1;
        int group = 0;
        clodBounds bounds{};
        std::uint32_t first_index = 0;
        std::uint32_t triangles = 0;
    };
    std::vector<clodGroup> groups;
    std::vector<std::uint32_t> group_first;  // first TempCluster of each group
    std::vector<TempCluster> temp;
    clodBuild(config, mesh, [&](clodGroup group, const clodCluster* clusters, std::size_t count) -> int {
        const int id = static_cast<int>(groups.size());
        groups.push_back(group);
        group_first.push_back(static_cast<std::uint32_t>(temp.size()));
        for (std::size_t c = 0; c < count; ++c) {
            TempCluster t;
            t.refined = clusters[c].refined;
            t.group = id;
            t.bounds = clusters[c].bounds;
            t.first_index = static_cast<std::uint32_t>(out.indices.size());
            t.triangles = static_cast<std::uint32_t>(clusters[c].index_count / 3);
            for (std::size_t i = 0; i < clusters[c].index_count; ++i) out.indices.push_back(clusters[c].indices[i] + vmin);
            temp.push_back(t);
        }
        return id;
    });
    if (temp.empty()) return;
    group_first.push_back(static_cast<std::uint32_t>(temp.size()));

    out.clusters.reserve(temp.size());
    std::uint32_t leaf_triangles = 0;
    for (const TempCluster& t : temp) {
        VirtualCluster c;
        c.cull_sphere = sphere(t.bounds);
        if (t.refined < 0) {
            c.lod_sphere = c.cull_sphere;
            c.lod_error = 0.0f;
            leaf_triangles += t.triangles;
        } else {
            const clodBounds& r = groups[static_cast<std::size_t>(t.refined)].simplified;
            c.lod_sphere = sphere(r);
            c.lod_error = clamp_error(r.error);
        }
        const clodGroup& g = groups[static_cast<std::size_t>(t.group)];
        c.parent_sphere = sphere(g.simplified);
        c.parent_error = clamp_error(g.simplified.error);
        c.first_index = t.first_index;
        const auto depth = static_cast<std::uint32_t>(std::min(g.depth, 255));
        c.packed = std::min(t.triangles, 255u) | (depth << 8) | (std::min(pi, 0xFFFFu) << 16);
        out.clusters.push_back(c);
    }

    int max_depth = 0;
    for (const clodGroup& g : groups) max_depth = std::max(max_depth, g.depth);
    const std::size_t levels = static_cast<std::size_t>(max_depth) + 1;
    std::vector<clodNode> nodes(clodBuildHierarchyBound(groups.size(), kNodeWidth, levels));
    const std::size_t node_count = clodBuildHierarchy(nodes.data(), groups.data(), groups.size(), kNodeWidth, levels);
    nodes.resize(node_count);
    out.nodes.reserve(node_count);
    for (const clodNode& n : nodes) {
        VirtualNode v;
        v.sphere = sphere(n.bounds);
        v.error = clamp_error(n.bounds.error);
        if (n.group >= 0) {
            v.first = group_first[static_cast<std::size_t>(n.group)];
            v.count = group_first[static_cast<std::size_t>(n.group) + 1] - v.first;
            v.flags = 1u;
        } else {
            v.first = n.child_offset;
            v.count = n.child_count;
        }
        out.nodes.push_back(v);
    }
    // Deepest root-to-leaf path (the GPU walks one node level per step).
    std::uint32_t tree_depth = 0;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> stack;
    for (std::uint32_t r = 0; r < levels; ++r) stack.emplace_back(r, 1u);
    while (!stack.empty()) {
        const auto [n, d] = stack.back();
        stack.pop_back();
        tree_depth = std::max(tree_depth, d);
        const VirtualNode& v = out.nodes[n];
        if (!v.leaf()) {
            for (std::uint32_t c = 0; c < v.count; ++c) stack.emplace_back(v.first + c, d + 1);
        }
    }

    out.prim.primitive = pi;
    out.prim.cluster_count = static_cast<std::uint32_t>(out.clusters.size());
    out.prim.node_count = static_cast<std::uint32_t>(out.nodes.size());
    out.prim.level_count = static_cast<std::uint32_t>(levels);
    out.prim.tree_depth = tree_depth;
    out.prim.leaf_triangles = leaf_triangles;
    out.built = true;
}

float projected_pixels(const glm::vec4& sphere, float error, const glm::vec3& camera, float scale_px) {
    const float d = std::max(glm::length(glm::vec3(sphere) - camera) - sphere.w, 1e-3f);
    return error / d * scale_px;
}

template <typename T>
void put(std::ofstream& f, const T& v) {
    f.write(reinterpret_cast<const char*>(&v), sizeof(T));
}
template <typename T>
void put_array(std::ofstream& f, const std::vector<T>& v) {
    put(f, static_cast<std::uint64_t>(v.size()));
    if (!v.empty()) f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(T)));
}
template <typename T>
bool get(std::ifstream& f, T& v) {
    return static_cast<bool>(f.read(reinterpret_cast<char*>(&v), sizeof(T)));
}
template <typename T>
bool get_array(std::ifstream& f, std::vector<T>& v, std::uint64_t limit) {
    std::uint64_t n = 0;
    if (!get(f, n) || n > limit) return false;
    v.resize(static_cast<std::size_t>(n));
    return n == 0 || static_cast<bool>(f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(T))));
}

}  // namespace

const VirtualPrimitive* VirtualGeometryData::find(std::uint32_t primitive) const {
    for (const VirtualPrimitive& p : primitives) {
        if (p.primitive == primitive) return &p;
    }
    return nullptr;
}

std::size_t VirtualGeometryData::byte_size() const {
    return clusters.size() * sizeof(VirtualCluster) + nodes.size() * sizeof(VirtualNode) +
           indices.size() * sizeof(std::uint32_t);
}

bool virtual_primitive_eligible(const ModelData& model, std::uint32_t primitive, const VirtualGeometryOptions& options) {
    if (options.mode == VirtualGeometryMode::Off || primitive >= model.primitives.size()) return false;
    const ModelPrimitive& p = model.primitives[primitive];
    if (p.skinned() || p.morph >= 0 || p.index_count < 3) return false;
    if (options.mode == VirtualGeometryMode::Auto && p.index_count / 3 < options.min_triangles) return false;
    return true;
}

std::uint64_t virtual_geometry_key(const ModelData& model, const VirtualGeometryOptions& options) {
    Hash h;
    h.word(kBuilderVersion);
    h.word(static_cast<std::uint64_t>(options.mode));
    h.word(options.min_triangles);
    h.word(kClusterMaxTriangles);
    h.bytes(model.vertices.data(), model.vertices.size() * sizeof(MeshVertex));
    h.word(model.primitives.size());
    for (std::uint32_t i = 0; i < model.primitives.size(); ++i) {
        const ModelPrimitive& p = model.primitives[i];
        h.word((std::uint64_t{p.first_index} << 32) | p.index_count);
        h.word((static_cast<std::uint64_t>(static_cast<std::uint32_t>(p.skin)) << 32) | static_cast<std::uint32_t>(p.morph));
        if (virtual_primitive_eligible(model, i, options)) {
            h.bytes(model.indices.data() + p.first_index, std::size_t{p.index_count} * sizeof(std::uint32_t));
        }
    }
    return h.h;
}

std::shared_ptr<VirtualGeometryData> build_virtual_geometry(
    const ModelData& model, const VirtualGeometryOptions& options,
    const std::function<void(std::uint32_t count, const std::function<void(std::uint32_t)>& body)>& parallel_for) {
    std::vector<std::uint32_t> eligible;
    for (std::uint32_t i = 0; i < model.primitives.size(); ++i) {
        if (virtual_primitive_eligible(model, i, options)) eligible.push_back(i);
    }
    if (eligible.empty()) return nullptr;
    std::vector<PrimitiveResult> results(eligible.size());
    const std::function<void(std::uint32_t)> body = [&](std::uint32_t i) { build_primitive(model, eligible[i], results[i]); };
    const auto count = static_cast<std::uint32_t>(eligible.size());
    if (parallel_for) {
        parallel_for(count, body);
    } else {
        for (std::uint32_t i = 0; i < count; ++i) body(i);
    }

    auto data = std::make_shared<VirtualGeometryData>();
    for (PrimitiveResult& r : results) {
        if (!r.built) continue;
        const auto cluster_base = static_cast<std::uint32_t>(data->clusters.size());
        const auto node_base = static_cast<std::uint32_t>(data->nodes.size());
        const auto index_base = static_cast<std::uint32_t>(data->indices.size());
        for (VirtualCluster& c : r.clusters) c.first_index += index_base;
        for (VirtualNode& n : r.nodes) n.first += n.leaf() ? cluster_base : node_base;
        r.prim.first_cluster = cluster_base;
        r.prim.first_node = node_base;
        data->clusters.insert(data->clusters.end(), r.clusters.begin(), r.clusters.end());
        data->nodes.insert(data->nodes.end(), r.nodes.begin(), r.nodes.end());
        data->indices.insert(data->indices.end(), r.indices.begin(), r.indices.end());
        data->tree_depth = std::max(data->tree_depth, r.prim.tree_depth);
        data->primitives.push_back(r.prim);
    }
    if (data->primitives.empty()) return nullptr;
    data->key = virtual_geometry_key(model, options);
    return data;
}

std::vector<std::uint32_t> virtual_geometry_cut(const VirtualGeometryData& data, const VirtualPrimitive& p, float threshold) {
    std::vector<std::uint32_t> out;
    for (std::uint32_t i = p.first_cluster; i < p.first_cluster + p.cluster_count; ++i) {
        const VirtualCluster& c = data.clusters[i];
        if (c.lod_error <= threshold && c.parent_error > threshold) {
            out.insert(out.end(), data.indices.begin() + c.first_index, data.indices.begin() + c.first_index + c.triangles() * 3);
        }
    }
    return out;
}

std::vector<std::uint32_t> virtual_geometry_cut_perspective(const VirtualGeometryData& data, const VirtualPrimitive& p,
                                                            const glm::vec3& camera, float fov_y, float height_px,
                                                            float pixels) {
    const float scale_px = height_px * 0.5f / std::tan(fov_y * 0.5f);
    std::vector<std::uint32_t> out;
    for (std::uint32_t i = p.first_cluster; i < p.first_cluster + p.cluster_count; ++i) {
        const VirtualCluster& c = data.clusters[i];
        const bool fine = c.lod_error <= 0.0f || projected_pixels(c.lod_sphere, c.lod_error, camera, scale_px) <= pixels;
        const bool coarse_parent = projected_pixels(c.parent_sphere, c.parent_error, camera, scale_px) > pixels;
        if (fine && coarse_parent) {
            out.insert(out.end(), data.indices.begin() + c.first_index, data.indices.begin() + c.first_index + c.triangles() * 3);
        }
    }
    return out;
}

std::filesystem::path virtual_geometry_file_path(const std::filesystem::path& game_folder, std::string_view model_key) {
    std::string name(model_key);
    for (char& c : name) {
        if (c == '/' || c == '\\' || c == ':') c = '_';
    }
    return game_folder / "baked" / "clusters" / (name + ".vgeo");
}

bool write_virtual_geometry_file(const std::filesystem::path& path, const VirtualGeometryData& data, std::string& error) {
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    // Written next to the target and renamed: a reader never sees a half-written file.
    std::filesystem::path tmp = path;
    tmp += std::format(".{}.tmp", static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(&data)));
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) {
            error = std::format("cannot write {}", tmp.string());
            return false;
        }
        put(f, kFileMagic);
        put(f, kBuilderVersion);
        put(f, data.key);
        put(f, data.tree_depth);
        put_array(f, data.primitives);
        put_array(f, data.clusters);
        put_array(f, data.nodes);
        put_array(f, data.indices);
        if (!f) {
            error = std::format("writing {} failed", tmp.string());
            return false;
        }
    }
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        std::filesystem::remove(tmp, ec);
        error = std::format("cannot replace {}", path.string());
        return false;
    }
    return true;
}

bool read_virtual_geometry_file(const std::filesystem::path& path, std::uint64_t key, VirtualGeometryData& out,
                                std::string& error) {
    out = VirtualGeometryData{};
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        error = "no cache file";
        return false;
    }
    std::uint32_t magic = 0, version = 0;
    if (!get(f, magic) || magic != kFileMagic || !get(f, version) || version != kBuilderVersion) {
        error = "not a virtual geometry file of this version";
        return false;
    }
    if (!get(f, out.key) || out.key != key) {
        error = "made for other geometry or options";
        return false;
    }
    if (!get(f, out.tree_depth) || !get_array(f, out.primitives, 1u << 20) || !get_array(f, out.clusters, 1u << 28) ||
        !get_array(f, out.nodes, 1u << 28) || !get_array(f, out.indices, 1ull << 32)) {
        error = "truncated";
        return false;
    }
    // Every reference must stay inside the arrays (a damaged file must not reach the GPU).
    for (const VirtualCluster& c : out.clusters) {
        if (std::uint64_t{c.first_index} + std::uint64_t{c.triangles()} * 3 > out.indices.size()) {
            error = "damaged cluster record";
            return false;
        }
    }
    for (const VirtualNode& n : out.nodes) {
        const std::size_t limit = n.leaf() ? out.clusters.size() : out.nodes.size();
        if (std::uint64_t{n.first} + n.count > limit) {
            error = "damaged node record";
            return false;
        }
    }
    for (const VirtualPrimitive& p : out.primitives) {
        if (std::uint64_t{p.first_cluster} + p.cluster_count > out.clusters.size() ||
            std::uint64_t{p.first_node} + p.node_count > out.nodes.size() || p.level_count > p.node_count) {
            error = "damaged primitive record";
            return false;
        }
    }
    return true;
}

}  // namespace engine
