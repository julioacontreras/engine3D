#include "assets/LightmapUv.h"

#include <algorithm>
#include <atomic>
#include <numeric>
#include <thread>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <unordered_map>

#include <xatlas.h>

#include "assets/GltfLoader.h"
#include "core/Log.h"
#include "core/Profiler.h"

namespace engine::lightmap {
namespace {

constexpr std::uint32_t kMagic = 0x4C325655u;  // "UV2L"
constexpr std::uint32_t kVersion = 1;

struct Fnv {
    std::uint64_t h = 1469598103934665603ull;
    void bytes(const void* data, std::size_t n) {
        const auto* p = static_cast<const std::uint8_t*>(data);
        for (std::size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 1099511628211ull;
    }
    template <typename T>
    void value(const T& v) {
        bytes(&v, sizeof(T));
    }
};

// The vertices a primitive's full-detail triangles use, in first-use order.
std::vector<std::uint32_t> used_vertices(const ModelData& model, const ModelPrimitive& p,
                                         std::unordered_map<std::uint32_t, std::uint32_t>& local) {
    local.clear();
    std::vector<std::uint32_t> xref;
    for (std::uint32_t i = p.first_index; i < p.first_index + p.index_count; ++i) {
        const std::uint32_t v = model.indices[i];
        if (local.try_emplace(v, static_cast<std::uint32_t>(xref.size())).second) xref.push_back(v);
    }
    return xref;
}

// An identity primitive (skinned, or not charted): its vertices with UV 0.
void identity_primitive(const ModelData& model, const ModelPrimitive& p, Uv2Primitive& out, bool with_model_uv2) {
    std::unordered_map<std::uint32_t, std::uint32_t> local;
    out.xref = used_vertices(model, p, local);
    out.uv.resize(out.xref.size(), glm::vec2(0.0f));
    if (with_model_uv2) {
        for (std::size_t i = 0; i < out.xref.size(); ++i) out.uv[i] = model.uv2[out.xref[i]];
    }
    out.indices.resize(p.index_count);
    for (std::uint32_t i = 0; i < p.index_count; ++i) out.indices[i] = local.at(model.indices[p.first_index + i]);
}

template <typename T>
void put(std::ofstream& f, const T& v) {
    f.write(reinterpret_cast<const char*>(&v), sizeof(T));
}
template <typename T>
void put_array(std::ofstream& f, const std::vector<T>& v) {
    if (!v.empty()) f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(T)));
}
template <typename T>
bool get(std::ifstream& f, T& v) {
    return static_cast<bool>(f.read(reinterpret_cast<char*>(&v), sizeof(T)));
}
template <typename T>
bool get_array(std::ifstream& f, std::vector<T>& v, std::size_t n) {
    v.resize(n);
    return n == 0 || static_cast<bool>(f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(T))));
}

}  // namespace

std::uint64_t geometry_hash(const ModelData& model) {
    Fnv f;
    f.value(static_cast<std::uint64_t>(model.vertices.size()));
    for (const MeshVertex& v : model.vertices) f.value(v.position);
    f.value(static_cast<std::uint64_t>(model.indices.size()));
    f.bytes(model.indices.data(), model.indices.size() * sizeof(std::uint32_t));
    f.value(static_cast<std::uint64_t>(model.primitives.size()));
    for (const ModelPrimitive& p : model.primitives) {
        f.value(p.first_index);
        f.value(p.index_count);
        f.value(p.skin);
    }
    return f.h;
}

std::filesystem::path uv2_file_path(const std::filesystem::path& game_folder, std::string_view model_key) {
    std::string name(model_key);
    for (char& c : name) {
        if (c == '/' || c == '\\' || c == ':') c = '_';
    }
    return game_folder / "baked" / "uv2" / (name + ".uv2");
}

double static_surface_area(const ModelData& model) {
    double area = 0.0;
    for (const ModelPrimitive& p : model.primitives) {
        if (p.skinned()) continue;
        for (std::uint32_t i = p.first_index; i + 2 < p.first_index + p.index_count; i += 3) {
            const glm::vec3 a = model.vertices[model.indices[i]].position;
            const glm::vec3 b = model.vertices[model.indices[i + 1]].position;
            const glm::vec3 c = model.vertices[model.indices[i + 2]].position;
            area += 0.5 * static_cast<double>(glm::length(glm::cross(b - a, c - a)));
        }
    }
    return area;
}

namespace {

// One primitive charted on its own (a job of generate_uv2's first stage): its charts packed at
// kReferenceTpu texels per unit without padding, i.e. chart UVs in world units x kReferenceTpu.
constexpr float kReferenceTpu = 64.0f;

struct ChartedPrimitive {
    std::uint32_t primitive = 0;
    std::uint32_t first_vertex = 0;
    std::vector<std::uint32_t> xref;   // per chart vertex: the primitive-local source vertex
    std::vector<glm::vec2> uv;         // per chart vertex: UV at kReferenceTpu
    std::vector<std::uint32_t> indices;
    std::string error;
    bool ok = false;
};

void chart_primitive(const ModelData& model, ChartedPrimitive& job) {
    const ModelPrimitive& p = model.primitives[job.primitive];
    std::uint32_t vmin = ~0u, vmax = 0;
    for (std::uint32_t i = p.first_index; i < p.first_index + p.index_count; ++i) {
        vmin = std::min(vmin, model.indices[i]);
        vmax = std::max(vmax, model.indices[i]);
    }
    job.first_vertex = vmin;
    xatlas::Atlas* atlas = xatlas::Create();
    xatlas::MeshDecl d;
    d.vertexPositionData = &model.vertices[vmin].position;
    d.vertexPositionStride = sizeof(MeshVertex);
    d.vertexNormalData = &model.vertices[vmin].normal;
    d.vertexNormalStride = sizeof(MeshVertex);
    d.vertexCount = vmax - vmin + 1;
    d.indexData = model.indices.data() + p.first_index;
    d.indexCount = p.index_count / 3 * 3;
    d.indexOffset = -static_cast<std::int32_t>(vmin);
    d.indexFormat = xatlas::IndexFormat::UInt32;
    const xatlas::AddMeshError e = xatlas::AddMesh(atlas, d, 1);
    if (e != xatlas::AddMeshError::Success) {
        xatlas::Destroy(atlas);
        job.error = std::format("xatlas could not add primitive {} (error {})", job.primitive, static_cast<int>(e));
        return;
    }
    xatlas::ChartOptions chart;
    chart.maxIterations = 1;
    chart.fixWinding = true;
    // Larger charts than xatlas's defaults: a game scene has thousands of small parts, and every
    // chart costs its padding (Sponza: 10000 charts at the defaults).
    chart.maxCost = 4.0f;
    chart.normalDeviationWeight = 1.0f;
    xatlas::ComputeCharts(atlas, chart);
    xatlas::PackOptions pack;
    pack.padding = 0;
    pack.texelsPerUnit = kReferenceTpu;
    pack.resolution = 0;
    pack.rotateCharts = false;
    pack.blockAlign = false;
    pack.bilinear = false;
    xatlas::PackCharts(atlas, pack);
    if (atlas->meshCount == 1) {
        const xatlas::Mesh& mesh = atlas->meshes[0];
        job.xref.resize(mesh.vertexCount);
        job.uv.resize(mesh.vertexCount);
        for (std::uint32_t v = 0; v < mesh.vertexCount; ++v) {
            job.xref[v] = mesh.vertexArray[v].xref;
            job.uv[v] = glm::vec2(mesh.vertexArray[v].uv[0], mesh.vertexArray[v].uv[1]);
        }
        job.indices.assign(mesh.indexArray, mesh.indexArray + mesh.indexCount);
        job.ok = !job.indices.empty();
    }
    if (!job.ok) job.error = std::format("xatlas made no charts for primitive {}", job.primitive);
    xatlas::Destroy(atlas);
}

}  // namespace

bool generate_uv2(const ModelData& model, const Uv2Options& options, Uv2Remap& out, std::string& error) {
    ENGINE_PROFILE_FUNCTION();
    out = Uv2Remap{};
    out.geometry_hash = geometry_hash(model);
    // Stage 1, in parallel: every unskinned primitive charted in its own xatlas atlas (charts depend
    // only on the primitive, as in one atlas where xatlas charts each mesh separately). Jobs are
    // taken largest first; each result depends only on its primitive, so the remap is the same for
    // any thread count.
    std::vector<ChartedPrimitive> jobs;
    for (std::uint32_t pi = 0; pi < model.primitives.size(); ++pi) {
        const ModelPrimitive& p = model.primitives[pi];
        if (p.skinned() || p.index_count < 3) continue;
        jobs.emplace_back().primitive = pi;
    }
    if (jobs.empty()) {
        error = "the model has no unskinned triangles";
        return false;
    }
    std::vector<std::uint32_t> order(jobs.size());
    std::iota(order.begin(), order.end(), 0u);
    std::stable_sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) {
        return model.primitives[jobs[a].primitive].index_count > model.primitives[jobs[b].primitive].index_count;
    });
    std::uint32_t threads = options.threads != 0 ? options.threads
                                                 : std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    threads = std::min<std::uint32_t>(threads, static_cast<std::uint32_t>(jobs.size()));
    std::atomic<std::uint32_t> next{0};
    auto worker = [&] {
        for (std::uint32_t k = next.fetch_add(1); k < order.size(); k = next.fetch_add(1)) {
            chart_primitive(model, jobs[order[k]]);
        }
    };
    if (threads <= 1) {
        worker();
    } else {
        std::vector<std::thread> pool;
        pool.reserve(threads);
        for (std::uint32_t t = 0; t < threads; ++t) pool.emplace_back(worker);
        for (std::thread& t : pool) t.join();
    }
    for (const ChartedPrimitive& job : jobs) {
        if (!job.ok) {
            error = job.error;
            return false;
        }
    }

    // Stage 2: the charts of every primitive (UV islands at kReferenceTpu) packed into one atlas, in
    // primitive order. A model with several glTF meshes packs each mesh (the primitives of its first
    // node: what mesh_renderer.mesh draws) into an atlas of its own, then those atlases side by side
    // (shelves, tallest first), so a mesh drawn on its own has a compact rectangle of the lightmap
    // (README "Baked lightmaps", mesh parts). Other primitives (further nodes of a mesh) form one
    // more group.
    std::vector<std::uint32_t> group_of(jobs.size());
    std::vector<std::uint32_t> group_keys;  // in order of first use
    for (std::size_t j = 0; j < jobs.size(); ++j) {
        const ModelPrimitive& p = model.primitives[jobs[j].primitive];
        const std::uint32_t key =
            p.mesh < model.meshes.size() && model.meshes[p.mesh].first_node == p.node ? p.mesh : ~0u;
        const auto it = std::find(group_keys.begin(), group_keys.end(), key);
        group_of[j] = static_cast<std::uint32_t>(it - group_keys.begin());
        if (it == group_keys.end()) group_keys.push_back(key);
    }
    const auto group_count = static_cast<std::uint32_t>(group_keys.size());
    std::vector<xatlas::Atlas*> atlases(group_count, nullptr);
    std::vector<std::uint32_t> mesh_in_group(jobs.size());  // the job's mesh index in its group's atlas
    const auto destroy_all = [&] {
        for (xatlas::Atlas*& a : atlases) {
            if (a != nullptr) xatlas::Destroy(a);
            a = nullptr;
        }
    };
    for (std::uint32_t g = 0; g < group_count; ++g) atlases[g] = xatlas::Create();
    std::vector<std::uint32_t> group_meshes(group_count, 0);
    for (std::size_t j = 0; j < jobs.size(); ++j) {
        const ChartedPrimitive& job = jobs[j];
        xatlas::UvMeshDecl d;
        d.vertexUvData = job.uv.data();
        d.vertexStride = sizeof(glm::vec2);
        d.vertexCount = static_cast<std::uint32_t>(job.uv.size());
        d.indexData = job.indices.data();
        d.indexCount = static_cast<std::uint32_t>(job.indices.size());
        d.indexFormat = xatlas::IndexFormat::UInt32;
        const xatlas::AddMeshError e = xatlas::AddUvMesh(atlases[group_of[j]], d);
        if (e != xatlas::AddMeshError::Success) {
            destroy_all();
            error = std::format("xatlas could not add the charts of primitive {} (error {})", job.primitive,
                                static_cast<int>(e));
            return false;
        }
        mesh_in_group[j] = group_meshes[group_of[j]]++;
    }
    for (xatlas::Atlas* a : atlases) xatlas::ComputeCharts(a);  // UV meshes: one chart per island
    // Texel density from the surface area; packed again smaller when the atlas comes out larger
    // than the maximum.
    const double area = static_surface_area(model);
    float tpu = std::max(options.texels_per_unit, 1e-4f);
    const double texels = area * static_cast<double>(tpu) * tpu / 0.6;  // ~60% of an atlas is charts
    if (std::sqrt(texels) < options.min_resolution) tpu *= static_cast<float>(options.min_resolution / std::sqrt(texels));
    xatlas::PackOptions pack;
    pack.padding = options.padding;
    pack.bilinear = true;
    pack.blockAlign = false;
    pack.rotateCharts = true;
    std::vector<glm::uvec2> offsets(group_count, glm::uvec2(0u));
    std::uint32_t size = 0;
    bool split = false;  // some group needed more than one xatlas atlas
    // The groups' atlases side by side in the smallest square (grown 5% at a time) their shelves fit.
    const auto place_groups = [&]() -> std::uint32_t {
        if (group_count == 1) return std::max(atlases[0]->width, atlases[0]->height);
        std::vector<std::uint32_t> order(group_count);
        std::iota(order.begin(), order.end(), 0u);
        std::stable_sort(order.begin(), order.end(),
                         [&](std::uint32_t a, std::uint32_t b) { return atlases[a]->height > atlases[b]->height; });
        const std::uint32_t gap = options.padding;
        std::uint64_t total = 0;
        std::uint32_t widest = 0;
        for (const xatlas::Atlas* a : atlases) {
            total += std::uint64_t{a->width + gap} * (a->height + gap);
            widest = std::max({widest, a->width, a->height});
        }
        auto side = std::max<std::uint32_t>(widest, static_cast<std::uint32_t>(std::ceil(std::sqrt(static_cast<double>(total)))));
        for (int tries = 0; tries < 200; ++tries) {
            std::uint32_t x = 0, y = 0, shelf = 0;
            bool fits = true;
            for (const std::uint32_t g : order) {
                const std::uint32_t w = atlases[g]->width, h = atlases[g]->height;
                if (x + w > side) {
                    x = 0;
                    y += shelf + gap;
                    shelf = 0;
                }
                if (x + w > side || y + h > side) {
                    fits = false;
                    break;
                }
                offsets[g] = glm::uvec2(x, y);
                x += w + gap;
                shelf = std::max(shelf, h);
            }
            if (fits) return side;
            side = std::max(side + 4u, side + side / 20u);
        }
        return ~0u;
    };
    for (int attempt = 0; attempt < 12; ++attempt) {
        pack.texelsPerUnit = tpu / kReferenceTpu;  // texels per UV unit of the islands
        pack.resolution = 0;
        split = false;
        for (xatlas::Atlas* a : atlases) {
            xatlas::PackCharts(a, pack);
            split = split || a->atlasCount > 1;
        }
        size = place_groups();
        ENGINE_LOG_DEBUG("xatlas: {:.3f} texels per unit -> {} texels ({} mesh groups)", tpu, size, group_count);
        if (!split && size <= options.max_resolution) break;
        // The charts' padding does not shrink with them: shrink faster than the size ratio.
        tpu *= 0.95f * std::pow(static_cast<float>(options.max_resolution) /
                                    static_cast<float>(size == ~0u ? options.max_resolution * 4u : std::max(size, 1u)),
                                1.5f);
    }
    bool meshes_ok = true;
    for (std::uint32_t g = 0; g < group_count; ++g) meshes_ok = meshes_ok && atlases[g]->meshCount == group_meshes[g];
    if (split || size == 0 || size > options.max_resolution || !meshes_ok) {
        destroy_all();
        error = std::format("xatlas could not pack the charts into one {}-texel atlas", options.max_resolution);
        return false;
    }
    out.resolution = size;
    out.texels_per_unit = atlases[0]->texelsPerUnit * kReferenceTpu;
    out.primitives.resize(model.primitives.size());
    const float inv = 1.0f / static_cast<float>(size);
    for (std::size_t j = 0; j < jobs.size(); ++j) {
        const xatlas::Atlas* atlas = atlases[group_of[j]];
        const glm::vec2 offset(offsets[group_of[j]]);
        const xatlas::Mesh& mesh = atlas->meshes[mesh_in_group[j]];
        const ChartedPrimitive& job = jobs[j];
        Uv2Primitive& p = out.primitives[job.primitive];
        p.xref.resize(mesh.vertexCount);
        p.uv.resize(mesh.vertexCount);
        for (std::uint32_t v = 0; v < mesh.vertexCount; ++v) {
            p.xref[v] = job.first_vertex + job.xref[mesh.vertexArray[v].xref];
            p.uv[v] = (glm::vec2(mesh.vertexArray[v].uv[0], mesh.vertexArray[v].uv[1]) + offset) * inv;
        }
        p.indices.assign(mesh.indexArray, mesh.indexArray + mesh.indexCount);
    }
    destroy_all();
    // Skinned and degenerate primitives keep their vertices (UV 0: never lightmapped).
    for (std::uint32_t pi = 0; pi < model.primitives.size(); ++pi) {
        if (std::none_of(jobs.begin(), jobs.end(), [&](const ChartedPrimitive& job) { return job.primitive == pi; })) {
            identity_primitive(model, model.primitives[pi], out.primitives[pi], false);
        }
    }
    return true;
}

bool uv2_from_model(const ModelData& model, std::uint32_t resolution, Uv2Remap& out, std::string& error) {
    out = Uv2Remap{};
    if (model.uv2.size() != model.vertices.size() || model.uv2_source != ModelData::Uv2Source::FileTexcoord1) {
        error = "the model has no TEXCOORD_1";
        return false;
    }
    resolution = std::clamp(resolution, 16u, 4096u);
    // Every UV in [0, 1], and few texels covered by two triangles (overlapping UVs are an AO or
    // detail set, not lightmap UVs).
    std::vector<std::uint8_t> coverage(std::size_t{resolution} * resolution, 0);
    std::size_t covered = 0, overlapped = 0;
    const float r = static_cast<float>(resolution);
    for (const ModelPrimitive& p : model.primitives) {
        if (p.skinned()) continue;
        for (std::uint32_t i = p.first_index; i + 2 < p.first_index + p.index_count; i += 3) {
            glm::vec2 t[3];
            for (int k = 0; k < 3; ++k) {
                t[k] = model.uv2[model.indices[i + static_cast<std::uint32_t>(k)]];
                if (!(t[k].x >= -1e-3f && t[k].x <= 1.001f && t[k].y >= -1e-3f && t[k].y <= 1.001f)) {
                    error = "TEXCOORD_1 leaves [0, 1]";
                    return false;
                }
                t[k] *= r;
            }
            const float area = (t[1].x - t[0].x) * (t[2].y - t[0].y) - (t[2].x - t[0].x) * (t[1].y - t[0].y);
            if (std::abs(area) < 1e-12f) continue;
            const int x0 = std::max(0, static_cast<int>(std::floor(std::min({t[0].x, t[1].x, t[2].x}))));
            const int x1 = std::min(static_cast<int>(resolution) - 1, static_cast<int>(std::ceil(std::max({t[0].x, t[1].x, t[2].x}))));
            const int y0 = std::max(0, static_cast<int>(std::floor(std::min({t[0].y, t[1].y, t[2].y}))));
            const int y1 = std::min(static_cast<int>(resolution) - 1, static_cast<int>(std::ceil(std::max({t[0].y, t[1].y, t[2].y}))));
            for (int y = y0; y <= y1; ++y) {
                for (int x = x0; x <= x1; ++x) {
                    const glm::vec2 c(static_cast<float>(x) + 0.5f, static_cast<float>(y) + 0.5f);
                    const float w0 = ((t[1].x - c.x) * (t[2].y - c.y) - (t[2].x - c.x) * (t[1].y - c.y)) / area;
                    const float w1 = ((t[2].x - c.x) * (t[0].y - c.y) - (t[0].x - c.x) * (t[2].y - c.y)) / area;
                    const float w2 = 1.0f - w0 - w1;
                    if (w0 < 0.0f || w1 < 0.0f || w2 < 0.0f) continue;
                    std::uint8_t& cell = coverage[static_cast<std::size_t>(y) * resolution + static_cast<std::size_t>(x)];
                    if (cell == 0) ++covered;
                    if (cell == 1) ++overlapped;
                    cell = static_cast<std::uint8_t>(std::min(cell + 1, 2));
                }
            }
        }
    }
    if (covered == 0) {
        error = "TEXCOORD_1 covers no texel";
        return false;
    }
    if (static_cast<double>(overlapped) > 0.05 * static_cast<double>(covered)) {
        error = std::format("TEXCOORD_1 overlaps itself ({:.0f}% of the texels)",
                            100.0 * static_cast<double>(overlapped) / static_cast<double>(covered));
        return false;
    }
    out.geometry_hash = geometry_hash(model);
    out.resolution = resolution;
    const double area = static_surface_area(model);
    out.texels_per_unit = area > 0.0 ? static_cast<float>(std::sqrt(static_cast<double>(covered) / area)) : 0.0f;
    out.from_file = true;
    out.primitives.resize(model.primitives.size());
    for (std::size_t pi = 0; pi < model.primitives.size(); ++pi) {
        identity_primitive(model, model.primitives[pi], out.primitives[pi], !model.primitives[pi].skinned());
    }
    return true;
}

bool apply_uv2(ModelData& model, const Uv2Remap& remap, std::string& error) {
    ENGINE_PROFILE_FUNCTION();
    if (remap.primitives.size() != model.primitives.size()) {
        error = std::format("the UVs have {} primitives, the model {}", remap.primitives.size(), model.primitives.size());
        return false;
    }
    std::size_t vertex_total = 0, index_total = 0;
    for (std::size_t pi = 0; pi < remap.primitives.size(); ++pi) {
        const Uv2Primitive& r = remap.primitives[pi];
        if (r.uv.size() != r.xref.size() || r.indices.size() != model.primitives[pi].index_count) {
            error = std::format("primitive {} does not match the model", pi);
            return false;
        }
        for (std::uint32_t x : r.xref) {
            if (x >= model.vertices.size()) {
                error = std::format("primitive {} refers to vertex {} of {}", pi, x, model.vertices.size());
                return false;
            }
        }
        for (std::uint32_t i : r.indices) {
            if (i >= r.xref.size()) {
                error = std::format("primitive {} has an index out of range", pi);
                return false;
            }
        }
        vertex_total += r.xref.size();
        index_total += r.indices.size();
    }
    std::vector<MeshVertex> vertices;
    std::vector<SkinVertex> skin;
    std::vector<MorphVertex> morph;
    std::vector<glm::vec2> uv2;
    std::vector<std::uint32_t> indices;
    vertices.reserve(vertex_total);
    uv2.reserve(vertex_total);
    indices.reserve(index_total);
    const bool has_skin = !model.skin_vertices.empty();
    if (has_skin) skin.reserve(vertex_total);
    const bool has_morph = !model.morph_vertices.empty();
    if (has_morph) morph.reserve(vertex_total);
    for (std::size_t pi = 0; pi < remap.primitives.size(); ++pi) {
        const Uv2Primitive& r = remap.primitives[pi];
        ModelPrimitive& p = model.primitives[pi];
        const auto base = static_cast<std::uint32_t>(vertices.size());
        for (std::size_t v = 0; v < r.xref.size(); ++v) {
            vertices.push_back(model.vertices[r.xref[v]]);
            if (has_skin) skin.push_back(model.skin_vertices[r.xref[v]]);
            if (has_morph) morph.push_back(model.morph_vertices[r.xref[v]]);
            uv2.push_back(r.uv[v]);
        }
        p.first_index = static_cast<std::uint32_t>(indices.size());
        for (std::uint32_t i : r.indices) indices.push_back(base + i);
        p.lods = {};
        p.lods[0] = ModelLod{p.first_index, p.index_count, 0.0f};
        p.lod_count = 1;
    }
    model.vertices = std::move(vertices);
    model.skin_vertices = std::move(skin);
    model.morph_vertices = std::move(morph);
    model.indices = std::move(indices);
    model.uv2 = std::move(uv2);
    model.uv2_source = ModelData::Uv2Source::Baked;
    return true;
}

bool write_uv2_file(const std::filesystem::path& path, const Uv2Remap& remap, std::string& error) {
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) {
        error = std::format("cannot write {}", path.string());
        return false;
    }
    put(f, kMagic);
    put(f, kVersion);
    put(f, remap.geometry_hash);
    put(f, remap.resolution);
    put(f, remap.texels_per_unit);
    put(f, static_cast<std::uint32_t>(remap.from_file ? 1u : 0u));
    put(f, static_cast<std::uint32_t>(remap.primitives.size()));
    for (const Uv2Primitive& p : remap.primitives) {
        put(f, static_cast<std::uint32_t>(p.xref.size()));
        put(f, static_cast<std::uint32_t>(p.indices.size()));
        put_array(f, p.xref);
        put_array(f, p.uv);
        put_array(f, p.indices);
    }
    if (!f) {
        error = std::format("writing {} failed", path.string());
        return false;
    }
    return true;
}

bool read_uv2_file(const std::filesystem::path& path, Uv2Remap& out, std::string& error) {
    out = Uv2Remap{};
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        error = std::format("cannot open {}", path.string());
        return false;
    }
    std::uint32_t magic = 0, version = 0, from_file = 0, count = 0;
    if (!get(f, magic) || magic != kMagic || !get(f, version) || version != kVersion) {
        error = "not a lightmap UV file of this version";
        return false;
    }
    if (!get(f, out.geometry_hash) || !get(f, out.resolution) || !get(f, out.texels_per_unit) || !get(f, from_file) ||
        !get(f, count) || count > (1u << 20)) {
        error = "truncated header";
        return false;
    }
    out.from_file = from_file != 0;
    out.primitives.resize(count);
    for (Uv2Primitive& p : out.primitives) {
        std::uint32_t vertices = 0, indices = 0;
        if (!get(f, vertices) || !get(f, indices) || vertices > (1u << 26) || indices > (1u << 28) ||
            !get_array(f, p.xref, vertices) || !get_array(f, p.uv, vertices) || !get_array(f, p.indices, indices)) {
            error = "truncated primitive data";
            return false;
        }
    }
    return true;
}

}  // namespace engine::lightmap
