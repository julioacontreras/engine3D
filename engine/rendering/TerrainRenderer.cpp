#include "rendering/TerrainRenderer.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "assets/Image.h"
#include "core/Log.h"
#include "core/Profiler.h"
#include "simulation/TerrainHeightfield.h"
#include "simulation/TerrainNoise.h"

namespace engine {
namespace {

constexpr std::uint32_t kGrid = terrain::kNodeCells;  // cells per node side
constexpr std::uint32_t kGridVertices = kGrid + 1;
constexpr std::size_t kArgsBytes = sizeof(rhi::DrawIndexedIndirectArgs);
// GPU cost estimates for the banded generation (M3 Pro, measured; README "Terrain").
constexpr double kHeightNsPerTexel = 1.5;
constexpr double kNormalNsPerTexel = 0.6;

// TerrainUniforms in include/terrain_common.slang.
struct TerrainUniformsGpu {
    glm::vec4 origin, size, camera, prev_camera, grid, material0, material1, grass, dirt, rock, snow, sun_shadow;
    glm::vec4 lightmap;
    glm::uvec4 lightmap_info;
    glm::vec4 water;          // terrain water wetness: xy grid corner (world xz), z 1 / texel, w strength (0 = none)
    glm::uvec4 water_size;    // x, y texels
};
// TerrainSunShadowParams in terrain_normals.slang.
struct SunShadowParamsGpu {
    glm::vec4 sun;   // xyz toward the sun, w penumbra slope
    glm::vec4 grid;  // x height samples per side, y spacing (m), z mask size, w march distance (m)
    glm::uvec4 window{0u};  // run-time edits: texel offset, size (z = 0: the whole mask)
    glm::vec4 edit{0.0f};   // the edited heights rectangle (heights texels x0, y0, x1, y1)
    glm::vec4 reach{0.0f};  // x farthest edit along a ray that can still shade (heights texels)
};
constexpr std::uint32_t kSunShadowSize = 1024;
// TerrainNode.
struct NodeGpu {
    glm::vec4 rect;
    glm::vec4 morph;
};
// TerrainCullData in terrain_cull.slang.
struct CullDataGpu {
    glm::vec4 planes[6];
    glm::mat4 cascade_view_proj[4];
    glm::vec4 origin;
    glm::uvec4 counts;
};
// TerrainGenParams in include/terrain_noise.slang.
struct GenParamsGpu {
    glm::vec4 shape0, shape1, grid;
    glm::uvec4 counts, band;
};
static_assert(sizeof(NodeGpu) == 32);
static_assert(sizeof(TerrainUniformsGpu) % 16 == 0);
static_assert(sizeof(CullDataGpu) % 16 == 0);

std::uint32_t groups_for(std::uint32_t n, std::uint32_t g) { return (n + g - 1) / g; }

}  // namespace

bool TerrainRenderer::init(rhi::Device& device, PipelineRegistry& r, const Formats& f) {
    ENGINE_PROFILE_FUNCTION();
    device_ = &device;
    const rhi::ShaderLibraryHandle draw = r.load(device, "terrain");
    const rhi::ShaderLibraryHandle shadow = r.load(device, "terrain_shadow");
    const rhi::ShaderLibraryHandle cull = r.load(device, "terrain_cull");
    const rhi::ShaderLibraryHandle gen = r.load(device, "terrain_generate");
    const rhi::ShaderLibraryHandle normals = r.load(device, "terrain_normals");
    const rhi::ShaderLibraryHandle layers = r.load(device, "terrain_textures", false);
    const rhi::ShaderLibraryHandle patch = r.load(device, "terrain_patch");
    if (!draw.valid() || !shadow.valid() || !cull.valid() || !gen.valid() || !normals.valid() || !layers.valid() ||
        !patch.valid()) {
        return false;
    }
    bool ok = true;
    rhi::GraphicsPipelineDesc d;
    d.debug_name = "Terrain depth prepass";
    d.vertex = {draw, "terrainVertexMain"};
    d.cull_mode = rhi::CullMode::Back;
    d.depth = {true, true, rhi::CompareOp::GreaterEqual};
    d.depth_format = f.depth;
    ok = r.add(device, d, depth_pipeline_) && ok;
    rhi::GraphicsPipelineDesc p = d;
    p.debug_name = "Terrain forward";
    p.fragment = {draw, "terrainForward"};
    p.depth = {true, false, rhi::CompareOp::Equal};
    p.color_count = 2;
    p.color_formats[0] = f.hdr;
    p.color_formats[1] = f.motion;
    ok = r.add(device, p, forward_pipeline_) && ok;
    rhi::GraphicsPipelineDesc ps = p;
    ps.debug_name = "Terrain forward (SSR)";
    ps.fragment = {draw, "terrainForwardSsr"};
    ps.color_count = 4;
    ps.color_formats[2] = f.ssr_normal;
    ps.color_formats[3] = f.ssr_reflection;
    ok = r.add(device, ps, forward_ssr_pipeline_) && ok;
    rhi::GraphicsPipelineDesc sp;
    sp.debug_name = "Terrain shadow";
    sp.vertex = {shadow, "terrainShadowVertex"};
    sp.cull_mode = rhi::CullMode::None;
    sp.depth = {true, true, rhi::CompareOp::GreaterEqual};
    sp.depth_bias = true;
    sp.depth_format = f.shadow;
    ok = r.add(device, sp, shadow_pipeline_) && ok;
    rhi::ComputePipelineDesc c;
    c.compute = {cull, "terrainCull"};
    c.thread_group_size = {64, 1, 1};
    c.debug_name = "Terrain culling";
    ok = r.add(device, c, cull_pipeline_) && ok;
    c.thread_group_size = {8, 8, 1};
    c.compute = {gen, "generateHeights"};
    c.debug_name = "Terrain heights";
    ok = r.add(device, c, heights_pipeline_) && ok;
    c.compute = {normals, "generateNormals"};
    c.debug_name = "Terrain normals";
    ok = r.add(device, c, normals_pipeline_) && ok;
    c.compute = {patch, "patchHeights"};
    c.debug_name = "Terrain height patch";
    ok = r.add(device, c, patch_pipeline_) && ok;
    c.compute = {normals, "generateSunShadow"};
    c.debug_name = "Terrain sun shadow";
    ok = r.add(device, c, sun_shadow_pipeline_) && ok;
    c.compute = {layers, "generateLayers"};
    c.debug_name = "Terrain material layers";
    ok = r.add(device, c, layers_pipeline_) && ok;
    if (!ok) return false;

    // The node grid: 64 x 64 cells, each split along the diagonal (i, j) -> (i + 1, j + 1)
    // (as Jolt's height field), counter-clockwise seen from above.
    std::vector<std::uint16_t> indices;
    indices.reserve(std::size_t{kGrid} * kGrid * 6);
    for (std::uint32_t j = 0; j < kGrid; ++j) {
        for (std::uint32_t i = 0; i < kGrid; ++i) {
            const auto v00 = static_cast<std::uint16_t>(j * kGridVertices + i);
            const auto v10 = static_cast<std::uint16_t>(v00 + 1);
            const auto v01 = static_cast<std::uint16_t>(v00 + kGridVertices);
            const auto v11 = static_cast<std::uint16_t>(v01 + 1);
            indices.insert(indices.end(), {v00, v01, v11, v00, v11, v10});
        }
    }
    grid_index_count_ = static_cast<std::uint32_t>(indices.size());
    rhi::BufferDesc bd;
    bd.size = indices.size() * sizeof(std::uint16_t);
    bd.usage = rhi::BufferUsage::Index;
    bd.debug_name = "Terrain grid indices";
    grid_indices_ = device.create_buffer(bd, indices.data());

    rhi::SamplerDesc sd;
    sd.max_anisotropy = 8.0f;
    sd.debug_name = "Terrain material sampler";
    material_sampler_ = device.create_sampler(sd);
    sd.address_u = sd.address_v = sd.address_w = rhi::AddressMode::ClampToEdge;
    sd.debug_name = "Terrain normal map sampler";
    clamp_sampler_ = device.create_sampler(sd);
    {
        const std::uint8_t zero = 0;
        rhi::TextureDesc hd;
        hd.width = hd.height = 1;
        hd.format = rhi::Format::R8Unorm;
        hd.usage = rhi::TextureUsage::Sampled;
        hd.debug_name = "Terrain no holes";
        const rhi::TextureMipData mip{&zero, 0};
        no_holes_ = device.create_texture(hd, std::span<const rhi::TextureMipData>(&mip, 1));
        if (!no_holes_.valid()) return false;
    }

    const rhi::BufferUsage storage = rhi::BufferUsage::Storage;
    if (!grid_indices_.valid() || !material_sampler_.valid() || !clamp_sampler_.valid() ||
        !node_ring_.init(device, kMaxNodes * sizeof(NodeGpu) + 256, "Terrain nodes", storage) ||
        !args_ring_.init(device, kSets * kArgsBytes + 256, "Terrain draw arguments", storage | rhi::BufferUsage::Indirect) ||
        !entry_ring_.init(device, std::size_t{kSets} * kMaxNodes * sizeof(std::uint32_t) + 256, "Terrain visible nodes",
                          storage) ||
        !patch_ring_.init(device, kPatchBytes + 256, "Terrain height patches", storage)) {
        return false;
    }
    return generate_layers(device);
}

bool TerrainRenderer::init_secondary(rhi::Device& device, const TerrainRenderer& primary) {
    device_ = &device;
    primary_ = &primary;
    const rhi::BufferUsage storage = rhi::BufferUsage::Storage;
    return node_ring_.init(device, kMaxNodes * sizeof(NodeGpu) + 256, "Terrain nodes", storage) &&
           args_ring_.init(device, kSets * kArgsBytes + 256, "Terrain draw arguments", storage | rhi::BufferUsage::Indirect) &&
           entry_ring_.init(device, std::size_t{kSets} * kMaxNodes * sizeof(std::uint32_t) + 256, "Terrain visible nodes",
                            storage) &&
           patch_ring_.init(device, kPatchBytes + 256, "Terrain height patches", storage);
}

void TerrainRenderer::apply_live(const RenderTerrainLive& live) {
    if (!active() || live.version == 0 || live.version == active_.version || !live.data ||
        live.data->samples != active_.samples) {
        return;
    }
    // The samples that changed since the version on the GPU: the edits back to it, or everything
    // when one was missed.
    const std::uint32_t n = active_.samples;
    glm::uvec4 r(n, n, 0u, 0u);
    bool complete = false;
    for (std::uint32_t i = live.edit_count; i-- > 0;) {
        const RenderTerrainEdit& e = live.edits[i];
        r = glm::uvec4(glm::min(glm::uvec2(r), glm::uvec2(e.rect)), glm::max(glm::uvec2(r.z, r.w), glm::uvec2(e.rect.z, e.rect.w)));
        if (e.previous == active_.version) {
            complete = true;
            break;
        }
    }
    if (!complete) r = glm::uvec4(0u, 0u, n, n);
    r = glm::uvec4(glm::min(glm::uvec2(r), glm::uvec2(n)), glm::min(glm::uvec2(r.z, r.w), glm::uvec2(n)));
    if (patch_pending_) {
        r = glm::uvec4(glm::min(glm::uvec2(r), glm::uvec2(patch_rect_)),
                       glm::max(glm::uvec2(r.z, r.w), glm::uvec2(patch_rect_.z, patch_rect_.w)));
    }
    active_.data = live.data;  // the LOD bounds and the grass see the new heights from now on
    active_.version = live.version;
    if (r.z <= r.x || r.w <= r.y) return;
    patch_rect_ = r;
    patch_row_ = 0;
    patch_pending_ = true;
}

bool TerrainRenderer::generate_layers(rhi::Device& device) {
    rhi::TextureDesc td;
    td.width = td.height = kLayerSize;
    td.array_layers = kLayers;
    td.type = rhi::TextureType::Texture2DArray;
    td.mip_levels = mip_level_count(kLayerSize, kLayerSize);
    td.format = rhi::Format::RGBA8Unorm;
    td.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled;
    td.debug_name = "Terrain layer albedo";
    layer_albedo_ = device.create_texture(td);
    td.debug_name = "Terrain layer detail";
    layer_detail_ = device.create_texture(td);
    if (!layer_albedo_.valid() || !layer_detail_.valid()) return false;
    auto mip0 = [&](rhi::TextureHandle t) {
        rhi::TextureViewDesc v;
        v.texture = t;
        v.type = rhi::TextureType::Texture2DArray;
        v.layer_count = kLayers;
        v.debug_name = "Terrain layer mip 0";
        return device.create_texture_view(v);
    };
    const rhi::TextureHandle a0 = mip0(layer_albedo_), d0 = mip0(layer_detail_);
    if (!a0.valid() || !d0.valid()) return false;
    using S = rhi::ResourceState;
    rhi::CommandList& cmd = device.begin_immediate();
    cmd.barrier(layer_albedo_, S::Undefined, S::ShaderWrite);
    cmd.barrier(layer_detail_, S::Undefined, S::ShaderWrite);
    cmd.begin_compute_pass("Terrain material layers");
    cmd.set_compute_pipeline(layers_pipeline_);
    cmd.set_storage_texture(0, a0);
    cmd.set_storage_texture(1, d0);
    cmd.dispatch(groups_for(kLayerSize, 8), groups_for(kLayerSize, 8), kLayers);
    cmd.end_compute_pass();
    for (rhi::TextureHandle t : {layer_albedo_, layer_detail_}) {
        cmd.barrier(t, S::ShaderWrite, S::CopyDst);
        cmd.generate_mips(t);
        cmd.barrier(t, S::CopyDst, S::ShaderRead);
    }
    double ms = 0.0;
    const bool ok = device.submit_immediate(&ms);
    device.destroy(a0);
    device.destroy(d0);
    ENGINE_LOG_INFO("Terrain material layers generated: {} x {}^2, {:.1f} ms GPU", kLayers, kLayerSize, ms);
    return ok;
}

void TerrainRenderer::destroy(rhi::Device& device, Gpu& g) {
    if (g.holes.valid()) device.destroy(g.holes);
    if (g.normals_mip0.valid()) device.destroy(g.normals_mip0);
    if (g.normals.valid()) device.destroy(g.normals);
    if (g.heights.valid()) device.destroy(g.heights);
    g = Gpu{};
}

void TerrainRenderer::shutdown(rhi::Device& device) {
    if (device_ == nullptr) return;
    if (sun_shadow_.valid()) device.destroy(sun_shadow_);
    sun_shadow_ = {};
    destroy(device, active_);
    destroy(device, staged_);
    stage_ = Stage::None;
    node_ring_.shutdown(device);
    args_ring_.shutdown(device);
    entry_ring_.shutdown(device);
    auto release = [&](auto& h) {
        if (h.valid()) device.destroy(h);
        h = {};
    };
    if (primary_ == nullptr) {
        release(grid_indices_);
        release(layer_albedo_);
        release(layer_detail_);
        release(material_sampler_);
        release(clamp_sampler_);
        release(no_holes_);
    }
    primary_ = nullptr;
    device_ = nullptr;  // pipelines belong to the registry
}

// ---- Scene upload -----------------------------------------------------------------------------

void TerrainRenderer::begin_upload(rhi::Device& device, UploadQueue& queue, const RenderTerrain& t,
                                   std::uint32_t owner) {
    auto cancel = [&] {
        if (stage_ != Stage::None) {
            queue.cancel(owner_);
            destroy(device, staged_);
            stage_ = Stage::None;
        }
    };
    if (!t.enabled || !t.data) {
        cancel();
        return;
    }
    if (active_.heights.valid() && active_.version == t.version && active_.data == t.data) {
        cancel();
        return;
    }
    if (stage_ != Stage::None && staged_.version == t.version && staged_.data == t.data) return;  // in progress
    cancel();

    const std::uint32_t n = t.data->samples;
    rhi::TextureDesc td;
    td.width = td.height = n;
    td.format = rhi::Format::R32Float;
    td.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled;
    td.debug_name = "Terrain heights";
    staged_.heights = device.create_texture(td);
    td.format = rhi::Format::RGBA8Unorm;
    td.mip_levels = mip_level_count(n, n);
    td.debug_name = "Terrain normal map";
    staged_.normals = device.create_texture(td);
    if (staged_.normals.valid()) {
        rhi::TextureViewDesc v;
        v.texture = staged_.normals;
        v.debug_name = "Terrain normal map mip 0";
        staged_.normals_mip0 = device.create_texture_view(v);
    }
    if (!staged_.heights.valid() || !staged_.normals.valid() || !staged_.normals_mip0.valid()) {
        ENGINE_LOG_ERROR("Terrain: GPU textures for {}x{} samples could not be created; the terrain is not drawn", n, n);
        destroy(device, staged_);
        return;
    }
    if (!t.data->hole_levels.empty()) {
        rhi::TextureDesc hd;
        hd.width = hd.height = n;
        hd.format = rhi::Format::R8Unorm;
        hd.usage = rhi::TextureUsage::Sampled;
        hd.mip_levels = static_cast<std::uint32_t>(t.data->hole_levels.size());
        hd.debug_name = "Terrain holes";
        staged_.holes = device.create_texture(hd);
        if (staged_.holes.valid()) {
            std::array<const void*, 8> mips{};
            for (std::size_t m = 0; m < t.data->hole_levels.size() && m < mips.size(); ++m) {
                mips[m] = t.data->hole_levels[m].data();
            }
            queue.enqueue_texture(owner, staged_.holes, rhi::Format::R8Unorm, n, n,
                                  std::span<const void* const>(mips.data(), t.data->hole_levels.size()));
        }
    }
    staged_.data = t.data;
    staged_.version = t.version;
    staged_.samples = n;
    staged_.bytes = std::uint64_t{n} * n * 4 * 7 / 3;  // heights + normals with mips (~1.33)
    owner_ = owner;
    next_row_ = 0;
    if (t.data->shape.gpu_generated()) {
        stage_ = Stage::Heights;
    } else {
        const void* mip = t.data->heights.data();
        queue.enqueue_texture(owner, staged_.heights, rhi::Format::R32Float, n, n, std::span<const void* const>(&mip, 1));
        stage_ = Stage::HeightUpload;
    }
    ENGINE_LOG_INFO("Terrain upload started: {}x{} samples, {} heights", n, n,
                    t.data->shape.gpu_generated() ? "generated on the GPU"
                    : t.data->shape.procedural() ? "eroded on the CPU, copied"
                                                 : "copied from the heightmap");
}

void TerrainRenderer::record_upload(UploadQueue& queue, double gpu_ms) {
    using S = rhi::ResourceState;
    const bool all = gpu_ms < 0.0;
    const std::uint32_t n = staged_.samples;
    double budget_ns = all ? 1e18 : gpu_ms * 1e6;
    while (upload_pending()) {
        if (stage_ == Stage::HeightUpload) {
            if (queue.has_tasks(owner_)) return;  // copies still being staged
            stage_ = Stage::Normals;
            next_row_ = 0;
            continue;
        }
        rhi::CommandList& cmd = queue.commands();
        if (stage_ == Stage::Mips) {
            if (queue.has_tasks(owner_)) return;  // hole mask copies still being staged
            cmd.barrier(staged_.normals, S::ShaderWrite, S::CopyDst);
            cmd.generate_mips(staged_.normals);
            cmd.barrier(staged_.normals, S::CopyDst, S::ShaderRead);
            stage_ = Stage::Ready;
            return;
        }
        const bool heights = stage_ == Stage::Heights;
        const double per_row = (heights ? kHeightNsPerTexel : kNormalNsPerTexel) * n;
        if (budget_ns < per_row * 8.0 && !all) return;
        const std::uint32_t rows =
            all ? n - next_row_
                : std::clamp<std::uint32_t>(static_cast<std::uint32_t>(budget_ns / per_row), 8u, n - next_row_);
        UploadQueue::Span params;
        if (!queue.allocate(sizeof(GenParamsGpu), params)) return;  // staging ring full: next frame
        const terrain::NoiseParams np = terrain::make_noise_params(staged_.data->shape);
        GenParamsGpu g{};
        g.shape0 = glm::vec4(np.inv_feature, np.lacunarity, np.gain, np.ridges);
        g.shape1 = glm::vec4(np.warp, np.erosion, np.valley_shape, np.height);
        g.grid = glm::vec4(staged_.data->spacing, np.size, np.border, np.island);
        g.counts = glm::uvec4(np.octaves, np.ridge_octaves, np.seed, n);
        g.band = glm::uvec4(next_row_, rows, 0u, 0u);
        std::memcpy(params.data, &g, sizeof(g));
        if (next_row_ == 0) {
            cmd.barrier(heights ? staged_.heights : staged_.normals, S::Undefined, S::ShaderWrite);
        }
        cmd.begin_compute_pass(heights ? "Terrain heights" : "Terrain normals");
        cmd.set_compute_pipeline(heights ? base().heights_pipeline_ : base().normals_pipeline_);
        cmd.set_uniform_buffer(0, params.buffer, params.offset);
        if (heights) {
            cmd.set_storage_texture(0, staged_.heights);
        } else {
            cmd.set_texture(0, staged_.heights);
            cmd.set_storage_texture(1, staged_.normals_mip0);
        }
        cmd.dispatch(groups_for(n, 8), groups_for(rows, 8));
        cmd.end_compute_pass();
        next_row_ += rows;
        budget_ns -= per_row * rows;
        if (next_row_ >= n) {
            if (heights) {
                cmd.barrier(staged_.heights, S::ShaderWrite, S::ShaderRead);
                stage_ = Stage::Normals;
            } else {
                stage_ = Stage::Mips;
            }
            next_row_ = 0;
        }
    }
}

void TerrainRenderer::commit(rhi::Device& device, const RenderTerrain& t) {
    if (stage_ == Stage::Ready) {
        destroy(device, active_);  // frames in flight keep the old textures alive (RHI)
        active_ = std::move(staged_);
        staged_ = Gpu{};
        stage_ = Stage::None;
    }
    if (!t.enabled) destroy(device, active_);
    enabled_ = t.enabled && active_.heights.valid() && active_.version == t.version;
    desc_ = t.desc;
    origin_ = t.origin;
    have_previous_ = false;
    gpu_bytes_ = active_.bytes;
    sun_shadow_ready_ = false;  // new heights: march again
    if (enabled_ && !sun_shadow_.valid()) {
        rhi::TextureDesc td;
        td.width = td.height = kSunShadowSize;
        td.format = rhi::Format::R32Float;
        td.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled;
        td.debug_name = "Terrain sun shadow";
        sun_shadow_ = device.create_texture(td);
        sun_shadow_written_ = false;
    }
    if (enabled_) {
        const terrain::TerrainHeightfield& h = *active_.data;
        ENGINE_LOG_INFO("Terrain committed: {:.0f} m, {}x{} samples ({:.2f} m), heights {:.1f} .. {:.1f} m, {} LOD levels, "
                        "{:.1f} MB GPU",
                        h.size, h.samples, h.samples, h.spacing, h.min_height, h.max_height, h.node_levels.size(),
                        static_cast<double>(gpu_bytes_) / (1024.0 * 1024.0));
    }
}

bool TerrainRenderer::world_bounds(glm::vec3& min, glm::vec3& max) const {
    if (!active()) return false;
    const terrain::TerrainHeightfield& h = *active_.data;
    min = origin_ + glm::vec3(0.0f, h.min_height, 0.0f);
    max = origin_ + glm::vec3(h.size, h.max_height, h.size);
    return true;
}

// ---- Per frame ----------------------------------------------------------------------------------

bool TerrainRenderer::frame_ready() const {
    return active() && node_count_ > 0 && nodes_alloc_ && args_alloc_ && entries_alloc_ && cull_alloc_ &&
           uniforms_alloc_;
}

void TerrainRenderer::select_nodes(const glm::vec3& cam, float dy, std::uint8_t* out) {
    const terrain::TerrainHeightfield& h = *active_.data;
    const auto levels = static_cast<std::uint32_t>(h.node_levels.size());
    const float lod = std::clamp(desc_.lod_distance, 1.5f, 4.0f);
    struct Item {
        std::uint32_t level, a, b;
    };
    std::array<Item, 128> stack{};
    std::size_t top = 0;
    stack[top++] = {levels - 1, 0, 0};
    auto* nodes = reinterpret_cast<NodeGpu*>(out);
    node_count_ = 0;
    while (top > 0) {
        const Item it = stack[--top];
        const std::uint32_t texels = kGrid << it.level;
        const float size = static_cast<float>(texels) * h.spacing;
        const float x0 = static_cast<float>(it.a) * size, z0 = static_cast<float>(it.b) * size;
        const float dx = std::max({x0 - cam.x, 0.0f, cam.x - (x0 + size)});
        const float dz = std::max({z0 - cam.z, 0.0f, cam.z - (z0 + size)});
        const float d = std::sqrt(dx * dx + dz * dz + dy * dy);
        if (it.level > 0 && d < lod * size && top + 4 <= stack.size()) {
            for (std::uint32_t k = 0; k < 4; ++k) stack[top++] = {it.level - 1, 2 * it.a + (k & 1), 2 * it.b + (k >> 1)};
            continue;
        }
        if (node_count_ == kMaxNodes) continue;
        const terrain::TerrainHeightfield::NodeLevel& nl = h.node_levels[it.level];
        const glm::vec2 mm = nl.min_max[std::size_t{it.b} * nl.nodes + it.a];
        NodeGpu& n = nodes[node_count_++];
        n.rect = glm::vec4(static_cast<float>(it.a * texels), static_cast<float>(it.b * texels),
                           static_cast<float>(texels), static_cast<float>(it.level));
        // Morph toward the next coarser level over the last 30% before the parent's split
        // distance; where a coarser neighbour starts this node is fully morphed. The root
        // has no coarser level.
        const float end = it.level + 1 < levels ? lod * 2.0f * size : 0.0f;
        n.morph = glm::vec4(end * 0.7f, end, mm.x, mm.y);
    }
}

void TerrainRenderer::prepare(UniformRing& uniforms, const FrameInputs& in) {
    nodes_alloc_ = args_alloc_ = entries_alloc_ = cull_alloc_ = uniforms_alloc_ = {};
    node_count_ = 0;
    if (!active()) return;
    patch_data_ = patch_params_ = patch_normals_ = {};
    if (patch_pending_) {
        // This frame's band of new heights (written in record_cull), and the normals once the
        // last band is in: the rectangle widened by the horizon's reach (64 texels) + 1.
        const terrain::TerrainHeightfield& d = *active_.data;
        const std::uint32_t n = active_.samples;
        patch_ring_.begin_frame(in.frame_index);
        patch_columns_ = patch_rect_.z - patch_rect_.x;
        const std::uint32_t left = patch_rect_.w - patch_rect_.y - patch_row_;
        patch_rows_ = std::min<std::uint32_t>(left, static_cast<std::uint32_t>(kPatchBytes / (patch_columns_ * 4u)));
        patch_data_ = patch_ring_.allocate(std::size_t{patch_columns_} * patch_rows_ * sizeof(float));
        if (patch_data_) {
            auto* dst = static_cast<float*>(patch_data_.cpu);
            for (std::uint32_t j = 0; j < patch_rows_; ++j) {
                const float* src = d.heights.data() + std::size_t{patch_rect_.y + patch_row_ + j} * n + patch_rect_.x;
                std::memcpy(dst + std::size_t{j} * patch_columns_, src, patch_columns_ * sizeof(float));
            }
            GenParamsGpu g{};
            g.grid = glm::vec4(d.spacing, d.size, 0.0f, 0.0f);
            g.counts = glm::uvec4(0u, 0u, 0u, n);
            g.band = glm::uvec4(patch_rect_.y + patch_row_, patch_rows_, patch_rect_.x, patch_columns_);
            patch_params_ = uniforms.push(g);
            if (patch_rows_ == left) {
                const std::uint32_t reach = 65;
                const std::uint32_t x0 = patch_rect_.x > reach ? patch_rect_.x - reach : 0u;
                const std::uint32_t y0 = patch_rect_.y > reach ? patch_rect_.y - reach : 0u;
                const std::uint32_t x1 = std::min(patch_rect_.z + reach, n), y1 = std::min(patch_rect_.w + reach, n);
                patch_normal_columns_ = x1 - x0;
                patch_normal_rows_ = y1 - y0;
                g.band = glm::uvec4(y0, patch_normal_rows_, x0, patch_normal_columns_);
                patch_normals_ = uniforms.push(g);
            }
        }
    }
    ENGINE_PROFILE_SCOPE("Terrain node selection");
    node_ring_.begin_frame(in.frame_index);
    args_ring_.begin_frame(in.frame_index);
    entry_ring_.begin_frame(in.frame_index);
    const terrain::TerrainHeightfield& h = *active_.data;
    const glm::vec3 cam = in.camera - origin_;
    const float dy = std::max({0.0f, cam.y - h.max_height, h.min_height - cam.y});
    const glm::vec4 camera(cam, dy);
    if (!have_previous_ || in.reset_history) previous_camera_ = camera;

    nodes_alloc_ = node_ring_.allocate(kMaxNodes * sizeof(NodeGpu));
    if (!nodes_alloc_) return;
    select_nodes(cam, dy, static_cast<std::uint8_t*>(nodes_alloc_.cpu));
    if (node_count_ == 0) return;
    visible_estimate_ = 0;
    for (std::uint32_t i = 0; i < node_count_; ++i) {
        const NodeGpu& n = static_cast<const NodeGpu*>(nodes_alloc_.cpu)[i];
        const glm::vec3 lo = origin_ + glm::vec3(n.rect.x * h.spacing, n.morph.z, n.rect.y * h.spacing);
        const glm::vec3 hi = origin_ + glm::vec3((n.rect.x + n.rect.z) * h.spacing, n.morph.w, (n.rect.y + n.rect.z) * h.spacing);
        if (box_visible(in.planes, lo, hi)) ++visible_estimate_;
    }
    args_alloc_ = args_ring_.allocate(kSets * kArgsBytes);
    entries_alloc_ = entry_ring_.allocate(std::size_t{kSets} * node_count_ * sizeof(std::uint32_t));
    if (!args_alloc_ || !entries_alloc_) return;
    auto* args = static_cast<rhi::DrawIndexedIndirectArgs*>(args_alloc_.cpu);
    for (std::uint32_t s = 0; s < kSets; ++s) {
        args[s] = rhi::DrawIndexedIndirectArgs{base().grid_index_count_, 0u, 0u, 0, s * node_count_};
    }
    CullDataGpu c{};
    for (std::size_t i = 0; i < 6; ++i) c.planes[i] = in.planes[i];
    for (std::size_t i = 0; i < 4; ++i) c.cascade_view_proj[i] = in.cascade_view_proj[i];
    c.origin = glm::vec4(origin_, h.spacing);
    const bool shadows = in.shadows && desc_.casts_shadows;
    c.counts = glm::uvec4(node_count_, in.cascade_mask, (in.frustum_culling ? 1u : 0u) | (shadows ? 2u : 0u), node_count_);
    cull_alloc_ = uniforms.push(c);

    const terrain::TerrainMaterial& m = desc_.material;
    const float height = std::max(h.shape.height, 1.0f);
    TerrainUniformsGpu u{};
    u.origin = glm::vec4(origin_, h.spacing);
    u.size = glm::vec4(h.size, static_cast<float>(h.samples), 1.0f / h.size, height);
    u.camera = camera;
    u.prev_camera = previous_camera_;
    u.grid = glm::vec4(static_cast<float>(kGrid), 1.0f / static_cast<float>(kGrid),
                       std::clamp(m.texture_scale, 0.25f, 4.0f), in.time);
    const float rock = glm::radians(std::clamp(m.rock_slope, 5.0f, 85.0f));
    const float rock_blend = std::sin(rock) * glm::radians(std::clamp(m.rock_blend, 0.5f, 30.0f)) * 0.5f;
    u.material0 = glm::vec4(m.snow_height * height, std::max(m.snow_blend * height, 0.5f), std::cos(rock), rock_blend);
    u.material1 = glm::vec4(std::clamp(m.dirt_amount, 0.0f, 1.0f), h.min_height, h.max_height, std::max(m.beach_height, 0.0f));
    u.grass = glm::vec4(m.grass_tint, 0.0f);
    u.dirt = glm::vec4(m.dirt_tint, 0.0f);
    u.rock = glm::vec4(m.rock_tint, 0.0f);
    u.snow = glm::vec4(m.snow_tint, 0.0f);
    // Sun shadow mask (terrain shadows beyond the cascades): re-marched when the sun has moved
    // by more than a quarter of a degree or the heights changed.
    const glm::vec3 to_sun = -glm::normalize(in.sun_direction);
    sun_shadow_alloc_ = {};
    if (in.shadows && in.sun_shadow_mask && desc_.casts_shadows && sun_shadow_.valid() && to_sun.y > 0.0f) {
        const terrain::TerrainHeightfield& hf = *active_.data;
        SunShadowParamsGpu p{};
        p.sun = glm::vec4(to_sun, 0.03f);
        p.grid = glm::vec4(static_cast<float>(hf.samples), hf.spacing, static_cast<float>(kSunShadowSize), hf.size);
        sun_shadow_dispatch_ = glm::uvec2(kSunShadowSize);
        if (!sun_shadow_ready_ || glm::dot(to_sun, sun_shadow_dir_) < std::cos(glm::radians(0.25f))) {
            sun_shadow_alloc_ = uniforms.push(p);
            if (sun_shadow_alloc_) {
                sun_shadow_dir_ = to_sun;
                sun_shadow_ready_ = true;
                sun_patch_pending_ = false;
                sun_height_range_ = glm::vec2(hf.min_height, hf.max_height);
            }
        } else if (sun_patch_pending_) {
            // Run-time edit (README "Run-time erosion"): march again only the texels whose ray toward
            // the sun passes over the edited rectangle close enough to be shaded by it. Beyond
            // range / (rise - penumbra / 2) a ray is so high over every height the terrain had since
            // the last full march that it is fully lit there, before and after the edit.
            sun_height_range_ = glm::vec2(std::min(sun_height_range_.x, hf.min_height),
                                          std::max(sun_height_range_.y, hf.max_height));
            const float horizontal = glm::length(glm::vec2(to_sun.x, to_sun.z));
            const float rise = horizontal > 1e-4f ? to_sun.y / horizontal : 1e9f;
            const float range = sun_height_range_.y - sun_height_range_.x + hf.spacing;
            const float reach_m = rise > 0.5f * p.sun.w + 1e-3f ? range / (rise - 0.5f * p.sun.w) + 2.0f * hf.spacing : hf.size;
            const float reach = std::min(reach_m, hf.size) / hf.spacing;
            const glm::vec2 dir = horizontal > 1e-4f ? glm::vec2(to_sun.x, to_sun.z) / horizontal : glm::vec2(0.0f);
            // Heights texels the edit's bilinear lookups touch, padded by one.
            const glm::vec2 e0 = glm::vec2(sun_patch_rect_.x, sun_patch_rect_.y) - 2.0f;
            const glm::vec2 e1 = glm::vec2(sun_patch_rect_.z, sun_patch_rect_.w) + 1.0f;
            p.edit = glm::vec4(e0, e1);
            p.reach = glm::vec4(reach, 0.0f, 0.0f, 0.0f);
            // The rays that reach it start in the rectangle swept back along -dir by the reach.
            const glm::vec2 lo = glm::min(e0, e0 - dir * reach), hi = glm::max(e1, e1 - dir * reach);
            const float to_mask = static_cast<float>(kSunShadowSize) / (static_cast<float>(hf.samples) - 1.0f);
            const glm::ivec2 m0 = glm::clamp(glm::ivec2(glm::floor(lo * to_mask - 0.5f)) - 1, 0, static_cast<int>(kSunShadowSize) - 1);
            const glm::ivec2 m1 = glm::clamp(glm::ivec2(glm::ceil(hi * to_mask - 0.5f)) + 1, 0, static_cast<int>(kSunShadowSize) - 1);
            p.window = glm::uvec4(glm::uvec2(m0), glm::uvec2(m1 - m0) + 1u);
            sun_shadow_alloc_ = uniforms.push(p);
            if (sun_shadow_alloc_) {
                sun_shadow_dispatch_ = glm::uvec2(p.window.z, p.window.w);
                sun_patch_pending_ = false;
            }
        }
        u.sun_shadow.x = sun_shadow_ready_ ? 1.0f : 0.0f;
    }
    u.sun_shadow.y = active_.holes.valid() ? 1.0f : 0.0f;  // terrainHoles is bound (terrain_common.slang)
    u.lightmap = lightmap_;
    u.lightmap_info = lightmap_info_;
    if (water_wetness_.valid()) {
        u.water = water_rect_;
        u.water_size = water_size_;
    }
    uniforms_alloc_ = uniforms.push(u);
    previous_camera_ = camera;
    have_previous_ = true;
}

void TerrainRenderer::record_cull(rhi::CommandList& cmd, std::uint32_t timing_slot) {
    using S = rhi::ResourceState;
    if (patch_pending_ && patch_data_ && patch_params_ && active_.heights.valid()) {
        // Run-time edit (README "Run-time erosion"): a band of new heights, then the normals.
        cmd.barrier(active_.heights, S::ShaderRead, S::ShaderWrite);
        cmd.begin_compute_pass("Terrain height patch", rhi::kNoTiming);
        cmd.set_compute_pipeline(base().patch_pipeline_);
        cmd.set_uniform_buffer(0, patch_params_.buffer, patch_params_.offset);
        cmd.set_storage_buffer(8, patch_data_.buffer, patch_data_.offset);
        cmd.set_storage_texture(0, active_.heights);
        cmd.dispatch(groups_for(patch_columns_, 8), groups_for(patch_rows_, 8));
        cmd.end_compute_pass();
        cmd.barrier(active_.heights, S::ShaderWrite, S::ShaderRead);
        patch_row_ += patch_rows_;
        if (patch_normals_) {
            cmd.barrier(active_.normals, S::ShaderRead, S::ShaderWrite);
            cmd.begin_compute_pass("Terrain normals patch", rhi::kNoTiming);
            cmd.set_compute_pipeline(base().normals_pipeline_);
            cmd.set_uniform_buffer(0, patch_normals_.buffer, patch_normals_.offset);
            cmd.set_texture(0, active_.heights);
            cmd.set_storage_texture(1, active_.normals_mip0);
            cmd.dispatch(groups_for(patch_normal_columns_, 8), groups_for(patch_normal_rows_, 8));
            cmd.end_compute_pass();
            cmd.barrier(active_.normals, S::ShaderWrite, S::CopyDst);
            cmd.generate_mips(active_.normals);
            cmd.barrier(active_.normals, S::CopyDst, S::ShaderRead);
            patch_pending_ = false;
            // March the far shadows again around the edit (next frame's prepare).
            sun_patch_rect_ = sun_patch_pending_
                                  ? glm::uvec4(glm::min(glm::uvec2(sun_patch_rect_), glm::uvec2(patch_rect_)),
                                               glm::max(glm::uvec2(sun_patch_rect_.z, sun_patch_rect_.w),
                                                        glm::uvec2(patch_rect_.z, patch_rect_.w)))
                                  : patch_rect_;
            sun_patch_pending_ = true;
            ++patches_;
        }
        patch_data_ = patch_params_ = patch_normals_ = {};
    }
    if (!frame_ready()) return;
    ENGINE_PROFILE_SCOPE("Record terrain culling");
    cmd.buffer_barrier(args_alloc_.buffer, S::IndirectArgument, S::ShaderWrite);
    cmd.buffer_barrier(entries_alloc_.buffer, S::ShaderRead, S::ShaderWrite);
    cmd.begin_compute_pass("Terrain culling", timing_slot);
    cmd.set_compute_pipeline(base().cull_pipeline_);
    cmd.set_uniform_buffer(0, cull_alloc_.buffer, cull_alloc_.offset);
    cmd.set_storage_buffer(8, nodes_alloc_.buffer, nodes_alloc_.offset);
    cmd.set_storage_buffer(10, args_alloc_.buffer, args_alloc_.offset);
    cmd.set_storage_buffer(11, entries_alloc_.buffer, entries_alloc_.offset);
    cmd.dispatch(groups_for(node_count_, 64));
    cmd.end_compute_pass();
    cmd.buffer_barrier(args_alloc_.buffer, S::ShaderWrite, S::IndirectArgument);
    cmd.buffer_barrier(entries_alloc_.buffer, S::ShaderWrite, S::ShaderRead);
    if (sun_shadow_alloc_) {
        cmd.barrier(sun_shadow_, sun_shadow_written_ ? S::ShaderRead : S::Undefined, S::ShaderWrite);
        cmd.begin_compute_pass("Terrain sun shadow", rhi::kNoTiming);
        cmd.set_compute_pipeline(base().sun_shadow_pipeline_);
        cmd.set_uniform_buffer(1, sun_shadow_alloc_.buffer, sun_shadow_alloc_.offset);
        cmd.set_texture(0, active_.heights);
        cmd.set_storage_texture(2, sun_shadow_);
        cmd.dispatch(groups_for(sun_shadow_dispatch_.x, 8), groups_for(sun_shadow_dispatch_.y, 8));
        cmd.end_compute_pass();
        cmd.barrier(sun_shadow_, S::ShaderWrite, S::ShaderRead);
        sun_shadow_written_ = true;
    }
}

void TerrainRenderer::record_depth(rhi::CommandList& cmd, const UniformRing::Allocation& frame) {
    if (!frame_ready() || !frame) return;
    cmd.push_debug_group("Terrain");
    cmd.set_pipeline(base().depth_pipeline_);
    cmd.set_uniform_buffer(0, frame.buffer, frame.offset);
    cmd.set_uniform_buffer(1, uniforms_alloc_.buffer, uniforms_alloc_.offset);
    cmd.set_texture(0, active_.heights);
    cmd.set_texture(19, hole_texture());
    cmd.set_storage_buffer(8, nodes_alloc_.buffer, nodes_alloc_.offset);
    cmd.set_storage_buffer(9, entries_alloc_.buffer, entries_alloc_.offset);
    cmd.set_index_buffer(base().grid_indices_, rhi::IndexType::Uint16);
    cmd.draw_indexed_indirect(args_alloc_.buffer, args_alloc_.offset);
    cmd.pop_debug_group();
}

void TerrainRenderer::record_forward(rhi::CommandList& cmd, const UniformRing::Allocation& frame,
                                     const LightingBindings& l, bool ssr) {
    if (!frame_ready() || !frame) return;
    cmd.push_debug_group("Terrain");
    cmd.set_pipeline(ssr ? base().forward_ssr_pipeline_ : base().forward_pipeline_);
    cmd.set_uniform_buffer(0, frame.buffer, frame.offset);
    cmd.set_uniform_buffer(1, uniforms_alloc_.buffer, uniforms_alloc_.offset);
    cmd.set_texture(0, active_.heights);
    cmd.set_texture(19, hole_texture());
    cmd.set_texture(1, active_.normals);
    cmd.set_texture(2, base().layer_albedo_);
    cmd.set_texture(3, base().layer_detail_);
    cmd.set_texture(5, l.irradiance);
    cmd.set_texture(6, l.prefiltered);
    cmd.set_texture(7, l.brdf_lut);
    cmd.set_texture(8, l.shadow_map);
    cmd.set_texture(9, l.ssao);
    cmd.set_texture(10, l.ssao_depth);
    cmd.set_texture(11, l.fog);
    cmd.set_texture(12, l.contact);
    cmd.set_texture(14, l.cloud_shadow);
    if (sun_shadow_written_) cmd.set_texture(4, sun_shadow_);
    cmd.set_texture(13, l.probe_cubes);
    cmd.set_texture(15, l.probe_atlas);
    if (l.probes) cmd.set_uniform_buffer(5, l.probes.buffer, l.probes.offset);
    if (l.local_shadow_map.valid()) cmd.set_texture(18, l.local_shadow_map);
    if (l.local_shadows) cmd.set_uniform_buffer(6, l.local_shadows.buffer, l.local_shadows.offset);
    if (l.lightmap_irradiance.valid()) cmd.set_texture(16, l.lightmap_irradiance);
    if (l.lightmap_direction.valid()) cmd.set_texture(17, l.lightmap_direction);
    // Terrain water wetness (README "Terrain water"); without water any buffer (not read).
    if (water_wetness_.valid()) {
        cmd.set_storage_buffer(10, water_wetness_, 0);
    } else {
        cmd.set_storage_buffer(10, nodes_alloc_.buffer, nodes_alloc_.offset);
    }
    cmd.set_sampler(0, base().material_sampler_);
    cmd.set_sampler(1, l.linear_clamp);
    cmd.set_sampler(2, l.shadow);
    cmd.set_sampler(3, l.data);
    cmd.set_sampler(4, base().clamp_sampler_);
    cmd.set_storage_buffer(8, nodes_alloc_.buffer, nodes_alloc_.offset);
    cmd.set_storage_buffer(9, entries_alloc_.buffer, entries_alloc_.offset);
    cmd.set_index_buffer(base().grid_indices_, rhi::IndexType::Uint16);
    cmd.draw_indexed_indirect(args_alloc_.buffer, args_alloc_.offset);
    cmd.pop_debug_group();
}

void TerrainRenderer::record_shadow(rhi::CommandList& cmd, std::uint32_t cascade, const UniformRing::Allocation& pass,
                                    float depth_bias, float slope_bias) {
    if (!frame_ready() || !pass || !desc_.casts_shadows || cascade >= kSets - 1) return;
    cmd.set_pipeline(base().shadow_pipeline_);
    cmd.set_depth_bias(depth_bias, slope_bias, 0.0f);
    cmd.set_uniform_buffer(0, pass.buffer, pass.offset);
    cmd.set_uniform_buffer(1, uniforms_alloc_.buffer, uniforms_alloc_.offset);
    cmd.set_texture(0, active_.heights);
    cmd.set_texture(19, hole_texture());
    cmd.set_storage_buffer(8, nodes_alloc_.buffer, nodes_alloc_.offset);
    cmd.set_storage_buffer(9, entries_alloc_.buffer, entries_alloc_.offset);
    cmd.set_index_buffer(base().grid_indices_, rhi::IndexType::Uint16);
    cmd.draw_indexed_indirect(args_alloc_.buffer, args_alloc_.offset + (1 + cascade) * kArgsBytes);
}

}  // namespace engine
