#include "rendering/VegetationRenderer.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>

#include "core/Log.h"
#include "core/Profiler.h"
#include "rendering/DrawBatching.h"

namespace engine {
namespace {

constexpr std::size_t kArgsBytes = sizeof(rhi::DrawIndexedIndirectArgs);
constexpr std::uint32_t kListsPerLayer = VegetationRenderer::kLevels * VegetationRenderer::kSets;  // 25

// include/wind.slang WindParams.
struct WindGpu {
    glm::vec4 a, b;
};
// include/vegetation_common.slang VegetationUniforms.
struct UniformsGpu {
    glm::vec4 camera, prev_camera;
    WindGpu wind, prev_wind;
    glm::vec4 sun, grass0, grass1, grass2, grass3, grass_color, grass_tip, view;
};
// VegetationLayerData.
struct LayerGpu {
    glm::vec4 bounds, shape, fade, lod_errors;
    glm::uvec4 info, lists;
};
// vegetation_cull.slang VegetationCullData.
struct CullGpu {
    glm::vec4 planes[6];
    glm::mat4 cascade_view_proj[4];
    glm::vec4 camera, cascade_texel;
    glm::uvec4 flags;
    glm::mat4 view_proj;
    glm::vec4 hiz;
};
// grass_cull.slang GrassCullData.
struct GrassCullGpu {
    glm::vec4 planes[6];
    glm::vec4 camera, bands;
    glm::ivec4 grid;
    glm::uvec4 flags;
};
// grass.slang GrassShadowData.
struct GrassShadowGpu {
    glm::mat4 light_view_proj;
    glm::vec4 params;  // x distance (m) from the camera up to which blades cast
};
// impostor_bake.slang BakeParams.
struct BakeParamsGpu {
    glm::vec4 sphere;
    glm::uvec4 info;
};
static_assert(sizeof(UniformsGpu) % 16 == 0 && sizeof(LayerGpu) % 16 == 0 && sizeof(CullGpu) % 16 == 0);

std::uint32_t groups_for(std::uint32_t n, std::uint32_t g) { return (n + g - 1) / g; }

WindGpu pack_wind(const RenderWind& w) {
    const glm::vec2 d = wind::direction_vector(w.desc.direction);
    WindGpu g;
    g.a = glm::vec4(d, std::max(w.desc.speed, 0.0f), std::clamp(w.desc.gusts, 0.0f, 1.0f));
    g.b = glm::vec4(std::clamp(w.desc.gust_size, 5.0f, 1000.0f), std::clamp(w.desc.turbulence, 0.0f, 1.0f),
                    static_cast<float>(w.phase.gust), static_cast<float>(w.phase.swirl));
    return g;
}

// Grass: the share of the near blade density kept at distance d (grass.slang grassDensityShare).
constexpr float kGrassThinStart = 0.15f;  // fraction of the grass distance
constexpr float kGrassBand1 = 0.25f, kGrassBand2 = 0.5f;
float grass_share(float d, float distance) {
    const float start = kGrassThinStart * distance;
    return d <= start ? 1.0f : std::max(start / d, 0.06f);
}

}  // namespace

bool VegetationRenderer::init(rhi::Device& device, PipelineRegistry& r, const Formats& f) {
    ENGINE_PROFILE_FUNCTION();
    device_ = &device;
    const rhi::ShaderLibraryHandle mesh = r.load(device, "vegetation");
    const rhi::ShaderLibraryHandle shadow = r.load(device, "vegetation_shadow");
    const rhi::ShaderLibraryHandle imp = r.load(device, "impostor");
    const rhi::ShaderLibraryHandle grass = r.load(device, "grass");
    const rhi::ShaderLibraryHandle cull = r.load(device, "vegetation_cull");
    const rhi::ShaderLibraryHandle grass_cull = r.load(device, "grass_cull");
    const rhi::ShaderLibraryHandle bake = r.load(device, "impostor_bake", false);
    if (!mesh.valid() || !shadow.valid() || !imp.valid() || !grass.valid() || !cull.valid() || !grass_cull.valid() ||
        !bake.valid()) {
        return false;
    }
    // The scene's mesh vertex layout (assets/GltfLoader.h MeshVertex, 48 bytes).
    rhi::VertexLayout layout;
    layout.buffer_count = 1;
    layout.buffers[0] = {48, rhi::VertexStepRate::PerVertex};
    layout.attribute_count = 4;
    layout.attributes[0] = {0, 0, rhi::Format::RGB32Float, 0};
    layout.attributes[1] = {1, 0, rhi::Format::RGB32Float, 12};
    layout.attributes[2] = {2, 0, rhi::Format::RGBA32Float, 24};
    layout.attributes[3] = {3, 0, rhi::Format::RG32Float, 40};
    rhi::VertexLayout shadow_layout;
    shadow_layout.buffer_count = 1;
    shadow_layout.buffers[0] = {48, rhi::VertexStepRate::PerVertex};
    shadow_layout.attribute_count = 2;
    shadow_layout.attributes[0] = {0, 0, rhi::Format::RGB32Float, 0};
    shadow_layout.attributes[1] = {1, 0, rhi::Format::RG32Float, 40};

    bool ok = true;
    const std::array<rhi::CullMode, 2> culls = {rhi::CullMode::Back, rhi::CullMode::None};
    for (std::size_t c = 0; c < 2; ++c) {
        rhi::GraphicsPipelineDesc d;
        d.debug_name = c == 0 ? "Vegetation depth prepass" : "Vegetation depth prepass (two-sided)";
        d.vertex = {mesh, "vegMeshVertex"};
        d.fragment = {mesh, "vegMeshDepth"};
        d.vertex_layout = layout;
        d.cull_mode = culls[c];
        d.depth = {true, true, rhi::CompareOp::GreaterEqual};
        d.depth_format = f.depth;
        ok = r.add(device, d, mesh_depth_[c]) && ok;
        rhi::GraphicsPipelineDesc p = d;
        p.debug_name = c == 0 ? "Vegetation forward" : "Vegetation forward (two-sided)";
        p.fragment = {mesh, "vegMeshForward"};
        p.depth = {true, false, rhi::CompareOp::Equal};
        p.color_count = 2;
        p.color_formats[0] = f.hdr;
        p.color_formats[1] = f.motion;
        ok = r.add(device, p, mesh_forward_[c]) && ok;
        p.debug_name = c == 0 ? "Vegetation forward (SSR)" : "Vegetation forward (two-sided, SSR)";
        p.fragment = {mesh, "vegMeshForwardSsr"};
        p.color_count = 4;
        p.color_formats[2] = f.ssr_normal;
        p.color_formats[3] = f.ssr_reflection;
        ok = r.add(device, p, mesh_forward_ssr_[c]) && ok;
    }
    {
        rhi::GraphicsPipelineDesc d;
        d.debug_name = "Vegetation shadow";
        d.vertex = {shadow, "vegShadowVertex"};
        d.vertex_layout = shadow_layout;
        d.cull_mode = rhi::CullMode::None;
        d.depth = {true, true, rhi::CompareOp::GreaterEqual};
        d.depth_bias = true;
        d.depth_format = f.shadow;
        ok = r.add(device, d, mesh_shadow_) && ok;
        d.debug_name = "Vegetation shadow (alpha test)";
        d.fragment = {shadow, "vegShadowMasked"};
        ok = r.add(device, d, mesh_shadow_masked_) && ok;
        rhi::GraphicsPipelineDesc s;
        s.debug_name = "Impostor shadow";
        s.vertex = {shadow, "impostorShadowVertex"};
        s.fragment = {shadow, "impostorShadowFragment"};
        s.cull_mode = rhi::CullMode::None;
        s.depth = {true, true, rhi::CompareOp::GreaterEqual};
        s.depth_bias = true;
        s.depth_format = f.shadow;
        ok = r.add(device, s, impostor_shadow_) && ok;
    }
    {
        rhi::GraphicsPipelineDesc d;
        d.debug_name = "Impostor depth prepass";
        d.vertex = {imp, "impostorVertex"};
        d.fragment = {imp, "impostorDepth"};
        d.cull_mode = rhi::CullMode::None;
        d.depth = {true, true, rhi::CompareOp::GreaterEqual};
        d.depth_format = f.depth;
        ok = r.add(device, d, impostor_depth_) && ok;
        rhi::GraphicsPipelineDesc p = d;
        p.debug_name = "Impostor forward";
        p.fragment = {imp, "impostorForward"};
        p.depth = {true, false, rhi::CompareOp::Equal};
        p.color_count = 2;
        p.color_formats[0] = f.hdr;
        p.color_formats[1] = f.motion;
        ok = r.add(device, p, impostor_forward_) && ok;
        p.debug_name = "Impostor forward (SSR)";
        p.fragment = {imp, "impostorForwardSsr"};
        p.color_count = 4;
        p.color_formats[2] = f.ssr_normal;
        p.color_formats[3] = f.ssr_reflection;
        ok = r.add(device, p, impostor_forward_ssr_) && ok;
    }
    {
        rhi::GraphicsPipelineDesc d;
        d.debug_name = "Grass depth prepass";
        d.vertex = {grass, "grassVertex"};
        d.cull_mode = rhi::CullMode::None;
        d.depth = {true, true, rhi::CompareOp::GreaterEqual};
        d.depth_format = f.depth;
        ok = r.add(device, d, grass_depth_) && ok;
        rhi::GraphicsPipelineDesc p = d;
        p.debug_name = "Grass forward";
        p.fragment = {grass, "grassForward"};
        p.depth = {true, false, rhi::CompareOp::Equal};
        p.color_count = 2;
        p.color_formats[0] = f.hdr;
        p.color_formats[1] = f.motion;
        ok = r.add(device, p, grass_forward_) && ok;
        p.debug_name = "Grass forward (SSR)";
        p.fragment = {grass, "grassForwardSsr"};
        p.color_count = 4;
        p.color_formats[2] = f.ssr_normal;
        p.color_formats[3] = f.ssr_reflection;
        ok = r.add(device, p, grass_forward_ssr_) && ok;
        rhi::GraphicsPipelineDesc s;
        s.debug_name = "Grass shadow";
        s.vertex = {grass, "grassShadowVertex"};
        s.cull_mode = rhi::CullMode::None;
        s.depth = {true, true, rhi::CompareOp::GreaterEqual};
        s.depth_bias = true;
        s.depth_format = f.shadow;
        ok = r.add(device, s, grass_shadow_) && ok;
    }
    {
        rhi::GraphicsPipelineDesc d;
        d.debug_name = "Impostor bake";
        d.vertex = {bake, "bakeVertex"};
        d.fragment = {bake, "bakeFragment"};
        d.vertex_layout = layout;
        d.cull_mode = rhi::CullMode::None;
        d.depth = {true, true, rhi::CompareOp::GreaterEqual};
        d.depth_format = rhi::Format::D32Float;
        d.color_count = 2;
        d.color_formats[0] = rhi::Format::RGBA8Srgb;
        d.color_formats[1] = rhi::Format::RGBA8Unorm;
        ok = r.add(device, d, bake_pipeline_) && ok;
        rhi::GraphicsPipelineDesc p;
        p.debug_name = "Impostor dilation";
        p.vertex = {bake, "dilateVertex"};
        p.fragment = {bake, "dilateFragment"};
        p.cull_mode = rhi::CullMode::None;
        p.color_count = 2;
        p.color_formats[0] = rhi::Format::RGBA8Srgb;
        p.color_formats[1] = rhi::Format::RGBA8Unorm;
        ok = r.add(device, p, dilate_pipeline_) && ok;
    }
    {
        rhi::ComputePipelineDesc c;
        c.thread_group_size = {64, 1, 1};
        c.compute = {cull, "vegetationCull"};
        c.debug_name = "Vegetation culling";
        ok = r.add(device, c, cull_pipeline_) && ok;
        c.compute = {cull, "vegetationArgs"};
        c.debug_name = "Vegetation draw arguments";
        ok = r.add(device, c, args_pipeline_) && ok;
        c.compute = {grass_cull, "grassCullTiles"};
        c.debug_name = "Grass tile culling";
        ok = r.add(device, c, grass_cull_pipeline_) && ok;
    }
    if (!ok) return false;

    // Index buffers: the impostor quad (vertex id bits: x, y), and kMaxBladesPerTile blades of
    // 7 vertices (pairs at 0, 1/3, 2/3 of the height, then the tip), 5 triangles each.
    const std::array<std::uint16_t, 6> quad = {0, 1, 2, 2, 1, 3};
    rhi::BufferDesc bd;
    bd.size = sizeof(quad);
    bd.usage = rhi::BufferUsage::Index;
    bd.debug_name = "Impostor quad indices";
    quad_indices_ = device.create_buffer(bd, quad.data());
    std::vector<std::uint16_t> blades;
    blades.reserve(std::size_t{kMaxBladesPerTile} * (15 + 9 + 3));
    const std::array<std::vector<std::uint16_t>, kGrassLods> patterns = {
        std::vector<std::uint16_t>{0, 1, 2, 2, 1, 3, 2, 3, 4, 4, 3, 5, 4, 5, 6},
        std::vector<std::uint16_t>{0, 1, 2, 2, 1, 3, 2, 3, 4}, std::vector<std::uint16_t>{0, 1, 2}};
    for (std::uint32_t lod = 0; lod < kGrassLods; ++lod) {
        blade_first_index_[lod] = static_cast<std::uint32_t>(blades.size());
        for (std::uint32_t b = 0; b < kMaxBladesPerTile; ++b) {
            const auto v = static_cast<std::uint16_t>(b * kBladeVertices[lod]);
            for (std::uint16_t i : patterns[lod]) blades.push_back(static_cast<std::uint16_t>(v + i));
        }
    }
    bd.size = blades.size() * sizeof(std::uint16_t);
    bd.debug_name = "Grass blade indices";
    blade_indices_ = device.create_buffer(bd, blades.data());

    rhi::SamplerDesc sd;
    sd.max_anisotropy = 4.0f;
    sd.debug_name = "Vegetation material sampler";
    material_sampler_ = device.create_sampler(sd);
    rhi::SamplerDesc as;
    as.address_u = as.address_v = as.address_w = rhi::AddressMode::ClampToEdge;
    as.debug_name = "Impostor atlas sampler";
    atlas_sampler_ = device.create_sampler(as);
    rhi::SamplerDesc bs;
    bs.debug_name = "Impostor bake sampler";
    bake_sampler_ = device.create_sampler(bs);

    const rhi::BufferUsage storage = rhi::BufferUsage::Storage;
    if (!quad_indices_.valid() || !blade_indices_.valid() || !material_sampler_.valid() || !atlas_sampler_.valid() ||
        !bake_sampler_.valid() ||
        !args_ring_.init(device, 64 * 1024, "Vegetation draw arguments", storage | rhi::BufferUsage::Indirect) ||
        !counter_ring_.init(device, 16 * 1024, "Vegetation list counters", storage) ||
        !entry_ring_.init(device, 64 * 1024, "Vegetation visible instances", storage) ||
        !grass_args_ring_.init(device, 1024, "Grass draw arguments", storage | rhi::BufferUsage::Indirect) ||
        !grass_entry_ring_.init(device, 64 * 1024, "Grass visible tiles", storage)) {
        return false;
    }
    return true;
}

void VegetationRenderer::destroy(rhi::Device& device, Impostor& im) {
    if (im.albedo.valid()) device.destroy(im.albedo);
    if (im.normal.valid()) device.destroy(im.normal);
    im.albedo = im.normal = {};
}

void VegetationRenderer::shutdown(rhi::Device& device) {
    if (device_ == nullptr) return;
    if (enabled_) {
        ENGINE_LOG_INFO("Vegetation, last counted frame: {} meshes and {} impostors in the main view ({}), {} shadow "
                        "casters, {} grass tiles",
                        stats_.meshes, stats_.impostors, late_cull_alloc_ ? "Hi-Z occlusion" : "frustum only",
                        stats_.shadow_casters, stats_.grass_tiles);
    }
    cancel_bakes(device);
    for (auto& im : impostors_) destroy(device, *im);
    impostors_.clear();
    auto release = [&](auto& h) {
        if (h.valid()) device.destroy(h);
        h = {};
    };
    release(instances_);
    release(staged_instances_);
    release(draw_lists_);
    release(quad_indices_);
    release(blade_indices_);
    release(material_sampler_);
    release(atlas_sampler_);
    release(bake_sampler_);
    args_ring_.shutdown(device);
    counter_ring_.shutdown(device);
    entry_ring_.shutdown(device);
    grass_args_ring_.shutdown(device);
    grass_entry_ring_.shutdown(device);
    layers_.clear();
    draws_.clear();
    device_ = nullptr;
}

// ---- Scene upload -----------------------------------------------------------------------------

void VegetationRenderer::begin_upload(rhi::Device& device, UploadQueue& queue, const RenderVegetation& v,
                                      std::uint32_t owner) {
    std::size_t total = 0;
    for (const RenderVegetationLayer& l : v.layers) total += l.instances ? l.instances->size() : 0;
    const bool wanted = v.enabled && total > 0;
    if (wanted && instances_.valid() && instances_version_ == v.version) {
        if (staged_owner_ != 0) queue.cancel(staged_owner_);
        if (staged_instances_.valid()) device.destroy(staged_instances_);
        staged_instances_ = {};
        staged_owner_ = 0;
        return;
    }
    if (wanted && staged_owner_ != 0 && staged_version_ == v.version) return;  // in progress
    if (staged_owner_ != 0) queue.cancel(staged_owner_);
    if (staged_instances_.valid()) device.destroy(staged_instances_);
    staged_instances_ = {};
    staged_owner_ = 0;
    staged_data_.clear();
    if (!wanted) return;
    total = std::min<std::size_t>(total, vegetation::kMaxInstances);
    staged_data_.reserve(total);
    for (const RenderVegetationLayer& l : v.layers) {
        if (!l.instances) continue;
        const std::size_t n = std::min(l.instances->size(), total - staged_data_.size());
        staged_data_.insert(staged_data_.end(), l.instances->begin(), l.instances->begin() + static_cast<std::ptrdiff_t>(n));
    }
    rhi::BufferDesc bd;
    bd.size = staged_data_.size() * sizeof(vegetation::Instance);
    bd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::CopyDst;
    bd.debug_name = "Vegetation instances";
    staged_instances_ = device.create_buffer(bd);
    if (!staged_instances_.valid()) {
        ENGINE_LOG_ERROR("Vegetation: the instance buffer ({} instances) could not be created; no vegetation is drawn",
                         staged_data_.size());
        staged_data_.clear();
        return;
    }
    queue.enqueue_buffer(owner, staged_instances_, staged_data_.data(), bd.size);
    staged_owner_ = owner;
    staged_version_ = v.version;
    ENGINE_LOG_INFO("Vegetation upload started: {} instances ({:.1f} MB)", staged_data_.size(),
                    static_cast<double>(bd.size) / (1024.0 * 1024.0));
}

VegetationRenderer::Impostor* VegetationRenderer::find_impostor(const std::filesystem::path& path, std::uint64_t version,
                                                                const vegetation::ImpostorDesc& d) {
    for (auto& im : impostors_) {
        if (im->path == path && im->version == version && im->frames == d.frames && im->resolution == d.resolution &&
            im->hemisphere == d.hemisphere) {
            return im.get();
        }
    }
    return nullptr;
}

void VegetationRenderer::begin_bakes(rhi::Device& device, const RenderVegetation& v, const ModelLookup& models) {
    if (!v.enabled) return;
    using U = rhi::TextureUsage;
    for (const RenderVegetationLayer& l : v.layers) {
        if (!l.desc.impostor.enabled || l.model == kInvalidRenderModel || !l.instances || l.instances->empty()) continue;
        const ModelView* m = models(l.model);
        if (m == nullptr || m->items.empty()) continue;
        const vegetation::ImpostorDesc& d = l.desc.impostor;
        if (find_impostor(m->path, m->version, d) != nullptr) continue;
        const bool queued = std::any_of(bakes_.begin(), bakes_.end(), [&](const Bake& b) {
            return b.im->path == m->path && b.im->version == m->version && b.im->frames == d.frames &&
                   b.im->resolution == d.resolution && b.im->hemisphere == d.hemisphere;
        });
        if (queued) continue;
        Bake b;
        b.model = *m;
        b.frames = std::clamp(d.frames, 4u, 16u);
        b.res = std::clamp(d.resolution, 32u, 512u);
        // Mips down to 8 texels per frame: coarser ones would blend neighbouring frames.
        b.mips = std::max(1u, static_cast<std::uint32_t>(std::log2(static_cast<float>(b.res))) - 2u);
        const std::uint32_t size = b.frames * b.res;
        auto make = [&](rhi::Format format, rhi::TextureUsage usage, std::uint32_t mip_levels, std::string_view name) {
            rhi::TextureDesc td;
            td.width = td.height = size;
            td.format = format;
            td.usage = usage;
            td.mip_levels = mip_levels;
            td.debug_name = name;
            return device.create_texture(td);
        };
        b.im = std::make_unique<Impostor>();
        b.im->path = m->path;
        b.im->version = m->version;
        b.im->frames = d.frames;  // the requested values: the cache key
        b.im->resolution = d.resolution;
        b.im->hemisphere = d.hemisphere;
        b.im->center = 0.5f * (m->bounds_min + m->bounds_max);
        b.im->radius = std::max(0.5f * glm::length(m->bounds_max - m->bounds_min), 1e-3f) * 1.01f;
        b.raw_albedo = make(rhi::Format::RGBA8Srgb, U::RenderTarget | U::Sampled, 1, "Impostor bake albedo");
        b.raw_normal = make(rhi::Format::RGBA8Unorm, U::RenderTarget | U::Sampled, 1, "Impostor bake normal");
        b.depth = make(rhi::Format::D32Float, U::DepthStencil, 1, "Impostor bake depth");
        b.im->albedo = make(rhi::Format::RGBA8Srgb, U::RenderTarget | U::Sampled, b.mips, "Impostor albedo atlas");
        b.im->normal = make(rhi::Format::RGBA8Unorm, U::RenderTarget | U::Sampled, b.mips, "Impostor normal atlas");
        if (b.im->albedo.valid() && b.im->normal.valid()) {
            rhi::TextureViewDesc tv;
            tv.texture = b.im->albedo;
            tv.debug_name = "Impostor albedo atlas mip 0";
            b.albedo0 = device.create_texture_view(tv);
            tv.texture = b.im->normal;
            tv.debug_name = "Impostor normal atlas mip 0";
            b.normal0 = device.create_texture_view(tv);
        }
        for (const ModelView::Item& it : m->items) b.triangles += it.index_count[0] / 3;
        if (!b.raw_albedo.valid() || !b.raw_normal.valid() || !b.depth.valid() || !b.albedo0.valid() || !b.normal0.valid()) {
            ENGINE_LOG_ERROR("Impostor of {}: bake resources could not be created; far instances use the meshes", m->label);
            release_bake(device, b);
            destroy(device, *b.im);
            continue;
        }
        bakes_.push_back(std::move(b));
    }
}

void VegetationRenderer::release_bake(rhi::Device& device, Bake& b) {
    for (rhi::TextureHandle* t : {&b.albedo0, &b.normal0, &b.raw_albedo, &b.raw_normal, &b.depth}) {
        if (t->valid()) device.destroy(*t);  // the RHI keeps them until the background work finished
        *t = {};
    }
}

void VegetationRenderer::cancel_bakes(rhi::Device& device) {
    for (Bake& b : bakes_) {
        release_bake(device, b);
        destroy(device, *b.im);
    }
    bakes_.clear();
}

void VegetationRenderer::record_bakes(rhi::Device& device, UploadQueue& queue, double gpu_ms) {
    ENGINE_PROFILE_FUNCTION();
    using S = rhi::ResourceState;
    // GPU cost of one triangle in one view (M3 Pro, measured: the example's three models).
    constexpr double kNsPerTriangleView = 3.0;
    double budget_ns = gpu_ms < 0.0 ? 1e18 : gpu_ms * 1e6;
    while (!bakes_.empty()) {
        Bake& b = bakes_.front();
        const std::uint32_t views = b.frames * b.frames;
        const double per_view = std::max(static_cast<double>(b.triangles), 1.0) * kNsPerTriangleView;
        std::uint32_t count = views - b.next_view;
        if (gpu_ms >= 0.0) {
            const auto fit = static_cast<std::uint32_t>(budget_ns / per_view);
            if (fit == 0 && b.next_view > 0) return;  // next frame (at least one view per call)
            count = std::clamp<std::uint32_t>(fit, 1u, count);
        }
        UploadQueue::Span params;
        if (!queue.allocate(sizeof(BakeParamsGpu), params)) return;  // staging ring full: next frame
        BakeParamsGpu p{};
        p.sphere = glm::vec4(b.im->center, b.im->radius);
        p.info = glm::uvec4(b.frames, b.im->hemisphere ? 1u : 0u, b.res, b.next_view);
        std::memcpy(params.data, &p, sizeof(p));
        rhi::CommandList& cmd = queue.commands();
        cmd.push_debug_group("Impostor bake");
        const bool first = b.next_view == 0;
        if (first) {
            cmd.barrier(b.raw_albedo, S::Undefined, S::RenderTarget);
            cmd.barrier(b.raw_normal, S::Undefined, S::RenderTarget);
            cmd.barrier(b.depth, S::Undefined, S::DepthWrite);
        }
        rhi::RenderPassDesc pass;
        pass.label = "Impostor bake";
        pass.color_count = 2;
        const rhi::LoadOp load = first ? rhi::LoadOp::Clear : rhi::LoadOp::Load;
        pass.colors[0] = {b.raw_albedo, load, rhi::StoreOp::Store, {0.0f, 0.0f, 0.0f, 0.0f}};
        pass.colors[1] = {b.raw_normal, load, rhi::StoreOp::Store, {0.5f, 0.5f, 0.5f, 0.0f}};
        const bool last = b.next_view + count >= views;
        pass.depth = {b.depth, load, last ? rhi::StoreOp::DontCare : rhi::StoreOp::Store, 0.0f};
        cmd.begin_render_pass(pass);
        cmd.set_pipeline(bake_pipeline_);
        cmd.set_uniform_buffer(0, params.buffer, params.offset);
        cmd.set_vertex_buffer(0, b.model.vertex_buffer);
        cmd.set_index_buffer(b.model.index_buffer, rhi::IndexType::Uint32);
        cmd.set_sampler(0, bake_sampler_);
        for (const ModelView::Item& it : b.model.items) {
            const ModelView::Material& m = b.model.materials[it.material];
            cmd.set_uniform_buffer(1, b.model.material_buffer, m.uniform_offset);
            cmd.set_texture(0, m.base_color);
            cmd.set_texture(1, m.metallic_roughness);
            cmd.set_texture(2, m.normal);
            cmd.draw_indexed(it.index_count[0], count, it.first_index[0], 0, 0);  // views next_view.. (info.w)
        }
        cmd.end_render_pass();
        b.next_view += count;
        budget_ns -= per_view * count;
        if (last) {
            cmd.barrier(b.raw_albedo, S::RenderTarget, S::ShaderRead);
            cmd.barrier(b.raw_normal, S::RenderTarget, S::ShaderRead);
            cmd.barrier(b.im->albedo, S::Undefined, S::RenderTarget);
            cmd.barrier(b.im->normal, S::Undefined, S::RenderTarget);
            rhi::RenderPassDesc dil;
            dil.label = "Impostor dilation";
            dil.color_count = 2;
            dil.colors[0] = {b.albedo0, rhi::LoadOp::DontCare, rhi::StoreOp::Store, {}};
            dil.colors[1] = {b.normal0, rhi::LoadOp::DontCare, rhi::StoreOp::Store, {}};
            cmd.begin_render_pass(dil);
            cmd.set_pipeline(dilate_pipeline_);
            cmd.set_uniform_buffer(0, params.buffer, params.offset);
            cmd.set_texture(0, b.raw_albedo);
            cmd.set_texture(1, b.raw_normal);
            cmd.draw(3);
            cmd.end_render_pass();
            for (rhi::TextureHandle t : {b.im->albedo, b.im->normal}) {
                cmd.barrier(t, S::RenderTarget, S::CopyDst);
                if (b.mips > 1) cmd.generate_mips(t);
                cmd.barrier(t, S::CopyDst, S::ShaderRead);
            }
        }
        cmd.pop_debug_group();
        if (!last) {
            if (gpu_ms >= 0.0) return;  // the rest in later frames
            continue;
        }
        const std::uint32_t size = b.frames * b.res;
        b.im->bytes = static_cast<std::uint64_t>(size) * size * 4 * 2 * 4 / 3;
        ENGINE_LOG_INFO("Impostor of {}: {}x{} views of {} px ({}x{} atlas, {} mips), {} triangles per view, {:.1f} MB",
                        b.model.label, b.frames, b.frames, b.res, size, size, b.mips, b.triangles,
                        static_cast<double>(b.im->bytes) / (1024.0 * 1024.0));
        release_bake(device, b);
        impostors_.push_back(std::move(b.im));
        bakes_.erase(bakes_.begin());
        if (budget_ns <= 0.0) return;
    }
}

void VegetationRenderer::commit(rhi::Device& device, const RenderVegetation& v, const ModelLookup& models,
                                bool terrain) {
    ENGINE_PROFILE_FUNCTION();
    if (staged_instances_.valid() && staged_version_ == v.version) {
        if (instances_.valid()) device.destroy(instances_);
        instances_ = staged_instances_;
        instances_version_ = staged_version_;
        staged_instances_ = {};
        staged_owner_ = 0;
        staged_data_ = {};
    }
    enabled_ = v.enabled;
    terrain_ = terrain;
    grass_ = v.grass;
    grass_on_ = v.enabled && v.grass.enabled && terrain;
    has_sea_ = v.has_sea;
    sea_level_ = v.sea_level;
    layers_.clear();
    draws_.clear();
    args_template_.clear();
    have_previous_ = false;
    for (auto& im : impostors_) im->used = false;
    const bool have_instances = instances_.valid() && instances_version_ == v.version;
    std::uint32_t offset = 0;
    entries_total_ = 0;
    bounds_min_ = glm::vec3(1e30f);
    bounds_max_ = glm::vec3(-1e30f);
    for (const RenderVegetationLayer& rl : v.layers) {
        const auto count = static_cast<std::uint32_t>(rl.instances ? rl.instances->size() : 0u);
        const std::uint32_t first = offset;
        offset += count;
        if (!v.enabled || !have_instances || count == 0 || first + count > vegetation::kMaxInstances) continue;
        const ModelView* m = rl.model == kInvalidRenderModel ? nullptr : models(rl.model);
        if (m == nullptr || m->items.empty()) continue;
        Layer L;
        L.desc = rl.desc;
        L.model = *m;
        if (rl.desc.impostor.enabled) {
            // Foliage cards (alpha-tested items) keep their full mesh: simplification removes whole
            // cards (a pine becomes a bare trunk), and the impostor takes over further out anyway.
            for (ModelView::Item& it : L.model.items) {
                if (!it.masked) continue;
                it.lod_count = 1;
                it.first_index.fill(it.first_index[0]);
                it.index_count.fill(it.index_count[0]);
            }
        }
        L.first_instance = first;
        L.count = count;
        const glm::vec3 c = 0.5f * (m->bounds_min + m->bounds_max);
        L.bounds = glm::vec4(c, std::max(0.5f * glm::length(m->bounds_max - m->bounds_min), 1e-3f));
        L.casts_shadows = rl.desc.casts_shadows;
        if (rl.desc.impostor.enabled) {
            Impostor* im = find_impostor(m->path, m->version, rl.desc.impostor);
            if (im != nullptr) {
                im->used = true;
                L.impostor = im;
                const float height = std::max(m->bounds_max.y - m->bounds_min.y, 0.1f) * 0.5f * (rl.desc.scale.x + rl.desc.scale.y);
                const float end = rl.desc.impostor.distance > 0.0f ? rl.desc.impostor.distance : std::max(40.0f, 12.0f * height);
                L.fade_end = end;
                L.fade_start = end * 0.85f;
            }
        }
        // Compact lists (vegetation_cull.slang appendInstance): the levels it has, the shadow sets
        // when it casts shadows. A max distance bounds what any list can hold: the instances
        // within it at twice the layer's mean density (groves), plus slack.
        L.capacity = count;
        if (rl.desc.max_distance > 0.0f) {
            const float r = rl.desc.max_distance + L.bounds.w * rl.desc.scale.y;
            const double area = 3.14159265 * static_cast<double>(r) * r;
            const auto bound = static_cast<std::uint32_t>(area * rl.desc.density * 2.5) + 1024u;
            L.capacity = std::min(count, bound);
        }
        L.list_count = (L.model.lod_count + (L.impostor != nullptr ? 1u : 0u)) * (L.casts_shadows ? kSets : 1u);
        L.entries_base = entries_total_;
        entries_total_ += L.capacity * L.list_count;
        for (const vegetation::Instance& inst : *rl.instances) {
            bounds_min_ = glm::min(bounds_min_, inst.position);
            bounds_max_ = glm::max(bounds_max_, inst.position + glm::vec3(0.0f, (m->bounds_max.y) * inst.scale, 0.0f));
        }
        ENGINE_LOG_INFO("Vegetation layer \"{}\": {} instances of {} ({} LODs, errors {:.3f} {:.3f} {:.3f} {:.3f} m), impostor "
                        "{}",
                        L.desc.name, count, m->label, m->lod_count, m->lod_errors[0], m->lod_errors[1], m->lod_errors[2],
                        m->lod_errors[3],
                        L.impostor != nullptr ? std::format("from {:.0f} m (cross-fade from {:.0f} m)", L.fade_end, L.fade_start)
                                              : std::string("none"));
        layers_.push_back(std::move(L));
    }
    // Impostors no scene layer uses any more (the RHI keeps them for frames in flight).
    for (auto& im : impostors_) {
        if (!im->used) destroy(device, *im);
    }
    std::erase_if(impostors_, [](const std::unique_ptr<Impostor>& im) { return !im->albedo.valid(); });

    // The draw table, set-major: each set's draws are layer, level, item (then the impostor).
    std::vector<glm::uvec2> lists;  // per draw: counter index, list capacity
    auto first_entry = [](const Layer& L, std::uint32_t level, std::uint32_t set) {
        const std::uint32_t slot = level == kImpostorLevel ? L.model.lod_count : level;
        return L.entries_base + (slot * (L.casts_shadows ? kSets : 1u) + set) * L.capacity;
    };
    for (std::uint32_t s = 0; s < kSets; ++s) {
        set_first_[s] = static_cast<std::uint32_t>(draws_.size());
        for (std::uint32_t li = 0; li < layers_.size(); ++li) {
            const Layer& L = layers_[li];
            if (s > 0 && !L.casts_shadows) continue;
            for (std::uint32_t level = 0; level < L.model.lod_count; ++level) {
                for (std::uint32_t i = 0; i < L.model.items.size(); ++i) {
                    const ModelView::Item& it = L.model.items[i];
                    const std::uint32_t l = std::min(level, it.lod_count - 1);
                    draws_.push_back({li, level, i, s});
                    args_template_.push_back(
                        rhi::DrawIndexedIndirectArgs{it.index_count[l], 0u, it.first_index[l], 0, first_entry(L, level, s)});
                    lists.emplace_back(li * kListsPerLayer + level * kSets + s, L.capacity);
                }
            }
            if (L.impostor != nullptr) {
                draws_.push_back({li, kImpostorLevel, 0, s});
                args_template_.push_back(rhi::DrawIndexedIndirectArgs{6u, 0u, 0u, 0, first_entry(L, kImpostorLevel, s)});
                lists.emplace_back(li * kListsPerLayer + kImpostorLevel * kSets + s, L.capacity);
            }
        }
    }
    set_first_[kSets] = static_cast<std::uint32_t>(draws_.size());
    if (draw_lists_.valid()) device.destroy(draw_lists_);
    draw_lists_ = {};
    if (!lists.empty()) {
        rhi::BufferDesc bd;
        bd.size = lists.size() * sizeof(glm::uvec2);
        bd.usage = rhi::BufferUsage::Storage;
        bd.debug_name = "Vegetation draw lists";
        draw_lists_ = device.create_buffer(bd, lists.data());
    }
    // Per-frame rings sized for this scene (load time).
    const std::size_t args_bytes = draws_.size() * kArgsBytes + 256;
    if (args_bytes > args_ring_.capacity_per_frame()) args_ring_.resize(device, args_bytes * 2);
    const std::size_t counter_bytes = layers_.size() * kListsPerLayer * sizeof(std::uint32_t) + 256;
    if (counter_bytes > counter_ring_.capacity_per_frame()) counter_ring_.resize(device, counter_bytes * 2);
    const std::size_t entry_bytes = std::size_t{entries_total_} * sizeof(std::uint32_t) + 256;
    if (entry_bytes > entry_ring_.capacity_per_frame()) entry_ring_.resize(device, entry_bytes + entry_bytes / 4);
    layer_allocs_.assign(layers_.size() * (kLevels + 1), {});
    readback_ = {};
    grass_readback_ = {};
    if (grass_on_) {
        const float density = std::clamp(grass_.density, 1.0f, 200.0f);
        const float tile = std::min(4.0f, std::sqrt(static_cast<float>(kMaxBladesPerTile) / density));
        const float distance = std::clamp(grass_.distance, 10.0f, 250.0f);
        grass_tiles_side_ = 2u * static_cast<std::uint32_t>(std::ceil(distance / tile)) + 2u;
        grass_max_tiles_ = grass_tiles_side_ * grass_tiles_side_;
        const std::size_t bytes = std::size_t{grass_max_tiles_} * kGrassLods * sizeof(std::uint32_t) + 256;
        if (bytes > grass_entry_ring_.capacity_per_frame()) grass_entry_ring_.resize(device, bytes);
        const auto b0 = std::min(kMaxBladesPerTile, static_cast<std::uint32_t>(std::lround(density * tile * tile)));
        grass_blades_[0] = std::max(b0, 1u);
        grass_blades_[1] = std::max(1u, static_cast<std::uint32_t>(std::ceil(b0 * grass_share(kGrassBand1 * distance, distance))));
        grass_blades_[2] = std::max(1u, static_cast<std::uint32_t>(std::ceil(b0 * grass_share(kGrassBand2 * distance, distance))));
    }
    instance_total_ = 0;
    for (const Layer& L : layers_) instance_total_ += L.count;
    if (active()) {
        ENGINE_LOG_INFO("Vegetation committed: {} layers, {} instances, {} indirect draws, {} impostors, visible lists "
                        "{:.1f} MB per frame; grass {}",
                        layers_.size(), instance_total_, draws_.size(), impostors_.size(),
                        static_cast<double>(entries_total_) * 4.0 / (1024.0 * 1024.0),
                        grass_on_ ? std::format("on ({} blades per {:.1f} m tile, {}x{} tiles)", grass_blades_[0],
                                                std::min(4.0f, std::sqrt(static_cast<float>(kMaxBladesPerTile) /
                                                                         std::clamp(grass_.density, 1.0f, 200.0f))),
                                                grass_tiles_side_, grass_tiles_side_)
                                  : std::string("off"));
    }
}

bool VegetationRenderer::world_bounds(glm::vec3& min, glm::vec3& max) const {
    if (layers_.empty() || bounds_min_.x > bounds_max_.x) return false;
    min = bounds_min_;
    max = bounds_max_;
    return true;
}

std::uint64_t VegetationRenderer::gpu_bytes() const {
    std::uint64_t b = std::uint64_t{instance_total_} * sizeof(vegetation::Instance);
    for (const auto& im : impostors_) b += im->bytes;
    return b;
}

// ---- Per frame -------------------------------------------------------------------------------

bool VegetationRenderer::frame_ready() const { return active() && uniforms_alloc_; }

void VegetationRenderer::prepare(UniformRing& uniforms, const FrameInputs& in, const TerrainRenderer& terrain) {
    args_alloc_ = counters_alloc_ = entries_alloc_ = uniforms_alloc_ = cull_alloc_ = late_cull_alloc_ = {};
    grass_args_alloc_ = grass_entries_alloc_ = grass_cull_alloc_ = {};
    grass_shadow_allocs_ = {};
    grass_shadow_bands_ = {};
    if (!active()) return;
    ENGINE_PROFILE_SCOPE("Vegetation frame data");
    const std::uint32_t slot = in.frame_index % rhi::kMaxFramesInFlight;
    // Statistics of the frame that last used this slot (it has finished: begin_frame waited).
    stats_ = {};
    if (const std::uint32_t* c = readback_[slot]) {
        for (std::uint32_t l = 0; l < layers_.size(); ++l) {
            for (std::uint32_t level = 0; level < kLevels; ++level) {
                const std::uint32_t main = c[l * kListsPerLayer + level * kSets];
                (level == kImpostorLevel ? stats_.impostors : stats_.meshes) += main;
                for (std::uint32_t s = 1; s < kSets; ++s) stats_.shadow_casters += c[l * kListsPerLayer + level * kSets + s];
            }
        }
    }
    if (const rhi::DrawIndexedIndirectArgs* g = grass_readback_[slot]) {
        for (std::uint32_t k = 0; k < kGrassLods; ++k) {
            stats_.grass_tiles += g[k].instance_count;
            stats_.grass_blades += g[k].instance_count * (g[k].index_count / kBladeIndices[k]);
        }
    }

    if (!have_previous_ || in.reset_history) {
        previous_wind_ = in.wind;
        previous_time_ = in.time;
        previous_camera_ = in.camera;
    }
    UniformsGpu u{};
    u.camera = glm::vec4(in.camera, in.time);
    u.prev_camera = glm::vec4(previous_camera_, previous_time_);
    u.wind = pack_wind(in.wind);
    u.prev_wind = pack_wind(previous_wind_);
    u.sun = glm::vec4(glm::normalize(in.sun_direction), static_cast<float>(in.frame_counter % 16));
    const float distance = std::clamp(grass_.distance, 10.0f, 250.0f);
    const float density = std::clamp(grass_.density, 1.0f, 200.0f);
    const float tile = std::min(4.0f, std::sqrt(static_cast<float>(kMaxBladesPerTile) / density));
    u.grass0 = glm::vec4(density, grass_.height, std::clamp(grass_.height_variation, 0.0f, 1.0f), grass_.width);
    u.grass1 = glm::vec4(distance, std::clamp(grass_.bend, 0.0f, 1.0f), std::clamp(grass_.sway, 0.0f, 3.0f), tile);
    // Bare ground below the sea (+ margin) and the beach line, in the terrain's local heights.
    float bare = -1.0e9f;
    if (const terrain::TerrainHeightfield* h = terrain.heights(); h != nullptr) {
        const float origin_y = terrain.origin().y;
        if (has_sea_) bare = std::max(bare, sea_level_ + grass_.water_margin - origin_y);
        const float beach = terrain.desc().material.beach_height;
        if (beach > 0.0f) bare = std::max(bare, beach + grass_.water_margin);
    }
    u.grass2 = glm::vec4(std::cos(glm::radians(std::clamp(grass_.max_slope, 0.0f, 90.0f))), grass_.min_height,
                         grass_.max_height, bare);
    u.grass3 = glm::vec4(static_cast<float>(grass_blades_[0]), kGrassThinStart, static_cast<float>(grass_max_tiles_),
                         static_cast<float>(grass_.surfaces));
    u.grass_color = glm::vec4(grass_.color, 0.0f);
    u.grass_tip = glm::vec4(grass_.tip_color, 0.0f);
    u.view = glm::vec4(in.pixels_per_unit, 1.0f, 0.0f, 0.0f);
    uniforms_alloc_ = uniforms.push(u);
    previous_wind_ = in.wind;
    previous_time_ = in.time;
    previous_camera_ = in.camera;
    have_previous_ = true;
    if (!uniforms_alloc_) return;

    if (in.meshes && !layers_.empty() && instances_.valid() && draw_lists_.valid()) {
        args_ring_.begin_frame(in.frame_index);
        counter_ring_.begin_frame(in.frame_index);
        entry_ring_.begin_frame(in.frame_index);
        args_alloc_ = args_ring_.allocate(draws_.size() * kArgsBytes);
        counters_alloc_ = counter_ring_.allocate(layers_.size() * kListsPerLayer * sizeof(std::uint32_t));
        entries_alloc_ = entry_ring_.allocate(std::size_t{entries_total_} * sizeof(std::uint32_t));
        if (args_alloc_ && counters_alloc_ && entries_alloc_) {
            std::memcpy(args_alloc_.cpu, args_template_.data(), draws_.size() * kArgsBytes);
            std::memset(counters_alloc_.cpu, 0, layers_.size() * kListsPerLayer * sizeof(std::uint32_t));
            readback_[slot] = static_cast<const std::uint32_t*>(counters_alloc_.cpu);
            CullGpu c{};
            for (std::size_t i = 0; i < 6; ++i) c.planes[i] = in.planes[i];
            for (std::size_t i = 0; i < 4; ++i) c.cascade_view_proj[i] = in.cascade_view_proj[i];
            c.camera = glm::vec4(in.camera, in.pixels_per_unit);
            c.cascade_texel = glm::vec4(in.cascade_texel[0], in.cascade_texel[1], in.cascade_texel[2], in.cascade_texel[3]);
            c.view_proj = in.view_proj;
            c.hiz = in.hiz;
            const bool late = in.occlusion && in.frustum_culling;
            c.flags = glm::uvec4(in.cascade_mask, (in.frustum_culling ? 1u : 0u) | (in.shadows ? 2u : 0u) | (late ? 4u : 0u),
                                 static_cast<std::uint32_t>(draws_.size()), 0u);
            cull_alloc_ = uniforms.push(c);
            if (late) {  // the main view, after the Hi-Z
                c.flags.y = 1u | 8u;
                late_cull_alloc_ = uniforms.push(c);
            }
            for (std::uint32_t li = 0; li < layers_.size(); ++li) {
                const Layer& L = layers_[li];
                LayerGpu g{};
                g.bounds = L.bounds;
                const float im_radius = L.impostor != nullptr ? L.impostor->radius : L.bounds.w;
                g.shape = glm::vec4(L.model.bounds_min.y, std::max(L.model.bounds_max.y - L.model.bounds_min.y, 0.01f),
                                    std::clamp(L.desc.sway, 0.0f, 3.0f), im_radius);
                const float threshold = lod_threshold_pixels(in.lod_bias + L.desc.lod_bias) * 2.0f;
                const bool impostor = L.impostor != nullptr && in.impostors;
                g.fade = impostor ? glm::vec4(L.fade_start, L.fade_end, L.desc.max_distance, threshold)
                                  : glm::vec4(0.0f, 0.0f, L.desc.max_distance, threshold);
                g.lod_errors = glm::vec4(L.model.lod_errors[0], L.model.lod_errors[1], L.model.lod_errors[2],
                                         L.model.lod_errors[3]);
                const std::uint32_t flags = (L.casts_shadows ? 1u : 0u) |
                                            (L.impostor != nullptr && L.impostor->hemisphere ? 2u : 0u);
                g.lists = glm::uvec4(L.first_instance, L.count, L.entries_base, L.capacity);
                // Draws: info.w = the level (LOD debug view); culling (the last one): the layer
                // index, which places its list counters.
                for (std::uint32_t level = 0; level <= kLevels; ++level) {
                    g.info = glm::uvec4(L.model.lod_count, impostor ? L.impostor->frames : 0u, flags,
                                        level < kLevels ? level : li);
                    layer_allocs_[li * (kLevels + 1) + level] = uniforms.push(g);
                }
            }
        } else {
            args_alloc_ = counters_alloc_ = entries_alloc_ = {};
        }
    }
    if (in.grass && grass_on_ && terrain.active()) {
        grass_args_ring_.begin_frame(in.frame_index);
        grass_entry_ring_.begin_frame(in.frame_index);
        grass_args_alloc_ = grass_args_ring_.allocate(kGrassLods * kArgsBytes);
        grass_entries_alloc_ = grass_entry_ring_.allocate(std::size_t{grass_max_tiles_} * kGrassLods * sizeof(std::uint32_t));
        if (grass_args_alloc_ && grass_entries_alloc_) {
            auto* args = static_cast<rhi::DrawIndexedIndirectArgs*>(grass_args_alloc_.cpu);
            for (std::uint32_t k = 0; k < kGrassLods; ++k) {
                args[k] = rhi::DrawIndexedIndirectArgs{grass_blades_[k] * kBladeIndices[k], 0u, blade_first_index_[k], 0,
                                                       k * grass_max_tiles_};
            }
            grass_readback_[slot] = args;
            GrassCullGpu g{};
            for (std::size_t i = 0; i < 6; ++i) g.planes[i] = in.planes[i];
            g.camera = glm::vec4(in.camera, tile);
            g.bands = glm::vec4(distance, kGrassBand1 * distance, kGrassBand2 * distance, grass_.height * 1.6f + 0.5f);
            const int side = static_cast<int>(grass_tiles_side_);
            const glm::ivec2 base(static_cast<int>(std::floor(in.camera.x / tile)) - side / 2,
                                  static_cast<int>(std::floor(in.camera.z / tile)) - side / 2);
            g.grid = glm::ivec4(base, side, static_cast<int>(grass_max_tiles_));
            g.flags = glm::uvec4(in.frustum_culling ? 1u : 0u, 0u, 0u, 0u);
            grass_cull_alloc_ = uniforms.push(g);
            // Grass shadows: the cascades that start before the shadow distance, the bands
            // that start before it (blades further out collapse in the vertex shader).
            const float shadow_distance = std::min(grass_.shadow_distance * std::max(in.grass_shadow_scale, 0.0f), distance);
            const std::array<float, kGrassLods> band_start = {0.0f, kGrassBand1 * distance, kGrassBand2 * distance};
            for (std::uint32_t c = 0; c < grass_shadow_allocs_.size(); ++c) {
                const float cascade_start = c == 0 ? 0.0f : in.cascade_split_far[c - 1];
                if (!in.shadows || shadow_distance <= 0.0f || cascade_start >= shadow_distance) continue;
                GrassShadowGpu s{in.cascade_view_proj[c], glm::vec4(shadow_distance, 0.0f, 0.0f, 0.0f)};
                grass_shadow_allocs_[c] = uniforms.push(s);
                std::uint32_t bands = 0;
                while (bands < kGrassLods && band_start[bands] < shadow_distance) ++bands;
                grass_shadow_bands_[c] = bands;
            }
        } else {
            grass_args_alloc_ = grass_entries_alloc_ = {};
        }
    }
}

void VegetationRenderer::record_cull(rhi::CommandList& cmd, std::uint32_t timing_slot, const TerrainRenderer& terrain) {
    if (!frame_ready()) return;
    ENGINE_PROFILE_SCOPE("Record vegetation culling");
    using S = rhi::ResourceState;
    const bool meshes = args_alloc_ && counters_alloc_ && entries_alloc_ && cull_alloc_;
    const bool grass = grass_args_alloc_ && grass_entries_alloc_ && grass_cull_alloc_ && terrain.frame_uniforms();
    if (meshes) {
        cmd.buffer_barrier(counters_alloc_.buffer, S::ShaderRead, S::ShaderWrite);
        cmd.buffer_barrier(entries_alloc_.buffer, S::ShaderRead, S::ShaderWrite);
        cmd.begin_compute_pass("Vegetation culling", rhi::kNoTiming);
        cmd.set_compute_pipeline(cull_pipeline_);
        cmd.set_storage_buffer(8, instances_, 0);
        cmd.set_storage_buffer(10, counters_alloc_.buffer, counters_alloc_.offset);
        cmd.set_storage_buffer(11, entries_alloc_.buffer, entries_alloc_.offset);
        cmd.set_uniform_buffer(0, cull_alloc_.buffer, cull_alloc_.offset);
        for (std::uint32_t li = 0; li < layers_.size(); ++li) {
            const UniformRing::Allocation& la = layer_allocs_[li * (kLevels + 1) + kLevels];  // info.w = layer index
            if (!la) continue;
            cmd.set_uniform_buffer(1, la.buffer, la.offset);
            cmd.dispatch(groups_for(layers_[li].count, 64));
        }
        cmd.end_compute_pass();
        cmd.buffer_barrier(counters_alloc_.buffer, S::ShaderWrite, S::ShaderRead);
        cmd.buffer_barrier(args_alloc_.buffer, S::IndirectArgument, S::ShaderWrite);
        cmd.begin_compute_pass("Vegetation draw arguments", grass ? rhi::kNoTiming : timing_slot);
        cmd.set_compute_pipeline(args_pipeline_);
        cmd.set_uniform_buffer(0, cull_alloc_.buffer, cull_alloc_.offset);
        cmd.set_storage_buffer(9, draw_lists_, 0);
        cmd.set_storage_buffer(10, counters_alloc_.buffer, counters_alloc_.offset);
        cmd.set_storage_buffer(12, args_alloc_.buffer, args_alloc_.offset);
        cmd.dispatch(groups_for(static_cast<std::uint32_t>(draws_.size()), 64));
        cmd.end_compute_pass();
        cmd.buffer_barrier(args_alloc_.buffer, S::ShaderWrite, S::IndirectArgument);
        cmd.buffer_barrier(entries_alloc_.buffer, S::ShaderWrite, S::ShaderRead);
    }
    if (grass) {
        cmd.buffer_barrier(grass_args_alloc_.buffer, S::IndirectArgument, S::ShaderWrite);
        cmd.buffer_barrier(grass_entries_alloc_.buffer, S::ShaderRead, S::ShaderWrite);
        cmd.begin_compute_pass("Grass tile culling", timing_slot);
        cmd.set_compute_pipeline(grass_cull_pipeline_);
        cmd.set_uniform_buffer(0, grass_cull_alloc_.buffer, grass_cull_alloc_.offset);
        const UniformRing::Allocation& t = terrain.frame_uniforms();
        cmd.set_uniform_buffer(1, t.buffer, t.offset);
        cmd.set_texture(0, terrain.heights_texture());
        cmd.set_storage_buffer(10, grass_args_alloc_.buffer, grass_args_alloc_.offset);
        cmd.set_storage_buffer(11, grass_entries_alloc_.buffer, grass_entries_alloc_.offset);
        cmd.dispatch(groups_for(grass_max_tiles_, 64));
        cmd.end_compute_pass();
        cmd.buffer_barrier(grass_args_alloc_.buffer, S::ShaderWrite, S::IndirectArgument);
        cmd.buffer_barrier(grass_entries_alloc_.buffer, S::ShaderWrite, S::ShaderRead);
    }
}

void VegetationRenderer::record_cull_late(rhi::CommandList& cmd, rhi::TextureHandle hiz, std::uint32_t timing_slot) {
    if (!frame_ready() || !late_cull_alloc_ || !args_alloc_ || !counters_alloc_ || !entries_alloc_ || !hiz.valid()) return;
    ENGINE_PROFILE_SCOPE("Record vegetation culling (phase 2)");
    using S = rhi::ResourceState;
    cmd.buffer_barrier(counters_alloc_.buffer, S::ShaderRead, S::ShaderWrite);
    cmd.buffer_barrier(entries_alloc_.buffer, S::ShaderRead, S::ShaderWrite);
    cmd.begin_compute_pass("Vegetation culling (phase 2)", rhi::kNoTiming);
    cmd.set_compute_pipeline(cull_pipeline_);
    cmd.set_texture(0, hiz);
    cmd.set_storage_buffer(8, instances_, 0);
    cmd.set_storage_buffer(10, counters_alloc_.buffer, counters_alloc_.offset);
    cmd.set_storage_buffer(11, entries_alloc_.buffer, entries_alloc_.offset);
    cmd.set_uniform_buffer(0, late_cull_alloc_.buffer, late_cull_alloc_.offset);
    for (std::uint32_t li = 0; li < layers_.size(); ++li) {
        const UniformRing::Allocation& la = layer_allocs_[li * (kLevels + 1) + kLevels];
        if (!la) continue;
        cmd.set_uniform_buffer(1, la.buffer, la.offset);
        cmd.dispatch(groups_for(layers_[li].count, 64));
    }
    cmd.end_compute_pass();
    // The draw arguments again (the shadow views' counts are unchanged).
    cmd.buffer_barrier(counters_alloc_.buffer, S::ShaderWrite, S::ShaderRead);
    cmd.buffer_barrier(args_alloc_.buffer, S::IndirectArgument, S::ShaderWrite);
    cmd.begin_compute_pass("Vegetation draw arguments (phase 2)", timing_slot);
    cmd.set_compute_pipeline(args_pipeline_);
    cmd.set_uniform_buffer(0, late_cull_alloc_.buffer, late_cull_alloc_.offset);
    cmd.set_storage_buffer(9, draw_lists_, 0);
    cmd.set_storage_buffer(10, counters_alloc_.buffer, counters_alloc_.offset);
    cmd.set_storage_buffer(12, args_alloc_.buffer, args_alloc_.offset);
    cmd.dispatch(groups_for(static_cast<std::uint32_t>(draws_.size()), 64));
    cmd.end_compute_pass();
    cmd.buffer_barrier(args_alloc_.buffer, S::ShaderWrite, S::IndirectArgument);
    cmd.buffer_barrier(entries_alloc_.buffer, S::ShaderWrite, S::ShaderRead);
}

void VegetationRenderer::record_depth_late(rhi::CommandList& cmd, const UniformRing::Allocation& frame) {
    if (!frame_ready() || !frame || !late_cull_alloc_) return;
    cmd.push_debug_group("Vegetation");
    record_draws(cmd, 0, 0, frame, nullptr, false, glm::vec2(0.0f));
    cmd.pop_debug_group();
}

void VegetationRenderer::bind_layer(rhi::CommandList& cmd, std::uint32_t layer, std::uint32_t level) const {
    const UniformRing::Allocation& la = layer_allocs_[layer * (kLevels + 1) + level];
    cmd.set_uniform_buffer(2, uniforms_alloc_.buffer, uniforms_alloc_.offset);
    cmd.set_uniform_buffer(3, la.buffer, la.offset);
    cmd.set_storage_buffer(8, instances_, 0);
    cmd.set_storage_buffer(9, entries_alloc_.buffer, entries_alloc_.offset);
}

// pass: 0 depth prepass, 1 forward, 2 shadow (frame = the cascade's ShadowPassData).
void VegetationRenderer::record_draws(rhi::CommandList& cmd, std::uint32_t set, std::uint32_t pass,
                                      const UniformRing::Allocation& frame, const LightingBindings* l, bool ssr,
                                      glm::vec2 bias) {
    if (!args_alloc_ || !entries_alloc_ || set_first_[set] == set_first_[set + 1]) return;
    rhi::GraphicsPipelineHandle bound{};
    auto use = [&](rhi::GraphicsPipelineHandle p) {
        if (p == bound) return false;
        bound = p;
        cmd.set_pipeline(p);
        if (pass == 2) cmd.set_depth_bias(bias.x, bias.y, 0.0f);
        cmd.set_uniform_buffer(0, frame.buffer, frame.offset);
        if (l != nullptr) {
            cmd.set_texture(5, l->irradiance);
            cmd.set_texture(6, l->prefiltered);
            cmd.set_texture(7, l->brdf_lut);
            cmd.set_texture(8, l->shadow_map);
            cmd.set_texture(9, l->ssao);
            cmd.set_texture(10, l->ssao_depth);
            cmd.set_texture(11, l->fog);
            cmd.set_texture(12, l->contact);
            cmd.set_texture(14, l->cloud_shadow);
            cmd.set_texture(13, l->probe_cubes);
            cmd.set_texture(15, l->probe_atlas);
            if (l->probes) cmd.set_uniform_buffer(5, l->probes.buffer, l->probes.offset);
            if (l->local_shadow_map.valid()) cmd.set_texture(18, l->local_shadow_map);
            if (l->local_shadows) cmd.set_uniform_buffer(6, l->local_shadows.buffer, l->local_shadows.offset);
            cmd.set_sampler(1, l->linear_clamp);
            cmd.set_sampler(2, l->shadow);
            cmd.set_sampler(3, l->data);
        }
        return true;
    };
    std::uint32_t bound_layer = ~0u, bound_level = ~0u, bound_material = ~0u;
    bool impostor_bound = false;
    for (std::uint32_t d = set_first_[set]; d < set_first_[set + 1]; ++d) {
        const Draw& dr = draws_[d];
        const Layer& L = layers_[dr.layer];
        const bool impostor = dr.level == kImpostorLevel;
        rhi::GraphicsPipelineHandle p;
        if (impostor) {
            p = pass == 0 ? impostor_depth_ : pass == 1 ? (ssr ? impostor_forward_ssr_ : impostor_forward_) : impostor_shadow_;
        } else {
            const ModelView::Item& it = L.model.items[dr.item];
            const bool masked = L.model.materials[it.material].masked;
            const std::size_t c = it.double_sided ? 1 : 0;
            p = pass == 0   ? mesh_depth_[c]
                : pass == 1 ? (ssr ? mesh_forward_ssr_[c] : mesh_forward_[c])
                            : (masked ? mesh_shadow_masked_ : mesh_shadow_);
        }
        if (use(p)) {
            bound_layer = bound_level = bound_material = ~0u;
            impostor_bound = false;
            cmd.set_sampler(0, impostor ? atlas_sampler_ : material_sampler_);
        }
        if (dr.layer != bound_layer || dr.level != bound_level) {
            bind_layer(cmd, dr.layer, dr.level);
            if (dr.layer != bound_layer) bound_material = ~0u;
            bound_layer = dr.layer;
            bound_level = dr.level;
            impostor_bound = false;
        }
        if (impostor) {
            if (!impostor_bound) {
                cmd.set_index_buffer(quad_indices_, rhi::IndexType::Uint16);
                cmd.set_texture(0, L.impostor->albedo);
                cmd.set_texture(1, L.impostor->normal);
                impostor_bound = true;
                bound_material = ~0u;
            }
        } else {
            const ModelView::Item& it = L.model.items[dr.item];
            if (bound_material == ~0u) {
                cmd.set_vertex_buffer(0, L.model.vertex_buffer);
                cmd.set_index_buffer(L.model.index_buffer, rhi::IndexType::Uint32);
            }
            if (it.material != bound_material) {
                const ModelView::Material& m = L.model.materials[it.material];
                cmd.set_uniform_buffer(1, L.model.material_buffer, m.uniform_offset);
                cmd.set_texture(0, m.base_color);
                if (pass == 1) {
                    cmd.set_texture(1, m.metallic_roughness);
                    cmd.set_texture(2, m.normal);
                    cmd.set_texture(3, m.occlusion);
                    cmd.set_texture(4, m.emissive);
                }
                bound_material = it.material;
            }
        }
        cmd.draw_indexed_indirect(args_alloc_.buffer, args_alloc_.offset + std::size_t{d} * kArgsBytes);
    }
}

void VegetationRenderer::record_grass(rhi::CommandList& cmd, bool forward, bool ssr, const UniformRing::Allocation& frame,
                                      const LightingBindings* l, const TerrainRenderer& terrain) {
    if (!grass_args_alloc_ || !grass_entries_alloc_ || !terrain.frame_uniforms()) return;
    cmd.push_debug_group("Grass");
    cmd.set_pipeline(forward ? (ssr ? grass_forward_ssr_ : grass_forward_) : grass_depth_);
    cmd.set_uniform_buffer(0, frame.buffer, frame.offset);
    const UniformRing::Allocation& t = terrain.frame_uniforms();
    cmd.set_uniform_buffer(1, t.buffer, t.offset);
    cmd.set_uniform_buffer(2, uniforms_alloc_.buffer, uniforms_alloc_.offset);
    cmd.set_texture(0, terrain.heights_texture());
    cmd.set_texture(19, terrain.hole_texture());
    cmd.set_texture(3, grass_trail_);
    cmd.set_texture(1, terrain.normal_map());
    cmd.set_texture(2, terrain.layer_albedo());
    cmd.set_sampler(0, terrain.material_sampler());
    cmd.set_sampler(4, terrain.normal_sampler());
    if (l != nullptr) {
        cmd.set_texture(5, l->irradiance);
        cmd.set_texture(6, l->prefiltered);
        cmd.set_texture(7, l->brdf_lut);
        cmd.set_texture(8, l->shadow_map);
        cmd.set_texture(9, l->ssao);
        cmd.set_texture(10, l->ssao_depth);
        cmd.set_texture(11, l->fog);
        cmd.set_texture(12, l->contact);
        cmd.set_texture(14, l->cloud_shadow);
        // Light probes (README "Light probes"): the gather / volume and the reflection probes.
        cmd.set_texture(13, l->probe_cubes);
        cmd.set_texture(15, l->probe_atlas);
        if (l->probes) cmd.set_uniform_buffer(5, l->probes.buffer, l->probes.offset);
        // The terrain's baked lightmap (README "Baked lightmaps", terrain): the ground's light under the blades.
        if (forward && l->lightmap_irradiance.valid()) cmd.set_texture(16, l->lightmap_irradiance);
        cmd.set_sampler(1, l->linear_clamp);
        cmd.set_sampler(2, l->shadow);
        cmd.set_sampler(3, l->data);
    }
    cmd.set_storage_buffer(9, grass_entries_alloc_.buffer, grass_entries_alloc_.offset);
    cmd.set_index_buffer(blade_indices_, rhi::IndexType::Uint16);
    for (std::uint32_t k = 0; k < kGrassLods; ++k) {
        cmd.draw_indexed_indirect(grass_args_alloc_.buffer, grass_args_alloc_.offset + std::size_t{k} * kArgsBytes);
    }
    cmd.pop_debug_group();
}

void VegetationRenderer::record_depth(rhi::CommandList& cmd, const UniformRing::Allocation& frame,
                                      const TerrainRenderer& terrain) {
    if (!frame_ready() || !frame) return;
    if (!late_cull_alloc_) {  // with occlusion the main view is drawn in phase 2 (record_depth_late)
        cmd.push_debug_group("Vegetation");
        record_draws(cmd, 0, 0, frame, nullptr, false, glm::vec2(0.0f));
        cmd.pop_debug_group();
    }
    record_grass(cmd, false, false, frame, nullptr, terrain);
}

void VegetationRenderer::record_forward(rhi::CommandList& cmd, const UniformRing::Allocation& frame,
                                        const LightingBindings& lighting, bool ssr, const TerrainRenderer& terrain) {
    if (!frame_ready() || !frame) return;
    cmd.push_debug_group("Vegetation");
    record_draws(cmd, 0, 1, frame, &lighting, ssr, glm::vec2(0.0f));
    cmd.pop_debug_group();
    record_grass(cmd, true, ssr, frame, &lighting, terrain);
}

void VegetationRenderer::record_shadow(rhi::CommandList& cmd, std::uint32_t cascade, const UniformRing::Allocation& pass,
                                       float depth_bias, float slope_bias, const UniformRing::Allocation& frame,
                                       const TerrainRenderer& terrain) {
    if (!pass || cascade + 1 >= kSets) return;
    if (frame_ready() && set_first_[cascade + 1] != set_first_[cascade + 2]) {
        record_draws(cmd, cascade + 1, 2, pass, nullptr, false, glm::vec2(depth_bias, slope_bias));
    }
    // Grass: this frame's visible tiles (the camera's list), blades within the shadow distance.
    const UniformRing::Allocation& g = grass_shadow_allocs_[cascade];
    if (!g || !frame || !grass_args_alloc_ || !grass_entries_alloc_ || !terrain.frame_uniforms()) return;
    cmd.push_debug_group("Grass shadow");
    cmd.set_pipeline(grass_shadow_);
    // No slope-scaled bias: a blade seen edge-on from the sun has a huge depth slope, which
    // would push it behind the ground it shadows.
    cmd.set_depth_bias(depth_bias, 0.0f, 0.0f);
    cmd.set_uniform_buffer(0, frame.buffer, frame.offset);
    const UniformRing::Allocation& t = terrain.frame_uniforms();
    cmd.set_uniform_buffer(1, t.buffer, t.offset);
    cmd.set_uniform_buffer(2, uniforms_alloc_.buffer, uniforms_alloc_.offset);
    cmd.set_uniform_buffer(3, g.buffer, g.offset);
    cmd.set_texture(0, terrain.heights_texture());
    cmd.set_texture(19, terrain.hole_texture());
    cmd.set_texture(3, grass_trail_);
    cmd.set_texture(1, terrain.normal_map());
    cmd.set_texture(2, terrain.layer_albedo());
    cmd.set_sampler(0, terrain.material_sampler());
    cmd.set_sampler(4, terrain.normal_sampler());
    cmd.set_storage_buffer(9, grass_entries_alloc_.buffer, grass_entries_alloc_.offset);
    cmd.set_index_buffer(blade_indices_, rhi::IndexType::Uint16);
    for (std::uint32_t k = 0; k < grass_shadow_bands_[cascade]; ++k) {
        cmd.draw_indexed_indirect(grass_args_alloc_.buffer, grass_args_alloc_.offset + std::size_t{k} * kArgsBytes);
    }
    cmd.pop_debug_group();
}

}  // namespace engine
