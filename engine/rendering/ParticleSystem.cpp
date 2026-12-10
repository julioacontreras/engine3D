// GPU particle system: resources, effect registration, CPU bookkeeping and pass recording
// (README "Particles"). The shaders are particle_sim.slang, particle_render.slang and
// particle_textures.slang; shaders/include/particle_common.slang has the shared layouts.

#include "rendering/ParticleSystem.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <format>
#include <limits>

#include "core/Log.h"
#include "core/Profiler.h"
#include "rendering/ShaderHotReload.h"

namespace engine {
namespace {

// Buffer layouts (particle_common.slang).
constexpr std::uint32_t kCounterSlotAlive = 16;
constexpr std::uint32_t kCounterSlotDraw = kCounterSlotAlive + ParticleSystem::kMaxEmitterSlots;
constexpr std::uint32_t kCounterArgs = kCounterSlotDraw + ParticleSystem::kMaxEmitterSlots;
constexpr std::uint32_t kCounterCount = kCounterArgs + 5 * ParticleSystem::kMaxEmitterSlots;
constexpr std::uint32_t kListRibbon = 2 * ParticleSystem::kMaxEmitterSlots;
constexpr std::uint32_t kListCount = kListRibbon + 4 * ParticleSystem::kMaxRibbons;
constexpr std::uint32_t kCurveSamples = fx::kCurveSamples;
constexpr std::size_t kTableFloat4s =
    std::size_t{ParticleSystem::kMaxDescSlots} * 16 + std::size_t{ParticleSystem::kMaxDescSlots} * 2 * kCurveSamples;
constexpr std::uint32_t kStatsWords = 16 + ParticleSystem::kMaxEmitterSlots;
constexpr std::uint32_t kFlipbookSize = 1024, kFlipbookLayers = 2;
constexpr std::uint32_t kSpriteSize = 256, kSpriteLayers = 7;
constexpr float kDegrees = 3.14159265358979f / 180.0f;

std::uint32_t groups_for(std::uint32_t n, std::uint32_t group) { return (n + group - 1) / group; }

std::uint32_t mip_count(std::uint32_t size) {
    std::uint32_t m = 1;
    while ((size >> m) > 0) ++m;
    return m;
}

// Atlas (0 flipbooks, 1 sprites) << 8 | layer.
std::uint32_t texture_code(fx::BuiltinTexture t) {
    switch (t) {
        case fx::BuiltinTexture::Smoke: return 0u;
        case fx::BuiltinTexture::Fire: return 1u;
        case fx::BuiltinTexture::SoftCircle: return 0x100u;
        case fx::BuiltinTexture::Spark: return 0x101u;
        case fx::BuiltinTexture::RainStreak: return 0x102u;
        case fx::BuiltinTexture::Snowflake: return 0x103u;
        case fx::BuiltinTexture::MagicGlow: return 0x104u;
        case fx::BuiltinTexture::MagicStar: return 0x105u;
        case fx::BuiltinTexture::Trail:
        case fx::BuiltinTexture::Count: break;
    }
    return 0x106u;
}

bool is_flipbook_texture(fx::BuiltinTexture t) {
    return t == fx::BuiltinTexture::Smoke || t == fx::BuiltinTexture::Fire;
}

}  // namespace

// ---- Init / shutdown -------------------------------------------------------------------------

bool ParticleSystem::init(rhi::Device& device, PipelineRegistry& pipelines, rhi::Format hdr_format,
                          std::uint32_t pool_size) {
    ENGINE_PROFILE_FUNCTION();
    device_ = &device;
    frames_in_flight_ = device.frames_in_flight();
    // A multiple of 256 keeps the draw-list region's offset aligned for storage binding.
    pool_ = std::clamp((pool_size + 255u) / 256u * 256u, 4096u, 4u << 20);

    const rhi::ShaderLibraryHandle sim = pipelines.load(device, "particle_sim");
    const rhi::ShaderLibraryHandle render = pipelines.load(device, "particle_render");
    const rhi::ShaderLibraryHandle textures = pipelines.load(device, "particle_textures");
    const rhi::ShaderLibraryHandle emit_mesh = pipelines.load(device, "particle_emit_mesh");
    if (!sim.valid() || !render.valid() || !textures.valid() || !emit_mesh.valid()) return false;
    auto compute = [&](rhi::ShaderLibraryHandle lib, std::string_view entry, std::uint32_t x, std::uint32_t y,
                       rhi::ComputePipelineHandle& out) {
        rhi::ComputePipelineDesc d;
        d.compute = {lib, entry};
        d.thread_group_size = {x, y, 1};
        d.debug_name = entry;
        return pipelines.add(device, d, out);
    };
    bool ok = compute(sim, "particleInit", 64, 1, init_pipeline_);
    ok = compute(sim, "particleBegin", 64, 1, begin_pipeline_) && ok;
    ok = compute(sim, "particleEmit", 64, 1, emit_pipeline_) && ok;
    ok = compute(emit_mesh, "particleEmitMesh", 64, 1, emit_mesh_pipeline_) && ok;
    ok = compute(sim, "particleArgs", 1, 1, args_pipeline_) && ok;
    ok = compute(sim, "particleSimulate", 64, 1, simulate_pipeline_) && ok;
    ok = compute(sim, "particleSplash", 64, 1, splash_pipeline_) && ok;
    ok = compute(sim, "particleFinish", 64, 1, finish_pipeline_) && ok;
    ok = compute(sim, "particleSort", 512, 1, sort_pipeline_) && ok;
    ok = compute(sim, "particleRibbon", 64, 1, ribbon_pipeline_) && ok;
    ok = compute(textures, "flipbookTextures", 8, 8, flipbook_pipeline_) && ok;
    ok = compute(textures, "spriteTextures", 8, 8, sprite_pipeline_) && ok;

    rhi::GraphicsPipelineDesc g;
    g.debug_name = "Particles";
    g.vertex = {render, "vertexParticle"};
    g.fragment = {render, "fragmentParticle"};
    g.cull_mode = rhi::CullMode::None;
    g.color_count = 1;
    g.color_formats[0] = hdr_format;
    // One blend state for additive, alpha and premultiplied output (see particle_render.slang);
    // the scene color's alpha is left alone.
    g.blend[0] = {true, rhi::BlendFactor::One, rhi::BlendFactor::OneMinusSrcAlpha, rhi::BlendOp::Add,
                  rhi::BlendFactor::Zero, rhi::BlendFactor::One, rhi::BlendOp::Add, 0x7};
    // TAA reactive mask: the strongest particle per pixel.
    g.color_count = 2;
    g.color_formats[1] = kReactiveFormat;
    g.blend[1] = {true, rhi::BlendFactor::One, rhi::BlendFactor::One, rhi::BlendOp::Max,
                  rhi::BlendFactor::One, rhi::BlendFactor::One, rhi::BlendOp::Max, 0x1};
    ok = pipelines.add(device, g, draw_pipeline_) && ok;
    rhi::GraphicsPipelineDesc r = g;
    r.debug_name = "Particle ribbons";
    r.vertex = {render, "vertexRibbon"};
    ok = pipelines.add(device, r, ribbon_draw_pipeline_) && ok;
    rhi::GraphicsPipelineDesc dist = g;
    dist.debug_name = "Particle distortion";
    dist.fragment = {render, "fragmentDistortion"};
    ok = pipelines.add(device, dist, distortion_pipeline_) && ok;
    rhi::GraphicsPipelineDesc cp;
    cp.debug_name = "Scene color copy";
    cp.vertex = {render, "vertexFullscreen"};
    cp.fragment = {render, "fragmentCopy"};
    cp.cull_mode = rhi::CullMode::None;
    cp.color_count = 1;
    cp.color_formats[0] = hdr_format;
    cp.color_formats[1] = rhi::Format::Undefined;
    ok = pipelines.add(device, cp, copy_pipeline_) && ok;
    if (!ok) return false;

    auto buffer = [&](std::size_t size, rhi::BufferUsage usage, rhi::MemoryType memory, std::string_view name,
                      const void* data = nullptr) {
        rhi::BufferDesc d;
        d.size = size;
        d.usage = usage;
        d.memory = memory;
        d.debug_name = name;
        return device.create_buffer(d, data);
    };
    using BU = rhi::BufferUsage;
    using MT = rhi::MemoryType;
    particles_ = buffer(std::size_t{pool_} * 64, BU::Storage, MT::GpuOnly, "Particle pool");
    indices_ = buffer((std::size_t{pool_} * 4 + std::size_t{kMaxSplashes} * 4) * 4, BU::Storage, MT::GpuOnly,
                      "Particle index lists");
    counters_ = buffer(std::size_t{kCounterCount} * 4, BU::Storage | BU::Indirect, MT::GpuOnly, "Particle counters");
    ribbons_ = buffer(std::size_t{kMaxRibbons} * kRibbonPoints * 32, BU::Storage, MT::GpuOnly, "Particle ribbons");
    stats_region_ = (std::size_t{kStatsWords} * 4 + 255) / 256 * 256;
    stats_buffer_ = buffer(stats_region_ * frames_in_flight_, BU::Storage, MT::Readback, "Particle statistics");
    table_ = buffer(kTableFloat4s * 16, BU::Storage, MT::Upload, "Particle effect table");
    const std::array<std::uint16_t, 6> quad = {0, 1, 2, 2, 1, 3};
    quad_indices_ = buffer(sizeof(quad), BU::Index, MT::GpuOnly, "Particle quad", quad.data());
    if (!particles_.valid() || !indices_.valid() || !counters_.valid() || !ribbons_.valid() ||
        !stats_buffer_.valid() || !table_.valid() || !quad_indices_.valid()) {
        return false;
    }
    table_cpu_ = static_cast<float*>(device.mapped_data(table_));
    if (table_cpu_ == nullptr) return false;
    std::memset(table_cpu_, 0, kTableFloat4s * 16);
    if (void* s = device.mapped_data(stats_buffer_); s != nullptr) std::memset(s, 0, stats_region_ * frames_in_flight_);
    if (!emitter_ring_.init(device, std::size_t{kMaxEmitterSlots} * sizeof(gpu::ParticleEmitter) + 256,
                            "Particle emitter ring", BU::Storage) ||
        !list_ring_.init(device,
                         std::size_t{kListCount} * 4 + 256 + fx::kMaxColliderShapes * sizeof(fx::ColliderShape) + 256,
                         "Particle list ring", BU::Storage)) {
        return false;
    }

    rhi::SamplerDesc sd;
    sd.address_u = sd.address_v = sd.address_w = rhi::AddressMode::ClampToEdge;
    sd.max_anisotropy = 4.0f;
    sd.debug_name = "Particle atlas";
    atlas_sampler_ = device.create_sampler(sd);

    auto array_texture = [&](std::uint32_t size, std::uint32_t layers, std::string_view name) {
        rhi::TextureDesc d;
        d.width = d.height = size;
        d.mip_levels = mip_count(size);
        d.array_layers = layers;
        d.type = rhi::TextureType::Texture2DArray;
        d.format = rhi::Format::RGBA8Unorm;
        d.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::Storage;
        d.debug_name = name;
        return device.create_texture(d);
    };
    flipbook_atlas_ = array_texture(kFlipbookSize, kFlipbookLayers, "Particle flipbooks");
    sprite_atlas_ = array_texture(kSpriteSize, kSpriteLayers, "Particle sprites");
    rhi::TextureDesc od;
    od.width = od.height = kOcclusionResolution;
    od.format = kOcclusionFormat;
    od.usage = rhi::TextureUsage::DepthStencil | rhi::TextureUsage::Sampled;
    od.debug_name = "Particle occlusion map (top-down)";
    occlusion_map_ = device.create_texture(od);
    rhi::TextureDesc dd;
    dd.format = rhi::Format::RGBA8Unorm;
    dd.debug_name = "Particle dummy color";
    const std::uint32_t black = 0;
    const rhi::TextureMipData mip{&black, 0};
    dummy_color_ = device.create_texture(dd, std::span<const rhi::TextureMipData>(&mip, 1));
    // Custom textures: a 1 x 1 array until a scene's effects name files (update_custom_textures).
    rhi::TextureDesc cd;
    cd.type = rhi::TextureType::Texture2DArray;
    cd.format = rhi::Format::RGBA8Srgb;
    cd.debug_name = "Particle custom textures (none)";
    const std::uint32_t white = 0xFFFFFFFFu;
    const rhi::TextureMipData wmip{&white, 0};
    custom_atlas_ = device.create_texture(cd, std::span<const rhi::TextureMipData>(&wmip, 1));
    if (!custom_atlas_.valid()) return false;
    if (!atlas_sampler_.valid() || !flipbook_atlas_.valid() || !sprite_atlas_.valid() || !occlusion_map_.valid() ||
        !dummy_color_.valid()) {
        return false;
    }

    draws_.reserve(kMaxEmitterSlots);
    spawn_list_.reserve(kMaxEmitterSlots);
    sort_list_.reserve(kMaxEmitterSlots);
    budget_request_.reserve(kMaxEmitterSlots);
    budget_offset_.reserve(kMaxEmitterSlots);
    budget_granted_.reserve(kMaxEmitterSlots);
    budget_slots_.reserve(kMaxEmitterSlots);
    ribbon_list_.reserve(kMaxRibbons);
    lights_.reserve(kMaxInstances);
    debug_lines_.reserve(kMaxDebugLines);
    effects_.reserve(64);
    profile_entries_.reserve(kMaxInstances);
    stats_.pool = pool_;
    if (const char* pr = std::getenv("ENGINE_PARTICLE_PROFILE"); pr != nullptr && pr[0] == '1') {
        profile = profile_forced_ = true;
        ENGINE_LOG_INFO("ENGINE_PARTICLE_PROFILE=1: per-effect particle GPU time on (logged every 600 frames)");
    }
    if (const char* l = std::getenv("ENGINE_PARTICLE_LOG"); l != nullptr && l[0] == '1') log_slots_ = true;

    if (!initialize_gpu()) return false;
    ENGINE_LOG_INFO("Particles: pool of {} particles ({:.1f} MB), built-in textures generated", pool_,
                    static_cast<double>(std::size_t{pool_} * (64 + 16)) / (1024.0 * 1024.0));
    return true;
}

bool ParticleSystem::initialize_gpu() {
    rhi::Device& device = *device_;
    // Texture views of mip 0 (storage writes need a single mip).
    auto mip0 = [&](rhi::TextureHandle t, std::uint32_t layers) {
        rhi::TextureViewDesc v;
        v.texture = t;
        v.type = rhi::TextureType::Texture2DArray;
        v.layer_count = layers;
        v.debug_name = "Particle atlas mip 0";
        return device.create_texture_view(v);
    };
    const rhi::TextureHandle flip0 = mip0(flipbook_atlas_, kFlipbookLayers);
    const rhi::TextureHandle sprite0 = mip0(sprite_atlas_, kSpriteLayers);
    gpu::ParticleSimParams p{};
    p.counts = glm::uvec4(pool_, 0u, 0u, 0u);
    rhi::BufferDesc bd;
    bd.size = 256;
    bd.usage = rhi::BufferUsage::Uniform;
    bd.memory = rhi::MemoryType::Upload;
    bd.debug_name = "Particle init parameters";
    std::array<std::uint8_t, 256> bytes{};
    std::memcpy(bytes.data(), &p, sizeof(p));
    const rhi::BufferHandle params = device.create_buffer(bd, bytes.data());
    if (!flip0.valid() || !sprite0.valid() || !params.valid()) return false;

    using S = rhi::ResourceState;
    rhi::CommandList& cmd = device.begin_immediate();
    cmd.barrier(flipbook_atlas_, S::Undefined, S::ShaderWrite);
    cmd.barrier(sprite_atlas_, S::Undefined, S::ShaderWrite);
    cmd.begin_compute_pass("Particle textures");
    cmd.set_compute_pipeline(flipbook_pipeline_);
    cmd.set_storage_texture(0, flip0);
    cmd.dispatch(groups_for(kFlipbookSize, 8), groups_for(kFlipbookSize, 8), kFlipbookLayers);
    cmd.end_compute_pass();
    cmd.begin_compute_pass("Particle sprites");
    cmd.set_compute_pipeline(sprite_pipeline_);
    cmd.set_storage_texture(0, sprite0);
    cmd.dispatch(groups_for(kSpriteSize, 8), groups_for(kSpriteSize, 8), kSpriteLayers);
    cmd.end_compute_pass();
    for (rhi::TextureHandle t : {flipbook_atlas_, sprite_atlas_}) {
        cmd.barrier(t, S::ShaderWrite, S::CopyDst);
        cmd.generate_mips(t);
        cmd.barrier(t, S::CopyDst, S::ShaderRead);
    }
    // Pool: every particle free.
    cmd.begin_compute_pass("Particle pool init");
    cmd.set_compute_pipeline(init_pipeline_);
    cmd.set_uniform_buffer(1, params, 0);
    cmd.set_storage_buffer(8, table_, 0);
    cmd.set_storage_buffer(9, table_, 0);
    cmd.set_storage_buffer(10, table_, 0);
    cmd.set_storage_buffer(11, particles_, 0);
    cmd.set_storage_buffer(12, indices_, 0);
    cmd.set_storage_buffer(13, counters_, 0);
    cmd.set_storage_buffer(14, stats_buffer_, 0);
    cmd.set_storage_buffer(15, ribbons_, 0);
    cmd.dispatch(groups_for(std::max({pool_, kCounterCount, kMaxRibbons * kRibbonPoints}), 64));
    cmd.end_compute_pass();
    // Occlusion map: cleared (nothing occludes until it is first rendered).
    cmd.barrier(occlusion_map_, S::Undefined, S::DepthWrite);
    rhi::RenderPassDesc rp;
    rp.label = "Particle occlusion map clear";
    rp.depth = {occlusion_map_, rhi::LoadOp::Clear, rhi::StoreOp::Store, 0.0f};
    cmd.begin_render_pass(rp);
    cmd.end_render_pass();
    cmd.barrier(occlusion_map_, S::DepthWrite, S::ShaderRead);
    const bool ok = device.submit_immediate();
    device.destroy(flip0);
    device.destroy(sprite0);
    device.destroy(params);
    initialized_gpu_ = ok;
    return ok;
}

void ParticleSystem::shutdown(rhi::Device& device) {
    emitter_ring_.shutdown(device);
    list_ring_.shutdown(device);
    auto destroy = [&](auto& h) {
        if (h.valid()) device.destroy(h);
        h = {};
    };
    destroy(particles_);
    destroy(indices_);
    destroy(counters_);
    destroy(ribbons_);
    destroy(stats_buffer_);
    destroy(table_);
    destroy(quad_indices_);
    destroy(flipbook_atlas_);
    destroy(sprite_atlas_);
    destroy(occlusion_map_);
    destroy(dummy_color_);
    destroy(custom_atlas_);
    custom_images_.clear();
    destroy(atlas_sampler_);
    table_cpu_ = nullptr;
    effects_.clear();
    instances_ = {};
    slots_ = {};
    device_ = nullptr;
}

// ---- Effect registration (scene commit) -------------------------------------------------------

std::uint32_t ParticleSystem::custom_layer(const std::shared_ptr<const fx::TextureImage>& image) const {
    if (!image) return ~0u;
    for (std::size_t i = 0; i < custom_images_.size(); ++i) {
        if (custom_images_[i] == image) return static_cast<std::uint32_t>(i);
    }
    return ~0u;
}

// One sRGB array layer per custom texture, all resampled to the largest one's power-of-two
// size (frames keep their grid: UVs are relative), mips by the GPU. Remade only at a scene
// commit whose set of files differs (a new scene, a hot-reloaded texture or effect): it waits
// for the GPU first, so no frame in flight samples the old array while it is replaced.
void ParticleSystem::update_custom_textures() {
    ENGINE_PROFILE_FUNCTION();
    rhi::Device& device = *device_;
    device.wait_idle();
    if (custom_atlas_.valid()) device.destroy(custom_atlas_);
    custom_atlas_ = {};
    std::uint32_t size = 1;
    for (const auto& img : custom_images_) size = std::max({size, img->width, img->height});
    std::uint32_t pow2 = 1;
    while (pow2 < size && pow2 < kMaxCustomTextureSize) pow2 <<= 1;
    size = custom_images_.empty() ? 1u : pow2;
    const auto layers = static_cast<std::uint32_t>(std::max<std::size_t>(custom_images_.size(), 1));
    rhi::TextureDesc d;
    d.width = d.height = size;
    d.mip_levels = mip_count(size);
    d.array_layers = layers;
    d.type = rhi::TextureType::Texture2DArray;
    d.format = rhi::Format::RGBA8Srgb;
    d.usage = rhi::TextureUsage::Sampled;
    d.debug_name = "Particle custom textures";
    custom_atlas_ = device.create_texture(d);
    custom_size_ = size;
    const std::size_t layer_bytes = std::size_t{size} * size * 4;
    rhi::BufferDesc bd;
    bd.size = layer_bytes * layers;
    bd.usage = rhi::BufferUsage::CopySrc;
    bd.memory = rhi::MemoryType::Upload;
    bd.debug_name = "Particle custom texture staging";
    const rhi::BufferHandle staging = device.create_buffer(bd);
    auto* dst = staging.valid() ? static_cast<std::uint8_t*>(device.mapped_data(staging)) : nullptr;
    if (!custom_atlas_.valid() || dst == nullptr) {
        ENGINE_LOG_ERROR("Particles: custom texture array ({} x {} x {}) failed; custom textures are not drawn", size, size,
                         layers);
        if (staging.valid()) device.destroy(staging);
        custom_images_.clear();
        return;
    }
    std::memset(dst, 0xFF, bd.size);
    for (std::size_t l = 0; l < custom_images_.size(); ++l) {
        const fx::TextureImage& img = *custom_images_[l];
        std::uint8_t* out = dst + l * layer_bytes;
        // Bilinear resample (sRGB values; the atlas is usually already a power of two).
        for (std::uint32_t y = 0; y < size; ++y) {
            const float fy = (static_cast<float>(y) + 0.5f) * static_cast<float>(img.height) / static_cast<float>(size) - 0.5f;
            const int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, static_cast<int>(img.height) - 1);
            const int y1 = std::min(y0 + 1, static_cast<int>(img.height) - 1);
            const float ty = std::clamp(fy - static_cast<float>(y0), 0.0f, 1.0f);
            for (std::uint32_t x = 0; x < size; ++x) {
                const float fx = (static_cast<float>(x) + 0.5f) * static_cast<float>(img.width) / static_cast<float>(size) - 0.5f;
                const int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, static_cast<int>(img.width) - 1);
                const int x1 = std::min(x0 + 1, static_cast<int>(img.width) - 1);
                const float tx = std::clamp(fx - static_cast<float>(x0), 0.0f, 1.0f);
                for (int c = 0; c < 4; ++c) {
                    auto at = [&](int xx, int yy) {
                        return static_cast<float>(img.rgba[(static_cast<std::size_t>(yy) * img.width + static_cast<std::size_t>(xx)) * 4 + static_cast<std::size_t>(c)]);
                    };
                    const float v = (at(x0, y0) * (1.0f - tx) + at(x1, y0) * tx) * (1.0f - ty) +
                                    (at(x0, y1) * (1.0f - tx) + at(x1, y1) * tx) * ty;
                    out[(std::size_t{y} * size + x) * 4 + static_cast<std::size_t>(c)] =
                        static_cast<std::uint8_t>(std::clamp(v + 0.5f, 0.0f, 255.0f));
                }
            }
        }
    }
    using S = rhi::ResourceState;
    rhi::CommandList& cmd = device.begin_immediate();
    cmd.barrier(custom_atlas_, S::Undefined, S::CopyDst);
    for (std::uint32_t l = 0; l < layers; ++l) {
        cmd.copy_buffer_to_texture(staging, layer_bytes * l, std::size_t{size} * 4, custom_atlas_, 0, l, 0, size);
    }
    cmd.generate_mips(custom_atlas_);
    cmd.barrier(custom_atlas_, S::CopyDst, S::ShaderRead);
    double ms = 0.0;
    device.submit_immediate(&ms);
    device.destroy(staging);
    if (!custom_images_.empty()) {
        ENGINE_LOG_INFO("Particles: {} custom texture{} in a {} x {} array ({:.1f} MB, {:.2f} ms GPU)", custom_images_.size(),
                        custom_images_.size() == 1 ? "" : "s", size, size,
                        static_cast<double>(layer_bytes * layers) * 4.0 / 3.0 / (1024.0 * 1024.0), ms);
    }
}

void ParticleSystem::write_desc(std::uint32_t slot, const fx::EmitterDesc& e) {
    gpu::ParticleEmitterDesc d{};
    const bool ribbon = e.render.mode == fx::RenderMode::Ribbon;
    const bool mesh = e.shape.type == fx::EmitterShape::Mesh;
    // Mesh: z carries the offset along the normal (no thickness).
    d.shape = glm::vec4(static_cast<float>(e.shape.type), e.shape.radius, mesh ? e.shape.normal_offset : e.shape.thickness,
                        e.shape.angle_degrees * kDegrees);
    d.box = glm::vec4(e.shape.box_half_extents, e.local_space ? 1.0f : 0.0f);
    d.offset = glm::vec4(e.shape.offset, e.motion.inherit_velocity);
    d.velocity = glm::vec4(e.motion.velocity, 0.0f);
    d.speed_life = glm::vec4(e.motion.speed_min, e.motion.speed_max, e.motion.lifetime_min,
                             std::max(e.motion.lifetime_max, e.motion.lifetime_min));
    d.size_rot = glm::vec4(e.appearance.size_min, e.appearance.size_max, e.appearance.rotation_min * kDegrees,
                           e.appearance.rotation_max * kDegrees);
    d.motion = glm::vec4(e.appearance.spin_min * kDegrees, e.appearance.spin_max * kDegrees, e.motion.gravity * 9.81f,
                         std::max(e.motion.drag, 0.0f));
    d.accel = glm::vec4(e.motion.acceleration, std::clamp(e.motion.wind, 0.0f, 1.0f));
    d.turbulence = glm::vec4(e.motion.turbulence, e.motion.turbulence_frequency, e.motion.turbulence_speed,
                             std::clamp(e.appearance.color_variation, 0.0f, 1.0f));
    std::uint32_t code = texture_code(e.render.texture);
    const std::uint32_t custom = custom_layer(e.render.custom_texture);
    if (custom != ~0u) code = 0x200u | custom;  // atlas 2: custom textures
    d.render = glm::vec4(static_cast<float>(e.render.mode), static_cast<float>(e.render.blend), static_cast<float>(code),
                         std::max(e.render.soft_fade, 0.0f));
    fx::FlipbookDesc fb = e.render.flipbook;
    if (custom == ~0u && is_flipbook_texture(e.render.texture)) {
        // The built-in flipbooks' own layout (4 x 4 frames).
        fb.columns = 4;
        fb.rows = 4;
        fb.frame_count = fb.frame_count > 1 ? std::min(fb.frame_count, 16u) : 16u;
    }
    if (ribbon) fb.columns = fb.rows = fb.frame_count = 1;
    d.flipbook = glm::vec4(static_cast<float>(fb.columns), static_cast<float>(fb.rows),
                           static_cast<float>(fb.frame_count), std::max(fb.frame_rate, 0.0f));
    d.flipbook2 = glm::vec4(fb.random_start ? 1.0f : 0.0f, fb.blend_frames ? 1.0f : 0.0f, e.render.stretch,
                            std::max(e.render.camera_fade, 0.0f));
    const bool lit = e.render.lighting == fx::LightingMode::Lit;
    d.lighting = glm::vec4(lit ? 1.0f : 0.0f, std::clamp(e.render.lit_wrap, 0.0f, 1.0f),
                           std::max(e.render.lit_translucency, 0.0f),
                           lit ? e.appearance.emission : e.appearance.emissive_intensity);
    // x: mode | 4 when the emitter also collides with the physics shapes.
    const std::uint32_t collision = static_cast<std::uint32_t>(e.collision.mode) | (e.collision.shapes ? 4u : 0u);
    d.collision = glm::vec4(static_cast<float>(collision), e.collision.bounce, std::clamp(e.collision.friction, 0.0f, 1.0f),
                            e.collision.kill ? 1.0f : 0.0f);
    d.volume = e.camera_volume.enabled ? glm::vec4(glm::max(e.camera_volume.half_extents, glm::vec3(0.1f)),
                                                   e.camera_volume.height_offset)
                                       : glm::vec4(0.0f);
    d.misc = glm::vec4(std::max(e.render.distortion, 0.0f),
                       custom == ~0u && e.render.texture == fx::BuiltinTexture::Smoke ? 1.0f : 0.0f,
                       e.ribbon.width, std::max(e.ribbon.lifetime, 0.01f));
    std::memcpy(table_cpu_ + std::size_t{slot} * 16 * 4, &d, sizeof(d));

    // Curves: (color, opacity) and (size, rotation in radians, emissive, 0).
    const auto opacity = fx::bake(e.appearance.opacity);
    const auto size = fx::bake(e.appearance.size);
    const auto rotation = fx::bake(e.appearance.rotation, 0.0f);
    const auto emissive = fx::bake(e.appearance.emissive);
    float* c = table_cpu_ + (std::size_t{kMaxDescSlots} * 16 + std::size_t{slot} * 2 * kCurveSamples) * 4;
    for (std::uint32_t i = 0; i < kCurveSamples; ++i) {
        const glm::vec3 color = e.appearance.color.evaluate(static_cast<float>(i) / static_cast<float>(kCurveSamples - 1));
        const std::array<float, 4> a = {color.r, color.g, color.b, opacity[i]};
        const std::array<float, 4> b = {size[i], rotation[i] * kDegrees, emissive[i], 0.0f};
        std::memcpy(c + std::size_t{i} * 4, a.data(), sizeof(a));
        std::memcpy(c + (std::size_t{kCurveSamples} + i) * 4, b.data(), sizeof(b));
    }
    desc_mode_[slot] = static_cast<std::uint8_t>(e.render.mode);
    desc_blend_[slot] = static_cast<std::uint8_t>(e.render.blend);
    desc_distortion_[slot] = e.render.distortion > 0.0f;
    desc_sorted_[slot] = e.render.sort && e.render.blend != fx::BlendMode::Additive && !ribbon && !desc_distortion_[slot];
    desc_budget_[slot] = ribbon ? 0u : std::max(e.spawn.max_particles, 1u);
    desc_order_[slot] = e.render.draw_order;
}

void ParticleSystem::release_desc_slots(EffectEntry& e) {
    for (std::uint32_t k = 0; k < e.emitter_count; ++k) {
        const std::uint16_t s = e.desc_slots[k];
        desc_used_[s] = false;
        desc_free_frame_[s] = frame_ + frames_in_flight_ + 1;  // no frame in flight reads it then
    }
    e.emitter_count = 0;
}

void ParticleSystem::set_effects(std::span<const RenderEffectAsset> effects, std::span<const RenderEffectAsset> extra) {
    ENGINE_PROFILE_FUNCTION();
    if (table_cpu_ == nullptr) return;
    // Custom textures of every effect registered from now on (layers), before any description
    // is written (they name their layer).
    std::vector<std::shared_ptr<const fx::TextureImage>> images;
    auto collect = [&](const RenderEffectAsset& a) {
        if (!a.desc) return;
        for (const fx::EmitterDesc& em : a.desc->emitters) {
            const auto& img = em.render.custom_texture;
            if (!img || img->rgba.empty() || images.size() >= kMaxCustomTextures) continue;
            if (std::find(images.begin(), images.end(), img) == images.end()) images.push_back(img);
        }
    };
    for (const RenderEffectAsset& a : effects) collect(a);
    for (const RenderEffectAsset& a : extra) collect(a);
    const bool textures_changed = images != custom_images_;
    if (textures_changed) {
        custom_images_ = std::move(images);
        update_custom_textures();
    }
    std::vector<EffectEntry> next;
    next.reserve(effects.size() + extra.size());
    std::vector<bool> kept(effects_.size(), false);
    auto add = [&](const RenderEffectAsset& a) {
        if (!a.desc || a.desc->emitters.empty()) return;
        for (std::size_t i = 0; i < effects_.size(); ++i) {
            EffectEntry& old = effects_[i];
            if (!kept[i] && old.id == a.id && old.name == a.name && old.version == a.version && old.desc == a.desc) {
                kept[i] = true;
                // The layers moved: rewrite its descriptions (update_custom_textures waited for the GPU).
                if (textures_changed) {
                    for (std::uint32_t k = 0; k < old.emitter_count; ++k) write_desc(old.desc_slots[k], a.desc->emitters[k]);
                }
                next.push_back(std::move(old));
                return;
            }
        }
        EffectEntry e;
        e.id = a.id;
        e.name = a.name;
        e.version = a.version;
        e.desc = a.desc;
        const std::size_t n = std::min(a.desc->emitters.size(), fx::kMaxEmittersPerEffect);
        if (a.desc->emitters.size() > n) {
            ENGINE_LOG_WARN("Particles: effect {} has {} emitters; only the first {} are used", a.name,
                            a.desc->emitters.size(), n);
        }
        for (std::size_t k = 0; k < n; ++k) {
            std::uint32_t slot = kMaxDescSlots;
            for (std::uint32_t s = 0; s < kMaxDescSlots; ++s) {
                if (!desc_used_[s] && desc_free_frame_[s] <= frame_) {
                    slot = s;
                    break;
                }
            }
            if (slot == kMaxDescSlots) {
                ENGINE_LOG_ERROR("Particles: more than {} emitter descriptions; effect {} is not drawn", kMaxDescSlots,
                                 a.name);
                release_desc_slots(e);
                return;
            }
            desc_used_[slot] = true;
            e.desc_slots[k] = static_cast<std::uint16_t>(slot);
            e.emitter_count = static_cast<std::uint32_t>(k + 1);
            write_desc(slot, a.desc->emitters[k]);
        }
        float drain = 0.0f;
        for (std::size_t k = 0; k < n; ++k) {
            const fx::EmitterDesc& em = a.desc->emitters[k];
            drain = std::max(drain, em.render.mode == fx::RenderMode::Ribbon ? em.ribbon.lifetime : em.motion.lifetime_max);
        }
        e.drain_seconds = drain;
        next.push_back(std::move(e));
    };
    for (const RenderEffectAsset& a : effects) add(a);
    for (const RenderEffectAsset& a : extra) add(a);
    for (std::size_t i = 0; i < effects_.size(); ++i) {
        if (!kept[i]) release_desc_slots(effects_[i]);
    }
    effects_ = std::move(next);
    ++effects_generation_;
    // Instances whose effect is gone end now (their particles die in the next simulation).
    for (InstanceState& st : instances_) {
        if (st.id != 0 && find_entry(st.effect) == kNone) release_instance(st);
    }
    uses_distortion_ = uses_occlusion_ = uses_mesh_ = uses_shapes_ = false;
    for (const EffectEntry& e : effects_) {
        for (const fx::EmitterDesc& em : e.desc->emitters) {
            uses_distortion_ = uses_distortion_ || em.render.distortion > 0.0f;
            uses_occlusion_ = uses_occlusion_ || em.collision.mode == fx::CollisionMode::HeightMap;
            uses_mesh_ = uses_mesh_ || em.shape.type == fx::EmitterShape::Mesh;
            uses_shapes_ = uses_shapes_ || em.collision.shapes;
        }
    }
    stats_.effects = static_cast<std::uint32_t>(effects_.size());
    ENGINE_LOG_INFO("Particles: {} effects registered{}{}{}{}{}", effects_.size(), uses_distortion_ ? ", distortion" : "",
                    uses_occlusion_ ? ", top-down occlusion map" : "", uses_mesh_ ? ", mesh emitters" : "",
                    uses_shapes_ ? ", physics shape collision" : "",
                    custom_images_.empty() ? std::string() : std::format(", {} custom textures", custom_images_.size()));
}

std::uint32_t ParticleSystem::find_entry(fx::EffectId id) const {
    for (std::uint32_t i = 0; i < effects_.size(); ++i) {
        if (effects_[i].id == id) return i;
    }
    return kNone;
}

const fx::EffectDesc* ParticleSystem::find_effect(fx::EffectId id) const {
    const std::uint32_t i = find_entry(id);
    return i == kNone ? nullptr : effects_[i].desc.get();
}

}  // namespace engine
