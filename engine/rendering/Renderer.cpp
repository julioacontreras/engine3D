#include "rendering/Renderer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

#include <glm/gtc/matrix_transform.hpp>

#include "core/Log.h"
#include "core/Profiler.h"
#include "core/Time.h"
#include "platform/FileSystem.h"
#include "platform/Input.h"
#include "platform/Window.h"
#include "assets/GltfLoader.h"
#include "assets/Image.h"
#include "rendering/TemporalJitter.h"

namespace engine {
namespace {

// Matches VSInput in shaders/triangle.slang.
struct TriangleVertex {
    float position[2];
    float color[3];
};

constexpr std::size_t kUniformBytesPerFrame = 256 * 1024;
// Per-frame budgets of a scene upload (see README "Asynchronous scene upload"). CPU: main-
// thread time for resource creation and copies into the staging ring; bytes: staged per
// frame; GPU: IBL precomputation work submitted per frame, in samples (texels x samples per
// texel), sized from the frame's GPU headroom (smoothed frame interval - GPU frame time -
// 1 ms margin, clamped to 0.3-2.5 ms) at kIblMsPerSample. Measured on the M3 Pro: 0.1-0.2 ns
// per sample when the GPU runs it alone (GPU times of background work that overlaps frames
// read 2-5x higher, so they are not used to adapt the estimate). README "Asynchronous scene
// upload".
constexpr double kUploadCpuBudgetMs = 2.0;
constexpr std::size_t kUploadBytesPerFrame = 24u << 20;
constexpr double kIblMsPerSample = 2e-7;
constexpr double kIblMinGpuMs = 0.3, kIblMaxGpuMs = 2.5, kIblMarginMs = 1.0;
constexpr std::size_t kStagingRingBytes = 64u << 20;
constexpr float kPi = 3.14159265358979f;

// Default sun when neither the environment nor the model provides one.
const glm::vec3 kDefaultSunDirection = glm::normalize(glm::vec3(-0.35f, -0.85f, -0.4f));

bool is_masked(std::uint32_t kind) { return kind >= 2; }

// Rotates a direction by elevation/azimuth offsets in degrees (overlay sun controls).
glm::vec3 offset_direction(const glm::vec3& dir, float elevation_deg, float azimuth_deg) {
    const glm::vec3 to_sun = -dir;
    float elevation = std::asin(std::clamp(to_sun.y, -1.0f, 1.0f));
    float azimuth = std::atan2(to_sun.x, to_sun.z);
    elevation = std::clamp(elevation + glm::radians(elevation_deg), glm::radians(-89.0f), glm::radians(89.0f));
    azimuth += glm::radians(azimuth_deg);
    const glm::vec3 s(std::cos(elevation) * std::sin(azimuth), std::sin(elevation),
                      std::cos(elevation) * std::cos(azimuth));
    return -glm::normalize(s);
}

// Initial capacities of the per-frame lists. Growth past them is logged (it allocates in
// the frame loop); scene load reserves more when the scene's models need it.
constexpr std::size_t kInitialInstances = 512;
constexpr std::size_t kInitialDraws = 2048;

float luminance(const glm::vec3& c) { return 0.2126f * c.r + 0.7152f * c.g + 0.0722f * c.b; }

gpu::Light make_gpu_light(const glm::vec3& position, const glm::vec3& direction, const glm::vec3& color_intensity,
                          float range, bool spot, float inner_cone, float outer_cone) {
    gpu::Light g{};
    g.position_range = glm::vec4(position, range);
    g.color = glm::vec4(color_intensity, 0.0f);
    g.direction_type = glm::vec4(direction, spot ? 1.0f : 0.0f);
    const float cos_outer = std::cos(outer_cone), cos_inner = std::cos(inner_cone);
    const float scale = 1.0f / std::max(0.001f, cos_inner - cos_outer);
    g.spot = glm::vec4(scale, -cos_outer * scale, 0.0f, 0.0f);
    return g;
}

const char* transcode_name(TranscodeTarget t) {
    switch (t) {
        case TranscodeTarget::ASTC4x4: return "KTX2 -> ASTC 4x4";
        case TranscodeTarget::BC7: return "KTX2 -> BC7";
        case TranscodeTarget::RGBA8: return "KTX2 -> RGBA8";
    }
    return "";
}

}  // namespace

Renderer::Renderer() = default;
Renderer::~Renderer() { shutdown(); }

namespace {

// Development overrides read once at init (until game.json / command-line options exist
// for them): ENGINE_AA = off | taa | upscaler (or metalfx), ENGINE_RENDER_SCALE = 0.34..1,
// ENGINE_BLOOM = 0 | 1, ENGINE_SSAO = 0 | 1, ENGINE_DEBUG_VIEW = n (overlay debug view),
// ENGINE_CAMERA_MOTION = 1 (slow automatic orbit, for judging TAA ghosting),
// ENGINE_DEBUG_OVERLAY = 0 | 1 (debug overlay visible at start).
struct StartupSettings {
    bool show_debug_overlay = true;
};

void apply_environment_overrides(RenderSettings& rs, StartupSettings& s) {
    if (const char* aa = std::getenv("ENGINE_AA"); aa != nullptr) {
        const std::string_view v(aa);
        if (v == "off") rs.anti_aliasing = AntiAliasing::Off;
        if (v == "taa") rs.anti_aliasing = AntiAliasing::Taa;
        if (v == "upscaler" || v == "metalfx") rs.anti_aliasing = AntiAliasing::TemporalUpscaler;
        ENGINE_LOG_INFO("ENGINE_AA={} (development override)", v);
    }
    if (const char* scale = std::getenv("ENGINE_RENDER_SCALE"); scale != nullptr) {
        const float v = std::strtof(scale, nullptr);
        if (v > 0.0f) rs.render_scale = v;
        ENGINE_LOG_INFO("ENGINE_RENDER_SCALE={:.3f} (development override)", rs.render_scale);
    }
    if (const char* bloom = std::getenv("ENGINE_BLOOM"); bloom != nullptr) {
        rs.bloom = bloom[0] != '0';
        ENGINE_LOG_INFO("ENGINE_BLOOM={} (development override)", rs.bloom ? 1 : 0);
    }
    if (const char* ssao = std::getenv("ENGINE_SSAO"); ssao != nullptr) {
        rs.ssao = ssao[0] != '0';
        ENGINE_LOG_INFO("ENGINE_SSAO={} (development override)", rs.ssao ? 1 : 0);
    }
    if (const char* view = std::getenv("ENGINE_DEBUG_VIEW"); view != nullptr) {
        rs.debug_view = std::atoi(view);
        ENGINE_LOG_INFO("ENGINE_DEBUG_VIEW={} (development override)", rs.debug_view);
    }
    if (const char* overlay = std::getenv("ENGINE_DEBUG_OVERLAY"); overlay != nullptr) {
        s.show_debug_overlay = overlay[0] != '0';
        ENGINE_LOG_INFO("ENGINE_DEBUG_OVERLAY={} (development override)", s.show_debug_overlay ? 1 : 0);
    }
    if (const char* motion = std::getenv("ENGINE_CAMERA_MOTION"); motion != nullptr && motion[0] == '1') {
        rs.camera_motion_test = true;
        ENGINE_LOG_INFO("ENGINE_CAMERA_MOTION=1 (development override): camera orbits slowly");
    }
}

constexpr float kMinRenderScale = 0.34f;  // MetalFX supports up to 3x per axis

std::uint32_t groups_for(std::uint32_t size, std::uint32_t group) { return (size + group - 1) / group; }

}  // namespace

bool Renderer::init(Window& window, const RendererDesc& desc) {
    ENGINE_PROFILE_FUNCTION();
    window_ = &window;
    vsync_ = desc.vsync;
    // Development override: ENGINE_VSYNC=0 runs uncapped, so the GPU stays saturated and its
    // clock governor at the highest level; that gives comparable per-pass costs (with vsync
    // the governor lowers clocks until the frame just fits, which scales every pass time).
    if (const char* v = std::getenv("ENGINE_VSYNC"); v != nullptr && v[0] == '0') {
        vsync_ = false;
        ENGINE_LOG_INFO("ENGINE_VSYNC=0 (development override): presenting without vsync");
    }
    allow_screenshots_ = desc.allow_screenshots;
    settings_.anti_aliasing = desc.anti_aliasing;
    settings_.render_scale = desc.render_scale;
    StartupSettings startup;
    startup.show_debug_overlay = desc.show_debug_overlay;
    apply_environment_overrides(settings_, startup);
    show_debug_overlay_ = startup.show_debug_overlay;

    rhi::DeviceDesc dd;
    dd.shader_dir = fs::executable_directory() / "shaders";
    dd.frames_in_flight = 3;
    device_ = rhi::create_device(dd);
    if (!device_) return false;
    settings_.upscaler_available = device_->temporal_upscaler() != rhi::UpscalerKind::None;

    void* layer = window.metal_layer();
    if (layer == nullptr) return false;
    const Extent2D px = window.pixel_size();
    const Extent2D pt = window.size();
    const float scale = pt.width > 0 ? static_cast<float>(px.width) / static_cast<float>(pt.width) : 1.0f;
    rhi::SwapchainDesc sd;
    sd.native_surface = layer;
    sd.width = static_cast<std::uint32_t>(px.width);
    sd.height = static_cast<std::uint32_t>(px.height);
    sd.content_scale = scale;
    sd.format = output_format_;
    sd.vsync = vsync_;
    sd.allow_readback = allow_screenshots_;
    if (!device_->create_swapchain(sd)) return false;

    if (!uniforms_.init(*device_, kUniformBytesPerFrame)) return false;
    if (!instance_ring_.init(*device_, kInitialInstances * device_->uniform_buffer_alignment(), "Instance ring")) {
        return false;
    }
    instances_.reserve(kInitialInstances);
    main_draws_.reserve(kInitialDraws);
    for (auto& list : shadow_draws_) list.reserve(kInitialDraws);
    if (!create_shadow_map()) return false;
    if (!create_pipelines()) return false;
    if (!create_default_textures()) return false;
    if (!uploads_.init(*device_, kStagingRingBytes)) return false;
    if (!ibl_.create(*device_)) return false;
    if (!create_render_targets(sd.width, sd.height)) return false;
    if (!overlay_.init(*device_, output_format_, rhi::Format::Undefined, scale)) {
        ENGINE_LOG_ERROR("Debug overlay initialization failed");
        return false;
    }
    if (!debug_lines_.init(*device_, pipelines_, output_format_)) return false;
    content_scale_ = scale;

    const rhi::DeviceInfo info = device_->info();
    overlay_info_.backend = info.backend.data();
    overlay_info_.device = info.device_name.data();
    if (!load_scene_assets(desc.scene)) return false;
    start_hot_reload();

    ENGINE_LOG_INFO("Renderer ready: {}, output {}x{}, internal {}x{}; GPU memory {:.1f} MB allocated (material "
                    "textures {:.1f} MB, IBL {:.1f} MB)",
                    aa_label_, output_width_, output_height_, render_width_, render_height_,
                    static_cast<double>(device_->allocated_memory_bytes()) / (1024.0 * 1024.0),
                    overlay_info_.texture_memory_mb,
                    static_cast<double>(environment_.gpu_bytes()) / (1024.0 * 1024.0));
    return true;
}

void Renderer::start_hot_reload() {
#if defined(ENGINE_SHADER_HOT_RELOAD)
    ShaderHotReload::Config c;
    c.source_dir = ENGINE_SHADER_SOURCE_DIR;
    // Development override: watch a copy of the shader folder (tests edit the copy).
    if (const char* dir = std::getenv("ENGINE_SHADER_SOURCE_DIR"); dir != nullptr && dir[0] != '\0') {
        c.source_dir = dir;
    }
    c.slangc = ENGINE_SLANGC_PATH;
    c.output_dir = fs::executable_directory() / "shaders" / "hot_reload";
    hot_reload_.start(*device_, pipelines_, c);
#endif
}

void Renderer::shutdown() {
    if (!device_) return;
    device_->wait_idle();
    hot_reload_.stop();
    overlay_.shutdown();
    debug_lines_.shutdown(*device_);
    uniforms_.shutdown(*device_);
    instance_ring_.shutdown(*device_);
    uploads_.shutdown();  // waits for background work
    for (StagedModel& m : upload_.staged) unload_model(m.model);
    upload_.env.shutdown(*device_);
    upload_ = SceneUpload{};
    environment_.shutdown(*device_);
    ibl_.destroy(*device_);
    for (GpuModel& m : models_) unload_model(m);
    models_.clear();
    destroy_render_targets();
    pipelines_.destroy_all(*device_);
    auto destroy = [&](auto& h) {
        if (h.valid()) device_->destroy(h);
        h = {};
    };
    for (auto& v : shadow_layers_) destroy(v);
    destroy(triangle_buffer_);
    destroy(white_srgb_);
    destroy(white_linear_);
    destroy(flat_normal_);
    destroy(material_sampler_);
    destroy(data_sampler_);
    destroy(linear_clamp_);
    destroy(shadow_sampler_);
    destroy(exposure_texture_);
    destroy(shadow_map_);
    device_.reset();
    window_ = nullptr;
}

// ---- Resources ------------------------------------------------------------------------------

Renderer::AaMode Renderer::resolve_aa_mode(AntiAliasing requested) const {
    const bool upscaler = settings_.upscaler_available;
    switch (requested) {
        case AntiAliasing::Off: return AaMode::Off;
        case AntiAliasing::Taa: return AaMode::Taa;
        case AntiAliasing::TemporalUpscaler:
            if (!upscaler) ENGINE_LOG_WARN("No temporal upscaler on this device; using TAA");
            return upscaler ? AaMode::Upscaler : AaMode::Taa;
        case AntiAliasing::Auto: break;
    }
    // Auto prefers native TAA; see the comment on RendererDesc::anti_aliasing.
    return AaMode::Taa;
}

void Renderer::destroy_render_targets() {
    auto destroy = [&](auto& h) {
        if (h.valid()) device_->destroy(h);
        h = {};
    };
    for (auto& v : bloom_levels_) destroy(v);
    destroy(bloom_);
    destroy(hdr_color_);
    destroy(motion_);
    destroy(depth_);
    destroy(ssao_depth_);
    destroy(ssao_raw_);
    destroy(ssao_blurred_);
    for (auto& t : taa_history_) destroy(t);
    destroy(upscaled_);
    destroy(upscaler_);
    resolved_ = {};
    bloom_level_count_ = 0;
}

bool Renderer::create_render_targets(std::uint32_t output_width, std::uint32_t output_height) {
    ENGINE_PROFILE_FUNCTION();
    destroy_render_targets();
    output_width_ = output_width;
    output_height_ = output_height;
    applied_aa_ = settings_.anti_aliasing;
    settings_.render_scale = std::clamp(settings_.render_scale, kMinRenderScale, 1.0f);
    applied_scale_ = settings_.render_scale;
    upscale_scale_ = settings_.render_scale;
    aa_mode_ = resolve_aa_mode(settings_.anti_aliasing);

    auto set_render_size = [&] {
        render_scale_ = aa_mode_ == AaMode::Upscaler ? upscale_scale_ : 1.0f;
        render_width_ = std::max(1u, static_cast<std::uint32_t>(std::lround(output_width * render_scale_)));
        render_height_ = std::max(1u, static_cast<std::uint32_t>(std::lround(output_height * render_scale_)));
    };
    set_render_size();
    if (aa_mode_ == AaMode::Upscaler) {
        rhi::UpscalerDesc ud;
        ud.input_width = render_width_;
        ud.input_height = render_height_;
        ud.output_width = output_width_;
        ud.output_height = output_height_;
        ud.color_format = hdr_format_;
        ud.depth_format = depth_format_;
        ud.motion_format = motion_format_;
        ud.output_format = hdr_format_;
        ud.debug_name = "Temporal upscaler";
        upscaler_ = device_->create_upscaler(ud);
        if (!upscaler_.valid()) {
            ENGINE_LOG_WARN("Temporal upscaler unavailable at {}x{} -> {}x{}; using TAA at native resolution",
                            render_width_, render_height_, output_width_, output_height_);
            aa_mode_ = AaMode::Taa;
            set_render_size();
        }
    }

    auto make = [&](std::uint32_t w, std::uint32_t h, rhi::Format format, rhi::TextureUsage usage,
                    std::string_view name, std::uint32_t mips = 1) {
        rhi::TextureDesc td;
        td.width = w;
        td.height = h;
        td.mip_levels = mips;
        td.format = format;
        td.usage = usage;
        td.debug_name = name;
        return device_->create_texture(td);
    };
    using U = rhi::TextureUsage;
    hdr_color_ = make(render_width_, render_height_, hdr_format_, U::RenderTarget | U::Sampled, "HDR scene color");
    motion_ = make(render_width_, render_height_, motion_format_, U::RenderTarget | U::Sampled, "Motion vectors");
    // Sampled: SSAO, TAA and the upscaler read scene depth.
    depth_ = make(render_width_, render_height_, depth_format_, U::DepthStencil | U::Sampled, "Scene depth");
    ssao_width_ = std::max(1u, (render_width_ + 1) / 2);
    ssao_height_ = std::max(1u, (render_height_ + 1) / 2);
    ssao_depth_ = make(ssao_width_, ssao_height_, rhi::Format::R32Float, U::Storage | U::Sampled, "SSAO linear depth");
    ssao_raw_ = make(ssao_width_, ssao_height_, rhi::Format::R16Float, U::Storage | U::Sampled, "SSAO raw");
    ssao_blurred_ = make(ssao_width_, ssao_height_, rhi::Format::R16Float, U::Storage | U::Sampled, "SSAO");
    bool ok = hdr_color_.valid() && motion_.valid() && depth_.valid() && ssao_depth_.valid() && ssao_raw_.valid() &&
              ssao_blurred_.valid();
    if (aa_mode_ == AaMode::Taa) {
        for (auto& t : taa_history_) {
            t = make(render_width_, render_height_, hdr_format_, U::RenderTarget | U::Sampled, "TAA history");
            ok = ok && t.valid();
        }
    }
    if (aa_mode_ == AaMode::Upscaler) {
        upscaled_ = make(output_width_, output_height_, hdr_format_, U::Sampled | U::Storage | U::RenderTarget,
                         "Upscaled HDR color");
        ok = ok && upscaled_.valid();
    }
    if (!exposure_texture_.valid()) {
        exposure_texture_ = make(1, 1, rhi::Format::R16Float, U::RenderTarget | U::Sampled, "Exposure");
        ok = ok && exposure_texture_.valid();
    }
    resolved_width_ = aa_mode_ == AaMode::Upscaler ? output_width_ : render_width_;
    resolved_height_ = aa_mode_ == AaMode::Upscaler ? output_height_ : render_height_;

    // Bloom chain from half the resolved resolution down to ~1/64.
    const std::uint32_t bw = std::max(1u, resolved_width_ / 2), bh = std::max(1u, resolved_height_ / 2);
    std::uint32_t levels = 1;
    while (levels < kMaxBloomLevels && (bw >> levels) >= 8 && (bh >> levels) >= 8) ++levels;
    bloom_ = make(bw, bh, bloom_format_, U::RenderTarget | U::Sampled, "Bloom chain", levels);
    ok = ok && bloom_.valid();
    if (bloom_.valid()) {
        bloom_level_count_ = levels;
        for (std::uint32_t i = 0; i < levels; ++i) {
            rhi::TextureViewDesc v;
            v.texture = bloom_;
            v.base_mip = i;
            v.debug_name = "Bloom level";
            bloom_levels_[i] = device_->create_texture_view(v);
            bloom_width_[i] = std::max(1u, bw >> i);
            bloom_height_[i] = std::max(1u, bh >> i);
            ok = ok && bloom_levels_[i].valid();
        }
    }
    history_valid_ = false;

    char label[64];
    switch (aa_mode_) {
        case AaMode::Off: std::snprintf(label, sizeof(label), "no anti-aliasing"); break;
        case AaMode::Taa: std::snprintf(label, sizeof(label), "TAA"); break;
        case AaMode::Upscaler:
            std::snprintf(label, sizeof(label), "%s x%.2f",
                          device_->temporal_upscaler() == rhi::UpscalerKind::MetalFXTemporal ? "MetalFX temporal"
                                                                                               : "FSR",
                          static_cast<double>(output_width_) / static_cast<double>(render_width_));
            break;
    }
    aa_label_ = label;
    overlay_info_.anti_aliasing = aa_label_.c_str();
    overlay_info_.render_width = render_width_;
    overlay_info_.render_height = render_height_;
    return ok;
}

bool Renderer::create_shadow_map() {
    rhi::TextureDesc td;
    td.width = td.height = shadow_resolution_;
    td.array_layers = kShadowCascades;
    td.type = rhi::TextureType::Texture2DArray;
    td.format = shadow_format_;
    td.usage = rhi::TextureUsage::DepthStencil | rhi::TextureUsage::Sampled;
    td.debug_name = "Cascaded shadow map";
    shadow_map_ = device_->create_texture(td);
    if (!shadow_map_.valid()) return false;
    for (std::uint32_t c = 0; c < kShadowCascades; ++c) {
        rhi::TextureViewDesc v;
        v.texture = shadow_map_;
        v.type = rhi::TextureType::Texture2D;
        v.base_layer = c;
        v.debug_name = "Shadow cascade";
        shadow_layers_[c] = device_->create_texture_view(v);
        if (!shadow_layers_[c].valid()) return false;
    }
    return true;
}

bool Renderer::create_default_textures() {
    auto one_texel = [&](std::uint32_t rgba, rhi::Format format, std::string_view name) {
        rhi::TextureDesc td;
        td.format = format;
        td.debug_name = name;
        const rhi::TextureMipData mip{&rgba, 0};
        return device_->create_texture(td, std::span(&mip, 1));
    };
    white_srgb_ = one_texel(0xFFFFFFFFu, rhi::Format::RGBA8Srgb, "Default white (sRGB)");
    white_linear_ = one_texel(0xFFFFFFFFu, rhi::Format::RGBA8Unorm, "Default white (linear)");
    flat_normal_ = one_texel(0xFFFF8080u, rhi::Format::RGBA8Unorm, "Default flat normal");  // (128, 128, 255, 255)

    rhi::SamplerDesc ms;
    ms.max_anisotropy = 8.0f;
    ms.debug_name = "Material detail sampler";
    material_sampler_ = device_->create_sampler(ms);
    rhi::SamplerDesc ds;
    ds.debug_name = "Material data sampler";
    data_sampler_ = device_->create_sampler(ds);
    rhi::SamplerDesc lc;
    lc.address_u = lc.address_v = lc.address_w = rhi::AddressMode::ClampToEdge;
    lc.debug_name = "Linear clamp";
    linear_clamp_ = device_->create_sampler(lc);
    rhi::SamplerDesc sc;
    sc.address_u = sc.address_v = sc.address_w = rhi::AddressMode::ClampToEdge;
    sc.mip_filter = rhi::Filter::Nearest;
    sc.compare_enable = true;
    sc.compare = rhi::CompareOp::GreaterEqual;  // reverse Z: lit where receiver >= occluder
    sc.debug_name = "Shadow comparison";
    shadow_sampler_ = device_->create_sampler(sc);
    return white_srgb_.valid() && white_linear_.valid() && flat_normal_.valid() && material_sampler_.valid() &&
           data_sampler_.valid() &&
           linear_clamp_.valid() && shadow_sampler_.valid();
}

bool Renderer::create_pipelines() {
    ENGINE_PROFILE_FUNCTION();
    PipelineRegistry& r = pipelines_;
    const rhi::ShaderLibraryHandle pbr = r.load(*device_, "pbr");
    const rhi::ShaderLibraryHandle shadow = r.load(*device_, "shadow");
    const rhi::ShaderLibraryHandle sky = r.load(*device_, "sky");
    const rhi::ShaderLibraryHandle tonemap = r.load(*device_, "tonemap");
    const rhi::ShaderLibraryHandle triangle = r.load(*device_, "triangle");
    const rhi::ShaderLibraryHandle taa = r.load(*device_, "taa");
    const rhi::ShaderLibraryHandle bloom = r.load(*device_, "bloom");
    const rhi::ShaderLibraryHandle ssao_depth = r.load(*device_, "ssao_depth");
    const rhi::ShaderLibraryHandle ssao_gtao = r.load(*device_, "ssao_gtao");
    const rhi::ShaderLibraryHandle ssao_blur = r.load(*device_, "ssao_blur");
    if (!pbr.valid() || !shadow.valid() || !sky.valid() || !tonemap.valid() || !triangle.valid() || !taa.valid() ||
        !bloom.valid() || !ssao_depth.valid() || !ssao_gtao.valid() || !ssao_blur.valid()) {
        return false;
    }

    rhi::VertexLayout mesh_layout;
    mesh_layout.buffer_count = 1;
    mesh_layout.buffers[0] = {sizeof(MeshVertex), rhi::VertexStepRate::PerVertex};
    mesh_layout.attribute_count = 4;
    mesh_layout.attributes[0] = {0, 0, rhi::Format::RGB32Float, offsetof(MeshVertex, position)};
    mesh_layout.attributes[1] = {1, 0, rhi::Format::RGB32Float, offsetof(MeshVertex, normal)};
    mesh_layout.attributes[2] = {2, 0, rhi::Format::RGBA32Float, offsetof(MeshVertex, tangent)};
    mesh_layout.attributes[3] = {3, 0, rhi::Format::RG32Float, offsetof(MeshVertex, uv)};

    static constexpr std::array<std::string_view, 4> kPbrNames = {"PBR opaque", "PBR opaque double-sided",
                                                                  "PBR masked", "PBR masked double-sided"};
    static constexpr std::array<std::string_view, 4> kPrepassNames = {
        "Depth prepass opaque", "Depth prepass opaque double-sided", "Depth prepass masked",
        "Depth prepass masked double-sided"};
    bool ok = true;
    for (std::uint32_t k = 0; k < pbr_pipelines_.size(); ++k) {
        const rhi::CullMode cull = (k % 2 == 1) ? rhi::CullMode::None : rhi::CullMode::Back;
        // Prepass: the same vertex function and layout as the forward pass, so depths match
        // exactly; masked materials alpha-test, opaque ones have no fragment stage.
        rhi::GraphicsPipelineDesc d;
        d.debug_name = kPrepassNames[k];
        d.vertex = {pbr, "vertexMain"};
        if (is_masked(k)) d.fragment = {pbr, "fragmentDepthMasked"};
        d.vertex_layout = mesh_layout;
        d.cull_mode = cull;
        d.depth = {true, true, rhi::CompareOp::GreaterEqual};  // reverse Z
        d.depth_format = depth_format_;
        ok = r.add(*device_, d, prepass_pipelines_[k]) && ok;

        // Forward: depth Equal, no writes; no alpha test needed (the prepass discarded).
        rhi::GraphicsPipelineDesc p;
        p.debug_name = kPbrNames[k];
        p.vertex = {pbr, "vertexMain"};
        p.fragment = {pbr, "fragmentForward"};
        p.vertex_layout = mesh_layout;
        p.cull_mode = cull;
        p.depth = {true, false, rhi::CompareOp::Equal};
        p.color_count = 2;
        p.color_formats[0] = hdr_format_;
        p.color_formats[1] = motion_format_;
        p.depth_format = depth_format_;
        ok = r.add(*device_, p, pbr_pipelines_[k]) && ok;
    }

    // Shadows: no culling (thin and single-sided geometry still casts), dynamic bias.
    rhi::GraphicsPipelineDesc sp;
    sp.debug_name = "Shadow depth";
    sp.vertex = {shadow, "vertexDepth"};
    sp.vertex_layout.buffer_count = 1;
    sp.vertex_layout.buffers[0] = {sizeof(MeshVertex), rhi::VertexStepRate::PerVertex};
    sp.vertex_layout.attribute_count = 1;
    sp.vertex_layout.attributes[0] = {0, 0, rhi::Format::RGB32Float, offsetof(MeshVertex, position)};
    sp.cull_mode = rhi::CullMode::None;
    sp.depth = {true, true, rhi::CompareOp::GreaterEqual};
    sp.depth_bias = true;
    sp.depth_format = shadow_format_;
    ok = r.add(*device_, sp, shadow_pipeline_) && ok;
    rhi::GraphicsPipelineDesc smp = sp;
    smp.debug_name = "Shadow depth masked";
    smp.vertex = {shadow, "vertexMasked"};
    smp.fragment = {shadow, "fragmentMasked"};
    smp.vertex_layout.attribute_count = 2;
    smp.vertex_layout.attributes[1] = {1, 0, rhi::Format::RG32Float, offsetof(MeshVertex, uv)};
    ok = r.add(*device_, smp, shadow_masked_pipeline_) && ok;

    rhi::GraphicsPipelineDesc skyp;
    skyp.debug_name = "Sky";
    skyp.vertex = {sky, "vertexMain"};
    skyp.fragment = {sky, "fragmentMain"};
    skyp.cull_mode = rhi::CullMode::None;
    skyp.depth = {true, false, rhi::CompareOp::GreaterEqual};  // only where depth is still the far plane (0)
    skyp.color_count = 2;
    skyp.color_formats[0] = hdr_format_;
    skyp.color_formats[1] = motion_format_;
    skyp.depth_format = depth_format_;
    ok = r.add(*device_, skyp, sky_pipeline_) && ok;

    // Fullscreen passes: no vertex input, no depth.
    auto fullscreen = [&](rhi::ShaderLibraryHandle lib, std::string_view fragment, rhi::Format format,
                          std::string_view name) {
        rhi::GraphicsPipelineDesc d;
        d.debug_name = name;
        d.vertex = {lib, "vertexMain"};
        d.fragment = {lib, fragment};
        d.cull_mode = rhi::CullMode::None;
        d.color_count = 1;
        d.color_formats[0] = format;
        return d;
    };
    ok = r.add(*device_, fullscreen(tonemap, "fragmentMain", output_format_, "Tone mapping"), tonemap_pipeline_) && ok;
    ok = r.add(*device_, fullscreen(tonemap, "fragmentExposure", rhi::Format::R16Float, "Exposure"),
               exposure_pipeline_) &&
         ok;
    ok = r.add(*device_, fullscreen(taa, "fragmentMain", hdr_format_, "TAA"), taa_pipeline_) && ok;
    ok = r.add(*device_, fullscreen(bloom, "fragmentDownsample", bloom_format_, "Bloom downsample"),
               bloom_down_pipeline_) &&
         ok;
    rhi::GraphicsPipelineDesc up = fullscreen(bloom, "fragmentUpsample", bloom_format_, "Bloom upsample");
    up.blend[0].enable = true;  // additive: each level accumulates the blurred smaller levels
    up.blend[0].src_color = rhi::BlendFactor::One;
    up.blend[0].dst_color = rhi::BlendFactor::One;
    up.blend[0].src_alpha = rhi::BlendFactor::One;
    up.blend[0].dst_alpha = rhi::BlendFactor::One;
    ok = r.add(*device_, up, bloom_up_pipeline_) && ok;

    rhi::GraphicsPipelineDesc tri;
    tri.debug_name = "Test triangle";
    tri.vertex = {triangle, "vertexMain"};
    tri.fragment = {triangle, "fragmentMain"};
    tri.vertex_layout.buffer_count = 1;
    tri.vertex_layout.buffers[0] = {sizeof(TriangleVertex), rhi::VertexStepRate::PerVertex};
    tri.vertex_layout.attribute_count = 2;
    tri.vertex_layout.attributes[0] = {0, 0, rhi::Format::RG32Float, offsetof(TriangleVertex, position)};
    tri.vertex_layout.attributes[1] = {1, 0, rhi::Format::RGB32Float, offsetof(TriangleVertex, color)};
    tri.cull_mode = rhi::CullMode::None;
    tri.depth = {false, false, rhi::CompareOp::Always};
    tri.color_count = 2;
    tri.color_formats[0] = hdr_format_;
    tri.color_formats[1] = motion_format_;
    tri.depth_format = depth_format_;
    ok = r.add(*device_, tri, triangle_pipeline_) && ok;

    auto compute = [&](rhi::ShaderLibraryHandle lib, std::string_view name) {
        rhi::ComputePipelineDesc d;
        d.compute = {lib, "computeMain"};
        d.thread_group_size = {8, 8, 1};
        d.debug_name = name;
        return d;
    };
    ok = r.add(*device_, compute(ssao_depth, "SSAO depth"), ssao_depth_pipeline_) && ok;
    ok = r.add(*device_, compute(ssao_gtao, "GTAO"), ssao_gtao_pipeline_) && ok;
    ok = r.add(*device_, compute(ssao_blur, "SSAO blur"), ssao_blur_pipeline_) && ok;
    return ok;
}

TranscodeTarget Renderer::texture_transcode_target() const {
    if (!device_) return TranscodeTarget::RGBA8;
    return choose_transcode_target(device_->supports_format(rhi::Format::ASTC4x4Srgb),
                                   device_->supports_format(rhi::Format::BC7Srgb));
}

bool Renderer::begin_environment(const RenderEnvironment& env) {
    ENGINE_PROFILE_FUNCTION();
    SceneUpload& u = upload_;
    // The asset pipeline decoded, rotated and sun-extracted the image on a worker thread.
    // Without data (renderer init before any scene, or a missing file): the built-in sky,
    // which is small enough to prepare here.
    u.env_data = env.data;
    if (!u.env_data) {
        if (!env.hdri.empty()) {
            ENGINE_LOG_WARN("Environment {}: no decoded data; using the built-in sky", env.hdri.string());
        }
        std::string warning;
        u.env_fallback = EnvironmentData{};
        prepare_environment({}, env.rotation_degrees, u.env_fallback, warning);
    }
    const EnvironmentData& data = u.env_data ? *u.env_data : u.env_fallback;
    u.env_path = env.hdri;
    u.env_rotation = env.rotation_degrees;
    u.env_version = env.version;
    u.has_env = true;
    return u.env.begin(*device_, ibl_, data.image, uploads_, next_owner_++);
}

// The committed environment's sun and labels (commit_scene_upload).
void Renderer::apply_environment_lighting() {
    const EnvironmentData& data = upload_.env_data ? *upload_.env_data : upload_.env_fallback;
    environment_label_ = data.label;
    const SunEstimate& sun = data.sun;
    if (sun.found) {
        sun_direction_ = sun.direction;
        sun_illuminance_ = sun.illuminance;
        const glm::vec3 to_sun = -sun.direction;
        ENGINE_LOG_INFO("Environment sun: elevation {:.1f} deg, azimuth {:.1f} deg, illuminance ({:.1f}, {:.1f}, "
                        "{:.1f}); peak luminance {:.0f} clamped to {:.1f}; sky mean luminance {:.3f}",
                        glm::degrees(std::asin(to_sun.y)), glm::degrees(std::atan2(to_sun.x, to_sun.z)),
                        sun.illuminance.r, sun.illuminance.g, sun.illuminance.b, sun.peak_luminance,
                        sun.clamp_luminance, sun.sky_luminance);
    } else {
        // No distinct sun (studio, overcast, built-in sky): a moderate key light.
        sun_direction_ = kDefaultSunDirection;
        sun_illuminance_ = glm::vec3(1.0f, 0.97f, 0.92f) * (2.0f * kPi * sun.sky_luminance);
        ENGINE_LOG_INFO("Environment has no distinct sun (peak luminance {:.1f}, mean {:.3f}); using a default key "
                        "light",
                        sun.peak_luminance, sun.sky_luminance);
    }
    env_sun_direction_ = sun_direction_;
    env_sun_illuminance_ = sun_illuminance_;
    env_sky_luminance_ = sun.sky_luminance;
}

bool Renderer::prepare_model_tables(const RenderModelAsset& asset, StagedModel& staged) {
    ENGINE_PROFILE_FUNCTION();
    if (!asset.data) {
        if (asset.version == 0) return false;  // the asset failed to load; the asset manager logged why
        ENGINE_LOG_ERROR("Model {}: no decoded data for version {}; its instances are not drawn",
                         asset.path.string(), asset.version);
        return false;
    }
    staged.data = asset.data;
    staged.owner = next_owner_++;
    const ModelData& model = *asset.data;
    GpuModel& out = staged.model;
    const TranscodeTarget transcode_target = texture_transcode_target();
    out.id = asset.id;
    out.path = asset.path;
    out.version = asset.version;
    out.label = asset.path.filename().string();
    out.textures.assign(model.textures.size(), {});  // created by create_next_model_resource

    std::uint32_t compressed = 0;
    for (const TextureData& t : model.textures) {
        if (rhi::format_is_compressed(t.format)) ++compressed;
    }
    const auto total = static_cast<std::uint32_t>(model.textures.size());
    if (compressed == total && total > 0) {
        out.texture_label = transcode_name(transcode_target);
    } else if (compressed == 0) {
        out.texture_label = "PNG/JPEG -> RGBA8";
    } else {
        out.texture_label = std::to_string(compressed) + " of " + std::to_string(total) + " " +
                            transcode_name(transcode_target);
    }

    // Materials: uniform data in one GPU buffer, 256-byte aligned slots. Texture handles
    // are filled in by resolve_materials() once the textures exist.
    const std::size_t align = device_->uniform_buffer_alignment();
    staged.material_data.assign(model.materials.size() * align, 0);
    out.materials.reserve(model.materials.size());
    for (std::size_t i = 0; i < model.materials.size(); ++i) {
        const ModelMaterial& m = model.materials[i];
        GpuMaterial g;
        g.uniform_offset = i * align;
        g.masked = m.alpha_mode != AlphaMode::Opaque;  // BLEND is alpha-tested for now
        gpu::MaterialData d;
        d.base_color_factor = m.base_color_factor;
        d.emissive_factor = glm::vec4(m.emissive_factor, m.alpha_mode == AlphaMode::Mask ? m.alpha_cutoff : 0.5f);
        d.params = glm::vec4(m.metallic_factor, m.roughness_factor, m.normal_scale, m.occlusion_strength);
        std::memcpy(&staged.material_data[i * align], &d, sizeof(d));
        out.materials.push_back(g);
    }

    out.items.reserve(model.primitives.size());
    for (const ModelPrimitive& p : model.primitives) {
        const ModelMaterial& m = model.materials[p.material];
        DrawItem d;
        d.first_index = p.first_index;
        d.index_count = p.index_count;
        d.material = p.material;
        const bool masked = m.alpha_mode != AlphaMode::Opaque;
        d.kind = static_cast<PassKind>((masked ? 2 : 0) + (m.double_sided ? 1 : 0));
        d.mesh = p.mesh;
        d.node = p.node;
        d.bounds_min = p.bounds_min;
        d.bounds_max = p.bounds_max;
        out.items.push_back(d);
    }
    std::sort(out.items.begin(), out.items.end(), [](const DrawItem& a, const DrawItem& b) {
        return a.kind != b.kind ? a.kind < b.kind : a.material < b.material;
    });

    // Meshes (mesh_renderer.mesh): the items of each mesh's first node, contiguous in
    // mesh_items, drawn in the mesh's own space (the node transform removed again).
    out.meshes.resize(model.meshes.size());
    for (std::size_t k = 0; k < model.meshes.size(); ++k) {
        const ModelMesh& src = model.meshes[k];
        MeshInfo& mi = out.meshes[k];
        mi.name = src.name;
        mi.first_item = static_cast<std::uint32_t>(out.mesh_items.size());
        if (src.first_node == ~0u) continue;
        mi.bounds_min = glm::vec3(std::numeric_limits<float>::max());
        mi.bounds_max = glm::vec3(std::numeric_limits<float>::lowest());
        for (std::uint32_t i = 0; i < out.items.size(); ++i) {
            const DrawItem& d = out.items[i];
            if (d.mesh != k || d.node != src.first_node) continue;
            out.mesh_items.push_back(i);
            mi.bounds_min = glm::min(mi.bounds_min, d.bounds_min);
            mi.bounds_max = glm::max(mi.bounds_max, d.bounds_max);
        }
        mi.item_count = static_cast<std::uint32_t>(out.mesh_items.size()) - mi.first_item;
        const glm::mat4& node = src.node_world;
        mi.valid = mi.item_count > 0 && std::abs(glm::determinant(glm::mat3(node))) > 1e-12f;
        if (mi.valid) mi.unbake = glm::inverse(node);
        if (mi.valid && glm::determinant(glm::mat3(node)) < 0.0f) {
            // Its winding was flipped at load; unbaking the mirror would flip it back
            // and back-face culling would show the inside. Keep the file placement.
            mi.unbake = glm::mat4(1.0f);
            ENGINE_LOG_WARN("Model {}: mesh {} ('{}') has a mirroring node transform; mesh_renderer.mesh draws it "
                            "where the file places it",
                            out.label, k, mi.name);
        }
    }

    // Lights: the first directional light can replace the environment's sun; point and
    // spot lights follow each instance.
    for (const ModelLight& l : model.lights) {
        if (l.type == ModelLightType::Directional) {
            if (!out.has_sun) {
                out.has_sun = true;
                out.sun_direction = l.direction;
                out.sun_illuminance = l.color * l.intensity;
            }
            continue;
        }
        ModelPointLight pl;
        pl.position = l.position;
        pl.direction = l.direction;
        pl.light = make_gpu_light(l.position, l.direction, l.color * l.intensity, l.range, l.type == ModelLightType::Spot,
                                  l.inner_cone, l.outer_cone);
        out.lights.push_back(pl);
    }

    out.triangles = static_cast<std::uint32_t>(model.indices.size() / 3);
    out.bounds_min = model.bounds_min;
    out.bounds_max = model.bounds_max;
    return true;
}

bool Renderer::create_next_model_resource(StagedModel& staged) {
    if (staged.prepared || staged.failed) return false;
    const ModelData& model = *staged.data;
    GpuModel& out = staged.model;
    if (staged.next_resource == 0) {
        // Buffers (GpuOnly), filled through the staging ring.
        rhi::BufferDesc vb;
        vb.size = model.vertices.size() * sizeof(MeshVertex);
        vb.usage = rhi::BufferUsage::Vertex | rhi::BufferUsage::CopyDst;
        vb.debug_name = "Model vertices";
        out.vertex_buffer = device_->create_buffer(vb);
        rhi::BufferDesc ib;
        ib.size = model.indices.size() * sizeof(std::uint32_t);
        ib.usage = rhi::BufferUsage::Index | rhi::BufferUsage::CopyDst;
        ib.debug_name = "Model indices";
        out.index_buffer = device_->create_buffer(ib);
        rhi::BufferDesc mb;
        mb.size = staged.material_data.size();
        mb.usage = rhi::BufferUsage::Uniform | rhi::BufferUsage::CopyDst;
        mb.debug_name = "Materials";
        out.material_buffer = device_->create_buffer(mb);
        if (!out.vertex_buffer.valid() || !out.index_buffer.valid() || !out.material_buffer.valid()) {
            staged.failed = true;
            return false;
        }
        uploads_.enqueue_buffer(staged.owner, out.vertex_buffer, model.vertices.data(), vb.size);
        uploads_.enqueue_buffer(staged.owner, out.index_buffer, model.indices.data(), ib.size);
        uploads_.enqueue_buffer(staged.owner, out.material_buffer, staged.material_data.data(), mb.size);
    } else {
        const std::uint32_t i = staged.next_resource - 1;
        const TextureData& t = model.textures[i];
        if (t.format != rhi::Format::Undefined && !t.mips.empty() && t.mips.size() <= UploadQueue::kMaxMips) {
            rhi::TextureDesc td;
            td.width = t.width;
            td.height = t.height;
            td.mip_levels = static_cast<std::uint32_t>(t.mips.size());
            td.format = t.format;
            td.usage = rhi::TextureUsage::Sampled;
            td.debug_name = "Material texture";
            const rhi::TextureHandle h = device_->create_texture(td);
            if (h.valid()) {
                std::array<const void*, UploadQueue::kMaxMips> mips{};
                for (std::size_t m = 0; m < t.mips.size(); ++m) mips[m] = t.mips[m].data();
                uploads_.enqueue_texture(staged.owner, h, t.format, t.width, t.height,
                                         std::span<const void* const>(mips.data(), t.mips.size()));
                out.texture_bytes += t.byte_size();
            }
            out.textures[i] = h;  // invalid = decode/upload failed: the default is used
        }
    }
    ++staged.next_resource;
    if (staged.next_resource > model.textures.size()) staged.prepared = true;
    return true;
}

void Renderer::resolve_materials(GpuModel& out) {
    const ModelData* model = nullptr;
    for (const StagedModel& s : upload_.staged) {
        if (&s.model == &out) model = s.data.get();
    }
    if (model == nullptr) return;
    for (std::size_t i = 0; i < out.materials.size(); ++i) {
        const ModelMaterial& m = model->materials[i];
        auto pick = [&](const std::optional<std::uint32_t>& slot, rhi::TextureHandle fallback) {
            return slot && *slot < out.textures.size() && out.textures[*slot].valid() ? out.textures[*slot] : fallback;
        };
        GpuMaterial& g = out.materials[i];
        g.base_color = pick(m.base_color, white_srgb_);
        g.metallic_roughness = pick(m.metallic_roughness, white_linear_);
        g.normal = pick(m.normal, flat_normal_);
        g.occlusion = pick(m.occlusion, white_linear_);
        g.emissive = pick(m.emissive, white_srgb_);
    }
}

bool Renderer::create_triangle() {
    if (triangle_buffer_.valid()) return true;
    const std::array<TriangleVertex, 3> verts = {{
        {{0.0f, 0.6f}, {1.0f, 0.2f, 0.2f}},
        {{-0.6f, -0.5f}, {0.2f, 1.0f, 0.2f}},
        {{0.6f, -0.5f}, {0.2f, 0.3f, 1.0f}},
    }};
    rhi::BufferDesc vb;
    vb.size = sizeof(verts);
    vb.usage = rhi::BufferUsage::Vertex;
    vb.debug_name = "Triangle vertices";
    triangle_buffer_ = device_->create_buffer(vb, verts.data());
    return triangle_buffer_.valid();
}

void Renderer::unload_model(GpuModel& model) {
    auto destroy = [&](auto& h) {
        if (h.valid()) device_->destroy(h);
        h = {};
    };
    for (rhi::TextureHandle& t : model.textures) destroy(t);
    destroy(model.vertex_buffer);
    destroy(model.index_buffer);
    destroy(model.material_buffer);
    model = GpuModel{};
}

void Renderer::update_model_labels() {
    texture_bytes_ = 0;
    for (const GpuModel& m : models_) texture_bytes_ += m.texture_bytes;
    if (models_.empty()) {
        model_label_ = "test triangle (the scene has no mesh_renderer)";
        texture_label_.clear();
    } else if (models_.size() == 1) {
        model_label_ = models_.front().label;
        texture_label_ = models_.front().texture_label;
    } else {
        model_label_ = std::to_string(models_.size()) + " models: ";
        for (std::size_t i = 0; i < models_.size(); ++i) {
            if (i > 0) model_label_ += ", ";
            if (i == 3) {
                model_label_ += "...";
                break;
            }
            model_label_ += models_[i].label;
        }
        texture_label_ = models_.front().texture_label;
    }
    overlay_info_.model = model_label_.c_str();
    overlay_info_.environment = environment_label_.c_str();
    overlay_info_.texture_format = texture_label_.c_str();
    overlay_info_.texture_memory_mb = static_cast<double>(texture_bytes_) / (1024.0 * 1024.0);
}

// ---- Asynchronous scene upload ---------------------------------------------------------------

void Renderer::drop_staged(StagedModel& m) {
    uploads_.cancel(m.owner);
    unload_model(m.model);
    m = StagedModel{};
}

void Renderer::begin_scene_upload(const SceneRenderAssets& assets) {
    ENGINE_PROFILE_FUNCTION();
    if (!device_) return;
    SceneUpload& u = upload_;
    const bool replacing = u.active;
    u.active = true;
    u.assets = assets;
    u.start_ns = replacing ? u.start_ns : Clock::now_ns();
    if (!replacing) {
        u.frames = 0;
        u.bytes = 0;
        u.worst_frame_ms = 0.0;
    }

    // Environment: keep the active one, or the one already being precomputed, when the
    // request names the same (hdri, rotation, version).
    const RenderEnvironment& env = assets.environment;
    const bool active_env = environment_loaded_ && env.hdri == environment_path_ &&
                            env.rotation_degrees == environment_rotation_ && env.version == environment_version_;
    const bool staged_env = u.has_env && env.hdri == u.env_path && env.rotation_degrees == u.env_rotation &&
                            env.version == u.env_version;
    if (u.has_env && (active_env || !staged_env)) {
        uploads_.cancel(u.env.owner());  // its source copy reads env_data, released below
        u.env.shutdown(*device_);
        u.has_env = false;
        u.env_data.reset();
    }
    if (!active_env && !staged_env && !begin_environment(env)) {
        ENGINE_LOG_ERROR("Environment upload could not start; keeping the current environment");
        uploads_.cancel(u.env.owner());
        u.env.shutdown(*device_);
        u.has_env = false;
    }

    // Models: those the renderer holds (active or staged) at the same (path, version) are
    // kept; staged ones the request no longer uses are dropped; the rest are staged.
    auto same = [](const GpuModel& m, const RenderModelAsset& a) { return m.path == a.path && m.version == a.version; };
    for (StagedModel& m : u.staged) {
        const bool wanted = std::any_of(assets.models.begin(), assets.models.end(),
                                        [&](const RenderModelAsset& a) { return same(m.model, a); });
        if (!wanted) drop_staged(m);
    }
    std::erase_if(u.staged, [](const StagedModel& m) { return m.owner == 0; });
    std::size_t total_items = 0;
    for (const RenderModelAsset& a : assets.models) {
        const bool held = std::any_of(models_.begin(), models_.end(), [&](const GpuModel& m) {
            return m.vertex_buffer.valid() && same(m, a);
        }) || std::any_of(u.staged.begin(), u.staged.end(), [&](const StagedModel& m) { return same(m.model, a); });
        if (held) continue;
        StagedModel m;
        if (prepare_model_tables(a, m)) {
            total_items += m.model.items.size();
            u.staged.push_back(std::move(m));
        }
    }
    for (const GpuModel& m : models_) total_items += m.items.size();
    // Draw lists: room for every item of every model a few times over before any growth
    // (allocates here, at load time, not in the frame loop).
    const std::size_t draws = std::max(kInitialDraws, total_items * 4);
    main_draws_.reserve(draws);
    for (auto& list : shadow_draws_) list.reserve(draws);
    if (assets.models.empty() && !create_triangle()) ENGINE_LOG_ERROR("Test triangle creation failed");

    std::size_t new_textures = 0;
    for (const StagedModel& m : u.staged) new_textures += m.model.textures.size();
    ENGINE_LOG_INFO("Scene upload {}: {} new models ({} textures), environment {}", replacing ? "replaced" : "started",
                    u.staged.size(), new_textures,
                    u.has_env ? "new" : "unchanged");
}

bool Renderer::advance_scene_upload(bool blocking) {
    SceneUpload& u = upload_;
    if (!u.active) return false;
    const std::int64_t start = Clock::now_ns();
    const std::int64_t deadline = blocking ? std::numeric_limits<std::int64_t>::max()
                                           : start + static_cast<std::int64_t>(kUploadCpuBudgetMs * 1e6);
    const std::size_t max_bytes = blocking ? std::numeric_limits<std::size_t>::max() : kUploadBytesPerFrame;
    uploads_.poll();

    // Copies first (they keep the staging ring busy), then the next resources to create.
    std::size_t copied = 0;
    while (true) {
        copied += uploads_.pump(deadline, max_bytes - copied);
        if (uploads_.has_tasks() || copied >= max_bytes || Clock::now_ns() >= deadline) break;
        bool created = false;
        for (StagedModel& m : u.staged) {
            if (create_next_model_resource(m)) {
                created = true;
                break;
            }
        }
        if (!created) break;
    }
    u.bytes += copied;

    if (u.has_env && !u.env.recorded()) {
        const double headroom = smoothed_interval_ms_ - smoothed_gpu_ms_ - kIblMarginMs;
        const double gpu_ms = std::clamp(headroom, kIblMinGpuMs, kIblMaxGpuMs);
        u.env.record(uploads_, ibl_, blocking ? 1e15 : gpu_ms / kIblMsPerSample);
    }
    uploads_.submit();
    ++u.frames;
    u.worst_frame_ms = std::max(u.worst_frame_ms, ns_to_ms(Clock::now_ns() - start));

    // Done when every resource exists, every copy and dispatch is recorded and the GPU
    // has finished them.
    for (const StagedModel& m : u.staged) {
        if (!m.prepared && !m.failed) return false;
    }
    if (u.has_env && !u.env.recorded()) return false;
    if (!uploads_.idle()) return false;
    if (u.has_env) u.env.finish(*device_);
    return true;
}

bool Renderer::update_scene_upload() {
    ENGINE_PROFILE_SCOPE("Scene upload");
    return advance_scene_upload(false);
}

void Renderer::commit_scene_upload() {
    ENGINE_PROFILE_FUNCTION();
    SceneUpload& u = upload_;
    if (!u.active) return;
    if (u.has_env && !u.env.ready()) {
        ENGINE_LOG_ERROR("commit_scene_upload before the upload finished; ignored");
        return;
    }
    const SceneRenderAssets& assets = u.assets;

    if (u.has_env) {
        // The previous environment's textures may still be read by frames in flight; the
        // RHI keeps them alive until those finish.
        environment_.shutdown(*device_);
        environment_ = std::move(u.env);
        environment_loaded_ = true;
        environment_path_ = u.env_path;
        environment_rotation_ = u.env_rotation;
        environment_version_ = u.env_version;
        apply_environment_lighting();
        u.has_env = false;
    }

    // Models, in the request's order: active ones kept, staged ones moved in, the rest
    // released.
    std::vector<GpuModel> next;
    next.reserve(assets.models.size());
    for (const RenderModelAsset& a : assets.models) {
        auto kept = std::find_if(models_.begin(), models_.end(), [&](const GpuModel& m) {
            return m.vertex_buffer.valid() && m.path == a.path && m.version == a.version;
        });
        if (kept != models_.end()) {
            kept->id = a.id;
            next.push_back(std::move(*kept));
            models_.erase(kept);
            continue;
        }
        auto staged = std::find_if(u.staged.begin(), u.staged.end(), [&](const StagedModel& m) {
            return m.model.path == a.path && m.model.version == a.version;
        });
        if (staged == u.staged.end()) continue;  // failed to load: not drawn
        if (staged->failed) {
            ENGINE_LOG_ERROR("Model {}: GPU resource creation failed; its instances are not drawn",
                             staged->model.label);
            drop_staged(*staged);
            continue;
        }
        resolve_materials(staged->model);
        staged->model.id = a.id;
        next.push_back(std::move(staged->model));
        staged->model = GpuModel{};
    }
    for (GpuModel& m : models_) unload_model(m);
    models_ = std::move(next);
    for (StagedModel& m : u.staged) {
        if (m.model.vertex_buffer.valid()) drop_staged(m);  // staged twice in one request
    }
    u.staged.clear();

    model_slot_.clear();
    for (std::uint32_t i = 0; i < models_.size(); ++i) {
        const RenderModelId id = models_[i].id;
        if (id >= model_slot_.size()) model_slot_.resize(std::size_t{id} + 1, ~0u);
        model_slot_[id] = i;
    }

    // Base sun: the environment's, or the first model's glTF directional light.
    base_sun_direction_ = env_sun_direction_;
    base_sun_illuminance_ = env_sun_illuminance_;
    for (const GpuModel& m : models_) {
        if (!m.has_sun) continue;
        base_sun_direction_ = m.sun_direction;
        base_sun_illuminance_ = m.sun_illuminance;
        break;
    }
    update_model_labels();

    settings_.exposure_ev = assets.environment.exposure_ev;
    history_valid_ = false;
    have_prev_view_proj_ = false;
    scene_calibrated_ = false;
    orbit_framed_ = false;
    debug_camera_ = false;
    warned_missing_model_ = 0;
    warned_bad_mesh_ = false;
    warned_lights_ = false;

    ENGINE_LOG_INFO("Scene upload committed {:.1f} ms after it started: {} frames, {:.1f} MB staged, worst "
                    "main-thread step {:.2f} ms; {} models",
                    ns_to_ms(Clock::now_ns() - u.start_ns), u.frames,
                    static_cast<double>(u.bytes) / (1024.0 * 1024.0), u.worst_frame_ms, models_.size());
    u.assets = {};  // drops the CPU data references
    u.env_data.reset();
    u.env_fallback = EnvironmentData{};
    u.active = false;
}

bool Renderer::load_scene_assets(const SceneRenderAssets& assets) {
    ENGINE_PROFILE_FUNCTION();
    if (!device_) return false;
    begin_scene_upload(assets);
    while (!advance_scene_upload(true)) {
        uploads_.wait();  // staging ring full or GPU still busy: let it drain
    }
    commit_scene_upload();
    // Blocking path (start-up, window hidden): a warm-up frame, so the first frames of the
    // loop do not pay for first use of render targets, textures and pipelines.
    device_->wait_idle();
    warm_up();
    return true;
}

template <typename T>
void Renderer::push_logged(std::vector<T>& list, const T& value, const char* what) {
    if (list.size() == list.capacity()) {
        ENGINE_LOG_WARN("Renderer: more than {} {} this frame; the list grows to {} (allocates in the frame loop)",
                        list.capacity(), what, list.capacity() * 2);
        list.reserve(list.capacity() * 2);
    }
    list.push_back(value);
}

void Renderer::resolve_instances(const RenderWorld& world) {
    instances_.clear();
    bool have_bounds = false;
    glm::vec3 bmin(0.0f), bmax(0.0f);
    for (const RenderMeshInstance& m : world.meshes) {
        const std::uint32_t slot = m.model < model_slot_.size() ? model_slot_[m.model] : ~0u;
        if (slot == ~0u) {
            if (warned_missing_model_ < 4) {
                ++warned_missing_model_;
                ENGINE_LOG_WARN("Renderer: instance of entity {} uses model id {}, which the scene's assets do not "
                                "list (or which failed to load); it is not drawn",
                                m.entity, m.model);
            }
            continue;
        }
        const GpuModel& model = models_[slot];
        FrameInstance fi;
        fi.model = slot;
        fi.casts_shadows = m.casts_shadows;
        std::int32_t mesh = m.mesh_index;
        if (mesh < 0 && !m.mesh_name.empty()) {
            for (std::size_t k = 0; k < model.meshes.size(); ++k) {
                if (model.meshes[k].name == m.mesh_name) {
                    mesh = static_cast<std::int32_t>(k);
                    break;
                }
            }
            if (mesh < 0) mesh = std::numeric_limits<std::int32_t>::max();  // not found
        }
        glm::vec3 lmin = model.bounds_min, lmax = model.bounds_max;
        glm::mat4 unbake(1.0f);
        if (mesh >= 0) {
            if (static_cast<std::size_t>(mesh) >= model.meshes.size() || !model.meshes[mesh].valid) {
                if (!warned_bad_mesh_) {
                    warned_bad_mesh_ = true;
                    ENGINE_LOG_WARN("Renderer: entity {}: model {} has no drawable mesh {}{}{} ({} meshes); not drawn",
                                    m.entity, model.label, m.mesh_name.empty() ? std::to_string(m.mesh_index) : "'",
                                    m.mesh_name, m.mesh_name.empty() ? "" : "'", model.meshes.size());
                }
                continue;
            }
            const MeshInfo& mi = model.meshes[static_cast<std::size_t>(mesh)];
            unbake = mi.unbake;
            lmin = mi.bounds_min;
            lmax = mi.bounds_max;
        }
        fi.mesh = mesh;
        fi.world = m.world * unbake;
        fi.previous_world = m.previous_world * unbake;
        const Aabb box = transform_aabb(fi.world, lmin, lmax);
        fi.bounds_min = box.min;
        fi.bounds_max = box.max;
        bmin = have_bounds ? glm::min(bmin, box.min) : box.min;
        bmax = have_bounds ? glm::max(bmax, box.max) : box.max;
        have_bounds = true;
        push_logged(instances_, fi, "instances");
    }
    if (have_bounds) {
        scene_min_ = bmin;
        scene_max_ = bmax;
    } else {
        scene_min_ = glm::vec3(-1.0f);
        scene_max_ = glm::vec3(1.0f);
    }
}

void Renderer::apply_lights(const RenderWorld& world) {
    // The first directional light replaces the environment's sun; point and spot lights
    // (scene lights first, then the models' glTF lights per instance) fill the light list.
    sun_direction_ = base_sun_direction_;
    sun_illuminance_ = base_sun_illuminance_;
    sun_casts_shadows_ = true;
    bool have_sun = false;
    light_count_ = 0;
    std::uint32_t dropped = 0;
    for (const RenderLight& l : world.lights) {
        if (l.type == RenderLightType::Directional) {
            if (!have_sun) {
                sun_direction_ = l.direction;
                sun_illuminance_ = l.color * l.intensity;
                sun_casts_shadows_ = l.casts_shadows;
                have_sun = true;
            }
            continue;
        }
        if (light_count_ >= gpu::kMaxLights) {
            ++dropped;
            continue;
        }
        lights_[light_count_++] = make_gpu_light(l.position, l.direction, l.color * l.intensity, l.range,
                                                 l.type == RenderLightType::Spot, l.inner_cone_radians,
                                                 l.outer_cone_radians);
    }
    for (const FrameInstance& fi : instances_) {
        const GpuModel& model = models_[fi.model];
        for (const ModelPointLight& pl : model.lights) {
            if (light_count_ >= gpu::kMaxLights) {
                ++dropped;
                continue;
            }
            gpu::Light g = pl.light;
            g.position_range = glm::vec4(glm::vec3(fi.world * glm::vec4(pl.position, 1.0f)), g.position_range.w);
            const glm::vec3 d = glm::vec3(fi.world * glm::vec4(pl.direction, 0.0f));
            const float len = glm::length(d);
            g.direction_type = glm::vec4(len > 0.0f ? d / len : pl.direction, g.direction_type.w);
            lights_[light_count_++] = g;
        }
    }
    if (dropped > 0 && !warned_lights_) {
        warned_lights_ = true;
        ENGINE_LOG_WARN("Renderer: {} point and spot lights this frame; only the first {} are used",
                        light_count_ + dropped, gpu::kMaxLights);
    }
}

void Renderer::calibrate_scene(const RenderWorld& world) {
    // Cascades cover the scene from anywhere inside it; fixed per scene so splits never move.
    const float scene_size = glm::length(scene_max_ - scene_min_);
    settings_.shadow_distance = std::clamp(scene_size, 1.0f, 200.0f);
    // AO radius: contact-scale occlusion, ~2% of the scene (0.7 m in Sponza, 7 mm on a 35 cm bottle).
    settings_.ssao_radius = std::clamp(scene_size * 0.02f, 0.005f, 1.0f);

    // Exposure. The environment map is in relative units; the sun in use (a scene
    // directional light in lux, else a glTF one, else the environment's own) sets the
    // absolute scale: the environment counts as `environment_scale_` lux per unit, which
    // keeps the photographed sun-to-sky ratio whatever the sun's lux value. Rendering
    // stays in the environment's units (lights are divided by the scale), so radiance stays
    // in the same range as without a scene sun and far from the RGBA16F limit (65504)
    // even for a 100000 lux sun. The automatic base exposure maps a white Lambertian
    // surface lit by that sun and the sky to ~1, so the image depends on the sun's
    // direction and color, not its absolute value.
    const float env_sun = luminance(env_sun_illuminance_);
    const float sun = luminance(sun_illuminance_);
    environment_scale_ = env_sun > 0.0f && sun > 0.0f ? sun / env_sun : 1.0f;
    light_scale_ = 1.0f / environment_scale_;
    const float white_radiance = (sun * light_scale_ + kPi * env_sky_luminance_) / kPi;
    base_exposure_ev_ = white_radiance > 0.0f ? -std::log2(white_radiance) : 0.0f;
    ENGINE_LOG_INFO("Scene calibration: {} instances, bounds {:.1f} m, shadow distance {:.1f} m; sun {:.4g} lux "
                    "(environment sun {:.4g} units: {:.4g} lux per environment unit), base exposure {:.2f} EV",
                    instances_.size(), scene_size, settings_.shadow_distance, sun, env_sun, environment_scale_,
                    base_exposure_ev_);

    if (!world.has_camera && !orbit_framed_) {
        camera_.frame_bounds(scene_min_, scene_max_);
        orbit_framed_ = true;
    }
    scene_calibrated_ = true;
}

void Renderer::apply_world(const RenderWorld& world, const Input& input, float dt) {
    resolve_instances(world);
    apply_lights(world);
    if (!scene_calibrated_) calibrate_scene(world);

    // Camera: the scene's active camera drives the view. The orbit camera is the fallback
    // for scenes without one, and a debug tool (F2, debug builds) that starts from the
    // scene camera's view.
    scene_has_camera_ = world.has_camera;
    if (world.has_camera) last_scene_camera_ = world.camera;
#if !defined(NDEBUG)
    if (input.key_pressed(Key::F2) && world.has_camera) {
        debug_camera_ = !debug_camera_;
        if (debug_camera_) {
            const RenderCamera& c = world.camera;
            const glm::vec3 eye = glm::vec3(c.world[3]);
            const glm::vec3 forward = glm::normalize(-glm::vec3(c.world[2]));
            float distance = glm::dot((scene_min_ + scene_max_) * 0.5f - eye, forward);
            if (!(distance > 0.05f)) distance = std::max(1.0f, glm::length(scene_max_ - scene_min_) * 0.25f);
            camera_.look_at(eye, eye + forward * distance);
            camera_.set_projection(c.fov_y_radians, c.near_plane);
        }
        ENGINE_LOG_INFO("Debug orbit camera {}", debug_camera_ ? "on (F2 returns to the scene camera)" : "off");
    }
#endif
    const bool use_scene_camera = world.has_camera && !debug_camera_;
    if (use_scene_camera) {
        const RenderCamera& c = world.camera;
        view_.position = glm::vec3(c.world[3]);
        view_.forward = glm::normalize(-glm::vec3(c.world[2]));
        view_.view = glm::inverse(c.world);
        view_.fov_y = c.fov_y_radians;
        view_.near_plane = c.near_plane;
        view_.far_plane = c.far_plane > c.near_plane ? c.far_plane : 0.0f;
    } else {
        camera_.update(input, dt, overlay_.wants_mouse());
        if (settings_.camera_motion_test) camera_.yaw += 0.3f * dt;  // ~17 degrees per second
        view_.position = camera_.position();
        view_.forward = camera_.forward();
        view_.view = camera_.view();
        view_.fov_y = camera_.fov_y();
        view_.near_plane = camera_.near_plane();
        view_.far_plane = 0.0f;
    }
}

void Renderer::resize(std::uint32_t width, std::uint32_t height, float content_scale) {
    if (!device_ || width == 0 || height == 0) return;
    device_->resize_swapchain(width, height, content_scale);
}

void Renderer::request_screenshot(const std::filesystem::path& path) {
    if (!allow_screenshots_) {
        ENGINE_LOG_ERROR("Screenshot requested, but the renderer was not created with screenshots enabled");
        screenshot_failed_ = true;
        return;
    }
    screenshot_path_ = path;
    screenshot_pending_ = true;
}

void Renderer::update_pass_timings() {
    std::array<double, rhi::kMaxTimedPasses> ms{};
    if (!device_->read_pass_timings(ms)) return;
    double shadows = 0.0;
    bool shadows_valid = false;
    for (std::uint32_t c = 0; c < kShadowCascades; ++c) {
        if (ms[kTimingShadowFirst + c] >= 0.0) {
            shadows += ms[kTimingShadowFirst + c];
            shadows_valid = true;
        }
    }
    const std::array<double, kPassGroups> groups = {
        shadows_valid ? shadows : -1.0, ms[kTimingDepth],  ms[kTimingSsao],  ms[kTimingForward],
        ms[kTimingResolve],             ms[kTimingBloom], ms[kTimingOutput]};
    const char* resolve = aa_mode_ == AaMode::Taa ? "TAA" : aa_mode_ == AaMode::Upscaler ? "upscale" : "resolve";
    const std::array<const char*, kPassGroups> names = {"shadows", "depth", "SSAO", "forward",
                                                        resolve,   "bloom", "output"};
    // The overlay shows a moving average (single frames vary with the GPU's clock). A
    // negative value means the pass was not measured: Metal samples stage boundaries, so a
    // render pass without draws (an empty scene's depth prepass, empty shadow cascades)
    // has no timestamps, and its clear and store are charged to the next timed pass.
    overlay_info_.pass_count = kPassGroups;
    for (std::size_t i = 0; i < kPassGroups; ++i) {
        overlay_info_.pass_names[i] = names[i];
        float& smoothed = pass_smoothed_ms_[i];
        if (groups[i] < 0.0) {
            smoothed = -1.0f;
        } else {
            const auto ms = static_cast<float>(groups[i]);
            smoothed = smoothed <= 0.0f ? ms : smoothed + (ms - smoothed) * (1.0f / 32.0f);
        }
        overlay_info_.pass_ms[i] = smoothed;
    }
    // Disabled passes (SSAO or bloom off, no anti-aliasing) count as 0.
    if (groups[3] >= 0.0 && groups[6] >= 0.0) {
        for (std::size_t i = 0; i < kPassGroups; ++i) pass_sum_ms_[i] += std::max(groups[i], 0.0);
        ++pass_frames_;
    }
}

GpuTimeSummary Renderer::take_gpu_summary() {
    if (pass_frames_ > 0) {
        const double n = pass_frames_;
        ENGINE_LOG_DEBUG("GPU passes (avg of {} frames): shadows {:.2f}, depth {:.2f}, SSAO {:.2f}, forward {:.2f}, "
                         "{} {:.2f}, bloom {:.2f}, output {:.2f} ms",
                         pass_frames_, pass_sum_ms_[0] / n, pass_sum_ms_[1] / n, pass_sum_ms_[2] / n,
                         pass_sum_ms_[3] / n, overlay_info_.pass_names[4], pass_sum_ms_[4] / n, pass_sum_ms_[5] / n,
                         pass_sum_ms_[6] / n);
    }
    pass_sum_ms_ = {};
    pass_frames_ = 0;
    GpuTimeSummary s;
    if (gpu_frames_ > 0) {
        s.average_ms = gpu_sum_ms_ / gpu_frames_;
        s.worst_ms = gpu_worst_ms_;
        s.frames = gpu_frames_;
    }
    gpu_sum_ms_ = 0.0;
    gpu_worst_ms_ = -1.0;
    gpu_frames_ = 0;
    return s;
}

// ---- Frame ----------------------------------------------------------------------------------

void Renderer::update_frame_data(float aspect) {
    ENGINE_PROFILE_SCOPE("Frame data and cascades");
    gpu::FrameData& f = frame_;
    f.view = view_.view;
    unjittered_proj_ = perspective_reverse_z(view_.fov_y, aspect, view_.near_plane, view_.far_plane);
    // Jitter: Halton (2, 3); longer cycles when upscaling so each output pixel sees enough
    // distinct sample positions.
    jitter_pixels_ = glm::vec2(0.0f);
    if (aa_mode_ != AaMode::Off) {
        const std::uint32_t phases =
            aa_mode_ == AaMode::Upscaler ? jitter_phase_count(1.0f / render_scale_) : jitter_phase_count(1.0f);
        jitter_pixels_ = halton_jitter(frame_counter_, phases);
    }
    f.proj = jitter_projection(unjittered_proj_, jitter_pixels_, render_width_, render_height_);
    f.view_proj = f.proj * f.view;
    f.inv_view_proj = glm::inverse(f.view_proj);
    const glm::mat4 unjittered_view_proj = unjittered_proj_ * f.view;
    f.unjittered_view_proj = unjittered_view_proj;
    f.prev_unjittered_view_proj = have_prev_view_proj_ ? prev_unjittered_view_proj_ : unjittered_view_proj;
    prev_unjittered_view_proj_ = unjittered_view_proj;
    have_prev_view_proj_ = true;
    f.camera_position = glm::vec4(view_.position, 1.0f);
    const glm::vec3 sun_dir =
        offset_direction(sun_direction_, settings_.sun_elevation_offset, settings_.sun_azimuth_offset);
    f.sun_direction = glm::vec4(sun_dir, 0.0f);
    f.sun_color = glm::vec4(sun_illuminance_ * (light_scale_ * settings_.sun_intensity), 0.0f);

    // Shadow casters' depth range: the scene bounds since load (only grows, so the
    // cascades' depth mapping stays put while objects move inside it).
    shadow_bounds_min_ = glm::min(shadow_bounds_min_, scene_min_);
    shadow_bounds_max_ = glm::max(shadow_bounds_max_, scene_max_);
    CascadeSettings cs;
    cs.max_distance = view_.far_plane > 0.0f ? std::min(settings_.shadow_distance, view_.far_plane)
                                             : settings_.shadow_distance;
    cs.split_lambda = settings_.split_lambda;
    cs.first_split_near = std::max(view_.near_plane, 0.05f);
    cs.resolution = shadow_resolution_;
    CascadeView cv;
    cv.position = view_.position;
    cv.forward = view_.forward;
    cv.fov_y = view_.fov_y;
    cv.aspect = aspect;
    cascades_ = compute_cascades(cv, sun_dir, shadow_bounds_min_, shadow_bounds_max_, cs);
    for (std::uint32_t c = 0; c < kShadowCascades; ++c) {
        f.cascade_view_proj[c] = cascades_.view_proj[c];
        f.cascade_splits[static_cast<int>(c)] = cascades_.split_far[c];
        f.cascade_texel_size[static_cast<int>(c)] = cascades_.texel_world[c];
    }
    // No shadows when the sun is below the horizon or its light has casts_shadows off.
    const bool shadows = settings_.shadows && sun_casts_shadows_ && sun_dir.y < 0.0f;
    f.shadow_params = glm::vec4(settings_.normal_offset, settings_.cascade_blend,
                                static_cast<float>(shadow_resolution_), shadows ? 1.0f : 0.0f);
    f.ibl_params = glm::vec4(settings_.ibl_intensity, static_cast<float>(environment_.prefiltered_mip_count() - 1),
                             settings_.ibl_intensity, 0.0f);
    f.debug = glm::uvec4(static_cast<std::uint32_t>(settings_.debug_view), settings_.show_cascades ? 1u : 0u,
                         light_count_, 0u);
    const float rw = static_cast<float>(render_width_), rh = static_cast<float>(render_height_);
    f.render_size = glm::vec4(rw, rh, 1.0f / rw, 1.0f / rh);
    f.jitter = glm::vec4(2.0f * jitter_pixels_.x / rw, -2.0f * jitter_pixels_.y / rh, 0.0f, 0.0f);
    f.ao_params = glm::vec4(settings_.ssao ? 1.0f : 0.0f, settings_.ssao_strength, static_cast<float>(ssao_width_),
                            static_cast<float>(ssao_height_));
    for (std::uint32_t i = 0; i < gpu::kMaxLights; ++i) {
        f.lights[i] = lights_[i];
        f.lights[i].color *= light_scale_;  // candela -> environment units (calibrate_scene)
    }
    frustum_planes_ = frustum_planes(unjittered_view_proj);

    frame_alloc_ = uniforms_.push(f);
    for (std::uint32_t c = 0; c < kShadowCascades; ++c) {
        shadow_allocs_[c] = uniforms_.push(gpu::ShadowPassData{cascades_.view_proj[c]});
    }
    build_draw_lists();
}

void Renderer::ensure_instance_capacity(std::size_t count) {
    const std::size_t slot = instance_ring_.alignment();
    if (count * slot <= instance_ring_.capacity_per_frame()) return;
    std::size_t bytes = instance_ring_.capacity_per_frame();
    while (bytes < count * slot) bytes *= 2;
    ENGINE_LOG_WARN("Renderer: {} instances; the instance ring grows to {} per frame in flight ({} KB each; "
                    "allocates in the frame loop)",
                    count, bytes / slot, bytes / 1024);
    if (!instance_ring_.resize(*device_, bytes)) ENGINE_LOG_ERROR("Renderer: instance ring growth failed");
}

void Renderer::build_draw_lists() {
    ENGINE_PROFILE_SCOPE("Culling and draw lists");
    main_draws_.clear();
    for (auto& list : shadow_draws_) list.clear();
    const bool cull = settings_.frustum_culling && !warming_up_;
    const bool shadows = frame_.shadow_params.w != 0.0f;
    std::uint32_t triangles = 0;
    for (std::uint32_t i = 0; i < instances_.size(); ++i) {
        FrameInstance& fi = instances_[i];
        fi.data = {};
        const GpuModel& model = models_[fi.model];
        const bool in_view = !cull || box_visible(frustum_planes_, fi.bounds_min, fi.bounds_max);
        std::array<bool, kShadowCascades> in_cascade{};
        bool any = in_view;
        for (std::uint32_t c = 0; c < kShadowCascades; ++c) {
            in_cascade[c] = shadows && fi.casts_shadows &&
                            (!cull || cascade_overlaps(cascades_, c, fi.bounds_min, fi.bounds_max));
            any = any || in_cascade[c];
        }
        if (!any) continue;
        fi.data = instance_ring_.push(pack_instance(fi.world, fi.previous_world));
        if (!fi.data) continue;

        const bool whole = fi.mesh < 0;
        const MeshInfo* mesh = whole ? nullptr : &model.meshes[static_cast<std::size_t>(fi.mesh)];
        const std::uint32_t count = whole ? static_cast<std::uint32_t>(model.items.size()) : mesh->item_count;
        // Models made of many parts (Sponza) are culled per part as well.
        const bool per_item = cull && count > 1;
        for (std::uint32_t k = 0; k < count; ++k) {
            const std::uint32_t item = whole ? k : model.mesh_items[mesh->first_item + k];
            const DrawItem& d = model.items[item];
            Aabb box{fi.bounds_min, fi.bounds_max};
            if (per_item) box = transform_aabb(fi.world, d.bounds_min, d.bounds_max);
            const DrawRef ref{draw_sort_key(static_cast<std::uint32_t>(d.kind), fi.model, d.material, i), i, item};
            if (in_view && (!per_item || box_visible(frustum_planes_, box.min, box.max))) {
                push_logged(main_draws_, ref, "main-view draws");
                triangles += d.index_count / 3;
            }
            for (std::uint32_t c = 0; c < kShadowCascades; ++c) {
                if (in_cascade[c] && (!per_item || cascade_overlaps(cascades_, c, box.min, box.max))) {
                    push_logged(shadow_draws_[c], ref, "shadow draws");
                }
            }
        }
    }
    // Pipeline, then buffers, then material: fewest state changes.
    auto by_key = [](const DrawRef& a, const DrawRef& b) { return a.key < b.key; };
    std::sort(main_draws_.begin(), main_draws_.end(), by_key);
    for (auto& list : shadow_draws_) std::sort(list.begin(), list.end(), by_key);
    triangles_drawn_ = triangles;
}

void Renderer::warm_up() {
    ENGINE_PROFILE_FUNCTION();
    // A small stand-in for the swapchain image (same format) for the output pipeline.
    rhi::TextureDesc td;
    td.width = td.height = 64;
    td.format = output_format_;
    td.usage = rhi::TextureUsage::RenderTarget;
    td.debug_name = "Warm-up output";
    const rhi::TextureHandle target = device_->create_texture(td);
    if (!target.valid()) return;

    // Every model once, at the origin, unculled.
    instances_.clear();
    glm::vec3 bmin(-1.0f), bmax(1.0f);
    for (std::uint32_t i = 0; i < models_.size(); ++i) {
        FrameInstance fi;
        fi.model = i;
        fi.bounds_min = models_[i].bounds_min;
        fi.bounds_max = models_[i].bounds_max;
        bmin = i == 0 ? fi.bounds_min : glm::min(bmin, fi.bounds_min);
        bmax = i == 0 ? fi.bounds_max : glm::max(bmax, fi.bounds_max);
        instances_.push_back(fi);
    }
    scene_min_ = shadow_bounds_min_ = bmin;
    scene_max_ = shadow_bounds_max_ = bmax;
    if (!models_.empty()) {
        // Look at the models so the GPU runs every pass with real coverage.
        camera_.frame_bounds(bmin, bmax);
        view_.position = camera_.position();
        view_.forward = camera_.forward();
        view_.view = camera_.view();
        view_.fov_y = camera_.fov_y();
        view_.near_plane = camera_.near_plane();
        view_.far_plane = 0.0f;
    }
    ensure_instance_capacity(instances_.size());
    uniforms_.begin_frame(0);  // the GPU is idle: frame 0's region is free
    instance_ring_.begin_frame(0);
    warming_up_ = true;
    rhi::CommandList& cmd = device_->begin_immediate();
    update_frame_data(static_cast<float>(render_width_) / static_cast<float>(std::max(render_height_, 1u)));
    if (frame_alloc_) {
        record_scene(cmd);
        record_output(cmd, target);
    }
    warming_up_ = false;
    double gpu_ms = 0.0;
    device_->submit_immediate(&gpu_ms);
    device_->destroy(target);
    instances_.clear();
    // The warm-up image is not a history for the first real frame.
    history_valid_ = false;
    have_prev_view_proj_ = false;
    ENGINE_LOG_INFO("Renderer warm-up frame: {} models, {:.1f} ms GPU", models_.size(), gpu_ms);
}

void Renderer::bind_material(rhi::CommandList& cmd, const GpuModel& model, const GpuMaterial& m, bool all_textures) {
    cmd.set_uniform_buffer(1, model.material_buffer, m.uniform_offset);
    cmd.set_texture(0, m.base_color);
    if (!all_textures) return;
    cmd.set_texture(1, m.metallic_roughness);
    cmd.set_texture(2, m.normal);
    cmd.set_texture(3, m.occlusion);
    cmd.set_texture(4, m.emissive);
}

void Renderer::record_shadows(rhi::CommandList& cmd) {
    ENGINE_PROFILE_SCOPE("Record shadows");
    std::uint32_t draws = 0;
    for (std::uint32_t c = 0; c < kShadowCascades; ++c) {
        cmd.barrier(shadow_layers_[c], rhi::ResourceState::Undefined, rhi::ResourceState::DepthWrite);
        rhi::RenderPassDesc pass;
        pass.label = "Shadow cascade";
        pass.timing_slot = kTimingShadowFirst + c;
        pass.depth = {shadow_layers_[c], rhi::LoadOp::Clear, rhi::StoreOp::Store, 0.0f};
        cmd.begin_render_pass(pass);
        const std::vector<DrawRef>& list = shadow_draws_[c];
        if (!list.empty() && shadow_allocs_[c]) {
            bool masked_bound = false;
            cmd.set_pipeline(shadow_pipeline_);
            cmd.set_depth_bias(settings_.depth_bias, settings_.slope_bias, 0.0f);
            cmd.set_uniform_buffer(0, shadow_allocs_[c].buffer, shadow_allocs_[c].offset);
            std::uint32_t bound_model = ~0u, bound_instance = ~0u, last_material = ~0u;
            for (const DrawRef& r : list) {
                const FrameInstance& fi = instances_[r.instance];
                const GpuModel& model = models_[fi.model];
                const DrawItem& d = model.items[r.item];
                const bool masked = is_masked(static_cast<std::uint32_t>(d.kind));
                if (masked && !masked_bound) {
                    cmd.set_pipeline(shadow_masked_pipeline_);
                    cmd.set_depth_bias(settings_.depth_bias, settings_.slope_bias, 0.0f);
                    cmd.set_uniform_buffer(0, shadow_allocs_[c].buffer, shadow_allocs_[c].offset);
                    cmd.set_sampler(0, material_sampler_);
                    masked_bound = true;
                    bound_model = bound_instance = last_material = ~0u;
                }
                if (fi.model != bound_model) {
                    cmd.set_vertex_buffer(0, model.vertex_buffer);
                    cmd.set_index_buffer(model.index_buffer, rhi::IndexType::Uint32);
                    bound_model = fi.model;
                    last_material = ~0u;
                }
                if (r.instance != bound_instance) {
                    cmd.set_uniform_buffer(2, fi.data.buffer, fi.data.offset);
                    bound_instance = r.instance;
                }
                if (masked && d.material != last_material) {
                    bind_material(cmd, model, model.materials[d.material], false);
                    last_material = d.material;
                }
                cmd.draw_indexed(d.index_count, 1, d.first_index, 0, 0);
                ++draws;
            }
        }
        cmd.end_render_pass();
    }
    cmd.barrier(shadow_map_, rhi::ResourceState::DepthWrite, rhi::ResourceState::ShaderRead);
    overlay_info_.shadow_draws = draws;
}

void Renderer::record_scene(rhi::CommandList& cmd) {
    record_shadows(cmd);
    record_depth_prepass(cmd);
    record_ssao(cmd);
    record_forward(cmd);
    record_resolve(cmd);
    record_bloom(cmd);
}

void Renderer::record_depth_prepass(rhi::CommandList& cmd) {
    ENGINE_PROFILE_SCOPE("Record depth prepass");
    cmd.barrier(depth_, rhi::ResourceState::Undefined, rhi::ResourceState::DepthWrite);
    rhi::RenderPassDesc pass;
    pass.label = "Depth prepass";
    pass.timing_slot = kTimingDepth;
    pass.depth = {depth_, rhi::LoadOp::Clear, rhi::StoreOp::Store, 0.0f};
    cmd.begin_render_pass(pass);
    PassKind bound = PassKind::Count;
    std::uint32_t bound_model = ~0u, bound_instance = ~0u, last_material = ~0u;
    for (const DrawRef& r : main_draws_) {
        const FrameInstance& fi = instances_[r.instance];
        const GpuModel& model = models_[fi.model];
        const DrawItem& d = model.items[r.item];
        const bool masked = is_masked(static_cast<std::uint32_t>(d.kind));
        if (d.kind != bound) {
            bound = d.kind;
            bound_model = bound_instance = last_material = ~0u;
            cmd.set_pipeline(prepass_pipelines_[static_cast<std::size_t>(d.kind)]);
            cmd.set_uniform_buffer(0, frame_alloc_.buffer, frame_alloc_.offset);
            if (masked) cmd.set_sampler(0, material_sampler_);
        }
        if (fi.model != bound_model) {
            cmd.set_vertex_buffer(0, model.vertex_buffer);
            cmd.set_index_buffer(model.index_buffer, rhi::IndexType::Uint32);
            bound_model = fi.model;
            last_material = ~0u;
        }
        if (r.instance != bound_instance) {
            cmd.set_uniform_buffer(2, fi.data.buffer, fi.data.offset);
            bound_instance = r.instance;
        }
        if (masked && d.material != last_material) {
            bind_material(cmd, model, model.materials[d.material], false);
            last_material = d.material;
        }
        cmd.draw_indexed(d.index_count, 1, d.first_index, 0, 0);
    }
    cmd.end_render_pass();
}

void Renderer::record_ssao(rhi::CommandList& cmd) {
    ENGINE_PROFILE_SCOPE("Record SSAO");
    using S = rhi::ResourceState;
    if (!settings_.ssao) {
        cmd.barrier(depth_, S::DepthWrite, S::DepthRead);
        return;
    }
    gpu::SsaoParams p;
    p.proj = glm::vec4(1.0f / unjittered_proj_[0][0], 1.0f / unjittered_proj_[1][1], view_.near_plane,
                       settings_.ssao_radius);
    p.depth = glm::vec4(view_.far_plane > 0.0f ? view_.near_plane / view_.far_plane : 0.0f, 0.0f, 0.0f, 0.0f);
    const float w = static_cast<float>(ssao_width_), h = static_cast<float>(ssao_height_);
    p.size = glm::vec4(w, h, 1.0f / w, 1.0f / h);
    // Falloff over the outer 60% of the radius; at most 64 AO texels of screen radius (close
    // to the camera the world radius spans hundreds of pixels, and widely scattered reads
    // thrash the texture cache); 2 slices x 6 steps per side (x 16 noise phases in the blur).
    p.params = glm::vec4(0.6f, 64.0f, 2.0f, 6.0f);
    p.frame = glm::uvec4(static_cast<std::uint32_t>(frame_counter_), 0u, 0u, 0u);
    const UniformRing::Allocation params = uniforms_.push(p);
    if (!params) {
        cmd.barrier(depth_, S::DepthWrite, S::DepthRead);
        return;
    }
    const std::uint32_t gx = groups_for(ssao_width_, 8), gy = groups_for(ssao_height_, 8);

    cmd.barrier(depth_, S::DepthWrite, S::ShaderRead);
    cmd.barrier(ssao_depth_, S::Undefined, S::ShaderWrite);
    cmd.begin_compute_pass("SSAO linear depth");
    cmd.set_compute_pipeline(ssao_depth_pipeline_);
    cmd.set_uniform_buffer(0, params.buffer, params.offset);
    cmd.set_texture(0, depth_);
    cmd.set_storage_texture(1, ssao_depth_);
    cmd.dispatch(gx, gy);
    cmd.end_compute_pass();

    cmd.barrier(ssao_depth_, S::ShaderWrite, S::ShaderRead);
    cmd.barrier(ssao_raw_, S::Undefined, S::ShaderWrite);
    cmd.begin_compute_pass("GTAO");
    cmd.set_compute_pipeline(ssao_gtao_pipeline_);
    cmd.set_uniform_buffer(0, params.buffer, params.offset);
    cmd.set_texture(0, ssao_depth_);
    cmd.set_storage_texture(1, ssao_raw_);
    cmd.dispatch(gx, gy);
    cmd.end_compute_pass();

    cmd.barrier(ssao_raw_, S::ShaderWrite, S::ShaderRead);
    cmd.barrier(ssao_blurred_, S::Undefined, S::ShaderWrite);
    cmd.begin_compute_pass("SSAO blur", kTimingSsao);
    cmd.set_compute_pipeline(ssao_blur_pipeline_);
    cmd.set_uniform_buffer(0, params.buffer, params.offset);
    cmd.set_texture(0, ssao_raw_);
    cmd.set_texture(1, ssao_depth_);
    cmd.set_storage_texture(2, ssao_blurred_);
    cmd.dispatch(gx, gy);
    cmd.end_compute_pass();
    cmd.barrier(ssao_blurred_, S::ShaderWrite, S::ShaderRead);
    cmd.barrier(depth_, S::ShaderRead, S::DepthRead);  // read-only attachment for the forward pass
}

void Renderer::record_forward(rhi::CommandList& cmd) {
    ENGINE_PROFILE_SCOPE("Record forward");
    cmd.barrier(hdr_color_, rhi::ResourceState::Undefined, rhi::ResourceState::RenderTarget);
    cmd.barrier(motion_, rhi::ResourceState::Undefined, rhi::ResourceState::RenderTarget);
    rhi::RenderPassDesc pass;
    pass.label = "Forward (HDR)";
    pass.timing_slot = kTimingForward;
    pass.color_count = 2;
    // Every pixel is covered by geometry or the sky. With the NaN check on, the target is
    // cleared to infinity instead, so uncovered pixels show up magenta too.
    const float inf = std::numeric_limits<float>::infinity();
    pass.colors[0] = {hdr_color_, settings_.nan_check ? rhi::LoadOp::Clear : rhi::LoadOp::DontCare,
                      rhi::StoreOp::Store, {inf, inf, inf, 1.0f}};
    pass.colors[1] = {motion_, rhi::LoadOp::DontCare, rhi::StoreOp::Store, {}};
    pass.depth = {depth_, rhi::LoadOp::Load, rhi::StoreOp::Store, 0.0f};
    cmd.begin_render_pass(pass);

    std::uint32_t draws = 0;
    const rhi::TextureHandle ao = settings_.ssao ? ssao_blurred_ : white_linear_;
    const rhi::TextureHandle ao_depth = settings_.ssao ? ssao_depth_ : white_linear_;
    if (!main_draws_.empty()) {
        cmd.push_debug_group("Scene");
        PassKind bound = PassKind::Count;
        std::uint32_t bound_model = ~0u, bound_instance = ~0u, last_material = ~0u;
        for (const DrawRef& r : main_draws_) {
            const FrameInstance& fi = instances_[r.instance];
            const GpuModel& model = models_[fi.model];
            const DrawItem& d = model.items[r.item];
            if (d.kind != bound) {
                bound = d.kind;
                bound_model = bound_instance = last_material = ~0u;
                cmd.set_pipeline(pbr_pipelines_[static_cast<std::size_t>(d.kind)]);
                cmd.set_uniform_buffer(0, frame_alloc_.buffer, frame_alloc_.offset);
                cmd.set_texture(5, environment_.irradiance_cube());
                cmd.set_texture(6, environment_.prefiltered_cube());
                cmd.set_texture(7, environment_.brdf_lut());
                cmd.set_texture(8, shadow_map_);
                cmd.set_texture(9, ao);
                cmd.set_texture(10, ao_depth);
                cmd.set_sampler(0, material_sampler_);
                cmd.set_sampler(1, linear_clamp_);
                cmd.set_sampler(2, shadow_sampler_);
                cmd.set_sampler(3, data_sampler_);
            }
            if (fi.model != bound_model) {
                cmd.set_vertex_buffer(0, model.vertex_buffer);
                cmd.set_index_buffer(model.index_buffer, rhi::IndexType::Uint32);
                bound_model = fi.model;
                last_material = ~0u;
            }
            if (r.instance != bound_instance) {
                cmd.set_uniform_buffer(2, fi.data.buffer, fi.data.offset);
                bound_instance = r.instance;
            }
            if (d.material != last_material) {
                bind_material(cmd, model, model.materials[d.material], true);
                last_material = d.material;
            }
            cmd.draw_indexed(d.index_count, 1, d.first_index, 0, 0);
            ++draws;
        }
        cmd.pop_debug_group();
    }

    // Background after opaque geometry: only pixels still at the far plane.
    cmd.push_debug_group("Sky");
    cmd.set_pipeline(sky_pipeline_);
    cmd.set_uniform_buffer(0, frame_alloc_.buffer, frame_alloc_.offset);
    cmd.set_texture(0, environment_.environment_cube());
    cmd.set_sampler(0, linear_clamp_);
    cmd.draw(3);
    cmd.pop_debug_group();

    if (models_.empty() && triangle_buffer_.valid()) {
        cmd.set_pipeline(triangle_pipeline_);
        cmd.set_vertex_buffer(0, triangle_buffer_);
        cmd.draw(3);
    }
    cmd.end_render_pass();
    cmd.barrier(hdr_color_, rhi::ResourceState::RenderTarget, rhi::ResourceState::ShaderRead);
    cmd.barrier(motion_, rhi::ResourceState::RenderTarget, rhi::ResourceState::ShaderRead);
    overlay_info_.draws = draws;
    overlay_info_.triangles = triangles_drawn_;
}

void Renderer::fullscreen_pass(rhi::CommandList& cmd, rhi::TextureHandle target, rhi::LoadOp load,
                               std::string_view label, std::uint32_t timing_slot) {
    rhi::RenderPassDesc pass;
    pass.label = label;
    pass.timing_slot = timing_slot;
    pass.color_count = 1;
    pass.colors[0] = {target, load, rhi::StoreOp::Store, {}};
    cmd.begin_render_pass(pass);
}

void Renderer::record_resolve(rhi::CommandList& cmd) {
    ENGINE_PROFILE_SCOPE("Record resolve");
    using S = rhi::ResourceState;
    const float exposure = std::exp2(base_exposure_ev_ + settings_.exposure_ev);
    if (aa_mode_ == AaMode::Off) {
        resolved_ = hdr_color_;
        return;
    }
    if (aa_mode_ == AaMode::Taa) {
        const rhi::TextureHandle out = taa_history_[taa_index_];
        // Before the first frame the other history texture holds nothing: bind the
        // current color in its place (the shader ignores history then).
        const rhi::TextureHandle previous = history_valid_ ? taa_history_[1 - taa_index_] : hdr_color_;
        gpu::TaaParams tp;
        tp.jitter = glm::vec4(jitter_pixels_, history_valid_ ? 1.0f : 0.0f, settings_.taa_min_weight);
        const float w = static_cast<float>(render_width_), h = static_cast<float>(render_height_);
        tp.size = glm::vec4(w, h, 1.0f / w, 1.0f / h);
        tp.params = glm::vec4(settings_.taa_max_weight, settings_.taa_clip_gamma, settings_.taa_anti_flicker, exposure);
        const UniformRing::Allocation params = uniforms_.push(tp);
        cmd.barrier(out, S::Undefined, S::RenderTarget);
        fullscreen_pass(cmd, out, rhi::LoadOp::DontCare, "TAA", kTimingResolve);
        if (params) {
            cmd.set_pipeline(taa_pipeline_);
            cmd.set_uniform_buffer(0, params.buffer, params.offset);
            cmd.set_texture(0, hdr_color_);
            cmd.set_texture(1, previous);
            cmd.set_texture(2, motion_);
            cmd.set_texture(3, depth_);
            cmd.set_sampler(0, linear_clamp_);
            cmd.draw(3);
        }
        cmd.end_render_pass();
        cmd.barrier(out, S::RenderTarget, S::ShaderRead);
        resolved_ = out;
        taa_index_ ^= 1u;
        history_valid_ = true;
        return;
    }

    // Temporal upscaler. Its exposure input is the tone mapper's exposure (1x1 texture,
    // written on the GPU so it never needs a CPU upload in the frame loop).
    gpu::TonemapParams ep{};
    ep.values = glm::vec4(exposure, 0.0f, 0.0f, 0.0f);
    const UniformRing::Allocation params = uniforms_.push(ep);
    cmd.barrier(exposure_texture_, S::Undefined, S::RenderTarget);
    fullscreen_pass(cmd, exposure_texture_, rhi::LoadOp::DontCare, "Exposure", rhi::kNoTiming);
    if (params) {
        cmd.set_pipeline(exposure_pipeline_);
        cmd.set_uniform_buffer(0, params.buffer, params.offset);
        cmd.draw(3);
    }
    cmd.end_render_pass();
    cmd.barrier(exposure_texture_, S::RenderTarget, S::ShaderRead);

    cmd.barrier(upscaled_, S::Undefined, S::ShaderWrite);
    rhi::UpscaleParams up;
    up.color = hdr_color_;
    up.depth = depth_;
    up.motion = motion_;
    up.exposure = exposure_texture_;
    up.output = upscaled_;
    up.jitter_x = jitter_pixels_.x;
    up.jitter_y = jitter_pixels_.y;
    up.motion_scale_x = static_cast<float>(render_width_);  // motion is in UV units
    up.motion_scale_y = static_cast<float>(render_height_);
    up.reset = !history_valid_;
    cmd.upscale(upscaler_, up);
    cmd.barrier(upscaled_, S::ShaderWrite, S::ShaderRead);
    resolved_ = upscaled_;
    history_valid_ = true;
}

void Renderer::record_bloom(rhi::CommandList& cmd) {
    ENGINE_PROFILE_SCOPE("Record bloom");
    using S = rhi::ResourceState;
    if (!settings_.bloom || bloom_level_count_ == 0) return;
    const std::uint32_t levels = bloom_level_count_;
    for (std::uint32_t i = 0; i < levels; ++i) {
        const bool first = i == 0;
        const rhi::TextureHandle src = first ? resolved_ : bloom_levels_[i - 1];
        const float sw = static_cast<float>(first ? resolved_width_ : bloom_width_[i - 1]);
        const float sh = static_cast<float>(first ? resolved_height_ : bloom_height_[i - 1]);
        const UniformRing::Allocation params =
            uniforms_.push(gpu::BloomParams{glm::vec4(1.0f / sw, 1.0f / sh, 1.0f, first ? 1.0f : 0.0f)});
        cmd.barrier(bloom_levels_[i], S::Undefined, S::RenderTarget);
        // The upscaler's work cannot be timed itself (see rhi::UpscaleParams): the first pass
        // that reads its output carries the resolve slot, so "upscale" = MetalFX + this pass.
        std::uint32_t slot = levels == 1 ? kTimingBloom : rhi::kNoTiming;
        if (first && aa_mode_ == AaMode::Upscaler) slot = kTimingResolve;
        fullscreen_pass(cmd, bloom_levels_[i], rhi::LoadOp::DontCare, "Bloom downsample", slot);
        if (params) {
            cmd.set_pipeline(bloom_down_pipeline_);
            cmd.set_uniform_buffer(0, params.buffer, params.offset);
            cmd.set_texture(0, src);
            cmd.set_sampler(0, linear_clamp_);
            cmd.draw(3);
        }
        cmd.end_render_pass();
        cmd.barrier(bloom_levels_[i], S::RenderTarget, S::ShaderRead);
    }
    for (std::uint32_t i = levels - 1; i-- > 0;) {
        const float sw = static_cast<float>(bloom_width_[i + 1]), sh = static_cast<float>(bloom_height_[i + 1]);
        const UniformRing::Allocation params =
            uniforms_.push(gpu::BloomParams{glm::vec4(1.0f / sw, 1.0f / sh, 1.0f, 0.0f)});
        cmd.barrier(bloom_levels_[i], S::ShaderRead, S::RenderTarget);
        fullscreen_pass(cmd, bloom_levels_[i], rhi::LoadOp::Load, "Bloom upsample",
                        i == 0 ? kTimingBloom : rhi::kNoTiming);
        if (params) {
            cmd.set_pipeline(bloom_up_pipeline_);
            cmd.set_uniform_buffer(0, params.buffer, params.offset);
            cmd.set_texture(0, bloom_levels_[i + 1]);
            cmd.set_sampler(0, linear_clamp_);
            cmd.draw(3);
        }
        cmd.end_render_pass();
        cmd.barrier(bloom_levels_[i], S::RenderTarget, S::ShaderRead);
    }
}

void Renderer::record_output(rhi::CommandList& cmd, rhi::TextureHandle backbuffer) {
    ENGINE_PROFILE_SCOPE("Record output");
    cmd.barrier(backbuffer, rhi::ResourceState::Undefined, rhi::ResourceState::RenderTarget);
    rhi::RenderPassDesc pass;
    pass.label = "Tone mapping + overlay";
    pass.timing_slot = kTimingOutput;
    pass.color_count = 1;
    pass.colors[0] = {backbuffer, rhi::LoadOp::DontCare, rhi::StoreOp::Store, {}};
    cmd.begin_render_pass(pass);
    const bool bloom = settings_.bloom && bloom_level_count_ > 0;
    gpu::TonemapParams tp;
    tp.values = glm::vec4(std::exp2(base_exposure_ev_ + settings_.exposure_ev), settings_.punchy_look ? 1.0f : 0.0f,
                          settings_.nan_check ? 1.0f : 0.0f, aa_mode_ != AaMode::Off ? settings_.sharpen : 0.0f);
    tp.bloom = glm::vec4(settings_.bloom_intensity, bloom ? 1.0f / static_cast<float>(bloom_level_count_) : 0.0f,
                         bloom ? 1.0f : 0.0f, 0.0f);
    tp.texel = glm::vec4(1.0f / static_cast<float>(resolved_width_), 1.0f / static_cast<float>(resolved_height_),
                         1.0f / static_cast<float>(output_width_), 1.0f / static_cast<float>(output_height_));
    const UniformRing::Allocation params = uniforms_.push(tp);
    if (params && resolved_.valid()) {
        cmd.set_pipeline(tonemap_pipeline_);
        cmd.set_uniform_buffer(0, params.buffer, params.offset);
        cmd.set_texture(0, resolved_);
        cmd.set_texture(1, bloom ? bloom_levels_[0] : white_linear_);
        cmd.set_sampler(0, linear_clamp_);
        cmd.draw(3);
    }
    // Physics view lines over the tone-mapped image, under the overlay. The resolved image is
    // unjittered, so the lines use the unjittered view-projection.
    debug_lines_.record(cmd, uniforms_, frame_.unjittered_view_proj, output_width_, output_height_, depth_,
                        render_width_, render_height_, settings_.physics_lines_depth_tested,
                        settings_.physics_line_width * content_scale_);
    overlay_.record(cmd);
    cmd.end_render_pass();
}

void Renderer::render(const RenderWorld& world, const Input& input, float dt, float cpu_frame_ms) {
    ENGINE_PROFILE_SCOPE("Renderer::render");
    if (!device_) return;
    hot_reload_.apply();  // debug builds: swap in recompiled shaders (never waits)

    {
        ENGINE_PROFILE_SCOPE("Build UI and camera");
        const Extent2D pt = window_->size();
        overlay_.begin_frame(input, dt, static_cast<float>(pt.width), static_cast<float>(pt.height),
                             static_cast<float>(device_->swapchain_width()),
                             static_cast<float>(device_->swapchain_height()));
        if (input.key_pressed(Key::F1)) show_debug_overlay_ = !show_debug_overlay_;
        apply_world(world, input, dt);
        overlay_info_.width = device_->swapchain_width();
        overlay_info_.height = device_->swapchain_height();
        overlay_info_.gpu_memory_mb = static_cast<double>(device_->allocated_memory_bytes()) / (1024.0 * 1024.0);
        overlay_info_.camera = debug_camera_ ? "debug orbit camera (F2)" : scene_has_camera_ ? "scene camera"
                                                                                              : "orbit camera";
        if (show_debug_overlay_) {
            overlay_.build_stats_window(history_, overlay_info_);
            overlay_.build_settings_window(settings_);
        }
        overlay_.build_hud(world.overlay_text, show_debug_overlay_);
        if (world.physics_debug_view) {
            const std::size_t lines = world.debug_lines.size();
            overlay_.build_physics_label(lines, std::min<std::size_t>(lines, DebugLineRenderer::kMaxLines),
                                         world.debug_lines_truncated);
        }
    }
    ensure_instance_capacity(instances_.size());

    rhi::CommandList& cmd = device_->begin_frame();
    const double gpu_ms = device_->last_gpu_frame_ms();
    history_.push(cpu_frame_ms, static_cast<float>(gpu_ms));
    // Smoothed frame interval and GPU time: the GPU headroom that sizes background work.
    if (cpu_frame_ms > 0.0f && cpu_frame_ms < 100.0f) {
        smoothed_interval_ms_ += 0.1 * (static_cast<double>(cpu_frame_ms) - smoothed_interval_ms_);
    }
    if (gpu_ms > 0.0 && gpu_ms < 100.0) smoothed_gpu_ms_ += 0.1 * (gpu_ms - smoothed_gpu_ms_);
    if (gpu_ms >= 0.0) {
        gpu_sum_ms_ += gpu_ms;
        gpu_worst_ms_ = std::max(gpu_worst_ms_, gpu_ms);
        ++gpu_frames_;
    }
    ENGINE_PROFILE_PLOT("GPU frame ms", gpu_ms);
    update_pass_timings();
    uniforms_.begin_frame(device_->frame_index());
    instance_ring_.begin_frame(device_->frame_index());
    overlay_.prepare(device_->frame_index(), uniforms_);
    debug_lines_.prepare(*device_, device_->frame_index(), world.debug_lines);

    const std::uint32_t width = device_->swapchain_width(), height = device_->swapchain_height();
    if (width != output_width_ || height != output_height_ || settings_.anti_aliasing != applied_aa_ ||
        settings_.render_scale != applied_scale_) {
        // Window resized or anti-aliasing changed in the overlay: not steady state, so
        // recreating targets and the upscaler (allocating) here is acceptable.
        create_render_targets(width, height);
    }

    {
        ENGINE_PROFILE_SCOPE("Record scene");
        update_frame_data(static_cast<float>(render_width_) / static_cast<float>(std::max(render_height_, 1u)));
        if (frame_alloc_) record_scene(cmd);
    }
    ++frame_counter_;

    // Acquire as late as possible: this is where the loop waits for the display.
    const rhi::TextureHandle backbuffer = device_->acquire_swapchain_texture();
    if (!backbuffer.valid()) {
        device_->end_frame();
        return;
    }
    record_output(cmd, backbuffer);

    if (screenshot_pending_) {
        save_screenshot(cmd, backbuffer);  // records the copy, submits, waits, writes the file
        return;
    }
    cmd.barrier(backbuffer, rhi::ResourceState::RenderTarget, rhi::ResourceState::Present);
    device_->end_frame();
}

void Renderer::save_screenshot(rhi::CommandList& cmd, rhi::TextureHandle backbuffer) {
    ENGINE_PROFILE_SCOPE("Screenshot");
    screenshot_pending_ = false;
    const std::uint32_t width = device_->swapchain_width(), height = device_->swapchain_height();
    const std::size_t row_pitch = (std::size_t{width} * 4 + 255) / 256 * 256;
    rhi::BufferDesc bd;
    bd.size = row_pitch * height;
    bd.usage = rhi::BufferUsage::CopyDst;
    bd.memory = rhi::MemoryType::Readback;
    bd.debug_name = "Screenshot readback";
    const rhi::BufferHandle readback = device_->create_buffer(bd);
    if (!readback.valid()) {
        screenshot_failed_ = true;
        cmd.barrier(backbuffer, rhi::ResourceState::RenderTarget, rhi::ResourceState::Present);
        device_->end_frame();
        return;
    }

    cmd.barrier(backbuffer, rhi::ResourceState::RenderTarget, rhi::ResourceState::CopySrc);
    cmd.copy_texture_to_buffer(backbuffer, readback, 0, row_pitch);
    cmd.barrier(backbuffer, rhi::ResourceState::CopySrc, rhi::ResourceState::Present);
    device_->end_frame();
    device_->wait_idle();

    // Swapchain pixels are BGRA (sRGB-encoded bytes); PNG wants RGBA.
    const auto* src = static_cast<const std::uint8_t*>(device_->mapped_data(readback));
    std::vector<std::uint8_t> rgba(std::size_t{width} * height * 4);
    const bool bgra = output_format_ == rhi::Format::BGRA8Srgb || output_format_ == rhi::Format::BGRA8Unorm;
    for (std::uint32_t y = 0; y < height; ++y) {
        const std::uint8_t* row = src + y * row_pitch;
        std::uint8_t* out = &rgba[std::size_t{y} * width * 4];
        for (std::uint32_t x = 0; x < width; ++x) {
            const std::uint8_t* p = row + std::size_t{x} * 4;
            out[x * 4 + 0] = bgra ? p[2] : p[0];
            out[x * 4 + 1] = p[1];
            out[x * 4 + 2] = bgra ? p[0] : p[2];
            out[x * 4 + 3] = 255;  // the window is opaque
        }
    }
    device_->destroy(readback);

    std::string error;
    if (write_png_rgba8(screenshot_path_, width, height, rgba.data(), std::size_t{width} * 4, error)) {
        ENGINE_LOG_INFO("Screenshot saved: {} ({}x{}, with debug overlay)", screenshot_path_.string(), width, height);
        screenshot_saved_ = true;
    } else {
        ENGINE_LOG_ERROR("Screenshot failed: {}", error);
        screenshot_failed_ = true;
    }
}

}  // namespace engine
