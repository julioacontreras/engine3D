#include "rendering/Renderer.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <limits>
#include <thread>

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
#include "simulation/TerrainHeightfield.h"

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
// Warm-up frames at load (Renderer::warm_up); ENGINE_WARMUP_FRAMES overrides. Three, not
// one: with one, the first real frames still paid first-use GPU costs (depth prepass 4-20 ms,
// forward and SSAO 2-3x) and the worst of the first 12 frame intervals was 19-37 ms in about
// half the runs; with three it stayed at 9-11 ms (effects/Sponza, README "Hitch study").
std::uint32_t g_warm_up_frames = 3;  // set once at init (ENGINE_WARMUP_FRAMES)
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
constexpr std::size_t kInitialObjects = 4096;  // cull objects (instances x draw items)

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

// Development overrides read once at init (until main.json / command-line options exist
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
    if (const char* scale = std::getenv("ENGINE_TAA_SCALE"); scale != nullptr) {
        const float v = std::strtof(scale, nullptr);
        if (v > 0.0f) rs.taa_render_scale = v;
        ENGINE_LOG_INFO("ENGINE_TAA_SCALE={:.3f} (development override)", rs.taa_render_scale);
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
    // Light probes (README "Light probes"): ENGINE_LIGHT_PROBES = 0 | 1 (the volume),
    // ENGINE_REFLECTION_PROBES = 0 | 1, ENGINE_PROBE_SPHERES = 0 | 1 | 2 (debug spheres colored by
    // irradiance, distance or state), ENGINE_PROBE_BUDGET = x (update budget scale, 0..4),
    // ENGINE_PROBE_RECAPTURE = 1 (capture the reflection probes over and over: measurements).
    if (const char* v = std::getenv("ENGINE_LIGHT_PROBES"); v != nullptr) {
        rs.light_probes = v[0] != '0';
        ENGINE_LOG_INFO("ENGINE_LIGHT_PROBES={} (development override)", rs.light_probes ? 1 : 0);
    }
    if (const char* v = std::getenv("ENGINE_REFLECTION_PROBES"); v != nullptr) {
        rs.reflection_probes = v[0] != '0';
        ENGINE_LOG_INFO("ENGINE_REFLECTION_PROBES={} (development override)", rs.reflection_probes ? 1 : 0);
    }
    if (const char* v = std::getenv("ENGINE_PROBE_SPHERES"); v != nullptr) {
        rs.show_probes = v[0] >= '0' && v[0] <= '2';
        rs.probe_sphere_mode = rs.show_probes ? v[0] - '0' : 0;
        ENGINE_LOG_INFO("ENGINE_PROBE_SPHERES={} (development override)", v);
    }
    if (const char* v = std::getenv("ENGINE_PROBE_BUDGET"); v != nullptr) {
        rs.probe_budget_scale = std::clamp(std::strtof(v, nullptr), 0.0f, 4.0f);
        ENGINE_LOG_INFO("ENGINE_PROBE_BUDGET={:.2f} (development override)", rs.probe_budget_scale);
    }
    if (const char* v = std::getenv("ENGINE_PROBE_RECAPTURE"); v != nullptr && v[0] == '1') {
        rs.probe_recapture = true;
        ENGINE_LOG_INFO("ENGINE_PROBE_RECAPTURE=1 (development override)");
    }
    if (const char* overlay = std::getenv("ENGINE_DEBUG_OVERLAY"); overlay != nullptr) {
        s.show_debug_overlay = overlay[0] != '0';
        ENGINE_LOG_INFO("ENGINE_DEBUG_OVERLAY={} (development override)", s.show_debug_overlay ? 1 : 0);
    }
    if (const char* ssr = std::getenv("ENGINE_SSR"); ssr != nullptr) {
        rs.ssr = ssr[0] != '0';
        ENGINE_LOG_INFO("ENGINE_SSR={} (development override)", rs.ssr ? 1 : 0);
    }
    if (const char* r = std::getenv("ENGINE_SSR_MAX_ROUGHNESS"); r != nullptr) {
        rs.ssr_max_roughness = std::clamp(std::strtof(r, nullptr), 0.05f, 1.0f);
        ENGINE_LOG_INFO("ENGINE_SSR_MAX_ROUGHNESS={:.2f} (development override)", rs.ssr_max_roughness);
    }
    if (const char* fog = std::getenv("ENGINE_FOG"); fog != nullptr) {
        rs.fog = fog[0] != '0';
        ENGINE_LOG_INFO("ENGINE_FOG={} (development override)", rs.fog ? 1 : 0);
    }
    if (const char* clouds = std::getenv("ENGINE_CLOUDS"); clouds != nullptr && clouds[0] == '0') {
        rs.clouds = false;
        ENGINE_LOG_INFO("ENGINE_CLOUDS=0 (development override)");
    }
    if (const char* alias = std::getenv("ENGINE_RG_ALIAS"); alias != nullptr) {
        rs.alias_transients = alias[0] != '0';
        ENGINE_LOG_INFO("ENGINE_RG_ALIAS={} (development override)", rs.alias_transients ? 1 : 0);
    }
    auto flag = [](const char* name, bool& value) {
        if (const char* v = std::getenv(name); v != nullptr) {
            value = v[0] != '0';
            ENGINE_LOG_INFO("{}={} (development override)", name, value ? 1 : 0);
        }
    };
    // Phase 6b
    flag("ENGINE_GPU_CULLING", rs.gpu_culling);
    flag("ENGINE_OCCLUSION", rs.occlusion_culling);
    flag("ENGINE_LOD", rs.lod);
    flag("ENGINE_SHADOW_CACHE", rs.shadow_cache);
    flag("ENGINE_CONTACT_SHADOWS", rs.contact_shadows);
    flag("ENGINE_FRUSTUM_CULLING", rs.frustum_culling);
    // Phase 9c
    flag("ENGINE_VEGETATION", rs.vegetation);
    flag("ENGINE_GRASS", rs.grass);
    flag("ENGINE_IMPOSTORS", rs.impostors);
    flag("ENGINE_LOD_CROSSFADE", rs.lod_crossfade);
    // Virtual geometry (README "Virtual geometry"): the cluster path for dense meshes, its error.
    flag("ENGINE_VIRTUAL_GEOMETRY", rs.virtual_geometry);
    if (const char* e = std::getenv("ENGINE_VGEO_PIXEL_ERROR"); e != nullptr) {
        rs.vgeo_pixel_error = std::clamp(std::strtof(e, nullptr), 0.1f, 32.0f);
        ENGINE_LOG_INFO("ENGINE_VGEO_PIXEL_ERROR={:.2f} (development override)", rs.vgeo_pixel_error);
    }
    // Phase B: the visibility buffer and its software rasterizer (README "Virtual geometry",
    // "Visibility buffer"), and the software rasterizer's largest cluster (projected diameter, pixels).
    flag("ENGINE_VGEO_VISIBILITY", rs.vgeo_visibility_buffer);
    flag("ENGINE_VGEO_SOFTWARE", rs.vgeo_software_raster);
    if (const char* e = std::getenv("ENGINE_VGEO_SOFTWARE_PIXELS"); e != nullptr) {
        rs.vgeo_software_pixels = std::clamp(std::strtof(e, nullptr), 1.0f, 128.0f);
        ENGINE_LOG_INFO("ENGINE_VGEO_SOFTWARE_PIXELS={:.1f} (development override)", rs.vgeo_software_pixels);
    }
    if (const char* r = std::getenv("ENGINE_SHADOW_RESOLUTION"); r != nullptr) {
        rs.shadow_resolution = std::clamp(std::atoi(r), 512, 4096);
        ENGINE_LOG_INFO("ENGINE_SHADOW_RESOLUTION={} (development override)", rs.shadow_resolution);
    }
    if (const char* b = std::getenv("ENGINE_LOD_BIAS"); b != nullptr) {
        rs.lod_bias = std::clamp(std::strtof(b, nullptr), -4.0f, 6.0f);
        ENGINE_LOG_INFO("ENGINE_LOD_BIAS={:.2f} (development override)", rs.lod_bias);
    }
    if (const char* motion = std::getenv("ENGINE_CAMERA_MOTION"); motion != nullptr && motion[0] == '1') {
        rs.camera_motion_test = true;
        ENGINE_LOG_INFO("ENGINE_CAMERA_MOTION=1 (development override): camera orbits slowly");
    }
    // Present rate: auto | display | a number of Hz (fixed rate, the display rate divided
    // down to at most that).
    if (const char* pr = std::getenv("ENGINE_PRESENT_RATE"); pr != nullptr) {
        const std::string_view v(pr);
        if (v == "auto") {
            rs.present_rate = 0;
        } else if (v == "display") {
            rs.present_rate = 1;
        } else if (const float hz = std::strtof(pr, nullptr); hz >= 1.0f) {
            rs.present_rate = 2;
            rs.present_fixed_hz = hz;
        }
        ENGINE_LOG_INFO("ENGINE_PRESENT_RATE={} (development override)", v);
    }
    // Sun offsets in degrees (the overlay's "Sun elevation / azimuth offset"), for light tests.
    if (const char* e = std::getenv("ENGINE_SUN_ELEVATION_OFFSET"); e != nullptr) {
        rs.sun_elevation_offset = std::clamp(std::strtof(e, nullptr), -60.0f, 60.0f);
    }
    if (const char* a = std::getenv("ENGINE_SUN_AZIMUTH_OFFSET"); a != nullptr) {
        rs.sun_azimuth_offset = std::clamp(std::strtof(a, nullptr), -180.0f, 180.0f);
    }
}

constexpr float kMinRenderScale = 0.34f;  // MetalFX supports up to 3x per axis
constexpr float kMinTaaScale = 0.5f;      // TAA upsampling from a 3x3 neighbourhood: at most 2x per axis


}  // namespace

bool Renderer::init(Window& window, const RendererDesc& desc) { return init_impl(&window, desc); }

bool Renderer::init_headless(const RendererDesc& desc) { return init_impl(nullptr, desc); }

bool Renderer::init_impl(Window* window, const RendererDesc& desc) {
    ENGINE_PROFILE_FUNCTION();
    window_ = window;
    vsync_ = window != nullptr && desc.vsync;
    // Development override: ENGINE_VSYNC=0 runs uncapped, so the GPU stays saturated and its
    // clock governor at the highest level; that gives comparable per-pass costs (with vsync
    // the governor lowers clocks until the frame just fits, which scales every pass time).
    if (const char* v = std::getenv("ENGINE_VSYNC"); v != nullptr && v[0] == '0' && window != nullptr) {
        vsync_ = false;
        ENGINE_LOG_INFO("ENGINE_VSYNC=0 (development override): presenting without vsync");
    }
    allow_screenshots_ = desc.allow_screenshots;
    settings_.anti_aliasing = desc.anti_aliasing;
    settings_.render_scale = desc.render_scale;
    // Quality preset first (README "Render quality"), then the game's explicit values, then the
    // ENGINE_* development overrides (apply_environment_overrides).
    RenderQuality quality = desc.quality;
    if (const char* q = std::getenv("ENGINE_RENDER_QUALITY"); q != nullptr) {
        if (const auto parsed = parse_render_quality(q)) {
            quality = *parsed;
            ENGINE_LOG_INFO("ENGINE_RENDER_QUALITY={} (development override)", render_quality_name(quality));
        } else {
            ENGINE_LOG_WARN("ENGINE_RENDER_QUALITY: expected low, medium or high, got '{}'; ignored", q);
        }
    }
    apply_render_quality(settings_, quality);
    ENGINE_LOG_INFO("Render quality: {}", render_quality_name(quality));
    if (desc.taa_render_scale) settings_.taa_render_scale = *desc.taa_render_scale;
    if (desc.lod_bias) settings_.lod_bias = *desc.lod_bias;
    if (desc.lod_crossfade) settings_.lod_crossfade = *desc.lod_crossfade;
    settings_.present_rate = static_cast<int>(desc.present_rate);
    settings_.present_fixed_hz = static_cast<float>(std::max(desc.present_fixed_hz, 1.0));
    StartupSettings startup;
    startup.show_debug_overlay = desc.show_debug_overlay;
    apply_environment_overrides(settings_, startup);
    if (const char* log = std::getenv("ENGINE_FRAME_LOG"); log != nullptr && log[0] != '\0') {
        frame_log_path_ = log;
        frame_log_.reserve(36000);  // 10 minutes at 60 Hz; later frames are not logged
        ENGINE_LOG_INFO("ENGINE_FRAME_LOG={} (development override): per-frame CPU and GPU times", log);
    }
    if (desc.bake_lighting) {
        // A bake (--bake-lighting): every scene gets a ray tracing scene, and the probe volume
        // converges four times faster in the frames before the bake.
        bake_mode_ = true;
        settings_.probe_budget_scale = 4.0f;
    }
    show_debug_overlay_ = startup.show_debug_overlay;

    rhi::DeviceDesc dd;
    dd.backend = rhi::resolve_backend(desc.backend);
    dd.shader_dir = desc.shader_dir.empty() ? fs::executable_directory() / "shaders" : desc.shader_dir;
    dd.frames_in_flight = 3;
    // Development overrides for pacing experiments (README "Pacing").
    if (const char* f = std::getenv("ENGINE_FRAMES_IN_FLIGHT"); f != nullptr && f[0] >= '1' && f[0] <= '3') {
        dd.frames_in_flight = static_cast<std::uint32_t>(f[0] - '0');
        ENGINE_LOG_INFO("ENGINE_FRAMES_IN_FLIGHT={} (development override)", dd.frames_in_flight);
    }
    if (const char* w = std::getenv("ENGINE_WARMUP_FRAMES"); w != nullptr) {
        g_warm_up_frames = static_cast<std::uint32_t>(std::clamp(std::atoi(w), 1, 60));
        ENGINE_LOG_INFO("ENGINE_WARMUP_FRAMES={} (development override)", g_warm_up_frames);
    }
    device_ = rhi::create_device(dd);
    if (!device_) return false;
    if (!frame_log_path_.empty()) device_->enable_present_log();
    settings_.upscaler_available = device_->temporal_upscaler() != rhi::UpscalerKind::None;

    rhi::SwapchainDesc sd;
    float scale = 1.0f;
    if (window != nullptr) {
        if (dd.backend == rhi::Backend::Vulkan) {
            // The device creates the surface on its instance, through the window (SDL).
            sd.create_surface = [](void* context, void* instance) {
                return static_cast<Window*>(context)->create_vulkan_surface(instance);
            };
            sd.surface_context = window;
        } else {
            void* layer = window->metal_layer();
            if (layer == nullptr) return false;
            sd.native_surface = layer;
        }
        const Extent2D px = window->pixel_size();
        const Extent2D pt = window->size();
        scale = pt.width > 0 ? static_cast<float>(px.width) / static_cast<float>(pt.width) : 1.0f;
        sd.width = static_cast<std::uint32_t>(px.width);
        sd.height = static_cast<std::uint32_t>(px.height);
    } else {
        scale = desc.offscreen_scale > 0.0f ? desc.offscreen_scale : 1.0f;
        sd.native_surface = nullptr;  // offscreen swapchain
        sd.width = desc.offscreen_width;
        sd.height = desc.offscreen_height;
    }
    sd.content_scale = scale;
    sd.format = output_format_;
    sd.vsync = vsync_;
    sd.allow_readback = allow_screenshots_;
    if (!device_->create_swapchain(sd)) return false;

    if (!uniforms_.init(*device_, kUniformBytesPerFrame)) return false;
    // GPU-driven draw data (RendererDraws.cpp): structured buffers and indirect arguments.
    const rhi::BufferUsage draw_usage = rhi::BufferUsage::Storage | rhi::BufferUsage::Indirect;
    // (+256: room for the allocation's alignment, as ensure_draw_capacity() assumes.)
    if (!instance_ring_.init(*device_, kInitialInstances * sizeof(gpu::InstanceData) + 256, "Instance ring",
                             draw_usage) ||
        !object_ring_.init(*device_, kInitialObjects * sizeof(gpu::CullObject) + 256, "Cull object ring", draw_usage) ||
        !entry_ring_.init(*device_, kDrawSets * kInitialObjects * kMaxDrawLods * sizeof(std::uint32_t) + 256,
                          "Draw entry ring",
                          draw_usage) ||
        !args_ring_.init(*device_, 64 * 1024, "Draw argument ring", draw_usage)) {
        return false;
    }
    // GPU skinning (README "Skinning"): palettes ring; the skinned vertex buffer is sized at
    // scene commit for the scene's skinned models.
    if (!skin_palette_ring_.init(*device_, 64 * 1024, "Skinning palette ring", rhi::BufferUsage::Storage)) return false;
    skin_jobs_.reserve(kInitialInstances);
    instances_.reserve(kInitialInstances);
    objects_.reserve(kInitialObjects);
    ensure_draw_capacity(kInitialObjects);
    if (!create_shadow_map()) return false;
    if (!create_local_shadow_map()) return false;
    // Development override: ENGINE_LOCAL_SHADOWS=0 starts with point/spot light shadows off.
    if (const char* ls = std::getenv("ENGINE_LOCAL_SHADOWS"); ls != nullptr && ls[0] == '0') settings_.local_shadows = false;
    // ENGINE_TERRAIN_FAR_SHADOWS=0 starts without the terrain's shadows beyond the cascades.
    if (const char* ts = std::getenv("ENGINE_TERRAIN_FAR_SHADOWS"); ts != nullptr && ts[0] == '0') {
        settings_.terrain_far_shadows = false;
    }
    // ENGINE_FLUID_SHADOWS=0 starts with the fluid out of the sun's shadow maps.
    if (const char* fs = std::getenv("ENGINE_FLUID_SHADOWS"); fs != nullptr && fs[0] == '0') settings_.fluid_shadows = false;
    // ENGINE_FLUID_HALF_RES=1 / 0: the fluid's surface at half / full resolution whatever the scene says.
    if (const char* fh = std::getenv("ENGINE_FLUID_HALF_RES"); fh != nullptr) settings_.fluid_resolution = fh[0] == '1' ? 2 : 1;
    // ENGINE_GPU_CULLING=0 starts with the CPU culling fallback (testing).
    if (const char* gc = std::getenv("ENGINE_GPU_CULLING"); gc != nullptr && gc[0] == '0') settings_.gpu_culling = false;
    if (!create_pipelines()) return false;
    if (!atmosphere_.init(*device_, pipelines_, hdr_format_, motion_format_, depth_format_)) return false;
    if (!fog_volume_.init(*device_, pipelines_)) return false;
    if (!clouds_.init(*device_, pipelines_)) return false;
    if (const char* c = std::getenv("ENGINE_CLOUDS"); c != nullptr && c[0] == '1') {
        force_clouds_ = true;  // development override: a default cloud layer in any atmosphere scene
        ENGINE_LOG_INFO("ENGINE_CLOUDS=1 (development override)");
    }
    if (!clouds_.init_composite(*device_, pipelines_, hdr_format_)) return false;
    if (!grass_trail_.init(*device_, pipelines_)) return false;
    if (const char* g = std::getenv("ENGINE_GRASS_TRAIL"); g != nullptr && g[0] == '0') {
        grass_trail_off_ = true;  // development override: no grass interaction (A/B measurements)
        ENGINE_LOG_INFO("ENGINE_GRASS_TRAIL=0 (development override)");
    }
    if (!ssr_.init(*device_, pipelines_, hdr_format_)) return false;
    {
        TerrainRenderer::Formats tf;
        tf.hdr = hdr_format_;
        tf.motion = motion_format_;
        tf.depth = depth_format_;
        tf.shadow = shadow_format_;
        tf.ssr_normal = ScreenSpaceReflections::kNormalFormat;
        tf.ssr_reflection = ScreenSpaceReflections::kReflectionFormat;
        if (!terrain_.init(*device_, pipelines_, tf)) return false;
        for (TerrainRenderer& t : more_terrains_) {
            if (!t.init_secondary(*device_, terrain_)) return false;
        }
        if (!vegetation_.init(*device_, pipelines_, tf)) return false;
        if (!vgeo_.init(*device_, pipelines_, depth_format_)) return false;
        OceanRenderer::Formats of;
        of.hdr = hdr_format_;
        of.motion = motion_format_;
        of.depth = depth_format_;
        of.ssr_normal = ScreenSpaceReflections::kNormalFormat;
        of.ssr_reflection = ScreenSpaceReflections::kReflectionFormat;
        if (!ocean_.init(*device_, pipelines_, of)) return false;
        if (!water_.init(*device_, pipelines_, of, ocean_.foam_texture())) return false;
        FluidRenderer::Formats ff;
        ff.hdr = hdr_format_;
        ff.motion = motion_format_;
        ff.depth = depth_format_;
        ff.shadow = shadow_format_;
        ff.ssr_normal = ScreenSpaceReflections::kNormalFormat;
        ff.ssr_reflection = ScreenSpaceReflections::kReflectionFormat;
        if (!fluid_.init(*device_, pipelines_, ff)) return false;
    }
    {
        // Particles (README "Particles"): pool, pipelines and built-in textures, all at init.
        std::uint32_t pool = ParticleSystem::kDefaultPoolSize;
        if (const char* p = std::getenv("ENGINE_PARTICLE_POOL"); p != nullptr) {
            pool = static_cast<std::uint32_t>(std::max(std::atoi(p), 0));
            ENGINE_LOG_INFO("ENGINE_PARTICLE_POOL={} (development override)", pool);
        }
        if (!particles_.init(*device_, pipelines_, hdr_format_, pool)) return false;
        if (!occlusion_entry_ring_.init(*device_, 64 * 1024, "Particle occlusion map entries",
                                        rhi::BufferUsage::Storage)) {
            return false;
        }
        if (const char* g = std::getenv("ENGINE_PARTICLE_GIZMOS"); g != nullptr && g[0] == '1') {
            settings_.particle_gizmos = true;
        }
    }
    if (!create_default_textures()) return false;
    if (!uploads_.init(*device_, kStagingRingBytes)) return false;
    if (!ibl_.create(*device_)) return false;
    // Light probes (Phase 10a): ray tracing pipelines; inactive without hardware ray tracing.
    if (!probes_.init(*device_, pipelines_, ibl_, hdr_format_, depth_format_,
                      bake_mode_ ? RayTracedScene::kMaxBakeInstances : RayTracedScene::kMaxInstances)) {
        ENGINE_LOG_ERROR("Light probes: initialization failed");
        return false;
    }
    probe_instances_.reserve(probes_.instance_capacity());
    if (!create_lightmap_defaults()) return false;
    if (!auto_exposure_.init(*device_, pipelines_)) {
        ENGINE_LOG_ERROR("Automatic exposure: initialization failed");
        return false;
    }
    if (!create_render_targets(sd.width, sd.height)) return false;
    if (!overlay_.init(*device_, output_format_, rhi::Format::Undefined, scale, desc.ui_fonts, desc.game_ui)) {
        ENGINE_LOG_ERROR("Debug overlay initialization failed");
        return false;
    }
    if (!debug_lines_.init(*device_, pipelines_, output_format_)) return false;
    content_scale_ = scale;
    overlay_.set_keyboard_enabled(desc.ui_keyboard);

    const rhi::DeviceInfo info = device_->info();
    overlay_info_.backend = info.backend.data();
    overlay_info_.device = info.device_name.data();
    if (!load_scene_assets(desc.scene)) return false;
    start_hot_reload();
    present_clock_start_ = std::chrono::steady_clock::now();
    update_present_rate(-1.0);  // applies the setting and logs the starting rate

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

void Renderer::write_frame_log() {
    if (frame_log_path_.empty() || frame_log_.empty()) return;
    std::FILE* f = std::fopen(frame_log_path_.c_str(), "w");
    if (f == nullptr) {
        ENGINE_LOG_ERROR("ENGINE_FRAME_LOG: cannot write {}", frame_log_path_);
        return;
    }
    static constexpr std::array<const char*, kPassGroups> kNames = {
        "shadows",   "depth",     "ssao",          "forward",       "resolve",      "bloom",     "output",
        "volumetrics", "ssr",     "culling",       "contact",       "particle_sim", "particles", "skinning",
        "terrain_cull", "ocean_sim", "ocean",       "vegetation_cull", "clouds",     "fluid_sim", "fluid",
        "probe_rays", "probe_blend", "probe_capture", "probe_gather", "exposure", "local_shadows", "vgeo_cull",
        "vgeo_raster", "vgeo_software", "vgeo_tiles", "water_sim", "water"};
    std::fprintf(f, "frame,interval_ms,outside_ms,render_ms,record_ms,gpu_ms");
    for (const char* n : kNames) std::fprintf(f, ",%s", n);
    std::fprintf(f, ",instances,batches,models,upload,commit,present_hz,onscreen_ms\n");
    fill_presented_times(true);
    double last_presented = -1.0;
    for (const FrameLogRow& r : frame_log_) {
        std::fprintf(f, "%llu,%.3f,%.3f,%.3f,%.3f,%.3f", static_cast<unsigned long long>(r.frame), r.interval_ms,
                     r.outside_ms, r.render_ms, r.record_ms, r.gpu_ms);
        for (const float ms : r.pass_ms) std::fprintf(f, ",%.3f", ms);
        // On screen: time since the previous frame that appeared (-1 not shown or not known).
        double onscreen = -1.0;
        if (r.presented_s > 0.0) {
            if (last_presented > 0.0) onscreen = 1000.0 * (r.presented_s - last_presented);
            last_presented = r.presented_s;
        }
        std::fprintf(f, ",%u,%u,%u,%u,%u,%.1f,%.3f\n", r.instances, r.batches, r.models, r.upload, r.commit,
                     r.present_hz, onscreen);
    }
    std::fclose(f);
    ENGINE_LOG_INFO("ENGINE_FRAME_LOG: {} frames written to {}", frame_log_.size(), frame_log_path_);
}

void Renderer::fill_presented_times(bool final_pass) {
    // Presented handlers run a frame or two after the present; give up on a row after 120 frames
    // (or at shutdown) and leave it at -1.
    while (frame_log_presented_ < frame_log_.size()) {
        FrameLogRow& r = frame_log_[frame_log_presented_];
        r.presented_s = device_->presented_seconds(r.present_id);
        if (r.presented_s < 0.0 && !final_pass && frame_log_.size() - frame_log_presented_ < 120) break;
        ++frame_log_presented_;
    }
}

void Renderer::shutdown() {
    if (!device_) return;
    device_->wait_idle();
    if (!frame_log_path_.empty()) std::this_thread::sleep_for(std::chrono::milliseconds(50));  // last presented handlers
    write_frame_log();
    hot_reload_.stop();
    overlay_.shutdown();
    debug_lines_.shutdown(*device_);
    uniforms_.shutdown(*device_);
    instance_ring_.shutdown(*device_);
    object_ring_.shutdown(*device_);
    entry_ring_.shutdown(*device_);
    args_ring_.shutdown(*device_);
    if (visibility_buffer_.valid()) device_->destroy(visibility_buffer_);
    visibility_buffer_ = {};
    skin_palette_ring_.shutdown(*device_);
    for (rhi::BufferHandle& b : skinned_buffers_) {
        if (b.valid()) device_->destroy(b);
        b = {};
    }
    skinned_vertices_ = {};
    skinned_vertex_capacity_ = 0;
    uploads_.shutdown();  // waits for background work
    for (StagedModel& m : upload_.staged) unload_model(m.model);
    upload_.env.shutdown(*device_);
    upload_ = SceneUpload{};
    environment_.shutdown(*device_);
    atmosphere_.shutdown(*device_);
    fog_volume_.shutdown(*device_);
    clouds_.shutdown(*device_);
    grass_trail_.shutdown(*device_);
    ssr_.shutdown(*device_);
    for (TerrainRenderer& t : more_terrains_) t.shutdown(*device_);
    terrain_.shutdown(*device_);
    vegetation_.shutdown(*device_);
    vgeo_.shutdown();
    water_.shutdown(*device_);
    ocean_.shutdown(*device_);
    fluid_.shutdown(*device_);
    shutdown_lightmap_denoiser();
    rt_outdoor_.clear(*device_);
    probes_.shutdown();
    auto_exposure_.shutdown(*device_);
    destroy_lightmap_pages(lightmap_pages_);
    destroy_lightmap_pages(staged_lightmap_pages_);
    if (dummy_lightmap_.valid()) device_->destroy(dummy_lightmap_);
    if (dummy_uv2_.valid()) device_->destroy(dummy_uv2_);
    particles_.shutdown(*device_);
    occlusion_entry_ring_.shutdown(*device_);
    ibl_.destroy(*device_);
    for (GpuModel& m : models_) unload_model(m);
    models_.clear();
    for (rhi::AccelerationStructureHandle& b : rt_retired_blas_) device_->destroy(b);
    rt_retired_blas_.clear();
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
    for (rhi::TextureHandle& t : local_shadow_layers_) destroy(t);
    destroy(local_shadow_map_);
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
    graph_.reset(device_.get());  // transients (scene color, depth, motion, SSAO, bloom)
    bloom_levels_ = {};
    hdr_color_ = motion_ = depth_ = ssao_depth_ = ssao_raw_ = ssao_blurred_ = {};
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
    settings_.taa_render_scale = std::clamp(settings_.taa_render_scale, kMinTaaScale, 1.0f);
    applied_taa_scale_ = settings_.taa_render_scale;
    aa_mode_ = resolve_aa_mode(settings_.anti_aliasing);

    auto set_render_size = [&] {
        render_scale_ = aa_mode_ == AaMode::Upscaler ? upscale_scale_
                        : aa_mode_ == AaMode::Taa    ? settings_.taa_render_scale
                                                     : 1.0f;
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
    ssao_width_ = std::max(1u, (render_width_ + 1) / 2);
    ssao_height_ = std::max(1u, (render_height_ + 1) / 2);
    bool ok = true;
    if (aa_mode_ == AaMode::Taa) {
        for (auto& t : taa_history_) {
            // At the output resolution: TAA upsamples when the render scale is below 1.
            t = make(output_width_, output_height_, hdr_format_, U::RenderTarget | U::Sampled, "TAA history");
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
    resolved_width_ = aa_mode_ != AaMode::Off ? output_width_ : render_width_;
    resolved_height_ = aa_mode_ != AaMode::Off ? output_height_ : render_height_;

    // Bloom chain from half the resolved resolution down to ~1/64 (a graph transient).
    const std::uint32_t bw = std::max(1u, resolved_width_ / 2), bh = std::max(1u, resolved_height_ / 2);
    std::uint32_t levels = 1;
    while (levels < kMaxBloomLevels && (bw >> levels) >= 8 && (bh >> levels) >= 8) ++levels;
    bloom_level_count_ = levels;
    for (std::uint32_t i = 0; i < levels; ++i) {
        bloom_width_[i] = std::max(1u, bw >> i);
        bloom_height_[i] = std::max(1u, bh >> i);
    }
    ok = ok && fog_volume_.resize(*device_, render_width_, render_height_);
    ok = ok && clouds_.configure(*device_, render_width_, render_height_, cloud_quality_);
    ok = ok && ssr_.resize(*device_, render_width_, render_height_);
    ssr_history_valid_ = false;
    fog_history_valid_ = false;
    ok = ok && build_frame_graph();
    history_valid_ = false;

    char label[64];
    switch (aa_mode_) {
        case AaMode::Off: std::snprintf(label, sizeof(label), "no anti-aliasing"); break;
        case AaMode::Taa:
            if (render_width_ == output_width_) {
                std::snprintf(label, sizeof(label), "TAA");
            } else {
                std::snprintf(label, sizeof(label), "TAA upsampling x%.2f",
                              static_cast<double>(output_width_) / static_cast<double>(render_width_));
            }
            break;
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
    shadow_resolution_ = static_cast<std::uint32_t>(std::clamp(settings_.shadow_resolution, 512, 4096));
    td.width = td.height = shadow_resolution_;
    td.array_layers = kShadowCascades;
    td.type = rhi::TextureType::Texture2DArray;
    td.format = shadow_format_;
    td.usage = rhi::TextureUsage::DepthStencil | rhi::TextureUsage::Sampled;
    td.debug_name = "Cascaded shadow map";
    shadow_map_ = device_->create_texture(td);
    if (!shadow_map_.valid()) return false;
    overlay_info_.shadow_resolution = shadow_resolution_;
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
        // LOD cross-fade (LodCrossFade.h): the same prepass with the fade's screen-door mask.
        static constexpr std::array<std::string_view, 4> kDitherNames = {
            "Depth prepass opaque (LOD fade)", "Depth prepass opaque double-sided (LOD fade)",
            "Depth prepass masked (LOD fade)", "Depth prepass masked double-sided (LOD fade)"};
        rhi::GraphicsPipelineDesc dd = d;
        dd.debug_name = kDitherNames[k];
        dd.fragment = {pbr, is_masked(k) ? "fragmentDepthMaskedDither" : "fragmentDepthDither"};
        ok = r.add(*device_, dd, prepass_dither_pipelines_[k]) && ok;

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

        // With screen-space reflections: two more targets (normal, specular weight + roughness).
        static constexpr std::array<std::string_view, 4> kSsrNames = {
            "PBR opaque (SSR)", "PBR opaque double-sided (SSR)", "PBR masked (SSR)", "PBR masked double-sided (SSR)"};
        rhi::GraphicsPipelineDesc ps = p;
        ps.debug_name = kSsrNames[k];
        ps.fragment = {pbr, "fragmentForwardSsr"};
        ps.color_count = 4;
        ps.color_formats[2] = ScreenSpaceReflections::kNormalFormat;
        ps.color_formats[3] = ScreenSpaceReflections::kReflectionFormat;
        ok = r.add(*device_, ps, pbr_ssr_pipelines_[k]) && ok;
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
    rhi::GraphicsPipelineDesc sdp = sp;
    sdp.debug_name = "Shadow depth (LOD fade)";
    sdp.vertex = {shadow, "vertexDepthDither"};
    sdp.fragment = {shadow, "fragmentDepthDither"};
    ok = r.add(*device_, sdp, shadow_dither_pipeline_) && ok;
    rhi::GraphicsPipelineDesc smdp = smp;
    smdp.debug_name = "Shadow depth masked (LOD fade)";
    smdp.vertex = {shadow, "vertexMaskedDither"};
    smdp.fragment = {shadow, "fragmentMaskedDither"};
    ok = r.add(*device_, smdp, shadow_masked_dither_pipeline_) && ok;

    // Virtual geometry (README "Virtual geometry"): the same states with the cluster vertex
    // functions, which fetch their vertices (no vertex layout). Prepass and forward share
    // vertexCluster, so the forward pass's Equal depth test matches.
    static constexpr std::array<std::string_view, 4> kVgPrepassNames = {
        "Depth prepass opaque (clusters)", "Depth prepass opaque double-sided (clusters)",
        "Depth prepass masked (clusters)", "Depth prepass masked double-sided (clusters)"};
    static constexpr std::array<std::string_view, 4> kVgPbrNames = {
        "PBR opaque (clusters)", "PBR opaque double-sided (clusters)", "PBR masked (clusters)",
        "PBR masked double-sided (clusters)"};
    static constexpr std::array<std::string_view, 4> kVgSsrNames = {
        "PBR opaque (clusters, SSR)", "PBR opaque double-sided (clusters, SSR)", "PBR masked (clusters, SSR)",
        "PBR masked double-sided (clusters, SSR)"};
    for (std::uint32_t k = 0; k < vg_pbr_pipelines_.size(); ++k) {
        const rhi::CullMode cull = (k % 2 == 1) ? rhi::CullMode::None : rhi::CullMode::Back;
        rhi::GraphicsPipelineDesc d;
        d.debug_name = kVgPrepassNames[k];
        d.vertex = {pbr, "vertexCluster"};
        if (is_masked(k)) d.fragment = {pbr, "fragmentDepthMasked"};
        d.cull_mode = cull;
        d.depth = {true, true, rhi::CompareOp::GreaterEqual};
        d.depth_format = depth_format_;
        ok = r.add(*device_, d, vg_prepass_pipelines_[k]) && ok;
        rhi::GraphicsPipelineDesc p;
        p.debug_name = kVgPbrNames[k];
        p.vertex = {pbr, "vertexCluster"};
        p.fragment = {pbr, "fragmentForward"};
        p.cull_mode = cull;
        p.depth = {true, false, rhi::CompareOp::Equal};
        p.color_count = 2;
        p.color_formats[0] = hdr_format_;
        p.color_formats[1] = motion_format_;
        p.depth_format = depth_format_;
        ok = r.add(*device_, p, vg_pbr_pipelines_[k]) && ok;
        rhi::GraphicsPipelineDesc ps = p;
        ps.debug_name = kVgSsrNames[k];
        ps.fragment = {pbr, "fragmentForwardSsr"};
        ps.color_count = 4;
        ps.color_formats[2] = ScreenSpaceReflections::kNormalFormat;
        ps.color_formats[3] = ScreenSpaceReflections::kReflectionFormat;
        ok = r.add(*device_, ps, vg_pbr_ssr_pipelines_[k]) && ok;
    }
    rhi::GraphicsPipelineDesc vsp;
    vsp.debug_name = "Shadow depth (clusters)";
    vsp.vertex = {shadow, "vertexClusterDepth"};
    vsp.cull_mode = rhi::CullMode::None;
    vsp.depth = {true, true, rhi::CompareOp::GreaterEqual};
    vsp.depth_bias = true;
    vsp.depth_format = shadow_format_;
    ok = r.add(*device_, vsp, vg_shadow_pipeline_) && ok;
    rhi::GraphicsPipelineDesc vsmp = vsp;
    vsmp.debug_name = "Shadow depth masked (clusters)";
    vsmp.vertex = {shadow, "vertexClusterMasked"};
    vsmp.fragment = {shadow, "fragmentMasked"};
    ok = r.add(*device_, vsmp, vg_shadow_masked_pipeline_) && ok;
    // Visibility buffer (README "Virtual geometry", "Visibility buffer"): the large clusters into
    // depth and the 32-bit visibility buffer, and the forward pass's per-batch resolve of its tiles
    // (no depth test: the visibility buffer already holds the nearest surface).
    static constexpr std::array<std::string_view, 4> kVgVisibilityNames = {
        "Visibility buffer opaque (clusters)", "Visibility buffer opaque double-sided (clusters)",
        "Visibility buffer masked (clusters)", "Visibility buffer masked double-sided (clusters)"};
    for (std::uint32_t k = 0; k < vg_visibility_pipelines_.size(); ++k) {
        rhi::GraphicsPipelineDesc d;
        d.debug_name = kVgVisibilityNames[k];
        d.vertex = {pbr, "vertexClusterVisibility"};
        d.fragment = {pbr, is_masked(k) ? "fragmentVisibilityMasked" : "fragmentVisibility"};
        d.cull_mode = (k % 2 == 1) ? rhi::CullMode::None : rhi::CullMode::Back;
        d.depth = {true, true, rhi::CompareOp::GreaterEqual};
        d.color_count = 1;
        d.color_formats[0] = rhi::Format::R32Uint;
        d.depth_format = depth_format_;
        ok = r.add(*device_, d, vg_visibility_pipelines_[k]) && ok;
    }
    rhi::GraphicsPipelineDesc rp;
    rp.debug_name = "PBR resolve (visibility buffer)";
    rp.vertex = {pbr, "vertexResolveTile"};
    rp.fragment = {pbr, "fragmentResolve"};
    rp.cull_mode = rhi::CullMode::None;
    rp.depth = {false, false, rhi::CompareOp::Always};
    rp.color_count = 2;
    rp.color_formats[0] = hdr_format_;
    rp.color_formats[1] = motion_format_;
    rp.depth_format = depth_format_;
    ok = r.add(*device_, rp, vg_resolve_pipeline_) && ok;
    rhi::GraphicsPipelineDesc rps = rp;
    rps.debug_name = "PBR resolve (visibility buffer, SSR)";
    rps.fragment = {pbr, "fragmentResolveSsr"};
    rps.color_count = 4;
    rps.color_formats[2] = ScreenSpaceReflections::kNormalFormat;
    rps.color_formats[3] = ScreenSpaceReflections::kReflectionFormat;
    ok = r.add(*device_, rps, vg_resolve_ssr_pipeline_) && ok;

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
    rhi::GraphicsPipelineDesc skys = skyp;
    skys.debug_name = "Sky (SSR targets)";
    skys.fragment = {sky, "fragmentMainSsr"};
    skys.color_count = 4;
    skys.color_formats[2] = ScreenSpaceReflections::kNormalFormat;
    skys.color_formats[3] = ScreenSpaceReflections::kReflectionFormat;
    ok = r.add(*device_, skys, sky_ssr_pipeline_) && ok;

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
    ok = r.add(*device_, fullscreen(taa, "fragmentUpsample", hdr_format_, "TAA upsampling"), taa_upsample_pipeline_) &&
         ok;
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

    // Phase 6b: GPU culling, its Hi-Z pyramid, contact shadows.
    const rhi::ShaderLibraryHandle cull = r.load(*device_, "gpu_cull");
    const rhi::ShaderLibraryHandle cull_hiz = r.load(*device_, "cull_hiz");
    const rhi::ShaderLibraryHandle contact = r.load(*device_, "contact_shadows");
    if (!cull.valid() || !cull_hiz.valid() || !contact.valid()) return false;
    rhi::ComputePipelineDesc cd;
    cd.thread_group_size = {64, 1, 1};
    cd.compute = {cull, "cullPhase1"};
    cd.debug_name = "GPU culling (phase 1)";
    ok = r.add(*device_, cd, cull_phase1_pipeline_) && ok;
    cd.compute = {cull, "cullPhase2"};
    cd.debug_name = "GPU culling (phase 2)";
    ok = r.add(*device_, cd, cull_phase2_pipeline_) && ok;
    // GPU skinning and morph targets (Phase 8; skinning.slang).
    const rhi::ShaderLibraryHandle skinning = r.load(*device_, "skinning");
    if (!skinning.valid()) return false;
    cd.compute = {skinning, "skinVertices"};
    cd.debug_name = "Skinning";
    ok = r.add(*device_, cd, skin_pipeline_) && ok;
    rhi::ComputePipelineDesc hd = compute(cull_hiz, "Hi-Z (culling)");
    hd.compute = {cull_hiz, "hizCullMain"};
    ok = r.add(*device_, hd, cull_hiz_pipeline_) && ok;
    rhi::ComputePipelineDesc ct = compute(contact, "Contact shadows");
    ct.compute = {contact, "contactShadowMain"};
    ok = r.add(*device_, ct, contact_pipeline_) && ok;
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
    image_sun_found_ = sun.found;
    image_sun_direction_ = env_sun_direction_;
    image_sun_illuminance_ = env_sun_illuminance_;
    image_sky_luminance_ = env_sky_luminance_;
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
    out.texture_model_version = model.texture_model_version;
    out.generated = asset.path.native().starts_with("generated:");
    out.texture_model_path = model.texture_model_path;
    if (out.texture_model_version == 0) out.texture_lease = std::make_shared<const int>(0);

    std::uint32_t compressed = 0;
    for (const TextureData& t : model.textures) {
        if (rhi::format_is_compressed(t.format)) ++compressed;
    }
    const auto total = static_cast<std::uint32_t>(model.textures.size());
    if (out.texture_model_version != 0) {
        out.texture_label = "shared with " + out.texture_model_path.filename().string();
    } else if (compressed == total && total > 0) {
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
        g.base_color_factor = m.base_color_factor;
        g.emissive_factor = m.emissive_factor;
        g.alpha_cutoff = m.alpha_mode == AlphaMode::Mask ? m.alpha_cutoff : 0.5f;
        g.metallic = m.metallic_factor;
        gpu::MaterialData d;
        d.base_color_factor = m.base_color_factor;
        d.emissive_factor = glm::vec4(m.emissive_factor, m.alpha_mode == AlphaMode::Mask ? m.alpha_cutoff : 0.5f);
        d.params = glm::vec4(m.metallic_factor, m.roughness_factor, m.normal_scale, m.occlusion_strength);
        std::memcpy(&staged.material_data[i * align], &d, sizeof(d));
        out.materials.push_back(g);
    }

    // GPU skinning (README "Skinning"): the skinned vertex range and palette size.
    out.skin_range = skinned_vertex_range(model);
    if (!model.skin_vertices.empty() && !out.skin_range.valid()) {
        ENGINE_LOG_WARN("Model {}: has skinning attributes but no skinned vertex with weights; drawn unskinned",
                        out.label);
    }
    out.items.reserve(model.primitives.size());
    // Virtual geometry (README "Virtual geometry"): the cluster DAG of its dense primitives.
    out.virtual_geometry = model.virtual_geometry;
    for (std::uint32_t pi = 0; pi < model.primitives.size(); ++pi) {
        const ModelPrimitive& p = model.primitives[pi];
        const ModelMaterial& m = model.materials[p.material];
        DrawItem d;
        d.first_index = p.first_index;
        d.index_count = p.index_count;
        d.lod_count = std::clamp(p.lod_count, 1u, kMaxDrawLods);
        for (std::uint32_t l = 0; l < d.lod_count; ++l) {
            d.lods[l] = LodRange{p.lods[l].first_index, p.lods[l].index_count, p.lods[l].error};
            d.lod_errors[l] = p.lods[l].error;
        }
        if (p.lod_count <= 1) d.lods[0] = LodRange{p.first_index, p.index_count, 0.0f};
        d.material = p.material;
        const bool masked = m.alpha_mode != AlphaMode::Opaque;
        d.kind = static_cast<PassKind>((masked ? 2 : 0) + (m.double_sided ? 1 : 0));
        d.mesh = p.mesh;
        d.node = p.node;
        d.bounds_min = p.bounds_min;
        d.bounds_max = p.bounds_max;
        d.skinned = p.skinned() && out.skin_range.valid();
        if (out.virtual_geometry && !d.skinned) {
            if (const VirtualPrimitive* vp = out.virtual_geometry->find(pi); vp != nullptr && vp->cluster_count > 0) {
                d.virtual_primitive = static_cast<std::int32_t>(vp - out.virtual_geometry->primitives.data());
            }
        }
        out.items.push_back(d);
    }
    std::sort(out.items.begin(), out.items.end(), [](const DrawItem& a, const DrawItem& b) {
        return a.kind != b.kind ? a.kind < b.kind : a.material < b.material;
    });
    // Ray tracing geometry (README "Ray tracing scene"): the unskinned items at level 0.
    out.vertex_count = static_cast<std::uint32_t>(model.vertices.size());
    out.index_count = static_cast<std::uint32_t>(model.indices.size());
    std::vector<std::uint32_t> item_geometry(out.items.size(), ~0u);  // item -> rt_geometries index
    for (std::size_t ii = 0; ii < out.items.size(); ++ii) {
        const DrawItem& d = out.items[ii];
        if (d.skinned || d.index_count < 3) continue;
        item_geometry[ii] = static_cast<std::uint32_t>(out.rt_geometries.size());
        RayTracedScene::Geometry g;
        g.first_index = d.first_index;
        g.index_count = d.index_count;
        g.material = d.material;
        g.double_sided = d.kind == PassKind::OpaqueDoubleSided || d.kind == PassKind::MaskedDoubleSided;
        g.masked = d.kind == PassKind::Masked || d.kind == PassKind::MaskedDoubleSided;
        out.rt_geometries.push_back(g);
    }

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
            if (d.skinned) {
                mi.skinned = true;
            } else {
                mi.static_bounds.min = mi.static_bounds.any ? glm::min(mi.static_bounds.min, d.bounds_min) : d.bounds_min;
                mi.static_bounds.max = mi.static_bounds.any ? glm::max(mi.static_bounds.max, d.bounds_max) : d.bounds_max;
                mi.static_bounds.any = true;
            }
        }
        mi.item_count = static_cast<std::uint32_t>(out.mesh_items.size()) - mi.first_item;
        // Its geometries in the ray tracing scene (README "Ray tracing scene"; generated models'
        // chunks move with their bodies and are never traced).
        if (!out.generated) {
            out.rt_mesh_geometries.resize(model.meshes.size());
            for (std::uint32_t j = 0; j < mi.item_count; ++j) {
                const std::uint32_t g = item_geometry[out.mesh_items[mi.first_item + j]];
                if (g != ~0u) out.rt_mesh_geometries[k].push_back(g);
            }
            std::sort(out.rt_mesh_geometries[k].begin(), out.rt_mesh_geometries[k].end());
        }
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

    for (const DrawItem& d : out.items) {
        if (d.skinned) continue;
        StaticBounds& b = out.static_bounds;
        b.min = b.any ? glm::min(b.min, d.bounds_min) : d.bounds_min;
        b.max = b.any ? glm::max(b.max, d.bounds_max) : d.bounds_max;
        b.any = true;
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
        // Ray tracing (Phase 10a): the buffers are also the bottom-level structure's build input
        // and the source of the ray tracing scene's combined copies.
        const rhi::BufferUsage rt = device_->supports_ray_tracing()
                                        ? rhi::BufferUsage::AccelerationStructureInput | rhi::BufferUsage::CopySrc
                                        : rhi::BufferUsage::None;
        rhi::BufferDesc vb;
        vb.size = model.vertices.size() * sizeof(MeshVertex);
        vb.usage = rhi::BufferUsage::Vertex | rhi::BufferUsage::CopyDst | rt;
        vb.debug_name = "Model vertices";
        const bool skinned = out.skin_range.valid();
        // Storage: read by the skinning pass, and by mesh particle emitters (README "Mesh emitters").
        vb.usage = vb.usage | rhi::BufferUsage::Storage;
        out.vertex_buffer = device_->create_buffer(vb);
        rhi::BufferDesc sb;
        sb.size = model.skin_vertices.size() * sizeof(SkinVertex);
        sb.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::CopyDst;
        sb.debug_name = "Model skin weights";
        if (skinned) out.skin_buffer = device_->create_buffer(sb);
        // Morph targets: read by the skinning pass with the skin weights.
        const bool morphed = skinned && !model.morph_vertices.empty() && model.morph_vertices.size() == model.vertices.size() &&
                             !model.morph_deltas.empty();
        rhi::BufferDesc mvb;
        mvb.size = model.morph_vertices.size() * sizeof(MorphVertex);
        mvb.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::CopyDst;
        mvb.debug_name = "Model morph vertices";
        rhi::BufferDesc mdb;
        mdb.size = model.morph_deltas.size() * sizeof(MorphDelta);
        mdb.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::CopyDst;
        mdb.debug_name = "Model morph deltas";
        if (morphed) {
            out.morph_vertex_buffer = device_->create_buffer(mvb);
            out.morph_delta_buffer = device_->create_buffer(mdb);
            out.morph_weight_count = 0;
            for (const MorphVertex& m : model.morph_vertices) {
                if (m.count() > 0) out.morph_weight_count = std::max(out.morph_weight_count, m.weight_base() + m.count());
            }
        }
        rhi::BufferDesc ib;
        ib.size = model.indices.size() * sizeof(std::uint32_t);
        ib.usage = rhi::BufferUsage::Index | rhi::BufferUsage::CopyDst | rt;
        ib.debug_name = "Model indices";
        out.index_buffer = device_->create_buffer(ib);
        rhi::BufferDesc mb;
        mb.size = staged.material_data.size();
        mb.usage = rhi::BufferUsage::Uniform | rhi::BufferUsage::CopyDst;
        mb.debug_name = "Materials";
        out.material_buffer = device_->create_buffer(mb);
        if (!out.vertex_buffer.valid() || !out.index_buffer.valid() || !out.material_buffer.valid() ||
            (skinned && !out.skin_buffer.valid())) {
            staged.failed = true;
            return false;
        }
        // Lightmap UVs (Phase 10b): a storage buffer the forward pass reads by vertex index.
        if (model.uv2.size() == model.vertices.size() && !model.uv2.empty()) {
            rhi::BufferDesc ub;
            ub.size = model.uv2.size() * sizeof(glm::vec2);
            ub.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::CopyDst;
            ub.debug_name = "Model lightmap UVs";
            out.uv2_buffer = device_->create_buffer(ub);
            if (out.uv2_buffer.valid()) uploads_.enqueue_buffer(staged.owner, out.uv2_buffer, model.uv2.data(), ub.size);
        }
        out.geometry_hash = model.geometry_hash;
        if (skinned) uploads_.enqueue_buffer(staged.owner, out.skin_buffer, model.skin_vertices.data(), sb.size);
        if (out.morph_vertex_buffer.valid() && out.morph_delta_buffer.valid()) {
            uploads_.enqueue_buffer(staged.owner, out.morph_vertex_buffer, model.morph_vertices.data(), mvb.size);
            uploads_.enqueue_buffer(staged.owner, out.morph_delta_buffer, model.morph_deltas.data(), mdb.size);
        } else {
            out.morph_weight_count = 0;  // drawn without morph targets (creation failed)
        }
        uploads_.enqueue_buffer(staged.owner, out.vertex_buffer, model.vertices.data(), vb.size);
        uploads_.enqueue_buffer(staged.owner, out.index_buffer, model.indices.data(), ib.size);
        uploads_.enqueue_buffer(staged.owner, out.material_buffer, staged.material_data.data(), mb.size);
        // Virtual geometry (README "Virtual geometry"): the clusters' triangles, read by the cluster
        // vertex functions (with the vertex buffer as a storage buffer).
        if (out.virtual_geometry && !out.virtual_geometry->indices.empty()) {
            rhi::BufferDesc cb;
            cb.size = out.virtual_geometry->indices.size() * sizeof(std::uint32_t);
            cb.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::CopyDst;
            cb.debug_name = "Model cluster indices";
            out.cluster_index_buffer = device_->create_buffer(cb);
            if (out.cluster_index_buffer.valid()) {
                uploads_.enqueue_buffer(staged.owner, out.cluster_index_buffer, out.virtual_geometry->indices.data(), cb.size);
            } else {
                ENGINE_LOG_WARN("Model {}: cluster index buffer failed; drawn from its LOD levels", out.label);
            }
        }
        if (!out.cluster_index_buffer.valid()) {
            out.virtual_geometry.reset();
            for (DrawItem& d : out.items) d.virtual_primitive = -1;
        }
        create_particle_emission_table(staged.owner, model, out);  // RendererParticles.cpp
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
    if (out.texture_model_version != 0 && !out.texture_lease) {
        // A generated model (README "Generated models"): the textures of the model it was made
        // from, active or uploaded in the same request, shared rather than uploaded again.
        const GpuModel* source = nullptr;
        for (const GpuModel& m : models_) {
            if (m.vertex_buffer.valid() && m.texture_lease && m.path == out.texture_model_path &&
                m.version == out.texture_model_version) {
                source = &m;
            }
        }
        for (const StagedModel& s : upload_.staged) {
            if (source == nullptr && s.prepared && !s.failed && s.model.texture_lease &&
                s.model.path == out.texture_model_path && s.model.version == out.texture_model_version) {
                source = &s.model;
            }
        }
        if (source != nullptr) {
            out.textures = source->textures;
            out.texture_lease = source->texture_lease;
        } else {
            ENGINE_LOG_WARN("Model {}: the model whose textures it shares ({}, version {}) is not held by the renderer; "
                            "drawn with plain material factors",
                            out.label, out.texture_model_path.string(), out.texture_model_version);
            out.texture_lease = std::make_shared<const int>(0);  // resolved: owns its (empty) texture list
        }
    }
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
    // Textures shared with generated models: only the last holder of the lease destroys them.
    if (!model.texture_lease || model.texture_lease.use_count() == 1) {
        for (rhi::TextureHandle& t : model.textures) destroy(t);
    }
    destroy(model.rt_blas);
    for (rhi::AccelerationStructureHandle& b : model.rt_mesh_blas) destroy(b);
    destroy(model.vertex_buffer);
    destroy(model.skin_buffer);
    destroy(model.morph_vertex_buffer);
    destroy(model.morph_delta_buffer);
    destroy(model.uv2_buffer);
    destroy(model.index_buffer);
    destroy(model.material_buffer);
    destroy(model.emission_buffer);
    destroy(model.cluster_index_buffer);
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
    overlay_info_.generated_models = 0;
    overlay_info_.generated_mb = 0.0;
    for (const GpuModel& m : models_) {
        if (!m.generated) continue;
        ++overlay_info_.generated_models;
        overlay_info_.generated_mb +=
            static_cast<double>(std::size_t{m.vertex_count} * sizeof(MeshVertex) + std::size_t{m.index_count} * 4) /
            (1024.0 * 1024.0);
    }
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
    // Models-only (run-time models; README "Models added while a scene runs"): only when this
    // request and the one it replaces (if any) change nothing but the model list.
    const bool models_only = assets.models_only && (!replacing || u.models_only) && models_only_request(assets);
    u.active = true;
    u.models_only = models_only;
    u.assets = assets;
    u.start_ns = replacing ? u.start_ns : Clock::now_ns();
    if (!replacing) {
        u.frames = 0;
        u.bytes = 0;
        u.worst_frame_ms = 0.0;
    }
    if (models_only) {
        u.bakes_started = false;  // the new models' materials and bottom levels
        begin_models(assets, replacing);
        return;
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

    // Baked lightmaps (Phase 10b): the pages upload with the models.
    begin_lightmap_upload(assets.lightmaps);
    // Terrain: new heights are generated (or copied) on the background queue in bands.
    terrain_.begin_upload(*device_, uploads_, assets.terrain, next_owner_++);
    for (std::size_t k = 0; k < more_terrains_.size(); ++k) {
        static const RenderTerrain kNone{};
        more_terrains_[k].begin_upload(*device_, uploads_, k < assets.more_terrains.size() ? assets.more_terrains[k] : kNone,
                                       next_owner_++);
    }
    // Vegetation (Phase 9c): the scattered instances; impostors are baked once the models exist.
    vegetation_.begin_upload(*device_, uploads_, assets.vegetation, next_owner_++);
    u.bakes_started = false;
    vegetation_.cancel_bakes(*device_);

    // Procedural sky: its first IBL is built during the upload (the commit waits for it).
    atmosphere_upload_ = env.sky == RenderSky::Atmosphere;
    if (atmosphere_upload_ && !atmosphere_.ibl_building()) {
        gpu::AtmosphereData d = atmosphere::pack(atmosphere_.parameters(), -initial_sun_direction(env),
                                                 glm::vec3(atmosphere::kSunIlluminance), view_.position, 0.001f);
        d.hdri = glm::vec4(active_env ? env.hdri_blend : 0.0f, 1.0f, settings_.ibl_intensity, 0.0f);
        atmosphere_.begin_ibl(*device_, ibl_, d, environment_.environment_cube(), frames_rendered_);
    }

    begin_models(assets, replacing);
}

bool Renderer::models_only_request(const SceneRenderAssets& assets) const {
    const RenderEnvironment& env = assets.environment;
    const bool same_env = environment_loaded_ && env.hdri == environment_path_ &&
                          env.rotation_degrees == environment_rotation_ && env.version == environment_version_ &&
                          (env.sky == RenderSky::Atmosphere) == atmosphere_mode_;
    const bool lightmaps_wanted = assets.lightmaps.enabled && assets.lightmaps.bundle != nullptr;
    const bool same_lightmaps = lightmaps_wanted ? lightmap_pages_.valid() && lightmap_pages_.version == assets.lightmaps.version
                                                 : !lightmap_pages_.valid();
    if (same_env && same_lightmaps) return true;
    ENGINE_LOG_WARN("Scene upload: a models-only request changes the {}; uploading it as a full scene request",
                    same_env ? "lightmaps" : "environment");
    return false;
}

void Renderer::begin_models(const SceneRenderAssets& assets, bool replacing) {
    SceneUpload& u = upload_;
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
    // Cull objects: room for every item of every model a few times over before any growth
    // (allocates here, at load time, not in the frame loop).
    objects_.reserve(std::max(objects_.capacity(), total_items * 4));
    // Draw arguments and the other per-batch and per-object buffers: sized now for the request
    // (and room for models added while it runs), so the commit and the frames after it do not
    // grow them.
    reserve_scene_capacity(assets, u.staged);
    if (assets.models.empty() && test_triangle_ && !create_triangle()) ENGINE_LOG_ERROR("Test triangle creation failed");

    std::size_t new_textures = 0;
    for (const StagedModel& m : u.staged) new_textures += m.model.textures.size();
    if (u.models_only) {
        ENGINE_LOG_DEBUG("Scene upload (models only) {}: {} new models ({} textures)", replacing ? "replaced" : "started",
                         u.staged.size(), new_textures);
        return;
    }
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
    if (atmosphere_upload_ && atmosphere_.ibl_building()) {
        const double headroom = smoothed_interval_ms_ - smoothed_gpu_ms_ - kIblMarginMs;
        const double gpu_ms = std::clamp(headroom, kIblMinGpuMs, kIblMaxGpuMs);
        atmosphere_.record_ibl(uploads_, ibl_, blocking ? 1e15 : gpu_ms / kIblMsPerSample);
    }
    if (terrain_.upload_pending()) {
        const double headroom = smoothed_interval_ms_ - smoothed_gpu_ms_ - kIblMarginMs;
        terrain_.record_upload(uploads_, blocking ? -1.0 : std::clamp(headroom, kIblMinGpuMs, kIblMaxGpuMs));
    } else {
        for (TerrainRenderer& t : more_terrains_) {  // one terrain at a time
            if (!t.upload_pending()) continue;
            const double headroom = smoothed_interval_ms_ - smoothed_gpu_ms_ - kIblMarginMs;
            t.record_upload(uploads_, blocking ? -1.0 : std::clamp(headroom, kIblMinGpuMs, kIblMaxGpuMs));
            break;
        }
    }
    const bool models_ready = std::all_of(u.staged.begin(), u.staged.end(),
                                          [](const StagedModel& m) { return m.prepared || m.failed; });
    if (!u.bakes_started && models_ready && !uploads_.has_tasks()) {
        // Vegetation impostors (Phase 9c): baked on the background queue once every model's
        // buffers and textures were copied (same queue: the bake runs after the copies).
        for (StagedModel& m : u.staged) {
            if (m.prepared && !m.failed) resolve_materials(m.model);
        }
        // Ray tracing (Phase 10a; README "Ray tracing scene"): each new model's bottom-level
        // structure, built on the same queue after its copies.
        // Not for a models-only request: its models stay out of the traced scene until the next
        // full commit (fracture pieces never enter it), and the build would delay residency.
        if (device_->supports_ray_tracing() && !u.models_only) {
            for (StagedModel& m : u.staged) {
                if (!m.prepared || m.failed || m.model.rt_geometries.empty() || m.model.rt_blas.valid()) continue;
                m.model.rt_blas = RayTracedScene::create_model_blas(*device_, m.model.vertex_buffer, m.model.vertex_count,
                                                                    m.model.index_buffer, m.model.rt_geometries,
                                                                    m.model.label);
                if (m.model.rt_blas.valid()) uploads_.commands().build_bottom_level(m.model.rt_blas);
                // Meshes drawn on their own (mesh_renderer.mesh) that are only part of the model:
                // a structure of their geometries (a model with a single mesh needs none).
                GpuModel& g = m.model;
                g.rt_mesh_blas.assign(g.rt_mesh_geometries.size(), {});
                if (!g.rt_blas.valid()) continue;
                for (std::size_t k = 0; k < g.rt_mesh_geometries.size(); ++k) {
                    const std::vector<std::uint32_t>& list = g.rt_mesh_geometries[k];
                    if (list.empty() || list.size() == g.rt_geometries.size() || k >= g.meshes.size() ||
                        !g.meshes[k].valid) {
                        continue;
                    }
                    std::vector<RayTracedScene::Geometry> subset;
                    subset.reserve(list.size());
                    for (const std::uint32_t gi : list) subset.push_back(g.rt_geometries[gi]);
                    g.rt_mesh_blas[k] = RayTracedScene::create_model_blas(
                        *device_, g.vertex_buffer, g.vertex_count, g.index_buffer, subset,
                        std::format("{} mesh {}", g.label, k));
                    if (g.rt_mesh_blas[k].valid()) uploads_.commands().build_bottom_level(g.rt_mesh_blas[k]);
                }
            }
        }
    }
    if (!u.bakes_started && !u.models_only && models_ready && !uploads_.has_tasks()) {
        // (A models-only request changes no vegetation: no impostor to bake.)
        std::vector<VegetationRenderer::ModelView> views;
        std::vector<RenderModelId> ids;
        views.reserve(u.assets.models.size());
        for (const RenderModelAsset& a : u.assets.models) {
            const GpuModel* g = nullptr;
            for (const StagedModel& m : u.staged) {
                if (m.prepared && !m.failed && m.model.path == a.path && m.model.version == a.version) g = &m.model;
            }
            for (const GpuModel& m : models_) {
                if (g == nullptr && m.vertex_buffer.valid() && m.path == a.path && m.version == a.version) g = &m;
            }
            if (g == nullptr) continue;
            views.push_back(vegetation_view(*g));
            ids.push_back(a.id);
        }
        vegetation_.begin_bakes(*device_, u.assets.vegetation, [&](RenderModelId id) -> const VegetationRenderer::ModelView* {
            for (std::size_t i = 0; i < ids.size(); ++i) {
                if (ids[i] == id) return &views[i];
            }
            return nullptr;
        });
    }
    if (models_ready && !uploads_.has_tasks()) u.bakes_started = true;
    if (vegetation_.bakes_pending()) {
        const double headroom = smoothed_interval_ms_ - smoothed_gpu_ms_ - kIblMarginMs;
        vegetation_.record_bakes(*device_, uploads_, blocking ? -1.0 : std::clamp(headroom, kIblMinGpuMs, kIblMaxGpuMs));
    }
    uploads_.submit();
    if (blocking && atmosphere_.ibl_building()) uploads_.wait();
    atmosphere_.finish_ibl(*device_, uploads_.idle(), frames_rendered_);
    ++u.frames;
    u.worst_frame_ms = std::max(u.worst_frame_ms, ns_to_ms(Clock::now_ns() - start));

    // Done when every resource exists, every copy and dispatch is recorded and the GPU
    // has finished them.
    for (const StagedModel& m : u.staged) {
        if (!m.prepared && !m.failed) return false;
    }
    if (u.has_env && !u.env.recorded()) return false;
    // A models-only request does not wait for a sky IBL rebuild of the running scene.
    if (!u.models_only && atmosphere_upload_ && (atmosphere_.ibl_building() || atmosphere_.active_ibl() == nullptr)) {
        return false;
    }
    if (terrain_.upload_pending()) return false;
    for (const TerrainRenderer& t : more_terrains_) {
        if (t.upload_pending()) return false;
    }
    if (!u.bakes_started || vegetation_.bakes_pending()) return false;
    if (!uploads_.idle()) return false;
    if (u.has_env) u.env.finish(*device_);
    return true;
}

VegetationRenderer::ModelView Renderer::vegetation_view(const GpuModel& m) const {
    VegetationRenderer::ModelView v;
    v.path = m.path;
    v.version = m.version;
    v.label = m.label;
    v.vertex_buffer = m.vertex_buffer;
    v.index_buffer = m.index_buffer;
    v.material_buffer = m.material_buffer;
    v.materials.reserve(m.materials.size());
    for (const GpuMaterial& g : m.materials) {
        v.materials.push_back({g.base_color, g.metallic_roughness, g.normal, g.occlusion, g.emissive, g.uniform_offset,
                               g.masked});
    }
    v.lod_errors = {};
    v.lod_count = 1;
    for (const DrawItem& it : m.items) {
        if (it.skinned) continue;  // vegetation draws static meshes (bind pose would be wrong)
        VegetationRenderer::ModelView::Item item;
        item.lod_count = std::clamp<std::uint32_t>(it.lod_count, 1u, 4u);
        for (std::uint32_t l = 0; l < 4; ++l) {
            const LodRange& r = it.lods[std::min(l, item.lod_count - 1)];
            item.first_index[l] = r.first_index;
            item.index_count[l] = r.index_count;
            v.lod_errors[l] = std::max(v.lod_errors[l], it.lod_errors[std::min(l, item.lod_count - 1)]);
        }
        item.material = it.material;
        item.double_sided = it.kind == PassKind::OpaqueDoubleSided || it.kind == PassKind::MaskedDoubleSided;
        item.masked = it.kind == PassKind::Masked || it.kind == PassKind::MaskedDoubleSided;
        v.lod_count = std::max(v.lod_count, item.lod_count);
        v.items.push_back(item);
    }
    // Errors must not decrease with the level.
    for (std::uint32_t l = 1; l < 4; ++l) v.lod_errors[l] = std::max(v.lod_errors[l], v.lod_errors[l - 1]);
    v.bounds_min = m.bounds_min;
    v.bounds_max = m.bounds_max;
    return v;
}

bool Renderer::update_scene_upload() {
    ENGINE_PROFILE_SCOPE("Scene upload");
    return advance_scene_upload(false);
}

bool Renderer::has_model(RenderModelId id, std::uint64_t version) const {
    if (id >= model_slot_.size() || model_slot_[id] == ~0u) return false;
    const GpuModel& m = models_[model_slot_[id]];
    return m.vertex_buffer.valid() && m.version == version;
}

void Renderer::commit_models_only() {
    ENGINE_PROFILE_FUNCTION();
    SceneUpload& u = upload_;
    const SceneRenderAssets& assets = u.assets;
    for (StagedModel& m : u.staged) {
        if (!m.failed && m.prepared) resolve_materials(m.model);
    }
    auto requested = [&](const GpuModel& m) -> const RenderModelAsset* {
        for (const RenderModelAsset& a : assets.models) {
            if (m.path == a.path && m.version == a.version) return &a;
        }
        return nullptr;
    };
    // Held models keep their index (the ray tracing scene and the level-of-detail state refer to
    // it); ones the request no longer lists are released and leave an empty slot. The RHI keeps
    // released resources alive for the frames in flight that still read them.
    std::size_t released = 0, added = 0;
    for (GpuModel& m : models_) {
        if (!m.vertex_buffer.valid()) continue;
        if (const RenderModelAsset* a = requested(m)) {
            m.id = a->id;
            continue;
        }
        if (m.rt_committed && m.rt_blas.valid()) {
            rt_retired_blas_.push_back(m.rt_blas);  // still listed by the top level until the next commit_probes
            m.rt_blas = {};
            for (rhi::AccelerationStructureHandle& b : m.rt_mesh_blas) {
                if (b.valid()) rt_retired_blas_.push_back(b);
                b = {};
            }
        }
        unload_model(m);
        ++released;
    }
    // New models: into the first empty slot, else appended (capacity reserved at the upload).
    for (const RenderModelAsset& a : assets.models) {
        auto staged = std::find_if(u.staged.begin(), u.staged.end(), [&](const StagedModel& m) {
            return m.model.path == a.path && m.model.version == a.version && m.model.vertex_buffer.valid();
        });
        if (staged == u.staged.end()) continue;  // held already, or failed to load
        if (staged->failed) {
            ENGINE_LOG_ERROR("Model {}: GPU resource creation failed; its instances are not drawn", staged->model.label);
            drop_staged(*staged);
            continue;
        }
        staged->model.id = a.id;
        auto hole = std::find_if(models_.begin(), models_.end(), [](const GpuModel& m) { return !m.vertex_buffer.valid(); });
        if (hole != models_.end()) {
            *hole = std::move(staged->model);
        } else {
            models_.push_back(std::move(staged->model));
        }
        staged->model = GpuModel{};
        ++added;
    }
    for (StagedModel& m : u.staged) {
        if (m.model.vertex_buffer.valid()) drop_staged(m);
    }
    u.staged.clear();
    // Trailing empty slots go (indices of the others do not change).
    while (!models_.empty() && !models_.back().vertex_buffer.valid() && !models_.back().rt_committed) models_.pop_back();

    std::fill(model_slot_.begin(), model_slot_.end(), ~0u);
    for (std::uint32_t i = 0; i < models_.size(); ++i) {
        if (!models_[i].vertex_buffer.valid()) continue;
        const RenderModelId id = models_[i].id;
        if (id >= model_slot_.size()) model_slot_.resize(std::size_t{id} + 1, ~0u);
        model_slot_[id] = i;
    }
    update_model_labels();
    rebuild_batches(true);  // the shadow cascades' content did not change
    {
        constexpr std::size_t kInitialSkinnedInstances = 16;
        std::size_t vertices = 0, matrices = 0;
        for (const GpuModel& m : models_) {
            if (!m.skin_range.valid()) continue;
            vertices += std::size_t{m.skin_range.count()} * kInitialSkinnedInstances;
            matrices += std::size_t{m.skin_range.palette_size} * kInitialSkinnedInstances;
        }
        if (vertices > 0) reserve_skinning(vertices, matrices);
    }
    occlusion_counts_.assign(batch_info_.size(), 0u);
    occlusion_first_.assign(batch_info_.size(), 0u);
    committed_this_frame_ = true;
    ENGINE_LOG_DEBUG("Scene upload (models only) committed {:.1f} ms after it started: {} frames, {:.2f} MB staged; "
                     "{} added, {} released, {} models",
                     ns_to_ms(Clock::now_ns() - u.start_ns), u.frames, static_cast<double>(u.bytes) / (1024.0 * 1024.0),
                     added, released, models_.size());
    u.assets = {};
    u.active = false;
    u.models_only = false;
}

void Renderer::commit_scene_upload() {
    ENGINE_PROFILE_FUNCTION();
    SceneUpload& u = upload_;
    if (!u.active) return;
    if (u.models_only) {
        commit_models_only();
        return;
    }
    // The swap and the frames after it are not steady state: no present-rate decisions.
    present_pacer_.hold(std::chrono::duration<double>(std::chrono::steady_clock::now() - present_clock_start_).count());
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
    // Sky mode: the image's sun and sky, or the atmosphere's for the scene's starting sun.
    atmosphere_mode_ = assets.environment.sky == RenderSky::Atmosphere;
    hdri_blend_ = assets.environment.hdri_blend;
    fog_ = assets.environment.fog;
    // Clouds and weather (README "Volumetric clouds", "Weather"): part of the graph from now on.
    clouds_scene_ = assets.clouds;
    weather_scene_ = assets.weather;
    cloud_quality_ = assets.cloud_quality;
    if (clouds_scene_ || force_clouds_) {
        if (!clouds_.configure(*device_, render_width_, render_height_, cloud_quality_)) {
            ENGINE_LOG_ERROR("Clouds: history targets could not be created; no clouds");
            clouds_scene_ = false;
        }
    }
    // The particle fluid (README "Fluid"): its pool for this scene (part of the graph from now on).
    fluid_.commit(assets.fluid);
    hdri_sky_luminance_ = image_sky_luminance_;
    if (atmosphere_mode_) {
        apply_atmosphere_lighting(initial_sun_direction(assets.environment));
    } else {
        env_sun_direction_ = image_sun_found_ ? image_sun_direction_ : env_sun_direction_;
        env_sun_illuminance_ = image_sun_illuminance_;
        env_sky_luminance_ = image_sky_luminance_;
    }

    // Materials of the new models first, while every model whose textures a generated model
    // shares is still where resolve_materials() looks for it.
    for (StagedModel& m : u.staged) {
        if (!m.failed && m.prepared) resolve_materials(m.model);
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
    rebuild_batches();
    {
        // GPU skinning: room for kInitialSkinnedInstances instances of every skinned model
        // (more grow the buffers once, logged).
        constexpr std::size_t kInitialSkinnedInstances = 16;
        std::size_t vertices = 0, matrices = 0;
        for (const GpuModel& m : models_) {
            if (!m.skin_range.valid()) continue;
            vertices += std::size_t{m.skin_range.count()} * kInitialSkinnedInstances;
            matrices += std::size_t{m.skin_range.palette_size} * kInitialSkinnedInstances;
        }
        if (vertices > 0) reserve_skinning(vertices, matrices);
        warned_stale_skin_ = false;
    }
    terrain_.commit(*device_, assets.terrain);
    for (std::size_t k = 0; k < more_terrains_.size(); ++k) {
        static const RenderTerrain kNone{};
        more_terrains_[k].commit(*device_, k < assets.more_terrains.size() ? assets.more_terrains[k] : kNone);
    }
    commit_lightmaps(assets.lightmaps);
    commit_probes(assets.probes, lightmap_pages_.bundle && lightmap_settings_.bake_probes && lightmap_pages_.bundle->probes.valid
                                     ? &lightmap_pages_.bundle->probes
                                     : nullptr,
                  &assets.vegetation);
    {
        // Vegetation (Phase 9c): the layers' models are the committed models.
        std::vector<VegetationRenderer::ModelView> views(models_.size());
        for (std::size_t i = 0; i < models_.size(); ++i) views[i] = vegetation_view(models_[i]);
        const auto lookup = [&](RenderModelId id) -> const VegetationRenderer::ModelView* {
            if (id >= model_slot_.size() || model_slot_[id] == ~0u) return nullptr;
            return &views[model_slot_[id]];
        };
        vegetation_.commit(*device_, assets.vegetation, lookup, terrain_.active());
    }
    // Particle effects: descriptions into the effect table (the built-in test effects too).
    particles_.set_effects(assets.effects);
    particles_.invalidate_occlusion();
    occlusion_counts_.assign(batch_info_.size(), 0u);
    occlusion_first_.assign(batch_info_.size(), 0u);

    settings_.exposure_ev = assets.environment.exposure_ev;
    {
        const exposure::AutoExposureDesc& ae = assets.environment.auto_exposure;
        settings_.auto_exposure = ae.enabled;
        settings_.auto_exposure_min_ev = ae.min_ev;
        settings_.auto_exposure_max_ev = ae.max_ev;
        settings_.auto_exposure_speed_up = ae.speed_up;
        settings_.auto_exposure_speed_down = ae.speed_down;
        settings_.auto_exposure_target = ae.target;
        if (const char* e = std::getenv("ENGINE_AUTO_EXPOSURE"); e != nullptr) {
            settings_.auto_exposure = e[0] == '1';  // development override (README "Development overrides")
        }
        exposure_reset_ = true;
    }
    history_valid_ = false;
    fog_history_valid_ = false;
    have_prev_view_proj_ = false;
    scene_calibrated_ = false;
    orbit_framed_ = false;
    debug_camera_ = false;
    warned_missing_model_ = 0;
    warned_bad_mesh_ = false;
    warned_lights_ = false;

    committed_this_frame_ = true;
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
        ++frame_loop_growths_;
        ENGINE_LOG_WARN("Renderer: more than {} {} this frame; the list grows to {} (allocates in the frame loop)",
                        list.capacity(), what, list.capacity() * 2);
        list.reserve(list.capacity() * 2);
    }
    list.push_back(value);
}

template void Renderer::push_logged<Renderer::CpuObject>(std::vector<Renderer::CpuObject>&, const Renderer::CpuObject&,
                                                        const char*);
template void Renderer::push_logged<Renderer::SkinWork>(std::vector<Renderer::SkinWork>&, const Renderer::SkinWork&,
                                                       const char*);
template void Renderer::push_logged<gpu::VgObject>(std::vector<gpu::VgObject>&, const gpu::VgObject&, const char*);

void Renderer::resolve_instances(const RenderWorld& world) {
    instances_.clear();
    overlay_info_.chunk_instances = 0;
    skin_jobs_.clear();
    skinned_vertices_used_ = 0;
    // Skinning palettes, parallel to world.meshes (README "Skinning"); ignored if malformed.
    skin_frame_ = world.skinning != nullptr && world.skinning->meshes.size() == world.meshes.size() ? world.skinning
                                                                                                     : nullptr;
    bool have_bounds = false, have_casters = false;
    glm::vec3 cmin(0.0f), cmax(0.0f);  // bounds of the shadow casters
    glm::vec3 bmin(0.0f), bmax(0.0f);
    for (std::size_t wi = 0; wi < world.meshes.size(); ++wi) {
        const RenderMeshInstance& m = world.meshes[wi];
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
        fi.virtual_geometry = m.virtual_geometry;
        fi.entity = m.entity;
        fi.lightmap = m.lightmap;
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
        bool selection_skinned = model.skin_range.valid();
        const StaticBounds* static_bounds = &model.static_bounds;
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
            selection_skinned = selection_skinned && mi.skinned;
            static_bounds = &mi.static_bounds;
        }
        fi.mesh = mesh;
        if (model.generated && mesh >= 0) ++overlay_info_.chunk_instances;
        fi.static_geometry = m.static_geometry;
        fi.world = m.world * unbake;
        fi.previous_world = m.previous_world * unbake;
        fi.scale = max_axis_scale(fi.world);
        if (skin_frame_ != nullptr && selection_skinned) {
            const anim::SkinRange& range = skin_frame_->meshes[wi];
            if (range.count > 0 && skin_range_usable(range, *skin_frame_, model.skin_range.palette_size)) {
                add_skin_job(slot, range);
                fi.skinned = true;
                fi.skin = glm::uvec4(skin_jobs_.back().job.output_first - model.skin_range.first,
                                     model.skin_range.first, model.skin_range.end, 1u);
                if (range.has_bounds) {
                    // The posed box replaces the bind-pose bounds of the skinned items.
                    fi.skin_min = range.bounds_min;
                    fi.skin_max = range.bounds_max;
                    lmin = static_bounds->any ? glm::min(range.bounds_min, static_bounds->min) : range.bounds_min;
                    lmax = static_bounds->any ? glm::max(range.bounds_max, static_bounds->max) : range.bounds_max;
                } else {
                    fi.skin_min = lmin;
                    fi.skin_max = lmax;
                }
            } else if (range.count > 0 && !warned_stale_skin_) {
                warned_stale_skin_ = true;
                ENGINE_LOG_WARN("Renderer: entity {}: model {} on the GPU references {} skinning matrices but the "
                                "animation has {} (hot reload in progress?); drawn unskinned until they agree",
                                m.entity, model.label, model.skin_range.palette_size, range.count);
            }
        }
        const Aabb box = transform_aabb(fi.world, lmin, lmax);
        fi.bounds_min = box.min;
        fi.bounds_max = box.max;
        bmin = have_bounds ? glm::min(bmin, box.min) : box.min;
        bmax = have_bounds ? glm::max(bmax, box.max) : box.max;
        have_bounds = true;
        if (fi.casts_shadows) {
            cmin = have_casters ? glm::min(cmin, box.min) : box.min;
            cmax = have_casters ? glm::max(cmax, box.max) : box.max;
            have_casters = true;
        }
        push_logged(instances_, fi, "instances");
    }
    // Terrain and vegetation cast shadows: their bounds join both unions.
    auto add_caster_bounds = [&](const glm::vec3& lo, const glm::vec3& hi) {
        cmin = have_casters ? glm::min(cmin, lo) : lo;
        cmax = have_casters ? glm::max(cmax, hi) : hi;
        have_casters = true;
    };
    if (glm::vec3 tmin, tmax; terrain_.world_bounds(tmin, tmax)) {
        bmin = have_bounds ? glm::min(bmin, tmin) : tmin;
        bmax = have_bounds ? glm::max(bmax, tmax) : tmax;
        have_bounds = true;
        add_caster_bounds(tmin, tmax);
    }
    for (const TerrainRenderer& t : more_terrains_) {
        if (glm::vec3 tmin, tmax; t.world_bounds(tmin, tmax)) {
            bmin = have_bounds ? glm::min(bmin, tmin) : tmin;
            bmax = have_bounds ? glm::max(bmax, tmax) : tmax;
            have_bounds = true;
            add_caster_bounds(tmin, tmax);
        }
    }
    if (glm::vec3 vmin, vmax; vegetation_.world_bounds(vmin, vmax)) {
        bmin = have_bounds ? glm::min(bmin, vmin) : vmin;
        bmax = have_bounds ? glm::max(bmax, vmax) : vmax;
        have_bounds = true;
        add_caster_bounds(vmin, vmax);
    }
    if (have_bounds) {
        scene_min_ = bmin;
        scene_max_ = bmax;
    } else {
        scene_min_ = glm::vec3(-1.0f);
        scene_max_ = glm::vec3(1.0f);
    }
    caster_min_ = have_casters ? cmin : scene_min_;
    caster_max_ = have_casters ? cmax : scene_max_;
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
        local_light_info_[light_count_] = {l.id, l.casts_shadows, l.intensity * luminance(l.color),
                                           l.outer_cone_radians};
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
            local_light_info_[light_count_] = {};  // models' glTF lights cast no shadow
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
    // Volumetric fog: the scene's medium; the volume covers the scene (or the given range).
    settings_.fog_density = fog_.density;
    if (const char* d = std::getenv("ENGINE_FOG_DENSITY"); d != nullptr) {
        settings_.fog_density = std::strtof(d, nullptr);  // development override (any scene)
    }
    settings_.fog_anisotropy = fog_.anisotropy;
    settings_.fog_range = fog_.range > 0.0f ? fog_.range : std::clamp(scene_size, 16.0f, 150.0f);
    // Weather fog reaches into the distance even when the scene's own fog is off.
    if (weather_scene_ && fog_.range <= 0.0f) settings_.fog_range = std::max(settings_.fog_range, 1500.0f);
    fog_history_valid_ = false;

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

    if (!world.has_camera && !orbit_framed_ && !editor_camera_) {
        camera_.frame_bounds(scene_min_, scene_max_);
        orbit_framed_ = true;
    }
    scene_calibrated_ = true;
}

void Renderer::orbit_from_scene_camera(const RenderCamera& c) {
    const glm::vec3 eye = glm::vec3(c.world[3]);
    const glm::vec3 forward = glm::normalize(-glm::vec3(c.world[2]));
    float distance = glm::dot((scene_min_ + scene_max_) * 0.5f - eye, forward);
    if (!(distance > 0.05f)) distance = std::max(1.0f, glm::length(scene_max_ - scene_min_) * 0.25f);
    camera_.look_at(eye, eye + forward * distance);
    camera_.set_projection(c.fov_y_radians, c.near_plane);
}

void Renderer::set_editor_camera(bool on) {
    if (on == editor_camera_) return;
    editor_camera_ = on;
    if (on) {
        if (debug_camera_) return;  // already orbiting: keep that view
        if (scene_has_camera_) {
            orbit_from_scene_camera(last_scene_camera_);
        } else if (!orbit_framed_) {
            camera_.frame_bounds(scene_min_, scene_max_);
            orbit_framed_ = true;
        }
    }
}

void Renderer::instance_boxes(std::vector<InstanceBox>& out) const {
    out.clear();
    out.reserve(instances_.size());
    for (const FrameInstance& i : instances_) out.push_back({i.entity, i.bounds_min, i.bounds_max});
}

void Renderer::apply_world(const RenderWorld& world, const Input& input, float dt) {
    probe_control_ = world.probe_control;
    exposure_control_ = world.exposure;
    lightmap_control_ = world.lightmaps;
    settings_.lightmap_instances = lightmapped_instances_;  // last frame's (overlay)
    ocean_.set(world.ocean);
    water_.set(world.water);
    fluid_.set(world.fluid);
    frame_dt_ = std::max(dt, 0.0f);
    world_clouds_ = world.clouds;
    weather_ = world.weather;
    grass_benders_.assign(world.grass_benders.begin(), world.grass_benders.end());
    // Run-time terrain edits (README "Run-time erosion").
    terrain_.apply_live(world.terrain_live[0]);
    for (std::size_t k = 0; k < more_terrains_.size() && k + 1 < world.terrain_live.size(); ++k) {
        more_terrains_[k].apply_live(world.terrain_live[k + 1]);
    }
    if (force_clouds_ && !world.clouds.enabled) {
        // ENGINE_CLOUDS=1: the default layer, drifting with the wind at the camera.
        world_clouds_ = {};
        world_clouds_.enabled = true;
        if (const char* c = std::getenv("ENGINE_CLOUDS_COVERAGE"); c != nullptr) {
            world_clouds_.desc.coverage = std::clamp(std::strtof(c, nullptr), 0.0f, 1.0f);  // development override
        }
        forced_cloud_drift_ += glm::dvec2(world.wind.x, world.wind.z) * (1.5 * static_cast<double>(frame_dt_));
        forced_cloud_drift_ = glm::mod(forced_cloud_drift_, glm::dvec2(clouds::kTilePeriod));
        world_clouds_.offset = glm::vec2(forced_cloud_drift_);
    }
    wind_field_ = world.wind_field;
    vegetation_time_ = std::fmod(vegetation_time_ + std::max(dt, 0.0f), 3600.0f);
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
        if (debug_camera_) orbit_from_scene_camera(world.camera);
        ENGINE_LOG_INFO("Debug orbit camera {}", debug_camera_ ? "on (F2 returns to the scene camera)" : "off");
    }
#endif
    const bool use_scene_camera = world.has_camera && !debug_camera_ && !editor_camera_;
    if (use_scene_camera) {
        const RenderCamera& c = world.camera;
        view_.position = glm::vec3(c.world[3]);
        view_.forward = glm::normalize(-glm::vec3(c.world[2]));
        view_.view = glm::inverse(c.world);
        view_.fov_y = c.fov_y_radians;
        view_.near_plane = c.near_plane;
        view_.far_plane = c.far_plane > c.near_plane ? c.far_plane : 0.0f;
    } else {
        if (!editor_camera_) camera_.update(input, dt, overlay_.wants_mouse());
        if (settings_.camera_motion_test) camera_.yaw += 0.3f * dt;  // ~17 degrees per second
        view_.position = camera_.position();
        view_.forward = camera_.forward();
        view_.view = camera_.view();
        view_.fov_y = camera_.fov_y();
        view_.near_plane = camera_.near_plane();
        view_.far_plane = 0.0f;
    }
    // Particles: instances, spawn clocks and the effects' lights (into the free light slots).
    update_particles(world, dt);
    for (const ParticleSystem::EffectLight& l : particles_.lights()) {
        if (light_count_ >= gpu::kMaxLights) break;
        local_light_info_[light_count_] = {};  // effects' lights cast no shadow
        lights_[light_count_++] = make_gpu_light(l.position, glm::vec3(0.0f, -1.0f, 0.0f), l.color, l.range, false,
                                                 0.0f, 0.785398f);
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
    auto sum = [](double a, double b) { return a < 0.0 ? b : b < 0.0 ? a : a + b; };
    const std::array<double, kPassGroups> groups = {
        shadows_valid ? shadows : -1.0, sum(ms[kTimingDepth], ms[kTimingDepth2]), ms[kTimingSsao], ms[kTimingForward],
        ms[kTimingResolve],             ms[kTimingBloom], ms[kTimingOutput], ms[kTimingVolumetrics],
        ms[kTimingSsr],                 sum(ms[kTimingCull1], ms[kTimingCull2]), ms[kTimingContact],
        ms[kTimingParticleSim],         sum(sum(ms[kTimingParticleDraw], ms[kTimingParticleProbe]), ms[kTimingParticleRest]),
        ms[kTimingSkinning], ms[kTimingTerrainCull],
        sum(ms[kTimingOceanSim], ms[kTimingOceanLocal]), ms[kTimingOcean], ms[kTimingVegetationCull],
        sum(sum(ms[kTimingClouds], ms[kTimingCloudShadow]), ms[kTimingCloudTemporal]), ms[kTimingFluidSim],
        ms[kTimingFluid],               ms[kTimingProbeTrace], ms[kTimingProbes], ms[kTimingProbeCapture],
        ms[kTimingProbeGather],         ms[kTimingExposure], ms[kTimingLocalShadows],
        sum(ms[kTimingVgeoCull1], ms[kTimingVgeoCull2]), sum(ms[kTimingVgeoRaster1], ms[kTimingVgeoRaster2]),
        ms[kTimingVgeoSoftware], ms[kTimingVgeoTiles], ms[kTimingWaterSim], ms[kTimingWater]};
    for (std::size_t i = 0; i < kPassGroups; ++i) pass_last_ms_[i] = static_cast<float>(groups[i]);
    particles_.add_profile_sample(ms[kTimingParticleProbe], ms[kTimingParticleSim]);  // per-effect GPU time
    const char* resolve = aa_mode_ == AaMode::Taa ? "TAA" : aa_mode_ == AaMode::Upscaler ? "upscale" : "resolve";
    const std::array<const char*, kPassGroups> names = {"shadows", "depth",       "SSAO", "forward",
                                                        resolve,   "bloom",       "output", "volumetrics",
                                                        "SSR",     "culling",     "contact",
                                                        "particle sim", "particles", "skinning", "terrain cull",
                                                        "ocean sim", "ocean", "vegetation cull", "clouds",
                                                        "fluid sim", "fluid", "probe rays", "probe blend",
                                                        "probe capture", "probe gather", "exposure",
                                                        "local shadows", "vgeo cull", "vgeo raster",
                                                        "vgeo software", "vgeo tiles", "water sim", "water"};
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
    if (gpu_busy_frames_ > 0) {
        ENGINE_LOG_DEBUG("GPU busy (cost per frame without overlap): avg {:.2f} ms ({} frames)",
                         gpu_busy_sum_ms_ / gpu_busy_frames_, gpu_busy_frames_);
    }
    gpu_busy_sum_ms_ = 0.0;
    gpu_busy_frames_ = 0;
    if (pass_frames_ > 0) {
        const double n = pass_frames_;
        ENGINE_LOG_DEBUG("GPU passes (avg of {} frames): shadows {:.2f}, depth {:.2f}, SSAO {:.2f}, forward {:.2f}, "
                         "{} {:.2f}, bloom {:.2f}, output {:.2f}, volumetrics {:.2f}, SSR {:.2f}, culling {:.2f}, "
                         "contact {:.2f}, particle sim {:.2f}, particles {:.2f}, skinning {:.3f}, terrain cull {:.3f}, "
                         "ocean sim {:.3f}, ocean {:.2f}, vegetation cull {:.3f}, clouds {:.3f}, fluid sim {:.3f}, "
                         "fluid {:.3f}, probe rays {:.3f}, probe blend {:.3f}, probe capture {:.3f}, probe gather "
                         "{:.3f}, exposure {:.3f}, local shadows {:.3f} ms",
                         pass_frames_, pass_sum_ms_[0] / n, pass_sum_ms_[1] / n, pass_sum_ms_[2] / n,
                         pass_sum_ms_[3] / n, overlay_info_.pass_names[4], pass_sum_ms_[4] / n, pass_sum_ms_[5] / n,
                         pass_sum_ms_[6] / n, pass_sum_ms_[7] / n, pass_sum_ms_[8] / n, pass_sum_ms_[9] / n,
                         pass_sum_ms_[10] / n, pass_sum_ms_[11] / n, pass_sum_ms_[12] / n, pass_sum_ms_[13] / n,
                         pass_sum_ms_[14] / n, pass_sum_ms_[15] / n, pass_sum_ms_[16] / n, pass_sum_ms_[17] / n,
                         pass_sum_ms_[18] / n, pass_sum_ms_[19] / n, pass_sum_ms_[20] / n, pass_sum_ms_[21] / n,
                         pass_sum_ms_[22] / n, pass_sum_ms_[23] / n, pass_sum_ms_[24] / n, pass_sum_ms_[25] / n,
                         pass_sum_ms_[26] / n);
        ENGINE_LOG_DEBUG("Draws (last frame, culling {}): main {} draws / {} instances / {} triangles, shadows {} draws "
                         "/ {} instances, {} cull objects; light shadows {} lights / {} layers / {} views rendered",
                         overlay_info_.culling, overlay_info_.draws, overlay_info_.instances, overlay_info_.triangles,
                         overlay_info_.shadow_draws, overlay_info_.shadow_instances, overlay_info_.cull_objects,
                         settings_.local_shadow_lights_shown, settings_.local_shadow_layers_shown,
                         settings_.local_shadow_views_shown);
    }
    if (graph_built_.auto_exposure && auto_exposure_.feedback().valid) {
        const exposure::ExposureFeedback& fb = auto_exposure_.feedback();
        ENGINE_LOG_DEBUG("Exposure: {:.2f} EV total ({:.2f} calibration, {:+.2f} scene, {:+.2f} automatic), metered "
                         "{:.3f} (target {:.3f})",
                         exposure_ev() + fb.adaptation_ev, base_exposure_ev_, exposure_ev() - base_exposure_ev_,
                         fb.adaptation_ev, fb.metered, settings_.auto_exposure_target);
    }
    if (terrain_.active()) {
        ENGINE_LOG_DEBUG("Terrain: {} LOD nodes selected, {} in the view ({} triangles before culling); {:.1f} MB of "
                         "terrain textures, GPU memory {:.1f} MB",
                         terrain_.selected_nodes(), terrain_.visible_nodes(),
                         static_cast<std::uint64_t>(terrain_.selected_nodes()) * terrain::kNodeCells *
                             terrain::kNodeCells * 2,
                         static_cast<double>(terrain_.gpu_bytes()) / (1024.0 * 1024.0),
                         static_cast<double>(device_->allocated_memory_bytes()) / (1024.0 * 1024.0));
    }
    if (vegetation_.active()) {
        const VegetationRenderer::Stats& vs = vegetation_.stats();
        ENGINE_LOG_DEBUG("Vegetation: {} instances; drawn {} meshes, {} impostors, {} shadow casters; grass {} tiles, "
                         "{} blades drawn (before thinning); {:.1f} MB",
                         vegetation_.instance_count(), vs.meshes, vs.impostors, vs.shadow_casters, vs.grass_tiles,
                         vs.grass_blades, static_cast<double>(vegetation_.gpu_bytes()) / (1024.0 * 1024.0));
    }
    if (fluid_.active()) {
        const FluidRenderer::Stats& st = fluid_.stats();
        ENGINE_LOG_DEBUG("Fluid: {} particles ({} spray, {} dropped) of {}; {} collision shapes; {} simulation passes; "
                         "{:.1f} MB",
                         st.count, st.spray, st.dropped, fluid_.capacity(), st.shapes, st.passes,
                         static_cast<double>(fluid_.gpu_bytes()) / (1024.0 * 1024.0));
    }
    if (water_.active()) {
        const WaterRenderer::Stats& ws = water_.stats();
        ENGINE_LOG_DEBUG("Terrain water: GPU water sim {:.3f}, water {:.3f} ms (avg); {} LOD nodes selected, {} drawn ({} "
                         "triangles); {} x {} texels (1/{}), {} uploaded last frame in {:.3f} ms; {} wake sources; {:.1f} MB",
                         pass_frames_ > 0 ? pass_sum_ms_[31] / pass_frames_ : -1.0,
                         pass_frames_ > 0 ? pass_sum_ms_[32] / pass_frames_ : -1.0, ws.selected_nodes, ws.visible_nodes,
                         static_cast<std::uint64_t>(ws.visible_nodes) * 32u * 32u * 2u, ws.texture_width, ws.texture_height,
                         ws.downsample, ws.uploaded_texels, ws.pack_ms, ws.wake_sources,
                         static_cast<double>(water_.gpu_bytes()) / (1024.0 * 1024.0));
    }
    if (ocean_.active()) {
        ENGINE_LOG_DEBUG("Ocean: {} LOD nodes selected, {} drawn ({} triangles); {:.1f} MB of ocean GPU memory",
                         ocean_.selected_nodes(), ocean_.visible_nodes(),
                         static_cast<std::uint64_t>(ocean_.visible_nodes()) * 32u * 32u * 2u,
                         static_cast<double>(ocean_.gpu_bytes()) / (1024.0 * 1024.0));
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
    const bool had_previous_view = have_prev_view_proj_;
    view_reset_ = !had_previous_view;
    f.view = view_.view;
    unjittered_proj_ = perspective_reverse_z(view_.fov_y, aspect, view_.near_plane, view_.far_plane);
    // Jitter: Halton (2, 3); longer cycles when upscaling so each output pixel sees enough
    // distinct sample positions.
    jitter_pixels_ = glm::vec2(0.0f);
    if (aa_mode_ != AaMode::Off) {
        const std::uint32_t phases =
            jitter_phase_count(1.0f / render_scale_);  // 8 at native resolution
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
    atmosphere_alloc_ = {};
    if (atmosphere_mode_) {
        update_atmosphere(sun_dir);  // sky-view data and the sun's color at the camera
        f.sun_color = glm::vec4(atmosphere_sun_color_, 0.0f);
    }
    // Clouds (README "Volumetric clouds"): lit by the sun above them, before the weather's
    // multiplier; then the sky's IBL, which captures them, is rebuilt when they changed.
    prepare_clouds(sun_dir);
    // Grass interaction: the push texture around the camera (README "Grass interaction").
    grass_trail_.prepare(uniforms_, grass_benders_, view_.position, frame_dt_,
                         graph_built_.vegetation && settings_.grass && !grass_trail_off_);
    f.grass_trail = grass_trail_.frame_params();
    vegetation_.set_grass_trail(grass_trail_.texture());
    if (atmosphere_mode_) update_atmosphere_ibl();
    f.sun_color *= weather_.sun;

    // Shadow casters' depth range: the casters' bounds since load (only grows, so the cascades'
    // depth mapping stays put while objects move inside it). Objects with casts_shadows false are
    // left out: a horizon-sized ground would spend the 16-bit depth on empty space, and
    // compute_cascades adds the receivers of each cascade itself.
    caster_bounds_min_ = glm::min(caster_bounds_min_, caster_min_);
    caster_bounds_max_ = glm::max(caster_bounds_max_, caster_max_);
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
    // Far cascades are re-rendered on alternate frames (settings_.shadow_cache): a cascade
    // that is not rendered this frame keeps the matrix its map was rendered with, and a
    // little margin keeps the moving view slice inside it.
    if (settings_.shadow_cache) cs.radius_scale = {1.0f, 1.0f, 1.06f, 1.06f};
    cascades_ = compute_cascades(cv, sun_dir, caster_bounds_min_, caster_bounds_max_, cs);
    // No shadows when the sun is below the horizon or its light has casts_shadows off.
    const bool shadows = settings_.shadows && sun_casts_shadows_ && sun_dir.y < 0.0f;
    if (!shadows) shadow_cache_valid_ = 0;
    cascade_mask_ = cascade_update_mask();
    for (std::uint32_t c = 0; c < kShadowCascades; ++c) {
        if ((cascade_mask_ >> c & 1u) != 0) {
            cached_cascade_view_proj_[c] = cascades_.view_proj[c];
            cached_cascade_texel_[c] = cascades_.texel_world[c];
        } else {
            cascades_.view_proj[c] = cached_cascade_view_proj_[c];
            cascades_.texel_world[c] = cached_cascade_texel_[c];
        }
    }
    if (shadows) shadow_cache_valid_ |= cascade_mask_;
    for (std::uint32_t c = 0; c < kShadowCascades; ++c) {
        f.cascade_view_proj[c] = cascades_.view_proj[c];
        f.cascade_splits[static_cast<int>(c)] = cascades_.split_far[c];
        f.cascade_texel_size[static_cast<int>(c)] = cascades_.texel_world[c];
    }
    f.shadow_params = glm::vec4(settings_.normal_offset, settings_.cascade_blend,
                                static_cast<float>(shadow_resolution_), shadows ? 1.0f : 0.0f);
    // The weather scales the sky's light; a lightning flash lights everything up for a moment.
    const float flash = std::max(weather_.lightning, 0.0f);
    f.ibl_params = glm::vec4(settings_.ibl_intensity * weather_.sky * (1.0f + 2.5f * flash),
                             static_cast<float>(lighting_environment().prefiltered_mip_count() - 1),
                             settings_.ibl_intensity * weather_.sky * (1.0f + 2.5f * flash), 0.0f);
    const bool clouds_drawn = graph_built_.clouds && clouds_.active();
    f.weather = glm::vec4(weather_.wetness, weather_.snow_cover, flash, clouds_drawn ? 1.0f : 0.0f);
    // Rain occlusion (README "Weather"): the shelter heights around the camera, two halves per uint.
    static_assert(kRainOcclusionCells == gpu::kRainOcclusionSize);
    const RenderRainOcclusion& ro = weather_.rain_occlusion;
    const bool rain_map = weather_.active && ro.enabled && ro.cell > 0.0f &&
                          (weather_.wetness > 0.0f || weather_.snow_cover > 0.0f);
    f.rain_occlusion = rain_map ? glm::vec4(ro.corner, 1.0f / ro.cell, ro.base) : glm::vec4(0.0f);
    if (rain_map) {
        for (std::size_t i = 0; i < std::size(f.rain_heights); ++i) {
            const std::uint16_t* h = &ro.heights[i * 8];
            f.rain_heights[i] = glm::uvec4(h[0] | (std::uint32_t{h[1]} << 16), h[2] | (std::uint32_t{h[3]} << 16),
                                           h[4] | (std::uint32_t{h[5]} << 16), h[6] | (std::uint32_t{h[7]} << 16));
        }
    }
    f.cloud_shadow = graph_built_.clouds && settings_.clouds ? clouds_.frame_shadow() : glm::vec4(0.0f);
    f.cloud_shadow2 = clouds_.frame_shadow2();
    f.debug = glm::uvec4(static_cast<std::uint32_t>(settings_.debug_view), settings_.show_cascades ? 1u : 0u,
                         light_count_, static_cast<std::uint32_t>(frame_counter_ & 15u));  // w: LOD fade phase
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
    // Material textures: a negative mip bias of log2(render scale) when rendering below the
    // output resolution, so the temporal resolve rebuilds texture detail at the output's
    // density instead of a blurrier mip (0 at native resolution).
    const float mip_bias = render_scale_ < 0.999f ? std::log2(render_scale_) : 0.0f;
    f.ssr_params = glm::vec4(graph_built_.ssr ? 1.0f : 0.0f, graph_built_.contact ? 1.0f : 0.0f, mip_bias, 0.0f);
    f.fog_params = glm::vec4(0.0f);
    if (graph_built_.fog) {
        const float near = VolumetricFog::kNear, far = std::max(settings_.fog_range, 1.0f);
        f.fog_params = glm::vec4(1.0f, near, far, 1.0f / std::log(far / near));
        const glm::uvec3 g = fog_volume_.grid();
        f.fog_grid = glm::vec4(static_cast<float>(g.x), static_cast<float>(g.y), static_cast<float>(g.z), 0.0f);
    }

    frame_alloc_ = uniforms_.push(f);
    for (std::uint32_t c = 0; c < kShadowCascades; ++c) {
        shadow_allocs_[c] = uniforms_.push(gpu::ShadowPassData{cascades_.view_proj[c]});
    }
    {
        // Terrain (README "Terrain"): LOD selection and this frame's culling data.
        TerrainRenderer::FrameInputs ti;
        ti.frame_index = warming_up_ ? 0u : device_->frame_index();
        ti.camera = view_.position;
        ti.planes = frustum_planes_;
        ti.frustum_culling = settings_.frustum_culling && !warming_up_;
        for (std::uint32_t c = 0; c < kShadowCascades; ++c) ti.cascade_view_proj[c] = cascades_.view_proj[c];
        ti.cascade_mask = cascade_mask_;
        ti.sun_direction = sun_dir;
        ti.sun_shadow_mask = settings_.terrain_far_shadows;
        ti.shadows = shadows;
        ti.time = static_cast<float>(frame_counter_ % 3600000) / 60.0f;
        ti.reset_history = !had_previous_view;
        // Baked lightmap of the main terrain (README "Baked lightmaps", terrain).
        glm::uvec4 lm_info(0u);
        if (terrain_lightmap_ >= 0 && lightmap_pages_.valid() && settings_.lightmaps && lightmap_control_.enabled &&
            !warming_up_) {
            const lightmap::TerrainRecord& r = lightmap_pages_.bundle->terrains[static_cast<std::size_t>(terrain_lightmap_)];
            const std::uint32_t flags = (lightmap_pages_.bundle->mode == lightmap::Mode::Full ? 1u : 0u) |
                                        (settings_.lightmap_directional ? 2u : 0u);
            const float intensity = settings_.lightmap_intensity * lightmap_control_.intensity;
            lm_info = glm::uvec4(r.layer + 1u, flags, std::bit_cast<std::uint32_t>(intensity), lightmap_pages_.size);
            terrain_.set_lightmap(r.scale_offset, lm_info);
        } else {
            terrain_.set_lightmap(glm::vec4(0.0f), lm_info);
        }
        // Terrain water (README "Terrain water"): the ground the water wets.
        const WaterRenderer::Wetness wet = water_.wetness();
        terrain_.set_water_wetness(wet.buffer, wet.rect, wet.size);
        for (TerrainRenderer& t : more_terrains_) t.set_water_wetness(wet.buffer, wet.rect, wet.size);
        terrain_.prepare(uniforms_, ti);
        for (TerrainRenderer& t : more_terrains_) t.prepare(uniforms_, ti);
    }
    {
        // Vegetation (README "Vegetation"): this frame's lists, wind and grass tiles.
        VegetationRenderer::FrameInputs vi;
        vi.frame_index = warming_up_ ? 0u : device_->frame_index();
        vi.camera = view_.position;
        vi.planes = frustum_planes_;
        vi.frustum_culling = settings_.frustum_culling && !warming_up_;
        for (std::uint32_t c = 0; c < kShadowCascades; ++c) {
            vi.cascade_view_proj[c] = cascades_.view_proj[c];
            vi.cascade_texel[c] = cascades_.texel_world[c];
        }
        vi.cascade_mask = cascade_mask_;
        vi.shadows = shadows;
        vi.sun_direction = sun_dir;
        vi.pixels_per_unit = lod_projection_scale(view_.fov_y, static_cast<float>(render_height_));
        vi.lod_bias = settings_.lod_bias;
        vi.time = vegetation_time_;
        vi.wind = wind_field_;
        vi.frame_counter = frame_counter_;
        vi.reset_history = !had_previous_view;
        vi.meshes = settings_.vegetation;
        vi.grass = settings_.grass;
        vi.impostors = settings_.impostors;
        vi.grass_shadow_scale = settings_.grass_shadow_scale;
        for (std::uint32_t c = 0; c < kShadowCascades && c < vi.cascade_split_far.size(); ++c) {
            vi.cascade_split_far[c] = cascades_.split_far[c];
        }
        // Hi-Z occlusion of the main view (README "Vegetation", "Hi-Z occlusion"): culled after
        // the Hi-Z of the phase-1 depth, drawn in the depth prepass phase 2.
        // Off by default: measured as a small loss in examples/vegetation (README "Vegetation",
        // "Hi-Z occlusion"). ENGINE_VEGETATION_OCCLUSION=1 (development override) turns it on.
        static const bool veg_occlusion_on = [] {
            const char* v = std::getenv("ENGINE_VEGETATION_OCCLUSION");
            const bool on = v != nullptr && v[0] == '1';
            if (on) ENGINE_LOG_INFO("ENGINE_VEGETATION_OCCLUSION=1 (development override)");
            return on;
        }();
        vi.occlusion = graph_built_.gpu_cull && graph_built_.occlusion && settings_.occlusion_culling && !warming_up_ &&
                       veg_occlusion_on;
        vi.view_proj = unjittered_view_proj;
        vi.hiz = glm::vec4(static_cast<float>(render_width_), static_cast<float>(render_height_),
                           static_cast<float>(cull_hiz_level_count_), 0.0f);
        vegetation_.prepare(uniforms_, vi, terrain_);
    }
    {
        // Ocean (README "Ocean"): LOD selection, culling, this frame's simulation parameters.
        OceanRenderer::FrameInputs oi;
        oi.frame_index = warming_up_ ? 0u : device_->frame_index();
        oi.camera = view_.position;
        oi.planes = frustum_planes_;
        oi.frustum_culling = settings_.frustum_culling && !warming_up_;
        oi.reset_history = !had_previous_view;
        oi.refraction_width = std::max(render_width_ / 2, 1u);
        oi.refraction_height = std::max(render_height_ / 2, 1u);
        if (const terrain::TerrainHeightfield* h = terrain_.heights()) {  // shore waves, shallow water
            oi.terrain_heights = terrain_.heights_texture();
            oi.terrain_origin = terrain_.origin();
            oi.terrain_spacing = h->spacing;
            oi.terrain_samples = h->samples;
        }
        ocean_.prepare(uniforms_, oi);
        // Terrain water (README "Terrain water"): upload of what the simulation changed, LOD
        // selection, this frame's waves, wakes and uniforms.
        WaterRenderer::FrameInputs wi;
        wi.frame_index = oi.frame_index;
        wi.camera = view_.position;
        wi.planes = frustum_planes_;
        wi.frustum_culling = oi.frustum_culling;
        wi.reset_history = oi.reset_history;
        wi.refraction_width = oi.refraction_width;
        wi.refraction_height = oi.refraction_height;
        wi.render_quality = settings_.quality;
        water_.prepare(uniforms_, wi);
    }
    {
        // Fluid (README "Fluid"): statistics readback, this frame's input, screen rectangle.
        FluidRenderer::FrameInputs fi;
        fi.frame_index = warming_up_ ? 0u : device_->frame_index();
        fi.view_proj = unjittered_view_proj;
        fi.camera = view_.position;
        fi.proj_y = unjittered_proj_[1][1];
        fi.render_width = render_width_;
        fi.render_height = render_height_;
        fi.frame_dt = frame_dt_ > 0.0f ? frame_dt_ : 1.0f / 60.0f;
        fi.simulate = !warming_up_;
        fi.shadows = shadows && settings_.fluid_shadows;
        fi.half_surface = graph_key().fluid_half;  // the graph recorded this frame has this key
        for (std::uint32_t c = 0; c < kShadowCascades && c < fi.cascade_view_proj.size(); ++c) {
            fi.cascade_view_proj[c] = cascades_.view_proj[c];
            fi.cascade_split_far[c] = cascades_.split_far[c];
        }
        fi.sun_direction = sun_dir;
        fluid_.prepare(uniforms_, fi);
    }
    prepare_probes(sun_dir);
    plan_local_shadows();
    build_draw_lists();
    prepare_particles();
}

void Renderer::ensure_instance_capacity(std::size_t count) {
    // Cull objects: every draw item of every instance (LOD selection does not change the count).
    std::size_t objects = 0;
    for (std::size_t i = 0; i < count && i < instances_.size(); ++i) {
        const FrameInstance& fi = instances_[i];
        const GpuModel& model = models_[fi.model];
        objects += fi.mesh < 0 ? model.items.size() : model.meshes[static_cast<std::size_t>(fi.mesh)].item_count;
    }
    // A LOD cross-fade adds a second cull object per fading item (LodCrossFade.h).
    ensure_draw_capacity(settings_.lod_crossfade ? objects * 2 : objects);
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

    // Every model once, at the origin, unculled (in bind pose: no skinning).
    instances_.clear();
    skin_jobs_.clear();
    skinned_vertices_used_ = 0;
    skin_frame_ = nullptr;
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
    scene_min_ = shadow_bounds_min_ = caster_min_ = caster_bounds_min_ = bmin;
    scene_max_ = shadow_bounds_max_ = caster_max_ = caster_bounds_max_ = bmax;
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
    // The committed scene's passes (light probes, terrain, ...): the frame graph as the first
    // real frame will have it, so the warm-up uses every pass it will run.
    if (graph_key() != graph_built_ && !build_frame_graph()) ENGINE_LOG_ERROR("Render graph: rebuild failed");
    // The first frames pay for first use of targets, textures and pipelines; see
    // g_warm_up_frames for why there are three.
    double first_ms = 0.0, gpu_ms = 0.0;
    for (std::uint32_t i = 0; i < g_warm_up_frames; ++i) {
        uniforms_.begin_frame(0);  // the GPU is idle: frame 0's region is free
        instance_ring_.begin_frame(0);
        object_ring_.begin_frame(0);
        vgeo_.begin_frame();
        entry_ring_.begin_frame(0);
        args_ring_.begin_frame(0);
        skin_palette_ring_.begin_frame(0);
        upload_skin_palettes();
        warming_up_ = true;
        rhi::CommandList& cmd = device_->begin_immediate();
        update_frame_data(static_cast<float>(render_width_) / static_cast<float>(std::max(render_height_, 1u)));
        if (frame_alloc_) {
            record_scene(cmd);
            record_output(cmd, target);
        }
        warming_up_ = false;
        device_->submit_immediate(&gpu_ms);
        if (i == 0) first_ms = gpu_ms;
    }
    device_->destroy(target);
    instances_.clear();
    probes_.restart();  // the warm-up traced every model at its origin: start over
    exposure_reset_ = true;  // the warm-up metered a different view
    // The warm-up image is not a history for the first real frame.
    history_valid_ = false;
    fog_history_valid_ = false;
    have_prev_view_proj_ = false;
    ENGINE_LOG_INFO("Renderer warm-up: {} frames, {} models, first {:.1f} ms GPU, last {:.1f} ms", g_warm_up_frames,
                    models_.size(), first_ms, gpu_ms);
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

Renderer::PixelRect Renderer::viewport_pixels() const {
    PixelRect r;
    if (game_viewport_.w <= 0.0f || game_viewport_.h <= 0.0f) return r;
    const float sw = static_cast<float>(device_->swapchain_width()), sh = static_cast<float>(device_->swapchain_height());
    const float s = content_scale_;
    const float x0 = std::clamp(std::round(game_viewport_.x * s), 0.0f, sw - 1.0f);
    const float y0 = std::clamp(std::round(game_viewport_.y * s), 0.0f, sh - 1.0f);
    const float x1 = std::clamp(std::round((game_viewport_.x + game_viewport_.w) * s), x0 + 1.0f, sw);
    const float y1 = std::clamp(std::round((game_viewport_.y + game_viewport_.h) * s), y0 + 1.0f, sh);
    r.x = static_cast<std::uint32_t>(x0);
    r.y = static_cast<std::uint32_t>(y0);
    r.w = std::max(static_cast<std::uint32_t>(x1 - x0), 16u);
    r.h = std::max(static_cast<std::uint32_t>(y1 - y0), 16u);
    r.active = true;
    return r;
}

void Renderer::game_view_points(float& width, float& height) const {
    if (game_viewport_.w > 0.0f) {
        width = game_viewport_.w;
        height = game_viewport_.h;
        return;
    }
    if (window_ != nullptr) {
        const Extent2D pt = window_->size();
        width = static_cast<float>(pt.width);
        height = static_cast<float>(pt.height);
    } else if (device_) {
        width = static_cast<float>(device_->swapchain_width()) / content_scale_;
        height = static_cast<float>(device_->swapchain_height()) / content_scale_;
    }
}

void Renderer::render(const RenderWorld& world, const Input& input, float dt, float cpu_frame_ms) {
    ENGINE_PROFILE_SCOPE("Renderer::render");
    if (!device_) return;
    const std::int64_t render_start_ns = Clock::now_ns();
    hot_reload_.apply();  // debug builds: swap in recompiled shaders (never waits)
    if (window_ != nullptr && !screenshot_pending_ && !device_->swapchain_visible()) {
        idle_hidden_frame();
        return;
    }
    hidden_idle_until_ = {};

    {
        ENGINE_PROFILE_SCOPE("Build UI and camera");
        // Window size in points; headless: the offscreen size divided by its scale.
        const Extent2D pt = window_ != nullptr
                                ? window_->size()
                                : Extent2D{static_cast<std::int32_t>(static_cast<float>(device_->swapchain_width()) /
                                                                     content_scale_),
                                           static_cast<std::int32_t>(static_cast<float>(device_->swapchain_height()) /
                                                                     content_scale_)};
        overlay_.begin_frame(input, dt, static_cast<float>(pt.width), static_cast<float>(pt.height),
                             static_cast<float>(device_->swapchain_width()),
                             static_cast<float>(device_->swapchain_height()));
        const Input& game_input = game_input_ != nullptr ? *game_input_ : input;
        if (ui_callback_) ui_callback_();  // the editor builds its panels and sets the game viewport
        if (game_viewport_.w > 0.0f) {
            overlay_.set_game_rect(game_viewport_.x, game_viewport_.y, game_viewport_.w, game_viewport_.h);
        } else {
            overlay_.set_game_rect(0.0f, 0.0f, 0.0f, 0.0f);
        }
        if (game_input.key_pressed(Key::F1)) show_debug_overlay_ = !show_debug_overlay_;
        apply_world(world, game_input, dt);
        overlay_info_.width = device_->swapchain_width();
        overlay_info_.height = device_->swapchain_height();
        overlay_info_.gpu_memory_mb = static_cast<double>(device_->allocated_memory_bytes()) / (1024.0 * 1024.0);
        overlay_info_.camera = debug_camera_ ? "debug orbit camera (F2)" : scene_has_camera_ ? "scene camera"
                                                                                              : "orbit camera";
        if (show_debug_overlay_) {
            overlay_.build_stats_window(history_, overlay_info_);
            overlay_.build_settings_window(settings_);
        }
        if (!game_hidden_ && !hud_hidden_ && world.ui != nullptr) overlay_.build_game_ui(*world.ui);
        if (!game_hidden_ && !hud_hidden_) overlay_.build_hud(world.overlay_text, show_debug_overlay_);
        if (world.physics_debug_view) {
            const std::size_t lines = world.debug_lines.size();
            overlay_.build_physics_label(lines, std::min<std::size_t>(lines, DebugLineRenderer::kMaxLines),
                                         world.debug_lines_truncated, world.debug_line_stats,
                                         world.debug_lines_legend);
        }
    }
    ensure_instance_capacity(instances_.size());
    ensure_skinning_capacity();

    const std::int64_t frame_wait_ns = Clock::now_ns();
    rhi::CommandList& cmd = device_->begin_frame();
    std::int64_t waited_ns = Clock::now_ns() - frame_wait_ns;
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
    const double gpu_busy_ms = device_->last_gpu_frame_busy_ms();
    ENGINE_PROFILE_PLOT("GPU busy ms", gpu_busy_ms);
    if (gpu_busy_ms >= 0.0) {
        gpu_busy_sum_ms_ += gpu_busy_ms;
        ++gpu_busy_frames_;
    }
    update_present_rate(gpu_busy_ms);
    update_pass_timings();
    uniforms_.begin_frame(device_->frame_index());
    instance_ring_.begin_frame(device_->frame_index());
    object_ring_.begin_frame(device_->frame_index());
    vgeo_.begin_frame();
    entry_ring_.begin_frame(device_->frame_index());
    args_ring_.begin_frame(device_->frame_index());
    skin_palette_ring_.begin_frame(device_->frame_index());
    upload_skin_palettes();  // before build_draw_lists(): a failure draws this frame unskinned
    overlay_.prepare(device_->frame_index(), uniforms_);
    // Physics view lines, plus the particle emitter gizmos when that debug view is on.
    debug_lines_.prepare(*device_, device_->frame_index(), world.debug_lines, particles_.debug_lines());

    if (static_cast<std::uint32_t>(std::clamp(settings_.shadow_resolution, 512, 4096)) != shadow_resolution_) {
        // The shadow resolution changed (overlay "Quality"): not steady state. The map is
        // recreated and every cascade re-rendered; its size is in the graph key, so the graph
        // binds the new map below.
        device_->wait_idle();
        for (auto& v : shadow_layers_) {
            if (v.valid()) device_->destroy(v);
            v = {};
        }
        if (shadow_map_.valid()) device_->destroy(shadow_map_);
        shadow_map_ = {};
        if (!create_shadow_map()) ENGINE_LOG_ERROR("Renderer: could not recreate the shadow map");
        shadow_cache_valid_ = 0;
        ENGINE_LOG_INFO("Shadow map: {} x {} per cascade", shadow_resolution_, shadow_resolution_);
    }

    // Editor: the game's render targets have the size of its viewport rectangle.
    applied_viewport_ = viewport_pixels();
    const std::uint32_t width = applied_viewport_.active ? applied_viewport_.w : device_->swapchain_width();
    const std::uint32_t height = applied_viewport_.active ? applied_viewport_.h : device_->swapchain_height();
    if (width != output_width_ || height != output_height_ || settings_.anti_aliasing != applied_aa_ ||
        settings_.render_scale != applied_scale_ || settings_.taa_render_scale != applied_taa_scale_) {
        // Window resized or anti-aliasing changed in the overlay: not steady state, so
        // recreating targets and the upscaler (allocating) here is acceptable.
        create_render_targets(width, height);
    } else if (graph_key() != graph_built_) {
        // A setting that adds or removes passes changed in the overlay: recompile the graph
        // (creates its transients; not steady state).
        if (!build_frame_graph()) ENGINE_LOG_ERROR("Render graph: rebuild failed");
    }

    {
        ENGINE_PROFILE_SCOPE("Record scene");
        update_frame_data(static_cast<float>(render_width_) / static_cast<float>(std::max(render_height_, 1u)));
        if (frame_alloc_) record_scene(cmd);
    }
    ++frame_counter_;
    ++frames_rendered_;

    // Acquire as late as possible: this is where the loop waits for the display.
    const std::int64_t acquire_ns = Clock::now_ns();
    const rhi::TextureHandle backbuffer = device_->acquire_swapchain_texture();
    waited_ns += Clock::now_ns() - acquire_ns;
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
    // Main-thread cost of the frame without the waits for a free frame slot and the drawable.
    last_cpu_record_ms_ = ns_to_ms(Clock::now_ns() - render_start_ns - waited_ns);
    device_->end_frame();
    if (!frame_log_path_.empty() && frame_log_.size() < frame_log_.capacity()) {
        const std::int64_t end_ns = Clock::now_ns();
        FrameLogRow& r = frame_log_.emplace_back();
        r.frame = frames_rendered_;
        r.interval_ms = cpu_frame_ms;
        r.outside_ms = frame_log_last_end_ns_ != 0 ? static_cast<float>(ns_to_ms(render_start_ns - frame_log_last_end_ns_))
                                                   : -1.0f;
        r.render_ms = static_cast<float>(ns_to_ms(end_ns - render_start_ns));
        r.record_ms = static_cast<float>(last_cpu_record_ms_);
        r.gpu_ms = static_cast<float>(gpu_ms);
        r.pass_ms = pass_last_ms_;
        r.instances = static_cast<std::uint32_t>(instances_.size());
        r.batches = static_cast<std::uint32_t>(batch_info_.size());
        r.models = static_cast<std::uint32_t>(models_.size());
        r.upload = upload_.active ? 1 : 0;
        r.commit = committed_this_frame_ ? 1 : 0;
        r.present_hz = window_ != nullptr && vsync_ ? static_cast<float>(present_pacer_.present_hz()) : 0.0f;
        r.present_id = device_->present_log_id();
        frame_log_last_end_ns_ = end_ns;
        fill_presented_times(false);
    }
    committed_this_frame_ = false;
}

double Renderer::present_period_seconds() const {
    return window_ != nullptr && vsync_ ? present_pacer_.period_seconds() : 0.0;
}

void Renderer::update_present_rate(double gpu_ms) {
    if (window_ == nullptr || !vsync_) {
        overlay_info_.present = vsync_ ? "" : "uncapped (vsync off)";
        return;
    }
    const double now = std::chrono::duration<double>(std::chrono::steady_clock::now() - present_clock_start_).count();
    const auto mode = static_cast<PresentRateMode>(std::clamp(settings_.present_rate, 0, 2));
    const double fixed_hz = std::max(static_cast<double>(settings_.present_fixed_hz), 1.0);
    bool apply = !present_applied_;  // first call (init)
    present_applied_ = true;
    // The display can change (the window moved to another screen): check about once a second.
    if (frames_rendered_ >= present_refresh_check_ + 60 || apply) {
        present_refresh_check_ = frames_rendered_;
        const double hz = window_->refresh_rate() > 0.0f ? window_->refresh_rate() : 60.0;
        if (std::abs(hz - present_pacer_.refresh_hz()) > 0.5 || apply) {
            present_pacer_.reset(hz, now);
            apply = true;
        }
    }
    if (mode != applied_present_mode_ || fixed_hz != applied_present_fixed_hz_ || apply) {
        PresentPacerConfig c = present_pacer_.config();
        c.mode = mode;
        c.fixed_hz = fixed_hz;
        c.start_hz = 60.0;  // auto starts at 60 Hz and raises once the GPU shows it fits (no queue fill at a rate it cannot hold)
        present_pacer_.set_config(c, now);
        applied_present_mode_ = mode;
        applied_present_fixed_hz_ = fixed_hz;
        apply = true;
    }
    const std::uint32_t before = present_pacer_.interval();
    const PresentPacerEvent event = present_pacer_.update(gpu_ms, now);
    if (!apply && event == PresentPacerEvent::None) return;
    const std::uint32_t interval = present_pacer_.interval();
    const double refresh = present_pacer_.refresh_hz();
    // Half a refresh period of slack: the drawable goes up at the first vertical blank at
    // least (interval - 0.5) periods after the previous one, i.e. exactly `interval` later.
    device_->set_present_min_duration(interval > 1 ? (interval - 0.5) / refresh : 0.0);
    const char* kind = mode == PresentRateMode::Auto ? "auto" : mode == PresentRateMode::Fixed ? "fixed" : "every refresh";
    std::snprintf(present_label_, sizeof(present_label_), "%.0f Hz (%s, %.0f Hz display)", present_pacer_.present_hz(),
                  kind, refresh);
    overlay_info_.present = present_label_;
    switch (event) {
        case PresentPacerEvent::Dropped:
            ENGINE_LOG_INFO("Present rate: {:.0f} -> {:.0f} Hz (GPU {:.2f} ms, budget {:.2f} ms missed too often; next "
                            "try at the faster rate in {:.0f} s)",
                            refresh / before, present_pacer_.present_hz(), gpu_ms, 1000.0 * before / refresh,
                            present_pacer_.probe_delay());
            break;
        case PresentPacerEvent::Raised:
            ENGINE_LOG_INFO("Present rate: {:.0f} -> {:.0f} Hz (GPU time fits the faster rate)", refresh / before,
                            present_pacer_.present_hz());
            break;
        case PresentPacerEvent::ProbeStarted:
            ENGINE_LOG_INFO("Present rate: trying {:.0f} Hz (from {:.0f} Hz)", present_pacer_.present_hz(),
                            refresh / before);
            break;
        case PresentPacerEvent::ProbeFailed:
            ENGINE_LOG_INFO("Present rate: {:.0f} Hz does not hold (GPU {:.2f} ms); back to {:.0f} Hz, next try in "
                            "{:.0f} s",
                            refresh / before, gpu_ms, present_pacer_.present_hz(), present_pacer_.probe_delay());
            break;
        case PresentPacerEvent::ProbePassed:
            ENGINE_LOG_INFO("Present rate: {:.0f} Hz holds", present_pacer_.present_hz());
            break;
        case PresentPacerEvent::None:
            ENGINE_LOG_INFO("Present rate: {} ({} refresh{} per frame)", static_cast<const char*>(present_label_), interval,
                            interval > 1 ? "es" : "");
            break;
    }
}

void Renderer::idle_hidden_frame() {
    // The window is not on screen: no drawable would come (acquiring blocks up to 1 s), so
    // record nothing. Stand in for the display's pacing at 60 Hz so the game keeps running
    // at a sane rate without spinning; the temporal histories are stale when frames resume.
    ENGINE_PROFILE_SCOPE("Window not visible (idle)");
    history_valid_ = false;
    fog_history_valid_ = false;
    ssr_history_valid_ = false;
    have_prev_view_proj_ = false;
    constexpr auto kIdlePeriod = std::chrono::microseconds(16'667);
    const auto now = std::chrono::steady_clock::now();
    hidden_idle_until_ += kIdlePeriod;
    if (hidden_idle_until_ < now) hidden_idle_until_ = now;  // first idle frame, or fell behind
    std::this_thread::sleep_until(hidden_idle_until_);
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
