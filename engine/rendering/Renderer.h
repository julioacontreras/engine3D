#pragma once

// Phase 3 forward renderer. Owns the RHI device and every GPU resource.
//
// Frame (render graph by hand for now; see engine/rendering/README.md):
//   1. Shadow: 4 cascades of the sun into a 2D-array depth map (one pass per cascade).
//   2. Depth prepass at the internal resolution (jittered), alpha test for masked materials.
//   3. SSAO (compute, half resolution): linear depth, GTAO, depth-aware blur.
//   4. Forward: PBR with depth test Equal (each pixel shaded once), then the background,
//      into HDR scene color (RGBA16F) + motion vectors (RG16F).
//   5. Resolve: TAA at the internal resolution, or the temporal upscaler (MetalFX) to the
//      output resolution, or nothing (anti-aliasing off).
//   6. Bloom: downsample/upsample chain of the resolved HDR image.
//   7. Output: sharpening, bloom mix, exposure + AgX tone mapping to the sRGB swapchain,
//      then the debug overlay.
//
// Frame-loop guarantees: render() does not allocate and does not create shaders or
// pipelines; everything is created in init(), including the IBL precomputation and the
// MetalFX scaler. Exceptions, each outside steady state: a window resize or a change of
// the anti-aliasing mode / render scale in the overlay recreates the render targets (and
// the upscaler); a requested screenshot allocates its readback buffer and PNG memory; in
// debug builds, a shader hot reload swaps pipelines that a worker thread compiled.

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "rendering/Camera.h"
#include "rendering/DebugOverlay.h"
#include "rendering/Environment.h"
#include "rendering/RenderWorld.h"
#include "rendering/ShaderTypes.h"
#include "rendering/ShaderHotReload.h"
#include "rendering/ShadowCascades.h"
#include "rendering/UniformRing.h"
#include "rendering/rhi/Device.h"

namespace engine {

class Input;
class Window;

struct RendererDesc {
    // The first scene's models and environment, loaded by init() (see load_scene_assets).
    SceneRenderAssets scene;
    // Anti-aliasing. Auto = TAA at native resolution. On the M3 Pro reference machine
    // (Phase 3b measurements, engine/rendering/README.md) MetalFX cost a fixed 4-6 ms and
    // gave a worse p99 frame interval than native TAA, so the temporal upscaler is opt-in
    // (AntiAliasing::TemporalUpscaler) until it measures better on some hardware.
    AntiAliasing anti_aliasing = AntiAliasing::Auto;
    // Internal resolution as a fraction of the output resolution, used with the temporal
    // upscaler (TAA and "off" render at native resolution). 0.67 = 1715 x 965 for 1440p.
    float render_scale = 0.67f;
    bool vsync = true;
    bool allow_screenshots = false;  // makes the swapchain readable (slightly slower)
};

// Per-second GPU timing summary for the application's frame log.
struct GpuTimeSummary {
    double average_ms = -1.0;
    double worst_ms = -1.0;
    std::uint32_t frames = 0;
};

class Renderer {
public:
    Renderer();
    ~Renderer();
    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;

    bool init(Window& window, const RendererDesc& desc);
    void shutdown();

    // True when presentation waits for the display (vsync): the application's frame
    // limiter is then unnecessary.
    bool paces_frames() const { return vsync_; }

    // The window's pixel size or density changed.
    void resize(std::uint32_t width_pixels, std::uint32_t height_pixels, float content_scale);

    // Loads (or keeps, when the path is unchanged) the GPU resources of a scene: models
    // and environment. Called between frames at scene load or switch; waits for the GPU
    // and may allocate. Phase 4 limitation: only the first model is loaded and only its
    // first instance in the RenderWorld is drawn (TODO(render-engineer): every model,
    // every instance, per-instance transforms in the draw data).
    bool load_scene_assets(const SceneRenderAssets& assets);

    // Records and submits one frame of `world`. `cpu_frame_ms` is the last frame's
    // wall-clock time, shown in the overlay.
    void render(const RenderWorld& world, const Input& input, float dt_seconds, float cpu_frame_ms);

    // Saves the next rendered frame (including the debug overlay) as a PNG. The file is
    // written before render() returns.
    void request_screenshot(const std::filesystem::path& path);
    bool screenshot_saved() const { return screenshot_saved_; }

    // GPU time since the previous call (for the once-per-second log line).
    GpuTimeSummary take_gpu_summary();

private:
    enum class PassKind : std::uint8_t { Opaque, OpaqueDoubleSided, Masked, MaskedDoubleSided, Count };

    struct DrawItem {
        std::uint32_t first_index = 0;
        std::uint32_t index_count = 0;
        std::uint32_t material = 0;
        PassKind kind = PassKind::Opaque;
        glm::vec3 bounds_min{0.0f};  // model space
        glm::vec3 bounds_max{0.0f};
        glm::vec3 world_min{0.0f};   // bounds under this frame's instance transform (culling)
        glm::vec3 world_max{0.0f};
    };

    struct GpuMaterial {
        rhi::TextureHandle base_color, metallic_roughness, normal, occlusion, emissive;
        std::size_t uniform_offset = 0;  // into material_buffer_
        bool masked = false;
    };

    // Anti-aliasing actually in use (Auto resolved, upscaler availability checked).
    enum class AaMode : std::uint8_t { Off, Taa, Upscaler };

    bool create_render_targets(std::uint32_t output_width, std::uint32_t output_height);
    void destroy_render_targets();
    bool create_shadow_map();
    bool create_pipelines();
    bool create_default_textures();
    bool load_model(const std::filesystem::path& path);
    void unload_model();
    // Per frame: picks the drawn instance, its transform and the scene camera and lights.
    void apply_world(const RenderWorld& world);
    bool load_environment(const std::filesystem::path& path, float rotation_degrees);
    bool create_triangle();
    AaMode resolve_aa_mode(AntiAliasing requested) const;
    void start_hot_reload();

    void update_frame_data(float aspect);
    // Renders one frame's passes once at load time (immediate command list) so that the
    // first frames of the loop do not pay for first use of render targets, textures and
    // pipelines on the GPU.
    void warm_up();
    // Every pass up to (not including) the swapchain output.
    void record_scene(rhi::CommandList& cmd);
    void record_shadows(rhi::CommandList& cmd);
    void record_depth_prepass(rhi::CommandList& cmd);
    void record_ssao(rhi::CommandList& cmd);
    void record_forward(rhi::CommandList& cmd);
    void record_resolve(rhi::CommandList& cmd);
    void record_bloom(rhi::CommandList& cmd);
    void record_output(rhi::CommandList& cmd, rhi::TextureHandle backbuffer);
    void bind_material(rhi::CommandList& cmd, const GpuMaterial& m, bool all_textures);
    void save_screenshot(rhi::CommandList& cmd, rhi::TextureHandle swapchain_texture);
    void fullscreen_pass(rhi::CommandList& cmd, rhi::TextureHandle target, rhi::LoadOp load, std::string_view label,
                         std::uint32_t timing_slot);

    std::unique_ptr<rhi::Device> device_;
    Window* window_ = nullptr;
    bool vsync_ = true;
    bool allow_screenshots_ = false;

    UniformRing uniforms_;
    DebugOverlay overlay_;
    FrameHistory history_;
    OrbitCamera camera_;
    OverlayInfo overlay_info_;
    RenderSettings settings_;
    std::string model_label_;
    std::string environment_label_;
    std::string texture_label_;
    std::string aa_label_;

    // ---- Targets ---------------------------------------------------------------------------
    // Internal resolution: depth, HDR color, motion, TAA history. Half internal: SSAO.
    // Output resolution: the upscaler's output. Half of the resolved image: bloom chain.
    rhi::Format output_format_ = rhi::Format::BGRA8Srgb;
    rhi::Format hdr_format_ = rhi::Format::RGBA16Float;
    rhi::Format motion_format_ = rhi::Format::RG16Float;
    rhi::Format depth_format_ = rhi::Format::D32Float;
    rhi::Format bloom_format_ = rhi::Format::RG11B10Float;
    rhi::TextureHandle hdr_color_;
    rhi::TextureHandle motion_;
    rhi::TextureHandle depth_;
    rhi::TextureHandle ssao_depth_, ssao_raw_, ssao_blurred_;
    std::array<rhi::TextureHandle, 2> taa_history_{};
    rhi::TextureHandle upscaled_;
    rhi::UpscalerHandle upscaler_;
    rhi::TextureHandle exposure_texture_;  // 1x1 R16F for the upscaler
    static constexpr std::uint32_t kMaxBloomLevels = 6;
    rhi::TextureHandle bloom_;
    std::array<rhi::TextureHandle, kMaxBloomLevels> bloom_levels_{};  // one view per mip
    std::array<std::uint32_t, kMaxBloomLevels> bloom_width_{}, bloom_height_{};
    std::uint32_t bloom_level_count_ = 0;
    std::uint32_t output_width_ = 0, output_height_ = 0;
    std::uint32_t render_width_ = 0, render_height_ = 0;
    std::uint32_t ssao_width_ = 0, ssao_height_ = 0;
    std::uint32_t resolved_width_ = 0, resolved_height_ = 0;
    AaMode aa_mode_ = AaMode::Taa;
    float render_scale_ = 1.0f;     // in use (1 unless upscaling)
    float upscale_scale_ = 0.67f;   // requested scale for the upscaler
    rhi::TextureHandle resolved_;   // this frame's resolved HDR image (TAA, upscaler or raw)

    rhi::TextureHandle shadow_map_;  // kShadowCascades layers
    std::array<rhi::TextureHandle, kShadowCascades> shadow_layers_{};  // per-layer views (attachments)
    std::uint32_t shadow_resolution_ = 2048;
    // 16-bit: orthographic shadow depth is linear, so 16 bits resolve ~0.6 mm over 40 m,
    // at half the clear/store and sampling bandwidth of D32.
    rhi::Format shadow_format_ = rhi::Format::D16Unorm;

    // ---- Pipelines, samplers, defaults --------------------------------------------------------
    // Shader libraries and pipelines are registered for hot reloading (debug builds).
    PipelineRegistry pipelines_;
    ShaderHotReload hot_reload_;
    std::array<rhi::GraphicsPipelineHandle, static_cast<std::size_t>(PassKind::Count)> pbr_pipelines_{};
    std::array<rhi::GraphicsPipelineHandle, static_cast<std::size_t>(PassKind::Count)> prepass_pipelines_{};
    rhi::GraphicsPipelineHandle shadow_pipeline_, shadow_masked_pipeline_;
    rhi::GraphicsPipelineHandle sky_pipeline_, tonemap_pipeline_, exposure_pipeline_, triangle_pipeline_;
    rhi::GraphicsPipelineHandle taa_pipeline_, bloom_down_pipeline_, bloom_up_pipeline_;
    rhi::ComputePipelineHandle ssao_depth_pipeline_, ssao_gtao_pipeline_, ssao_blur_pipeline_;
    rhi::SamplerHandle material_sampler_, data_sampler_, linear_clamp_, shadow_sampler_;
    rhi::TextureHandle white_srgb_, white_linear_, flat_normal_;

    // ---- Scene --------------------------------------------------------------------------------
    bool has_model_ = false;   // a model is loaded
    bool draw_model_ = false;  // this frame: the RenderWorld has an instance of it
    RenderModelId model_id_ = kInvalidRenderModel;
    std::filesystem::path model_path_;
    bool environment_loaded_ = false;
    std::filesystem::path environment_path_;
    float environment_rotation_ = 0.0f;
    glm::mat4 model_world_{1.0f};       // this frame's instance transform
    glm::mat4 prev_model_world_{1.0f};  // and the previous frame's (motion vectors)
    glm::mat4 bounds_world_{0.0f};      // transform the world bounds were computed for
    glm::vec3 model_min_{-1.0f}, model_max_{1.0f};  // model-space bounds of the loaded model
    bool warned_instances_ = false;
    // Scene camera last applied to the orbit camera: re-applied only when it changes, so
    // the orbit controls keep working with a static scene camera.
    bool scene_camera_applied_ = false;
    // A script moved the scene camera after it was first applied: the scene camera then
    // drives the view every frame and the orbit controls are off (until the next scene).
    bool scene_camera_driven_ = false;
    RenderCamera applied_camera_;
    rhi::BufferHandle vertex_buffer_;
    rhi::BufferHandle index_buffer_;
    rhi::BufferHandle material_buffer_;
    std::vector<DrawItem> draws_;  // sorted by PassKind, then material; filled at load time
    std::vector<GpuMaterial> materials_;
    std::vector<rhi::TextureHandle> textures_;
    std::uint64_t texture_bytes_ = 0;
    std::uint32_t triangle_count_ = 0;
    glm::vec3 scene_min_{-1.0f}, scene_max_{1.0f};

    // ---- Lighting -----------------------------------------------------------------------------
    Environment environment_;
    glm::vec3 sun_direction_{0.0f, -1.0f, 0.0f};  // direction the light travels
    glm::vec3 sun_illuminance_{0.0f};
    // Sun from the environment (or the model's glTF directional light); a scene
    // directional light replaces it per frame.
    glm::vec3 base_sun_direction_{0.0f, -1.0f, 0.0f};
    glm::vec3 base_sun_illuminance_{0.0f};
    bool model_has_sun_ = false;
    glm::vec3 model_sun_direction_{0.0f}, model_sun_illuminance_{0.0f};
    std::uint32_t model_light_count_ = 0;  // lights_[0, n) come from the model's glTF
    float base_exposure_ev_ = 0.0f;  // automatic, from the environment's light level
    std::array<gpu::Light, gpu::kMaxLights> lights_{};
    std::uint32_t light_count_ = 0;

    // ---- GPU pass timing ----------------------------------------------------------------------
    // Timing slots: one per shadow cascade, then the other passes. Only the last pass of a
    // multi-pass group is timed: exclusive accounting charges it the untimed passes before it.
    static constexpr std::uint32_t kTimingShadowFirst = 0;
    static constexpr std::uint32_t kTimingDepth = kShadowCascades;
    static constexpr std::uint32_t kTimingSsao = kShadowCascades + 1;
    static constexpr std::uint32_t kTimingForward = kShadowCascades + 2;
    static constexpr std::uint32_t kTimingResolve = kShadowCascades + 3;
    static constexpr std::uint32_t kTimingBloom = kShadowCascades + 4;
    static constexpr std::uint32_t kTimingOutput = kShadowCascades + 5;
    static constexpr std::size_t kPassGroups = 7;  // shadows, depth, SSAO, forward, resolve, bloom, output
    std::array<double, kPassGroups> pass_sum_ms_{};
    std::uint32_t pass_frames_ = 0;
    void update_pass_timings();

    // ---- Per-frame state (no allocation) -------------------------------------------------------
    gpu::FrameData frame_{};
    CascadeSetup cascades_{};
    UniformRing::Allocation frame_alloc_;
    std::array<UniformRing::Allocation, kShadowCascades> shadow_allocs_{};
    std::array<glm::vec4, 5> frustum_planes_{};  // main view: left, right, bottom, top, near
    std::uint64_t frame_counter_ = 0;            // drives the jitter sequence
    glm::vec2 jitter_pixels_{0.0f};              // this frame's jitter (x right, y down)
    glm::mat4 prev_unjittered_view_proj_{1.0f};
    glm::mat4 unjittered_proj_{1.0f};
    bool have_prev_view_proj_ = false;
    bool history_valid_ = false;  // TAA history / upscaler history usable
    std::uint32_t taa_index_ = 0;  // which taa_history_ texture this frame writes
    // Settings that require recreating targets when changed in the overlay.
    AntiAliasing applied_aa_ = AntiAliasing::Auto;
    float applied_scale_ = 0.0f;

    // Screenshot request (debug tool; may allocate).
    std::filesystem::path screenshot_path_;
    bool screenshot_pending_ = false;
    bool screenshot_failed_ = false;
    bool screenshot_saved_ = false;

    // GPU timing for the log.
    double gpu_sum_ms_ = 0.0;
    double gpu_worst_ms_ = -1.0;
    std::uint32_t gpu_frames_ = 0;
};

}  // namespace engine
