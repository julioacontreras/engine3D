#pragma once

// Phase 3 forward renderer. Owns the RHI device and every GPU resource.
//
// Frame (render graph by hand for now; see engine/rendering/README.md):
//   1. Shadow: 4 cascades of the sun into a 2D-array depth map (one pass per cascade).
//   2. Forward: opaque, then alpha-tested PBR, then the environment background, into the
//      HDR scene color (RGBA16F) + depth (D32F) at the internal render resolution.
//   3. Output: exposure + AgX tone mapping from HDR to the sRGB swapchain, then the
//      debug overlay. Phase 3b inserts bloom, SSAO, TAA and MetalFX upscaling between
//      2 and 3 (the HDR and depth targets are already sampled-capable and stored).
//
// Frame-loop guarantees: render() does not allocate and does not create shaders or
// pipelines; everything is created in init(), including the IBL precomputation.
// Exceptions, each outside steady state: a window resize recreates the render targets,
// and a requested screenshot allocates its readback buffer and PNG encoder memory.

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "rendering/Camera.h"
#include "rendering/DebugOverlay.h"
#include "rendering/Environment.h"
#include "rendering/ShaderTypes.h"
#include "rendering/ShadowCascades.h"
#include "rendering/UniformRing.h"
#include "rendering/rhi/Device.h"

namespace engine {

class Input;
class Window;

struct RendererDesc {
    std::filesystem::path preview_model;  // absolute path to a glTF file; empty = test triangle
    std::filesystem::path environment;    // absolute path to an equirectangular .hdr; empty = built-in sky
    float environment_rotation_degrees = 0.0f;  // about +Y; rotates lighting, reflections and background
    struct Camera {
        glm::vec3 position{0.0f};
        glm::vec3 target{0.0f};
    };
    std::optional<Camera> camera;  // initial camera; empty = frame the model
    float exposure_ev = 0.0f;      // exposure offset in stops on top of the automatic base
    // Internal (HDR) resolution as a fraction of the swapchain resolution. The tone
    // mapping pass resamples to the output; Phase 3b replaces that with MetalFX/FSR.
    float render_scale = 1.0f;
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

    // Records and submits one frame. `cpu_frame_ms` is the last frame's wall-clock time,
    // shown in the overlay.
    void render(const Input& input, float dt_seconds, float cpu_frame_ms);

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
        glm::vec3 bounds_min{0.0f};
        glm::vec3 bounds_max{0.0f};
    };

    struct GpuMaterial {
        rhi::TextureHandle base_color, metallic_roughness, normal, occlusion, emissive;
        std::size_t uniform_offset = 0;  // into material_buffer_
        bool masked = false;
    };

    bool create_render_targets(std::uint32_t output_width, std::uint32_t output_height);
    bool create_shadow_map();
    bool create_pipelines();
    bool create_default_textures();
    bool load_model(const std::filesystem::path& path);
    bool load_environment(const std::filesystem::path& path, float rotation_degrees);
    bool create_triangle();

    void update_frame_data(float aspect);
    // Renders one frame's passes once at load time (immediate command list) so that the
    // first frames of the loop do not pay for first use of render targets, textures and
    // pipelines on the GPU.
    void warm_up();
    void record_shadows(rhi::CommandList& cmd);
    void record_forward(rhi::CommandList& cmd);
    void record_output(rhi::CommandList& cmd, rhi::TextureHandle backbuffer);
    void bind_material(rhi::CommandList& cmd, const GpuMaterial& m, bool all_textures);
    void save_screenshot(rhi::CommandList& cmd, rhi::TextureHandle swapchain_texture);

    std::unique_ptr<rhi::Device> device_;
    Window* window_ = nullptr;
    bool vsync_ = true;
    bool allow_screenshots_ = false;
    float render_scale_ = 1.0f;

    UniformRing uniforms_;
    DebugOverlay overlay_;
    FrameHistory history_;
    OrbitCamera camera_;
    OverlayInfo overlay_info_;
    RenderSettings settings_;
    std::string model_label_;
    std::string environment_label_;
    std::string texture_label_;

    // ---- Targets ---------------------------------------------------------------------------
    rhi::Format output_format_ = rhi::Format::BGRA8Srgb;
    rhi::Format hdr_format_ = rhi::Format::RGBA16Float;
    rhi::Format depth_format_ = rhi::Format::D32Float;
    rhi::TextureHandle hdr_color_;
    rhi::TextureHandle depth_;
    std::uint32_t output_width_ = 0, output_height_ = 0;
    std::uint32_t render_width_ = 0, render_height_ = 0;

    rhi::TextureHandle shadow_map_;  // kShadowCascades layers
    std::array<rhi::TextureHandle, kShadowCascades> shadow_layers_{};  // per-layer views (attachments)
    std::uint32_t shadow_resolution_ = 2048;
    // 16-bit: orthographic shadow depth is linear, so 16 bits resolve ~0.6 mm over 40 m,
    // at half the clear/store and sampling bandwidth of D32.
    rhi::Format shadow_format_ = rhi::Format::D16Unorm;

    // ---- Pipelines, samplers, defaults --------------------------------------------------------
    rhi::ShaderLibraryHandle pbr_shaders_, shadow_shaders_, sky_shaders_, tonemap_shaders_, triangle_shaders_;
    std::array<rhi::GraphicsPipelineHandle, static_cast<std::size_t>(PassKind::Count)> pbr_pipelines_{};
    rhi::GraphicsPipelineHandle shadow_pipeline_, shadow_masked_pipeline_;
    rhi::GraphicsPipelineHandle sky_pipeline_, tonemap_pipeline_, triangle_pipeline_;
    rhi::SamplerHandle material_sampler_, data_sampler_, linear_clamp_, shadow_sampler_;
    rhi::TextureHandle white_srgb_, white_linear_, flat_normal_;

    // ---- Scene --------------------------------------------------------------------------------
    bool has_model_ = false;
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
    float base_exposure_ev_ = 0.0f;  // automatic, from the environment's light level
    std::array<gpu::Light, gpu::kMaxLights> lights_{};
    std::uint32_t light_count_ = 0;

    // ---- GPU pass timing ----------------------------------------------------------------------
    // Timing slots: one per shadow cascade, then forward and output. Grouped for display.
    static constexpr std::uint32_t kTimingShadowFirst = 0;
    static constexpr std::uint32_t kTimingForward = kShadowCascades;
    static constexpr std::uint32_t kTimingOutput = kShadowCascades + 1;
    static constexpr std::size_t kPassGroups = 3;  // shadows, forward, output
    std::array<double, kPassGroups> pass_sum_ms_{};
    std::uint32_t pass_frames_ = 0;
    void update_pass_timings();

    // ---- Per-frame state (no allocation) -------------------------------------------------------
    gpu::FrameData frame_{};
    CascadeSetup cascades_{};
    UniformRing::Allocation frame_alloc_;
    std::array<UniformRing::Allocation, kShadowCascades> shadow_allocs_{};
    std::array<glm::vec4, 5> frustum_planes_{};  // main view: left, right, bottom, top, near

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
