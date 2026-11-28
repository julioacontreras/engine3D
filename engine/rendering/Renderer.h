#pragma once

// Phase 2 renderer: one forward pass into the swapchain that draws either the game's
// preview model (glTF, base color texture, simple lighting) or, without one, the test
// triangle, followed by the debug overlay. Owns the RHI device and every GPU resource.
//
// Frame-loop guarantees: render() does not allocate and does not create shaders or
// pipelines; everything is created in init(). Exceptions, each outside steady state:
// a window resize recreates the depth buffer, and a requested screenshot allocates its
// readback buffer and PNG encoder memory.

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "rendering/Camera.h"
#include "rendering/DebugOverlay.h"
#include "rendering/UniformRing.h"
#include "rendering/rhi/Device.h"

namespace engine {

class Input;
class Window;

struct RendererDesc {
    std::filesystem::path preview_model;  // absolute path to a glTF file; empty = test triangle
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
    struct GpuPrimitive {
        std::uint32_t first_index = 0;
        std::uint32_t index_count = 0;
        rhi::TextureHandle base_color;
        float base_color_factor[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    };

    bool create_depth_buffer(std::uint32_t width, std::uint32_t height);
    bool create_pipelines();
    bool load_model(const std::filesystem::path& path);
    bool create_triangle();
    void record_scene(rhi::CommandList& cmd, float aspect);
    void save_screenshot(rhi::CommandList& cmd, rhi::TextureHandle swapchain_texture);

    std::unique_ptr<rhi::Device> device_;
    Window* window_ = nullptr;
    bool vsync_ = true;
    bool allow_screenshots_ = false;

    UniformRing uniforms_;
    DebugOverlay overlay_;
    FrameHistory history_;
    OrbitCamera camera_;
    OverlayInfo overlay_info_;
    std::string model_label_;

    rhi::Format color_format_ = rhi::Format::BGRA8Srgb;
    rhi::Format depth_format_ = rhi::Format::D32Float;
    rhi::TextureHandle depth_;
    std::uint32_t depth_width_ = 0;
    std::uint32_t depth_height_ = 0;

    rhi::ShaderLibraryHandle mesh_shaders_;
    rhi::ShaderLibraryHandle triangle_shaders_;
    rhi::GraphicsPipelineHandle mesh_pipeline_;
    rhi::GraphicsPipelineHandle triangle_pipeline_;
    rhi::SamplerHandle material_sampler_;
    rhi::TextureHandle white_texture_;

    // Scene: the preview model, or the triangle when there is none.
    bool has_model_ = false;
    rhi::BufferHandle vertex_buffer_;
    rhi::BufferHandle index_buffer_;
    std::vector<GpuPrimitive> primitives_;  // filled at load time
    std::vector<rhi::TextureHandle> textures_;
    std::uint32_t triangle_count_ = 0;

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
