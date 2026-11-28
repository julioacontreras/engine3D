#pragma once

// RHI device and command recording interfaces. One Device per process; the backend is
// chosen by create_device(). Portable C++ only: no Metal, Vulkan or Objective-C types.

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string_view>

#include "rendering/rhi/Types.h"

namespace engine::rhi {

// Records GPU work for one frame. Obtained from Device::begin_frame(); valid until
// Device::end_frame(). Not thread-safe; record from the thread that called begin_frame().
//
// Rules that keep both backends correct:
// - Draw state (pipeline, buffers, textures, samplers, viewport, scissor) is reset by
//   begin_render_pass(): set it inside each pass, after the pipeline.
// - Copies and barriers are recorded outside render passes.
// - Attachments must be in RenderTarget / DepthWrite state when a pass begins, and the
//   swapchain texture must be in Present state when the frame ends (see barrier()).
// - Recording never allocates engine memory and never creates pipelines.
class CommandList {
public:
    virtual ~CommandList() = default;

    virtual void begin_render_pass(const RenderPassDesc& desc) = 0;
    virtual void end_render_pass() = 0;

    virtual void set_pipeline(GraphicsPipelineHandle pipeline) = 0;
    virtual void set_viewport(const Viewport& viewport) = 0;
    virtual void set_scissor(const ScissorRect& scissor) = 0;

    virtual void set_vertex_buffer(std::uint32_t slot, BufferHandle buffer, std::size_t offset = 0) = 0;
    virtual void set_index_buffer(BufferHandle buffer, IndexType type, std::size_t offset = 0) = 0;
    // `offset` must be a multiple of Device::uniform_buffer_alignment().
    virtual void set_uniform_buffer(std::uint32_t slot, BufferHandle buffer, std::size_t offset) = 0;
    virtual void set_texture(std::uint32_t slot, TextureHandle texture) = 0;
    virtual void set_sampler(std::uint32_t slot, SamplerHandle sampler) = 0;

    virtual void draw(std::uint32_t vertex_count, std::uint32_t instance_count = 1, std::uint32_t first_vertex = 0,
                      std::uint32_t first_instance = 0) = 0;
    virtual void draw_indexed(std::uint32_t index_count, std::uint32_t instance_count = 1,
                              std::uint32_t first_index = 0, std::int32_t vertex_offset = 0,
                              std::uint32_t first_instance = 0) = 0;

    // Declares that `texture` moves from `before` to `after`. Outside render passes only.
    virtual void barrier(TextureHandle texture, ResourceState before, ResourceState after) = 0;

    // Copies mip 0 of a 2D texture into a Readback buffer, rows `row_pitch` bytes apart
    // (row_pitch must be a multiple of 256). The texture must be in CopySrc state and have
    // been created readable (the swapchain needs SwapchainDesc::allow_readback).
    virtual void copy_texture_to_buffer(TextureHandle src, BufferHandle dst, std::size_t dst_offset,
                                        std::size_t row_pitch) = 0;

    // Labels for GPU captures (Xcode, RenderDoc). `name` must outlive the call only.
    virtual void push_debug_group(std::string_view name) = 0;
    virtual void pop_debug_group() = 0;
};

struct DeviceDesc {
    std::filesystem::path shader_dir;  // where <name>.metallib / <name>.spv live
    std::uint32_t frames_in_flight = 3;  // 1..kMaxFramesInFlight; CPU may run this far ahead
    bool validation = false;           // backend debug layers where available
};

struct SwapchainDesc {
    // Metal: CAMetalLayer*. Vulkan: VkSurfaceKHR (cast to void*).
    void* native_surface = nullptr;
    std::uint32_t width = 0;  // pixels
    std::uint32_t height = 0;
    float content_scale = 1.0f;          // pixels per point (Retina = 2)
    Format format = Format::BGRA8Srgb;   // shaders write linear color; the hardware encodes sRGB
    bool vsync = true;                   // present on vertical blank (paces the frame loop)
    bool allow_readback = false;         // swapchain textures may be copied (screenshots)
};

struct DeviceInfo {
    std::string_view backend;     // "Metal", "Vulkan"
    std::string_view device_name;
    bool unified_memory = false;
};

class Device {
public:
    virtual ~Device() = default;

    virtual DeviceInfo info() const = 0;
    virtual std::uint32_t frames_in_flight() const = 0;
    virtual std::size_t uniform_buffer_alignment() const = 0;

    // ---- Resources (load time; these may allocate and block) -----------------------------
    // Creation failures log the reason and return an invalid handle. destroy() may be
    // called at any time: the backend keeps the object alive until frames in flight that
    // use it have completed.
    virtual BufferHandle create_buffer(const BufferDesc& desc, const void* initial_data = nullptr) = 0;
    virtual TextureHandle create_texture(const TextureDesc& desc, std::span<const TextureMipData> initial_data = {}) = 0;
    virtual SamplerHandle create_sampler(const SamplerDesc& desc) = 0;
    // Loads <shader_dir>/<name>.<backend extension>. Metal falls back to compiling
    // <name>.metal (with a warning) when the .metallib is missing.
    virtual ShaderLibraryHandle load_shader_library(std::string_view name) = 0;
    virtual GraphicsPipelineHandle create_graphics_pipeline(const GraphicsPipelineDesc& desc) = 0;

    virtual void destroy(BufferHandle handle) = 0;
    virtual void destroy(TextureHandle handle) = 0;
    virtual void destroy(SamplerHandle handle) = 0;
    virtual void destroy(ShaderLibraryHandle handle) = 0;
    virtual void destroy(GraphicsPipelineHandle handle) = 0;

    // Persistent CPU pointer to an Upload or Readback buffer; nullptr for GpuOnly.
    virtual void* mapped_data(BufferHandle handle) = 0;

    // ---- Swapchain (one per device) ------------------------------------------------------
    virtual bool create_swapchain(const SwapchainDesc& desc) = 0;
    // Call when the window's pixel size changes. Cheap; no GPU wait.
    virtual void resize_swapchain(std::uint32_t width, std::uint32_t height, float content_scale) = 0;
    virtual Format swapchain_format() const = 0;

    // ---- Frame -----------------------------------------------------------------------------
    // begin_frame() blocks until the GPU has finished the frame that last used this frame
    // slot (frames_in_flight() frames ago), then returns the frame's command list.
    // After it returns, per-frame Upload memory for frame_index() may be rewritten.
    virtual CommandList& begin_frame() = 0;
    virtual std::uint32_t frame_index() const = 0;  // 0 .. frames_in_flight() - 1

    // Next swapchain texture, in Undefined state. Blocks until the display releases one
    // (this, together with vsync, paces the loop). Call it as late as possible in the
    // frame. Returns an invalid handle when no image is available (minimized window): skip
    // the passes that target it. The handle is valid until end_frame().
    virtual TextureHandle acquire_swapchain_texture() = 0;
    virtual std::uint32_t swapchain_width() const = 0;
    virtual std::uint32_t swapchain_height() const = 0;

    // Submits the frame's commands and presents the acquired swapchain texture.
    virtual void end_frame() = 0;

    // Blocks until all submitted GPU work has finished (load time, readback, shutdown).
    virtual void wait_idle() = 0;

    // GPU execution time of the most recent completed frame in milliseconds, or a negative
    // value if not known yet.
    virtual double last_gpu_frame_ms() const = 0;
};

// Creates the native backend for this platform (Metal on Apple). Returns nullptr and logs
// the reason on failure.
std::unique_ptr<Device> create_device(const DeviceDesc& desc);

}  // namespace engine::rhi
