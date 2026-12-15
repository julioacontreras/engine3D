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
//   begin_render_pass() and begin_compute_pass(): set it inside each pass, after the
//   pipeline.
// - Copies, mip generation and barriers are recorded outside render and compute passes.
// - Compute passes: dispatches inside one pass may run concurrently on Vulkan unless a
//   barrier separates them, and barriers are only legal outside passes, so put dependent
//   dispatches (write, then read) in separate compute passes with a barrier between.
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
    // Binds a texture (or view) for shader writes (RWTexture*). Compute passes only. The
    // texture needs TextureUsage::Storage and must be in ShaderWrite state.
    virtual void set_storage_texture(std::uint32_t slot, TextureHandle texture) = 0;
    // Dynamic depth bias for pipelines created with depth_bias = true. In API units:
    // `constant` is in units of the minimum resolvable depth difference, `slope` scales
    // the polygon's depth slope. With reverse Z, pushing depth away from the viewer (or
    // light) needs negative values.
    virtual void set_depth_bias(float constant, float slope, float clamp) = 0;

    virtual void draw(std::uint32_t vertex_count, std::uint32_t instance_count = 1, std::uint32_t first_vertex = 0,
                      std::uint32_t first_instance = 0) = 0;
    virtual void draw_indexed(std::uint32_t index_count, std::uint32_t instance_count = 1,
                              std::uint32_t first_index = 0, std::int32_t vertex_offset = 0,
                              std::uint32_t first_instance = 0) = 0;
    // Indexed draw whose arguments the GPU reads from `args` at `offset` (a multiple of 4):
    // DrawIndexedIndirectArgs, written by the CPU or by a compute shader (GPU culling).
    // `args` needs BufferUsage::Indirect and, when a shader wrote it, a buffer_barrier()
    // ShaderWrite -> IndirectArgument first. first_index is relative to the bound index
    // buffer's offset. Metal: drawIndexedPrimitives:...indirectBuffer:indirectBufferOffset:
    // (MTLDrawIndexedPrimitivesIndirectArguments has the same layout). Vulkan:
    // vkCmdDrawIndexedIndirect(drawCount 1). (Merging consecutive draws that share all
    // bindings into one vkCmdDrawIndexedIndirectCount is not done.)
    virtual void draw_indexed_indirect(BufferHandle args, std::size_t offset) = 0;
    // Non-indexed draw whose arguments the GPU reads from `args` at `offset` (a multiple of 4):
    // DrawIndirectArgs, same rules as draw_indexed_indirect. Metal: drawPrimitives:indirectBuffer:
    // (MTLDrawPrimitivesIndirectArguments). Vulkan: vkCmdDrawIndirect (drawCount 1). Used by the
    // virtual geometry, whose vertex shaders fetch their vertices themselves (README "Virtual geometry").
    virtual void draw_indirect(BufferHandle args, std::size_t offset) = 0;

    // Binds a storage buffer (StructuredBuffer / RWStructuredBuffer) range at slot
    // kFirstStorageBufferSlot..kMaxStorageBufferSlots-1, visible to every stage of render
    // passes, or to the dispatches of compute passes. `offset` must be a multiple of
    // Device::uniform_buffer_alignment(). The buffer needs BufferUsage::Storage.
    // Metal: set{Vertex,Fragment,}Buffer at index `slot`. Vulkan: a push descriptor of type
    // STORAGE_BUFFER at binding 64 + slot.
    virtual void set_storage_buffer(std::uint32_t slot, BufferHandle buffer, std::size_t offset) = 0;

    // ---- Compute ------------------------------------------------------------------------
    // Metal: one MTLComputeCommandEncoder per pass. Vulkan: no pass object; bindings are
    // pushed with vkCmdPushDescriptorSetKHR on the compute bind point.
    // `timing_slot`: see RenderPassDesc::timing_slot (frame command lists only).
    virtual void begin_compute_pass(std::string_view label, std::uint32_t timing_slot = kNoTiming) = 0;
    virtual void end_compute_pass() = 0;
    virtual void set_compute_pipeline(ComputePipelineHandle pipeline) = 0;
    // Dispatches thread groups (not threads); the group size is the pipeline's.
    virtual void dispatch(std::uint32_t groups_x, std::uint32_t groups_y = 1, std::uint32_t groups_z = 1) = 0;
    // Dispatch whose thread group counts (3 x uint32: x, y, z) the GPU reads from `args` at
    // `offset` (a multiple of 4), e.g. written by an earlier compute pass. `args` needs
    // BufferUsage::Indirect and, when a shader wrote it, a buffer_barrier() ShaderWrite ->
    // IndirectArgument first. Metal: dispatchThreadgroupsWithIndirectBuffer:
    // indirectBufferOffset:threadsPerThreadgroup:. Vulkan: vkCmdDispatchIndirect
    // (VkDispatchIndirectCommand has the same layout).
    virtual void dispatch_indirect(BufferHandle args, std::size_t offset) = 0;

    // Fills mips 1..n-1 of every layer from mip 0 with a box filter. Outside passes; the
    // texture must be in CopyDst state and is left in CopyDst state.
    // Metal: generateMipmapsForTexture. Vulkan: a vkCmdBlitImage chain with barriers.
    virtual void generate_mips(TextureHandle texture) = 0;

    // Declares that `texture` moves from `before` to `after`. Outside passes only.
    virtual void barrier(TextureHandle texture, ResourceState before, ResourceState after) = 0;
    // Buffer hazard between passes: ShaderWrite (compute writes, atomics), ShaderRead,
    // IndirectArgument, CopyDst. Outside passes only. Metal tracks buffer hazards itself
    // (no-op). Vulkan: vkCmdPipelineBarrier2 with a VkBufferMemoryBarrier2 (e.g. compute
    // SHADER_WRITE -> DRAW_INDIRECT INDIRECT_COMMAND_READ | VERTEX_SHADER SHADER_READ).
    virtual void buffer_barrier(BufferHandle buffer, ResourceState before, ResourceState after) = 0;

    // Copies mip 0 of a 2D texture into a Readback buffer, rows `row_pitch` bytes apart
    // (row_pitch must be a multiple of 256). The texture must be in CopySrc state and have
    // been created readable (the swapchain needs SwapchainDesc::allow_readback).
    virtual void copy_texture_to_buffer(TextureHandle src, BufferHandle dst, std::size_t dst_offset,
                                        std::size_t row_pitch) = 0;

    // ---- Copies from staging memory (uploads) ----------------------------------------------
    // Outside passes. `src` is an Upload buffer, or for copy_buffer() also a GpuOnly buffer
    // with BufferUsage::CopySrc (GPU to GPU: the ray tracing scene's combined geometry,
    // frame command lists). Offsets must be multiples of 256 bytes
    // (covers Metal's pixel-size rule and Vulkan's optimalBufferCopyOffsetAlignment).
    // Metal: one MTLBlitCommandEncoder is kept open across consecutive copies.
    // Vulkan: vkCmdCopyBuffer / vkCmdCopyBufferToImage (legal on a transfer queue).
    virtual void copy_buffer(BufferHandle src, std::size_t src_offset, BufferHandle dst, std::size_t dst_offset,
                             std::size_t size) = 0;
    // Copies rows [y, y + height) of mip `mip`, array layer `layer` of `dst` from `src`,
    // `row_pitch` bytes between rows of texels (rows of blocks for compressed formats; `y`
    // and `height` are then multiples of the block height, except a last band that ends at
    // the mip's height). The texture must be in CopyDst state.
    virtual void copy_buffer_to_texture(BufferHandle src, std::size_t src_offset, std::size_t row_pitch,
                                        TextureHandle dst, std::uint32_t mip, std::uint32_t layer, std::uint32_t y,
                                        std::uint32_t height) = 0;

    // ---- Temporal upscaling -------------------------------------------------------------
    // Runs `upscaler` on the given inputs (see UpscaleParams for states and usage). Outside
    // passes. Metal: sets the MTLFXTemporalScaler's textures and parameters and encodes it
    // into the frame's command buffer. Vulkan: FidelityFX FSR is not integrated yet (the
    // plan: ffxFsr*ContextDispatch on the frame's VkCommandBuffer); temporal_upscaler() is
    // None, create_upscaler() fails and upscale() does nothing.
    virtual void upscale(UpscalerHandle upscaler, const UpscaleParams& params) = 0;

    // ---- Ray tracing (Phase 10a; Device::supports_ray_tracing()) ---------------------------
    // Builds a bottom-level structure from the geometry it was created with (vertex and
    // index buffers filled by earlier commands of this list or earlier submissions). Outside
    // passes. Metal: an MTLAccelerationStructureCommandEncoder build with the structure's own
    // scratch buffer (released once recorded: the command buffer keeps it alive). Vulkan:
    // vkCmdBuildAccelerationStructuresKHR, then a barrier ACCELERATION_STRUCTURE_WRITE ->
    // ACCELERATION_STRUCTURE_READ for the ray queries that read it.
    virtual void build_bottom_level(AccelerationStructureHandle blas) = 0;
    // Rebuilds a top-level structure from `instances` (at most its max_instances; the CPU
    // writes them into the structure's instance region of this frame in flight). Outside
    // passes; frame command lists only. Instances that reference a missing bottom-level
    // structure are dropped. Metal: the instance descriptors (user id type) and a build
    // with the structure's scratch buffer; the next frame's build waits for this frame's
    // readers (hazard tracking). Vulkan: VkAccelerationStructureInstanceKHR in a
    // host-visible buffer, vkCmdBuildAccelerationStructuresKHR and a barrier.
    virtual void build_top_level(AccelerationStructureHandle tlas, std::span<const RayTracingInstance> instances) = 0;
    // Binds a top-level structure for the ray queries of the current compute pass at a
    // storage buffer slot (kFirstStorageBufferSlot..; Slang RaytracingAccelerationStructure
    // at register(tN, space1)). Metal: setAccelerationStructure:atBufferIndex: plus
    // useResources: of its bottom-level structures. Vulkan: a push descriptor of type
    // ACCELERATION_STRUCTURE_KHR at binding 64 + slot.
    virtual void set_acceleration_structure(std::uint32_t slot, AccelerationStructureHandle tlas) = 0;

    // Labels for GPU captures (Xcode, RenderDoc). `name` must outlive the call only.
    virtual void push_debug_group(std::string_view name) = 0;
    virtual void pop_debug_group() = 0;
};

// Arguments of draw_indexed_indirect (20 bytes, 4-byte aligned): the layout of both
// MTLDrawIndexedPrimitivesIndirectArguments and VkDrawIndexedIndirectCommand.
struct DrawIndexedIndirectArgs {
    std::uint32_t index_count = 0;
    std::uint32_t instance_count = 0;
    std::uint32_t first_index = 0;
    std::int32_t vertex_offset = 0;
    std::uint32_t first_instance = 0;
};
static_assert(sizeof(DrawIndexedIndirectArgs) == 20);

// Arguments of draw_indirect (16 bytes): MTLDrawPrimitivesIndirectArguments and VkDrawIndirectCommand.
struct DrawIndirectArgs {
    std::uint32_t vertex_count = 0;
    std::uint32_t instance_count = 0;
    std::uint32_t first_vertex = 0;
    std::uint32_t first_instance = 0;
};
static_assert(sizeof(DrawIndirectArgs) == 16);

// Graphics API behind the RHI. Default: Metal on Apple, Vulkan elsewhere; the ENGINE_BACKEND
// environment variable (metal | vulkan) overrides Default (resolve_backend()). Vulkan on Apple
// runs through MoltenVK (development and testing only: no hardware ray tracing there).
enum class Backend : std::uint8_t { Default, Metal, Vulkan };

std::string_view backend_name(Backend backend);  // "default", "metal", "vulkan"
// "metal" / "vulkan" (case-insensitive); Default for anything else, with `ok` false.
Backend parse_backend(std::string_view text, bool* ok = nullptr);
// True when this build contains the backend (Vulkan: ENGINE_ENABLE_VULKAN).
bool backend_available(Backend backend);
// Default -> ENGINE_BACKEND if set and valid, else the platform default. Never returns Default.
Backend resolve_backend(Backend requested);

struct DeviceDesc {
    std::filesystem::path shader_dir;  // where <name>.metallib / <name>.spv live
    Backend backend = Backend::Default;
    std::uint32_t frames_in_flight = 3;  // 1..kMaxFramesInFlight; CPU may run this far ahead
    bool validation = false;           // backend debug layers where available
};

struct SwapchainDesc {
    // Metal: CAMetalLayer*. Vulkan: a VkSurfaceKHR (cast to void*) created for the device's
    // instance, or nullptr with create_surface set (the usual way: the window system creates the
    // surface once the device's VkInstance exists).
    // nullptr = offscreen swapchain (headless runs): one render target of width x height per
    // frame in flight; acquire returns the frame slot's texture, end_frame presents nothing,
    // and only the frame slots pace the loop (vsync is ignored). The textures can always be
    // read back. Metal: private MTLTextures. Vulkan: VkImages (COLOR_ATTACHMENT |
    // TRANSFER_SRC); the Present state maps to COLOR_ATTACHMENT_OPTIMAL (nothing presents).
    void* native_surface = nullptr;
    // Vulkan: creates the window's VkSurfaceKHR for `instance` (a VkInstance) and returns it
    // (0 on failure); see platform/Window::create_vulkan_surface. Metal ignores it. Offscreen
    // when both this and native_surface are null.
    std::uint64_t (*create_surface)(void* context, void* instance) = nullptr;
    void* surface_context = nullptr;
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
    //
    // Thread safety: load_shader_library(), load_shader_library_file(),
    // create_graphics_pipeline(), create_compute_pipeline() and destroy() of shader
    // libraries and pipelines may be called from any thread, concurrently with frame
    // recording (shader hot reload compiles on a worker thread and swaps the handles on
    // the render thread between frames). Every other creation function is render-thread
    // only. Metal: the shader/pipeline pools are guarded by a mutex that is never held
    // during compilation. Vulkan: vkCreate*Pipelines and vkCreateShaderModule are
    // thread-safe per device (the VkPipelineCache is internally synchronized); the pools
    // need the same mutex, and destroyed pipelines go to the per-frame deletion queue.
    //
    // Loads <shader_dir>/<name>.<backend extension>. Metal falls back to compiling
    // <name>.metal (with a warning) when the .metallib is missing.
    virtual ShaderLibraryHandle load_shader_library(std::string_view name) = 0;
    // Loads a compiled shader library from an explicit file (shader hot reload). Metal:
    // a .metallib, or .metal source compiled by the Metal framework; Vulkan: a .spv.
    // Blocks for the compile: call it from a worker thread when the frame loop runs.
    virtual ShaderLibraryHandle load_shader_library_file(const std::filesystem::path& path) = 0;
    virtual GraphicsPipelineHandle create_graphics_pipeline(const GraphicsPipelineDesc& desc) = 0;
    virtual ComputePipelineHandle create_compute_pipeline(const ComputePipelineDesc& desc) = 0;
    // A view of part of an existing texture (see TextureViewDesc).
    virtual TextureHandle create_texture_view(const TextureViewDesc& desc) = 0;

    // ---- Placed resources (memory aliasing; load or resize time) ---------------------------
    // A heap holds textures created with TextureDesc::heap; textures placed at overlapping
    // ranges share memory (the render graph aliases transient targets whose lifetimes do
    // not overlap). False when the backend cannot place resources: callers then create
    // each texture in its own allocation.
    // Metal: MTLHeap of type Placement, private storage, hazardTrackingMode Tracked, so
    // Metal orders every access to the heap's resources itself (dependencies at heap
    // granularity), which also covers aliasing hazards. Vulkan: one DEVICE_LOCAL VMA
    // allocation and vmaBindImageMemory2 at the offset; the first barrier of each placed
    // image has oldLayout UNDEFINED and must wait for all earlier work on the memory
    // (srcStageMask ALL_COMMANDS, srcAccessMask MEMORY_WRITE), which barrier() does for any
    // transition from ResourceState::Undefined.
    virtual bool supports_placed_resources() const = 0;
    virtual MemoryRequirements texture_memory_requirements(const TextureDesc& desc) const = 0;
    virtual HeapHandle create_heap(const HeapDesc& desc) = 0;
    // Destroy the heap's textures first.
    virtual void destroy(HeapHandle handle) = 0;

    virtual void destroy(BufferHandle handle) = 0;
    virtual void destroy(TextureHandle handle) = 0;
    virtual void destroy(SamplerHandle handle) = 0;
    virtual void destroy(ShaderLibraryHandle handle) = 0;
    virtual void destroy(GraphicsPipelineHandle handle) = 0;
    virtual void destroy(ComputePipelineHandle handle) = 0;
    virtual void destroy(UpscalerHandle handle) = 0;

    // ---- Temporal upscaler (load or resize time) -------------------------------------------
    // Which temporal upscaler this device offers (None when the GPU or OS lacks one).
    virtual UpscalerKind temporal_upscaler() const = 0;
    // Creates the upscaler's internal state for one input/output size. May compile
    // pipelines and block (MetalFX is created with synchronous initialization so the first
    // frames do not run a slower interim upscaler). Returns an invalid handle and logs the
    // reason when unsupported (sizes out of range, formats).
    virtual UpscalerHandle create_upscaler(const UpscalerDesc& desc) = 0;

    // ---- Ray tracing (Phase 10a; load time) -----------------------------------------------
    // Inline ray queries in compute shaders and acceleration structures. Metal:
    // MTLDevice.supportsRaytracing (Apple silicon; hardware-accelerated from M3). Vulkan:
    // VK_KHR_acceleration_structure + VK_KHR_ray_query (not on CPU implementations unless
    // ENGINE_VULKAN_RAY_TRACING=1: README "Vulkan backend"). When false the create functions
    // return invalid handles and renderers fall back (light probes are off).
    virtual bool supports_ray_tracing() const = 0;
    // Sizes and allocates a bottom-level structure (and its build scratch) for `desc`'s
    // geometry; build it with CommandList::build_bottom_level(). The geometry's buffers must
    // stay alive until the build has run. Invalid handle on failure (logged).
    virtual AccelerationStructureHandle create_bottom_level(const BottomLevelDesc& desc) = 0;
    // A top-level structure for up to desc.max_instances instances of the listed bottom-level
    // structures (which must outlive it); built with CommandList::build_top_level().
    virtual AccelerationStructureHandle create_top_level(const TopLevelDesc& desc) = 0;
    // Bytes of a structure (statistics).
    virtual std::uint64_t acceleration_structure_bytes(AccelerationStructureHandle handle) const = 0;
    virtual void destroy(AccelerationStructureHandle handle) = 0;

    // True when `format` can be created as a sampled texture on this device.
    virtual bool supports_format(Format format) const = 0;

    // Bytes of GPU memory the device currently has allocated for this process (Metal:
    // MTLDevice.currentAllocatedSize; Vulkan: the sum of VK_EXT_memory_budget heap usage).
    virtual std::uint64_t allocated_memory_bytes() const = 0;

    // ---- Load-time GPU work ----------------------------------------------------------------
    // Records GPU work outside the frame loop (environment map precomputation, mip
    // generation). begin_immediate() returns a command list separate from the frame's;
    // submit_immediate() submits it and blocks until the GPU has finished, returning false
    // if the GPU reported an error. Never call these from the frame loop.
    // Vulkan: a dedicated command pool and fence.
    virtual CommandList& begin_immediate() = 0;
    // `gpu_ms` (optional) receives the GPU execution time of the submitted work.
    virtual bool submit_immediate(double* gpu_ms = nullptr) = 0;

    // ---- Background GPU work (asynchronous uploads and precomputation) ----------------------
    // A second queue whose work the frame loop never waits for: staging copies of scene
    // uploads and the IBL precomputation run here while frames keep rendering. One
    // background command list at a time, recorded on the render thread between frames.
    // submit_background() returns a ticket (increasing from 1; 0 = nothing was recorded or
    // the submit failed) and does not block. Resources written by background work may be
    // used by frames only after background_complete(ticket) returned true (there is no GPU
    // dependency between the queues; the CPU observes completion first, so no cross-queue
    // synchronization is needed). destroy() of a resource that submitted background work
    // still uses is legal, as for frames.
    // Metal: a second MTLCommandQueue; completion is the command buffer's status, polled.
    // Vulkan: a second VkQueue of the graphics family (blits and compute are needed, and the
    // same family needs no queue-family ownership transfers), else a queue of another
    // graphics + compute family with every resource created CONCURRENT between the two
    // families (MoltenVK exposes four families of one queue each), a command pool per
    // in-flight submit, and a timeline semaphore signalled with the ticket (polled with
    // vkGetSemaphoreCounterValue, waited with vkWaitSemaphores). Each frame submit also waits
    // on the timeline for the tickets the CPU has seen complete (free, and it makes the
    // ordering explicit to validation). A device without a second queue submits to the main
    // queue in order (still non-blocking).
    virtual CommandList& begin_background() = 0;
    virtual std::uint64_t submit_background() = 0;
    // Non-blocking: true when the ticket's work finished (or failed: see the log).
    virtual bool background_complete(std::uint64_t ticket) = 0;
    // Blocks until `ticket` finished (synchronous loads, shutdown).
    virtual void wait_background(std::uint64_t ticket) = 0;
    // GPU execution time of a completed background submission, negative if unknown (the
    // device remembers the last 16).
    virtual double background_gpu_ms(std::uint64_t ticket) const = 0;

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
    // frame. Returns an invalid handle when no image is available within the backend's
    // bounded wait (see swapchain_visible()): skip the passes that target it and end the
    // frame (nothing is presented). The handle is valid until end_frame().
    virtual TextureHandle acquire_swapchain_texture() = 0;
    // acquire_swapchain_texture() waits a bounded time (Metal: 100 ms) and returns an invalid
    // handle past it. False while such a request is still unanswered: the OS is not handing
    // out swapchain images (window covered, on another Space or minimized; Metal's own wait
    // would block up to 1 s per drawable). Check before begin_frame() and skip the frame
    // without recording; true again once an image is available. Always true offscreen.
    virtual bool swapchain_visible() = 0;
    virtual std::uint32_t swapchain_width() const = 0;
    virtual std::uint32_t swapchain_height() const = 0;

    // Submits the frame's commands and presents the acquired swapchain texture.
    virtual void end_frame() = 0;

    // Minimum time between the presentation of the previous frame and this one, in seconds,
    // for frames presented from now on; 0 = the next vertical blank (plain vsync). Set it to
    // a multiple of the refresh period (minus a little slack) to present at a steady divisor
    // of the display rate, e.g. 60 Hz on a 120 Hz display (README "Present rate"). Ignored
    // without vsync and offscreen. Metal: presentDrawable:afterMinimumDuration:. Vulkan:
    // CPU-side pacing before vkQueuePresentKHR (FIFO): the present waits until the duration
    // has passed since the previous one (VK_EXT_present_timing is not used yet).
    virtual void set_present_min_duration(double seconds) = 0;

    // Development (ENGINE_FRAME_LOG): when presented frames actually appeared on screen. After
    // enable_present_log(), present_log_id() right after end_frame() names that frame and
    // presented_seconds(id) gives the time it appeared on screen (seconds on the display's clock;
    // only differences are meaningful), 0 if the OS never showed it, negative while not known yet
    // (the last ~500 frames are kept) or when the backend does not report it. Metal:
    // MTLDrawable presentedTime. Vulkan and offscreen: not reported.
    virtual void enable_present_log() {}
    virtual std::uint64_t present_log_id() const { return 0; }
    virtual double presented_seconds(std::uint64_t /*id*/) const { return -1.0; }

    // Blocks until all submitted GPU work has finished (load time, readback, shutdown).
    virtual void wait_idle() = 0;

    // GPU execution time of the most recent completed frame in milliseconds, or a negative
    // value if not known yet.
    virtual double last_gpu_frame_ms() const = 0;
    // GPU cost of that frame without the overlap with the previous one: the smaller of its
    // duration and the time between the previous frame's end and its end. When the GPU is
    // behind, consecutive frames overlap and the duration overstates the cost (headless
    // Sponza: 10.3 ms duration, 7.35 ms per frame); this is what a present-rate decision
    // needs. Negative if not known yet. Vulkan: the same from the frame's timestamp queries.
    virtual double last_gpu_frame_busy_ms() const = 0;

    // Per-pass GPU times (ms) of the most recent completed frame, indexed by timing slot;
    // negative for slots that frame did not time. Times are exclusive: passes overlap on
    // tile-based GPUs, so each pass is charged from the end of the previously finishing
    // timed pass to its own end, and the times add up to the frame. Metal: counter sample buffers sampled
    // at stage boundaries (start of vertex to end of fragment work, or encoder start/end
    // for compute), resolved into a per-frame buffer on the GPU. Vulkan: a timestamp
    // query pool per frame, vkCmdWriteTimestamp2 around each pass, read after the frame
    // fence (the same exclusive accounting). Returns false when the device cannot time passes.
    virtual bool read_pass_timings(std::span<double, kMaxTimedPasses> out_ms) const = 0;
};

// Creates the backend desc.backend selects (resolve_backend()). Returns nullptr and logs the
// reason on failure.
std::unique_ptr<Device> create_device(const DeviceDesc& desc);

}  // namespace engine::rhi
