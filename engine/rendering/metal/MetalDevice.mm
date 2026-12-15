// Metal backend for the RHI (rendering/rhi/Device.h). Objective-C++ with ARC.
//
// Mapping (see engine/rendering/README.md for the full rationale):
// - Handles index HandlePools of small structs that hold strong ARC references.
// - Frames in flight: a MTLSharedEvent signalled with the frame number at the end of each
//   frame's command buffer; begin_frame() waits for frame N - frames_in_flight.
// - Swapchain: CAMetalLayer with displaySyncEnabled (vsync) and 3 drawables. The current
//   drawable's texture lives in a reserved texture slot for the duration of the frame.
//   Offscreen (headless, SwapchainDesc::native_surface == nullptr): one private render
//   target per frame in flight takes the drawable's place; nothing is presented.
// - Bindings: uniform slot N -> [[buffer(N)]], texture slot N -> [[texture(N)]], sampler
//   slot N -> [[sampler(N)]], bound to both the vertex and fragment stage. Vertex buffer
//   slot N -> [[buffer(30 - N)]] so it never collides with uniform slots.
// - Storage texture slot N -> [[texture(N)]] (one MSL texture index space; see Types.h).
// - Compute passes are MTLComputeCommandEncoders with serial dispatch; the thread group
//   size comes from ComputePipelineDesc at dispatch time.
// - Pass timing: one MTLCounterSampleBuffer (timestamp counter set, sampled at stage
//   boundaries, shared storage) per frame in flight. begin_frame() resolves it on the CPU
//   once that frame has completed. (A GPU resolve blit at the end of the frame is not
//   ordered after the last pass's fragment-stage counter writes: it read stale values.)
//   resolveCounterRange returns an autoreleased NSData, a small framework allocation per
//   frame like the command buffer and encoders.
// - Barriers are no-ops: resources use Metal's automatic hazard tracking.
// - Destruction is immediate: command buffers retain the resources they reference, so
//   releasing our reference while a frame is in flight is safe.
// - Thread safety (shader hot reload): the shader library and pipeline pools are guarded
//   by shader_mutex_, held only around pool access, never during Metal compilation. The
//   command list looks pipelines up under the same mutex (uncontended: tens of ns).
// - Background work (scene uploads, IBL precomputation): a second MTLCommandQueue. Its
//   command buffers are kept in a 16-entry ring; completion is polled from their status
//   (no completion handlers, so nothing is allocated per submit beyond the command buffer).
//   Consecutive copies share one blit encoder.
// - Temporal upscaling: MTLFXTemporalScaler, created with synchronous initialization;
//   upscale() encodes it into the frame's command buffer between passes.

#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#import <QuartzCore/CAMetalLayer.h>

#include <pthread/qos.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "core/Log.h"
#include "core/Profiler.h"
#include "platform/FileSystem.h"
#include "rendering/rhi/Device.h"
#include "rendering/rhi/HandlePool.h"

namespace engine::rhi {
namespace {

constexpr NSUInteger kVertexBufferIndexBase = 30;  // vertex buffer slot N -> buffer(30 - N)
constexpr std::size_t kUniformAlignment = 256;
constexpr std::uint64_t kFrameWaitTimeoutMs = 2000;
// The longest the main thread waits for a drawable. Waits of one or two refresh periods
// (plus a slow GPU frame) are how vsync paces the loop; past this the window is not being
// composited (covered, on another Space, minimized) and nextDrawable may block for its full
// 1 s timeout, so the frame is not presented and frames are skipped until a drawable comes.
constexpr auto kDrawableWaitTimeout = std::chrono::milliseconds(100);

// ---- Conversions --------------------------------------------------------------------------

MTLPixelFormat to_mtl_pixel(Format f) {
    switch (f) {
        case Format::R8Unorm: return MTLPixelFormatR8Unorm;
        case Format::RG8Unorm: return MTLPixelFormatRG8Unorm;
        case Format::RGBA8Unorm: return MTLPixelFormatRGBA8Unorm;
        case Format::RGBA8Srgb: return MTLPixelFormatRGBA8Unorm_sRGB;
        case Format::BGRA8Unorm: return MTLPixelFormatBGRA8Unorm;
        case Format::BGRA8Srgb: return MTLPixelFormatBGRA8Unorm_sRGB;
        case Format::R16Float: return MTLPixelFormatR16Float;
        case Format::RG16Float: return MTLPixelFormatRG16Float;
        case Format::RGBA16Float: return MTLPixelFormatRGBA16Float;
        case Format::RG11B10Float: return MTLPixelFormatRG11B10Float;
        case Format::RGB9E5Float: return MTLPixelFormatRGB9E5Float;
        case Format::BC7Unorm: return MTLPixelFormatBC7_RGBAUnorm;
        case Format::BC6HUfloat: return MTLPixelFormatBC6H_RGBUfloat;
        case Format::BC7Srgb: return MTLPixelFormatBC7_RGBAUnorm_sRGB;
        case Format::ASTC4x4Unorm: return MTLPixelFormatASTC_4x4_LDR;
        case Format::ASTC4x4Srgb: return MTLPixelFormatASTC_4x4_sRGB;
        case Format::R32Float: return MTLPixelFormatR32Float;
        case Format::R32Uint: return MTLPixelFormatR32Uint;
        case Format::RG32Float: return MTLPixelFormatRG32Float;
        case Format::RGBA32Float: return MTLPixelFormatRGBA32Float;
        case Format::D16Unorm: return MTLPixelFormatDepth16Unorm;
        case Format::D32Float: return MTLPixelFormatDepth32Float;
        case Format::RGB32Float:
        case Format::Undefined: break;
    }
    return MTLPixelFormatInvalid;
}

MTLVertexFormat to_mtl_vertex(Format f) {
    switch (f) {
        case Format::R32Float: return MTLVertexFormatFloat;
        case Format::RG32Float: return MTLVertexFormatFloat2;
        case Format::RGB32Float: return MTLVertexFormatFloat3;
        case Format::RGBA32Float: return MTLVertexFormatFloat4;
        case Format::RGBA8Unorm: return MTLVertexFormatUChar4Normalized;
        case Format::BGRA8Unorm: return MTLVertexFormatUChar4Normalized_BGRA;
        case Format::RG8Unorm: return MTLVertexFormatUChar2Normalized;
        case Format::R8Unorm: return MTLVertexFormatUCharNormalized;
        default: break;
    }
    return MTLVertexFormatInvalid;
}

MTLCompareFunction to_mtl(CompareOp op) {
    switch (op) {
        case CompareOp::Never: return MTLCompareFunctionNever;
        case CompareOp::Less: return MTLCompareFunctionLess;
        case CompareOp::LessEqual: return MTLCompareFunctionLessEqual;
        case CompareOp::Greater: return MTLCompareFunctionGreater;
        case CompareOp::GreaterEqual: return MTLCompareFunctionGreaterEqual;
        case CompareOp::Equal: return MTLCompareFunctionEqual;
        case CompareOp::NotEqual: return MTLCompareFunctionNotEqual;
        case CompareOp::Always: return MTLCompareFunctionAlways;
    }
    return MTLCompareFunctionAlways;
}

MTLBlendFactor to_mtl(BlendFactor f) {
    switch (f) {
        case BlendFactor::Zero: return MTLBlendFactorZero;
        case BlendFactor::One: return MTLBlendFactorOne;
        case BlendFactor::SrcColor: return MTLBlendFactorSourceColor;
        case BlendFactor::OneMinusSrcColor: return MTLBlendFactorOneMinusSourceColor;
        case BlendFactor::SrcAlpha: return MTLBlendFactorSourceAlpha;
        case BlendFactor::OneMinusSrcAlpha: return MTLBlendFactorOneMinusSourceAlpha;
        case BlendFactor::DstColor: return MTLBlendFactorDestinationColor;
        case BlendFactor::OneMinusDstColor: return MTLBlendFactorOneMinusDestinationColor;
        case BlendFactor::DstAlpha: return MTLBlendFactorDestinationAlpha;
        case BlendFactor::OneMinusDstAlpha: return MTLBlendFactorOneMinusDestinationAlpha;
    }
    return MTLBlendFactorOne;
}

MTLBlendOperation to_mtl(BlendOp op) {
    switch (op) {
        case BlendOp::Add: return MTLBlendOperationAdd;
        case BlendOp::Subtract: return MTLBlendOperationSubtract;
        case BlendOp::ReverseSubtract: return MTLBlendOperationReverseSubtract;
        case BlendOp::Min: return MTLBlendOperationMin;
        case BlendOp::Max: return MTLBlendOperationMax;
    }
    return MTLBlendOperationAdd;
}

MTLSamplerAddressMode to_mtl(AddressMode m) {
    switch (m) {
        case AddressMode::Repeat: return MTLSamplerAddressModeRepeat;
        case AddressMode::MirroredRepeat: return MTLSamplerAddressModeMirrorRepeat;
        case AddressMode::ClampToEdge: return MTLSamplerAddressModeClampToEdge;
    }
    return MTLSamplerAddressModeRepeat;
}

MTLPrimitiveType to_mtl(PrimitiveTopology t) {
    switch (t) {
        case PrimitiveTopology::TriangleList: return MTLPrimitiveTypeTriangle;
        case PrimitiveTopology::TriangleStrip: return MTLPrimitiveTypeTriangleStrip;
        case PrimitiveTopology::LineList: return MTLPrimitiveTypeLine;
        case PrimitiveTopology::PointList: return MTLPrimitiveTypePoint;
    }
    return MTLPrimitiveTypeTriangle;
}

MTLLoadAction to_mtl(LoadOp op) {
    switch (op) {
        case LoadOp::Load: return MTLLoadActionLoad;
        case LoadOp::Clear: return MTLLoadActionClear;
        case LoadOp::DontCare: return MTLLoadActionDontCare;
    }
    return MTLLoadActionDontCare;
}

MTLStoreAction to_mtl(StoreOp op) { return op == StoreOp::Store ? MTLStoreActionStore : MTLStoreActionDontCare; }

MTLTextureType to_mtl(TextureType t, std::uint32_t layers) {
    switch (t) {
        case TextureType::Texture2D: return MTLTextureType2D;
        case TextureType::Texture2DArray: return MTLTextureType2DArray;
        case TextureType::TextureCube: return layers > 6 ? MTLTextureTypeCubeArray : MTLTextureTypeCube;
        case TextureType::Texture3D: return MTLTextureType3D;
        case TextureType::TextureCubeArray: return MTLTextureTypeCubeArray;
    }
    return MTLTextureType2D;
}

NSString* to_ns(std::string_view s) {
    return [[NSString alloc] initWithBytes:s.data() length:s.size() encoding:NSUTF8StringEncoding];
}

// ---- Pool entries -------------------------------------------------------------------------

struct MetalBuffer {
    id<MTLBuffer> buffer = nil;
    MemoryType memory = MemoryType::GpuOnly;
    std::size_t size = 0;
};

struct MetalTexture {
    id<MTLTexture> texture = nil;
    TextureDesc desc;
};

struct MetalSampler {
    id<MTLSamplerState> sampler = nil;
};

struct MetalShaderLibrary {
    id<MTLLibrary> library = nil;
    std::string name;
};

struct MetalPipeline {
    id<MTLRenderPipelineState> state = nil;
    id<MTLDepthStencilState> depth = nil;
    MTLPrimitiveType primitive = MTLPrimitiveTypeTriangle;
    MTLCullMode cull = MTLCullModeBack;
    MTLWinding winding = MTLWindingCounterClockwise;
    bool depth_bias = false;
};

struct MetalComputePipeline {
    id<MTLComputePipelineState> state = nil;
    MTLSize thread_group_size = MTLSizeMake(1, 1, 1);
};

struct MetalHeap {
    id<MTLHeap> heap = nil;
};

struct MetalUpscaler {
    id<MTLFXTemporalScaler> scaler = nil;
    bool usage_error_logged = false;
};

// Ray tracing (Phase 10a). Bottom level: the primitive descriptor (kept for the build) and a
// scratch buffer released once the build is recorded. Top level: the instance descriptor (its
// instance count and buffer offset change per build), the bottom-level structures it may
// reference (also the resources useResources: makes resident), the instance descriptors (one
// region of max_instances per frame in flight, Shared memory) and the scratch buffer.
struct MetalAccelerationStructure {
    id<MTLAccelerationStructure> structure = nil;
    MTLAccelerationStructureDescriptor* descriptor = nil;
    id<MTLBuffer> scratch = nil;
    std::uint64_t bytes = 0;
    bool top_level = false;
    bool built = false;
    std::uint32_t max_instances = 0;
    id<MTLBuffer> instances = nil;
    std::vector<id<MTLAccelerationStructure>> bottom_levels;  // index = RayTracingInstance::blas_index
    std::vector<id<MTLResource>> resident;                    // non-nil entries of bottom_levels
};

class MetalDevice;

// ---- Command list -------------------------------------------------------------------------

class MetalCommandList final : public CommandList {
public:
    explicit MetalCommandList(MetalDevice& device);

    void begin(id<MTLCommandBuffer> cb, id<MTLCounterSampleBuffer> timing = nil) {
        cb_ = cb;
        debug_depth_ = 0;
        timing_ = timing;
        timed_mask_ = 0;
    }
    std::uint64_t timed_mask() const { return timed_mask_; }
    id<MTLCommandBuffer> command_buffer() const { return cb_; }
    // Ends any open encoder; the command buffer is then ready to commit.
    void finish();

    void begin_render_pass(const RenderPassDesc& desc) override;
    void end_render_pass() override;
    void set_pipeline(GraphicsPipelineHandle pipeline) override;
    void set_viewport(const Viewport& v) override;
    void set_scissor(const ScissorRect& s) override;
    void set_vertex_buffer(std::uint32_t slot, BufferHandle buffer, std::size_t offset) override;
    void set_index_buffer(BufferHandle buffer, IndexType type, std::size_t offset) override;
    void set_uniform_buffer(std::uint32_t slot, BufferHandle buffer, std::size_t offset) override;
    void set_texture(std::uint32_t slot, TextureHandle texture) override;
    void set_sampler(std::uint32_t slot, SamplerHandle sampler) override;
    void set_storage_texture(std::uint32_t slot, TextureHandle texture) override;
    void set_depth_bias(float constant, float slope, float clamp) override;
    void begin_compute_pass(std::string_view label, std::uint32_t timing_slot) override;
    void end_compute_pass() override;
    void set_compute_pipeline(ComputePipelineHandle pipeline) override;
    void dispatch(std::uint32_t x, std::uint32_t y, std::uint32_t z) override;
    void dispatch_indirect(BufferHandle args, std::size_t offset) override;
    void generate_mips(TextureHandle texture) override;
    void draw(std::uint32_t vertex_count, std::uint32_t instance_count, std::uint32_t first_vertex,
              std::uint32_t first_instance) override;
    void draw_indexed(std::uint32_t index_count, std::uint32_t instance_count, std::uint32_t first_index,
                      std::int32_t vertex_offset, std::uint32_t first_instance) override;
    void barrier(TextureHandle, ResourceState, ResourceState) override {}  // automatic hazard tracking
    void buffer_barrier(BufferHandle, ResourceState, ResourceState) override {}  // tracked buffers
    void draw_indexed_indirect(BufferHandle args, std::size_t offset) override;
    void draw_indirect(BufferHandle args, std::size_t offset) override;
    void set_storage_buffer(std::uint32_t slot, BufferHandle buffer, std::size_t offset) override;
    void upscale(UpscalerHandle upscaler, const UpscaleParams& params) override;
    void copy_texture_to_buffer(TextureHandle src, BufferHandle dst, std::size_t dst_offset,
                                std::size_t row_pitch) override;
    void copy_buffer(BufferHandle src, std::size_t src_offset, BufferHandle dst, std::size_t dst_offset,
                     std::size_t size) override;
    void copy_buffer_to_texture(BufferHandle src, std::size_t src_offset, std::size_t row_pitch, TextureHandle dst,
                                std::uint32_t mip, std::uint32_t layer, std::uint32_t y,
                                std::uint32_t height) override;
    void push_debug_group(std::string_view name) override;
    void pop_debug_group() override;
    void build_bottom_level(AccelerationStructureHandle blas) override;
    void build_top_level(AccelerationStructureHandle tlas, std::span<const RayTracingInstance> instances) override;
    void set_acceleration_structure(std::uint32_t slot, AccelerationStructureHandle tlas) override;
    void set_frame_slot(std::uint32_t slot) { frame_slot_ = slot; }

private:
    NSString* label(std::string_view s);
    std::uint32_t frame_slot_ = 0;  // frame in flight (top-level instance region)
    // The blit encoder shared by consecutive copies; any other command ends it.
    id<MTLBlitCommandEncoder> blit();
    void end_blit();

    MetalDevice& device_;
    id<MTLCommandBuffer> cb_ = nil;
    id<MTLBlitCommandEncoder> blit_ = nil;
    id<MTLRenderCommandEncoder> encoder_ = nil;
    id<MTLComputeCommandEncoder> compute_ = nil;
    MTLComputePassDescriptor* compute_desc_ = nil;  // reused for every compute pass
    id<MTLCounterSampleBuffer> timing_ = nil;     // nil: no pass timing this frame
    std::uint64_t timed_mask_ = 0;
    const MetalComputePipeline* compute_pipeline_ = nullptr;
    MTLRenderPassDescriptor* pass_desc_ = nil;  // reused for every pass
    const MetalPipeline* pipeline_ = nullptr;
    id<MTLBuffer> index_buffer_ = nil;
    std::size_t index_offset_ = 0;
    MTLIndexType index_type_ = MTLIndexTypeUInt32;
    std::uint32_t index_size_ = 4;

    // Debug group nesting: true = pushed on the current (render or compute) encoder,
    // false = on the command buffer.
    std::array<bool, 32> debug_on_encoder_{};
    std::uint32_t debug_depth_ = 0;

    // NSString cache for debug labels, keyed by the string_view (labels are string literals),
    // so recording does not allocate a new NSString per call.
    struct LabelEntry {
        const char* data = nullptr;
        std::size_t size = 0;
        NSString* string = nil;
    };
    std::array<LabelEntry, 64> labels_{};
};

// ---- Device -------------------------------------------------------------------------------

class MetalDevice final : public Device {
public:
    MetalDevice() : cmd_(*this), immediate_cmd_(*this), background_cmd_(*this) {}
    ~MetalDevice() override;

    bool init(const DeviceDesc& desc);

    DeviceInfo info() const override { return {"Metal", device_name_, unified_memory_}; }
    std::uint32_t frames_in_flight() const override { return frames_in_flight_; }
    std::size_t uniform_buffer_alignment() const override { return kUniformAlignment; }

    BufferHandle create_buffer(const BufferDesc& desc, const void* initial_data) override;
    TextureHandle create_texture(const TextureDesc& desc, std::span<const TextureMipData> initial_data) override;
    SamplerHandle create_sampler(const SamplerDesc& desc) override;
    ShaderLibraryHandle load_shader_library(std::string_view name) override;
    ShaderLibraryHandle load_shader_library_file(const std::filesystem::path& path) override;
    GraphicsPipelineHandle create_graphics_pipeline(const GraphicsPipelineDesc& desc) override;
    ComputePipelineHandle create_compute_pipeline(const ComputePipelineDesc& desc) override;
    TextureHandle create_texture_view(const TextureViewDesc& desc) override;

    void destroy(BufferHandle h) override { remove(buffers_, h); }
    void destroy(TextureHandle h) override {
        if (h == swapchain_texture_) return;  // owned by the swapchain
        remove(textures_, h);
    }
    void destroy(SamplerHandle h) override { remove(samplers_, h); }
    void destroy(ShaderLibraryHandle h) override {
        MetalShaderLibrary dead;
        std::lock_guard lock(shader_mutex_);
        libraries_.remove(h, dead);
    }
    void destroy(GraphicsPipelineHandle h) override {
        MetalPipeline dead;
        std::lock_guard lock(shader_mutex_);
        pipelines_.remove(h, dead);
    }
    void destroy(ComputePipelineHandle h) override {
        MetalComputePipeline dead;
        std::lock_guard lock(shader_mutex_);
        compute_pipelines_.remove(h, dead);
    }
    void destroy(UpscalerHandle h) override { remove(upscalers_, h); }
    bool supports_ray_tracing() const override { return ray_tracing_; }
    AccelerationStructureHandle create_bottom_level(const BottomLevelDesc& desc) override;
    AccelerationStructureHandle create_top_level(const TopLevelDesc& desc) override;
    std::uint64_t acceleration_structure_bytes(AccelerationStructureHandle h) const override {
        const MetalAccelerationStructure* a = acceleration_structures_.get(h);
        return a != nullptr ? a->bytes : 0;
    }
    void destroy(AccelerationStructureHandle h) override { remove(acceleration_structures_, h); }
    bool supports_placed_resources() const override { return true; }
    MemoryRequirements texture_memory_requirements(const TextureDesc& desc) const override;
    HeapHandle create_heap(const HeapDesc& desc) override;
    void destroy(HeapHandle h) override { remove(heaps_, h); }
    UpscalerKind temporal_upscaler() const override { return upscaler_kind_; }
    UpscalerHandle create_upscaler(const UpscalerDesc& desc) override;

    bool supports_format(Format format) const override;
    std::uint64_t allocated_memory_bytes() const override { return device_.currentAllocatedSize; }
    CommandList& begin_immediate() override;
    bool submit_immediate(double* gpu_ms) override;
    CommandList& begin_background() override;
    std::uint64_t submit_background() override;
    bool background_complete(std::uint64_t ticket) override;
    void wait_background(std::uint64_t ticket) override;
    double background_gpu_ms(std::uint64_t ticket) const override {
        if (ticket == 0 || ticket > background_completed_ || background_completed_ - ticket >= kBackgroundSlots) {
            return -1.0;
        }
        return background_ms_[ticket % kBackgroundSlots];
    }

    void* mapped_data(BufferHandle h) override {
        MetalBuffer* b = buffers_.get(h);
        if (b == nullptr || b->memory == MemoryType::GpuOnly) return nullptr;
        return [b->buffer contents];
    }

    bool create_swapchain(const SwapchainDesc& desc) override;
    void resize_swapchain(std::uint32_t width, std::uint32_t height, float content_scale) override;
    Format swapchain_format() const override { return swapchain_format_; }

    CommandList& begin_frame() override;
    void read_frame_gpu_time(id<MTLCommandBuffer> cb);
    std::uint32_t frame_index() const override { return frame_index_; }
    TextureHandle acquire_swapchain_texture() override;
    bool swapchain_visible() override;
    std::uint32_t swapchain_width() const override { return swapchain_width_; }
    std::uint32_t swapchain_height() const override { return swapchain_height_; }
    void end_frame() override;
    void wait_idle() override;
    double last_gpu_frame_ms() const override { return last_gpu_ms_; }
    double last_gpu_frame_busy_ms() const override { return last_gpu_busy_ms_; }
    void set_present_min_duration(double seconds) override { present_min_duration_ = std::max(seconds, 0.0); }
    void enable_present_log() override {
        if (!present_log_) present_log_ = std::make_shared<PresentLog>();
    }
    std::uint64_t present_log_id() const override { return present_log_ ? submitted_frames_ : 0; }
    double presented_seconds(std::uint64_t id) const override {
        if (!present_log_ || id == 0) return -1.0;
        const PresentLog::Entry& e = present_log_->entries[id % PresentLog::kSize];
        if (e.id.load(std::memory_order_acquire) != id) return -1.0;
        return e.seconds.load(std::memory_order_relaxed);
    }
    bool read_pass_timings(std::span<double, kMaxTimedPasses> out_ms) const override {
        for (std::size_t i = 0; i < kMaxTimedPasses; ++i) out_ms[i] = pass_ms_[i];
        return timing_supported_;
    }

    // Lookups for the command list.
    MetalBuffer* buffer(BufferHandle h) { return buffers_.get(h); }
    MetalTexture* texture(TextureHandle h) { return textures_.get(h); }
    MetalSampler* sampler(SamplerHandle h) { return samplers_.get(h); }
    // Slots never move (HandlePool), so the pointers stay valid after the lock is released
    // until the pipeline is destroyed, which only the render thread does between frames.
    MetalPipeline* pipeline(GraphicsPipelineHandle h) {
        std::lock_guard lock(shader_mutex_);
        return pipelines_.get(h);
    }
    MetalComputePipeline* compute_pipeline(ComputePipelineHandle h) {
        std::lock_guard lock(shader_mutex_);
        return compute_pipelines_.get(h);
    }
    MetalUpscaler* upscaler(UpscalerHandle h) { return upscalers_.get(h); }
    MetalAccelerationStructure* acceleration_structure(AccelerationStructureHandle h) {
        return acceleration_structures_.get(h);
    }
    std::uint32_t frames_in_flight_count() const { return frames_in_flight_; }

private:
    template <typename H, typename T>
    static void remove(HandlePool<H, T>& pool, H h) {
        T dead;
        pool.remove(h, dead);  // `dead` releases the Metal object when it goes out of scope
    }

    // Copies `bytes` into a private resource through a temporary shared staging buffer and
    // waits for completion. Load time only.
    bool upload_to_buffer(id<MTLBuffer> dst, const void* data, std::size_t size);
    bool upload_to_texture(id<MTLTexture> dst, const TextureDesc& desc, std::span<const TextureMipData> mips);

    id<MTLDevice> device_ = nil;
    id<MTLCommandQueue> queue_ = nil;
    id<MTLSharedEvent> frame_event_ = nil;
    std::string device_name_;
    bool unified_memory_ = false;
    std::filesystem::path shader_dir_;

    HandlePool<BufferHandle, MetalBuffer> buffers_;
    HandlePool<TextureHandle, MetalTexture> textures_;
    HandlePool<SamplerHandle, MetalSampler> samplers_;
    HandlePool<ShaderLibraryHandle, MetalShaderLibrary> libraries_;
    HandlePool<GraphicsPipelineHandle, MetalPipeline> pipelines_;
    HandlePool<ComputePipelineHandle, MetalComputePipeline> compute_pipelines_;
    HandlePool<UpscalerHandle, MetalUpscaler> upscalers_;
    HandlePool<HeapHandle, MetalHeap> heaps_;
    HandlePool<AccelerationStructureHandle, MetalAccelerationStructure> acceleration_structures_;
    bool ray_tracing_ = false;
    // Texture descriptor for create_texture and texture_memory_requirements (nil if invalid).
    MTLTextureDescriptor* texture_descriptor(const TextureDesc& desc) const;
    std::mutex shader_mutex_;  // guards libraries_, pipelines_, compute_pipelines_
    UpscalerKind upscaler_kind_ = UpscalerKind::None;

    ShaderLibraryHandle insert_library(id<MTLLibrary> library, std::string name);
    id<MTLLibrary> library_object(ShaderLibraryHandle h, std::string* name = nullptr);

    // Swapchain
    CAMetalLayer* layer_ = nil;
    Format swapchain_format_ = Format::Undefined;
    std::uint32_t swapchain_width_ = 0;
    std::uint32_t swapchain_height_ = 0;
    TextureHandle swapchain_texture_;  // reserved slot, re-pointed at each drawable
    id<CAMetalDrawable> drawable_ = nil;
    // Drawable acquisition runs on its own thread so that the main thread never blocks in
    // nextDrawable for longer than kDrawableWaitTimeout (see acquire_swapchain_texture).
    std::thread acquire_thread_;
    std::mutex acquire_mutex_;
    std::condition_variable acquire_cv_;
    bool acquire_requested_ = false;  // guarded by acquire_mutex_: the thread calls nextDrawable
    bool acquire_stop_ = false;
    id<CAMetalDrawable> acquired_ = nil;  // handed over by the thread
    std::chrono::steady_clock::time_point acquire_requested_at_{};
    double present_min_duration_ = 0.0;  // set_present_min_duration (0 = next vsync)
    // enable_present_log (development): presentedTime per frame, written by the drawables'
    // presented handlers (any thread); shared with the handlers so a late one outlives the device.
    struct PresentLog {
        static constexpr std::size_t kSize = 512;
        struct Entry {
            std::atomic<std::uint64_t> id{0};
            std::atomic<double> seconds{-1.0};
        };
        std::array<Entry, kSize> entries;
    };
    std::shared_ptr<PresentLog> present_log_;
    bool presenting_ = true;  // false while frames are skipped (for logging transitions)
    void acquire_loop();
    void stop_acquire_thread();
    // Offscreen swapchain (no layer): the frame slot's texture stands in for a drawable.
    bool offscreen_ = false;
    std::array<id<MTLTexture>, kMaxFramesInFlight> offscreen_textures_{};
    bool create_offscreen_textures(std::uint32_t width, std::uint32_t height);

    // Frames
    MetalCommandList cmd_;
    MetalCommandList immediate_cmd_;
    bool in_immediate_ = false;

    // Background queue
    static constexpr std::uint64_t kBackgroundSlots = 16;
    void poll_background();
    id<MTLCommandQueue> background_queue_ = nil;
    MetalCommandList background_cmd_;
    bool in_background_ = false;
    std::uint64_t background_submitted_ = 0;  // last ticket handed out
    std::uint64_t background_completed_ = 0;  // every ticket <= this has finished
    std::array<id<MTLCommandBuffer>, kBackgroundSlots> background_cbs_{};
    std::array<double, kBackgroundSlots> background_ms_{};
    std::uint32_t frames_in_flight_ = 3;
    std::uint32_t frame_index_ = 0;
    std::uint64_t frame_number_ = 0;     // frames begun; frame N signals N when it completes
    std::uint64_t submitted_frames_ = 0;
    std::array<id<MTLCommandBuffer>, kMaxFramesInFlight> frame_cbs_{};
    // A frame's command buffer whose frame event had fired but which Metal had not marked
    // completed yet when its slot was reused: its GPU time is read at the next begin_frame.
    id<MTLCommandBuffer> late_cb_ = nil;
    id<MTLCommandBuffer> current_cb_ = nil;
    bool in_frame_ = false;
    double last_gpu_ms_ = -1.0;
    double last_gpu_busy_ms_ = -1.0;  // min(duration, end - previous frame's end)
    double last_gpu_end_ = 0.0;       // GPUEndTime of the last frame read (s)

    // Pass timing
    void init_pass_timing();
    void read_frame_timings(std::uint32_t slot);
    bool timing_supported_ = false;
    std::array<id<MTLCounterSampleBuffer>, kMaxFramesInFlight> timing_samples_{};
    std::array<std::uint64_t, kMaxFramesInFlight> timing_masks_{};
    std::array<double, kMaxTimedPasses> pass_ms_{};
    MTLTimestamp calib_cpu_ = 0, calib_gpu_ = 0;  // first (CPU ns, GPU tick) pair
    double gpu_tick_ns_ = 1.0;
};

// ---- MetalCommandList implementation ------------------------------------------------------

MetalCommandList::MetalCommandList(MetalDevice& device) : device_(device) {
    pass_desc_ = [MTLRenderPassDescriptor renderPassDescriptor];
    compute_desc_ = [MTLComputePassDescriptor computePassDescriptor];
    compute_desc_.dispatchType = MTLDispatchTypeSerial;
}

NSString* MetalCommandList::label(std::string_view s) {
    for (LabelEntry& e : labels_) {
        if (e.string == nil) {
            e = {s.data(), s.size(), to_ns(s)};
            return e.string;
        }
        if (e.data == s.data() && e.size == s.size()) return e.string;
    }
    return to_ns(s);  // cache full: correct, but allocates
}

id<MTLBlitCommandEncoder> MetalCommandList::blit() {
    if (blit_ == nil && cb_ != nil) blit_ = [cb_ blitCommandEncoder];
    return blit_;
}

void MetalCommandList::end_blit() {
    if (blit_ == nil) return;
    [blit_ endEncoding];
    blit_ = nil;
}

void MetalCommandList::finish() {
    end_blit();
    if (encoder_ != nil) end_render_pass();
    if (compute_ != nil) end_compute_pass();
    while (debug_depth_ > 0) pop_debug_group();
    cb_ = nil;
}

// ---- Ray tracing (Phase 10a) ---------------------------------------------------------------

void MetalCommandList::build_bottom_level(AccelerationStructureHandle handle) {
    MetalAccelerationStructure* a = device_.acceleration_structure(handle);
    if (a == nullptr || a->top_level || cb_ == nil || a->descriptor == nil || a->scratch == nil) return;
    if (encoder_ != nil || compute_ != nil) {
        ENGINE_LOG_ERROR("build_bottom_level inside a pass");
        return;
    }
    end_blit();
    id<MTLAccelerationStructureCommandEncoder> e = [cb_ accelerationStructureCommandEncoder];
    [e buildAccelerationStructure:a->structure descriptor:a->descriptor scratchBuffer:a->scratch scratchBufferOffset:0];
    [e endEncoding];
    // The command buffer keeps the scratch buffer alive until the build has run.
    a->scratch = nil;
    a->descriptor = nil;
    a->built = true;
}

void MetalCommandList::build_top_level(AccelerationStructureHandle handle, std::span<const RayTracingInstance> instances) {
    MetalAccelerationStructure* a = device_.acceleration_structure(handle);
    if (a == nullptr || !a->top_level || cb_ == nil || a->instances == nil) return;
    if (encoder_ != nil || compute_ != nil) {
        ENGINE_LOG_ERROR("build_top_level inside a pass");
        return;
    }
    const std::size_t region = std::size_t{a->max_instances} * sizeof(MTLAccelerationStructureUserIDInstanceDescriptor);
    const std::size_t offset = std::size_t{frame_slot_} * region;
    auto* out = reinterpret_cast<MTLAccelerationStructureUserIDInstanceDescriptor*>(
        static_cast<std::uint8_t*>(a->instances.contents) + offset);
    std::uint32_t count = 0;
    for (const RayTracingInstance& in : instances) {
        if (count >= a->max_instances) break;
        if (in.blas_index >= a->bottom_levels.size() || a->bottom_levels[in.blas_index] == nil) continue;
        MTLAccelerationStructureUserIDInstanceDescriptor& d = out[count++];
        // Rows of the 3x4 row-major matrix -> four packed columns.
        for (int c = 0; c < 4; ++c) {
            d.transformationMatrix.columns[c] =
                MTLPackedFloat3Make(in.transform[c], in.transform[4 + c], in.transform[8 + c]);
        }
        d.options = MTLAccelerationStructureInstanceOptionDisableTriangleCulling;
        d.mask = in.mask;
        d.intersectionFunctionTableOffset = 0;
        d.accelerationStructureIndex = in.blas_index;
        d.userID = in.user_id;
    }
    auto* desc = static_cast<MTLInstanceAccelerationStructureDescriptor*>(a->descriptor);
    desc.instanceCount = count;
    desc.instanceDescriptorBufferOffset = offset;
    end_blit();
    id<MTLAccelerationStructureCommandEncoder> e = [cb_ accelerationStructureCommandEncoder];
    [e buildAccelerationStructure:a->structure descriptor:desc scratchBuffer:a->scratch scratchBufferOffset:0];
    [e endEncoding];
    a->built = true;
}

void MetalCommandList::set_acceleration_structure(std::uint32_t slot, AccelerationStructureHandle handle) {
    const MetalAccelerationStructure* a = device_.acceleration_structure(handle);
    if (a == nullptr || !a->top_level || compute_ == nil || slot < kFirstStorageBufferSlot ||
        slot >= kMaxStorageBufferSlots) {
        return;
    }
    [compute_ setAccelerationStructure:a->structure atBufferIndex:slot];
    if (!a->resident.empty()) {
        [compute_ useResources:a->resident.data() count:a->resident.size() usage:MTLResourceUsageRead];
    }
}

void MetalCommandList::begin_render_pass(const RenderPassDesc& desc) {
    end_blit();
    if (encoder_ != nil) {
        ENGINE_LOG_ERROR("begin_render_pass: a render pass is already open");
        end_render_pass();
    }
    if (compute_ != nil) {
        ENGINE_LOG_ERROR("begin_render_pass: a compute pass is still open");
        end_compute_pass();
    }
    std::uint32_t width = 0, height = 0;
    for (std::uint32_t i = 0; i < kMaxColorTargets; ++i) {
        MTLRenderPassColorAttachmentDescriptor* a = pass_desc_.colorAttachments[i];
        const MetalTexture* t = i < desc.color_count ? device_.texture(desc.colors[i].texture) : nullptr;
        if (t == nullptr) {
            a.texture = nil;
            continue;
        }
        const ColorAttachment& c = desc.colors[i];
        a.texture = t->texture;
        a.loadAction = to_mtl(c.load);
        a.storeAction = to_mtl(c.store);
        a.clearColor = MTLClearColorMake(c.clear.r, c.clear.g, c.clear.b, c.clear.a);
        width = t->desc.width;
        height = t->desc.height;
    }
    const MetalTexture* depth = desc.depth.texture.valid() ? device_.texture(desc.depth.texture) : nullptr;
    pass_desc_.depthAttachment.texture = depth != nullptr ? depth->texture : nil;
    if (depth != nullptr) {
        pass_desc_.depthAttachment.loadAction = to_mtl(desc.depth.load);
        pass_desc_.depthAttachment.storeAction = to_mtl(desc.depth.store);
        pass_desc_.depthAttachment.clearDepth = desc.depth.clear_depth;
        width = depth->desc.width;
        height = depth->desc.height;
    }
    MTLRenderPassSampleBufferAttachmentDescriptor* sample = pass_desc_.sampleBufferAttachments[0];
    if (timing_ != nil && desc.timing_slot < kMaxTimedPasses) {
        sample.sampleBuffer = timing_;
        sample.startOfVertexSampleIndex = desc.timing_slot * 2;
        sample.endOfVertexSampleIndex = MTLCounterDontSample;
        sample.startOfFragmentSampleIndex = MTLCounterDontSample;
        sample.endOfFragmentSampleIndex = desc.timing_slot * 2 + 1;
        timed_mask_ |= std::uint64_t{1} << desc.timing_slot;

    } else {
        sample.sampleBuffer = nil;
    }
    encoder_ = [cb_ renderCommandEncoderWithDescriptor:pass_desc_];
    if (!desc.label.empty()) encoder_.label = label(desc.label);
    pipeline_ = nullptr;
    index_buffer_ = nil;
    // Same default on every backend: full-target viewport and scissor.
    set_viewport({0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height), 0.0f, 1.0f});
}

void MetalCommandList::end_render_pass() {
    if (encoder_ == nil) return;
    // Debug groups opened inside the pass must close with it.
    while (debug_depth_ > 0 && debug_on_encoder_[debug_depth_ - 1]) pop_debug_group();
    [encoder_ endEncoding];
    encoder_ = nil;
    pipeline_ = nullptr;
}

void MetalCommandList::set_pipeline(GraphicsPipelineHandle handle) {
    const MetalPipeline* p = device_.pipeline(handle);
    if (p == nullptr || encoder_ == nil) return;
    pipeline_ = p;
    [encoder_ setRenderPipelineState:p->state];
    if (p->depth != nil) [encoder_ setDepthStencilState:p->depth];
    if (!p->depth_bias) [encoder_ setDepthBias:0.0f slopeScale:0.0f clamp:0.0f];
    [encoder_ setCullMode:p->cull];
    [encoder_ setFrontFacingWinding:p->winding];
}

void MetalCommandList::set_viewport(const Viewport& v) {
    if (encoder_ == nil) return;
    const MTLViewport vp{v.x, v.y, v.width, v.height, v.min_depth, v.max_depth};
    [encoder_ setViewport:vp];
}

void MetalCommandList::set_scissor(const ScissorRect& s) {
    if (encoder_ == nil) return;
    const MTLScissorRect rect{static_cast<NSUInteger>(std::max(s.x, 0)), static_cast<NSUInteger>(std::max(s.y, 0)),
                              s.width, s.height};
    [encoder_ setScissorRect:rect];
}

void MetalCommandList::set_vertex_buffer(std::uint32_t slot, BufferHandle handle, std::size_t offset) {
    const MetalBuffer* b = device_.buffer(handle);
    if (b == nullptr || encoder_ == nil || slot >= kMaxVertexBuffers) return;
    [encoder_ setVertexBuffer:b->buffer offset:offset atIndex:kVertexBufferIndexBase - slot];
}

void MetalCommandList::set_index_buffer(BufferHandle handle, IndexType type, std::size_t offset) {
    const MetalBuffer* b = device_.buffer(handle);
    if (b == nullptr) return;
    index_buffer_ = b->buffer;
    index_offset_ = offset;
    index_type_ = type == IndexType::Uint16 ? MTLIndexTypeUInt16 : MTLIndexTypeUInt32;
    index_size_ = type == IndexType::Uint16 ? 2u : 4u;
}

void MetalCommandList::set_uniform_buffer(std::uint32_t slot, BufferHandle handle, std::size_t offset) {
    const MetalBuffer* b = device_.buffer(handle);
    if (b == nullptr || slot >= kMaxUniformBuffers) return;
    if (compute_ != nil) {
        [compute_ setBuffer:b->buffer offset:offset atIndex:slot];
        return;
    }
    if (encoder_ == nil) return;
    [encoder_ setVertexBuffer:b->buffer offset:offset atIndex:slot];
    [encoder_ setFragmentBuffer:b->buffer offset:offset atIndex:slot];
}

void MetalCommandList::set_storage_buffer(std::uint32_t slot, BufferHandle handle, std::size_t offset) {
    const MetalBuffer* b = device_.buffer(handle);
    if (b == nullptr || slot < kFirstStorageBufferSlot || slot >= kMaxStorageBufferSlots) return;
    if (compute_ != nil) {
        [compute_ setBuffer:b->buffer offset:offset atIndex:slot];
        return;
    }
    if (encoder_ == nil) return;
    [encoder_ setVertexBuffer:b->buffer offset:offset atIndex:slot];
    [encoder_ setFragmentBuffer:b->buffer offset:offset atIndex:slot];
}

void MetalCommandList::set_texture(std::uint32_t slot, TextureHandle handle) {
    const MetalTexture* t = device_.texture(handle);
    if (t == nullptr || slot >= kMaxTextures) return;
    if (compute_ != nil) {
        [compute_ setTexture:t->texture atIndex:slot];
        return;
    }
    if (encoder_ == nil) return;
    [encoder_ setVertexTexture:t->texture atIndex:slot];
    [encoder_ setFragmentTexture:t->texture atIndex:slot];
}

void MetalCommandList::set_sampler(std::uint32_t slot, SamplerHandle handle) {
    const MetalSampler* s = device_.sampler(handle);
    if (s == nullptr || slot >= kMaxSamplers) return;
    if (compute_ != nil) {
        [compute_ setSamplerState:s->sampler atIndex:slot];
        return;
    }
    if (encoder_ == nil) return;
    [encoder_ setVertexSamplerState:s->sampler atIndex:slot];
    [encoder_ setFragmentSamplerState:s->sampler atIndex:slot];
}

void MetalCommandList::set_storage_texture(std::uint32_t slot, TextureHandle handle) {
    const MetalTexture* t = device_.texture(handle);
    if (t == nullptr || compute_ == nil || slot >= kMaxTextures) return;
    [compute_ setTexture:t->texture atIndex:slot];
}

void MetalCommandList::set_depth_bias(float constant, float slope, float clamp) {
    if (encoder_ == nil || pipeline_ == nullptr || !pipeline_->depth_bias) return;
    [encoder_ setDepthBias:constant slopeScale:slope clamp:clamp];
}

void MetalCommandList::begin_compute_pass(std::string_view name, std::uint32_t timing_slot) {
    end_blit();
    if (encoder_ != nil) {
        ENGINE_LOG_ERROR("begin_compute_pass: a render pass is still open");
        end_render_pass();
    }
    if (compute_ != nil) end_compute_pass();
    MTLComputePassSampleBufferAttachmentDescriptor* sample = compute_desc_.sampleBufferAttachments[0];
    if (timing_ != nil && timing_slot < kMaxTimedPasses) {
        sample.sampleBuffer = timing_;
        sample.startOfEncoderSampleIndex = timing_slot * 2;
        sample.endOfEncoderSampleIndex = timing_slot * 2 + 1;
        timed_mask_ |= std::uint64_t{1} << timing_slot;
    } else {
        sample.sampleBuffer = nil;
    }
    compute_ = [cb_ computeCommandEncoderWithDescriptor:compute_desc_];
    if (!name.empty()) compute_.label = label(name);
    compute_pipeline_ = nullptr;
}

void MetalCommandList::end_compute_pass() {
    if (compute_ == nil) return;
    while (debug_depth_ > 0 && debug_on_encoder_[debug_depth_ - 1]) pop_debug_group();
    [compute_ endEncoding];
    compute_ = nil;
    compute_pipeline_ = nullptr;
}

void MetalCommandList::set_compute_pipeline(ComputePipelineHandle handle) {
    const MetalComputePipeline* p = device_.compute_pipeline(handle);
    if (p == nullptr || compute_ == nil) return;
    compute_pipeline_ = p;
    [compute_ setComputePipelineState:p->state];
}

void MetalCommandList::dispatch(std::uint32_t x, std::uint32_t y, std::uint32_t z) {
    if (compute_ == nil || compute_pipeline_ == nullptr) return;
    [compute_ dispatchThreadgroups:MTLSizeMake(x, y, z) threadsPerThreadgroup:compute_pipeline_->thread_group_size];
}

void MetalCommandList::dispatch_indirect(BufferHandle args, std::size_t offset) {
    const MetalBuffer* b = device_.buffer(args);
    if (compute_ == nil || compute_pipeline_ == nullptr || b == nullptr) return;
    [compute_ dispatchThreadgroupsWithIndirectBuffer:b->buffer
                                indirectBufferOffset:offset
                               threadsPerThreadgroup:compute_pipeline_->thread_group_size];
}

void MetalCommandList::generate_mips(TextureHandle handle) {
    const MetalTexture* t = device_.texture(handle);
    if (t == nullptr || cb_ == nil) return;
    if (encoder_ != nil || compute_ != nil) {
        ENGINE_LOG_ERROR("generate_mips inside a pass");
        return;
    }
    if (t->texture.mipmapLevelCount < 2) return;
    [blit() generateMipmapsForTexture:t->texture];
}

void MetalCommandList::draw(std::uint32_t vertex_count, std::uint32_t instance_count, std::uint32_t first_vertex,
                            std::uint32_t first_instance) {
    if (pipeline_ == nullptr) return;
    [encoder_ drawPrimitives:pipeline_->primitive
                 vertexStart:first_vertex
                 vertexCount:vertex_count
               instanceCount:instance_count
                baseInstance:first_instance];
}

void MetalCommandList::draw_indexed(std::uint32_t index_count, std::uint32_t instance_count,
                                    std::uint32_t first_index, std::int32_t vertex_offset,
                                    std::uint32_t first_instance) {
    if (pipeline_ == nullptr || index_buffer_ == nil) return;
    [encoder_ drawIndexedPrimitives:pipeline_->primitive
                         indexCount:index_count
                          indexType:index_type_
                        indexBuffer:index_buffer_
                  indexBufferOffset:index_offset_ + static_cast<std::size_t>(first_index) * index_size_
                      instanceCount:instance_count
                         baseVertex:vertex_offset
                       baseInstance:first_instance];
}

void MetalCommandList::draw_indexed_indirect(BufferHandle args, std::size_t offset) {
    const MetalBuffer* b = device_.buffer(args);
    if (pipeline_ == nullptr || index_buffer_ == nil || b == nullptr || encoder_ == nil) return;
    [encoder_ drawIndexedPrimitives:pipeline_->primitive
                          indexType:index_type_
                        indexBuffer:index_buffer_
                  indexBufferOffset:index_offset_
                     indirectBuffer:b->buffer
               indirectBufferOffset:offset];
}

void MetalCommandList::draw_indirect(BufferHandle args, std::size_t offset) {
    const MetalBuffer* b = device_.buffer(args);
    if (pipeline_ == nullptr || b == nullptr || encoder_ == nil) return;
    [encoder_ drawPrimitives:pipeline_->primitive indirectBuffer:b->buffer indirectBufferOffset:offset];
}

void MetalCommandList::copy_texture_to_buffer(TextureHandle src, BufferHandle dst, std::size_t dst_offset,
                                              std::size_t row_pitch) {
    const MetalTexture* t = device_.texture(src);
    const MetalBuffer* b = device_.buffer(dst);
    if (t == nullptr || b == nullptr || cb_ == nil) return;
    if (encoder_ != nil || compute_ != nil) {
        ENGINE_LOG_ERROR("copy_texture_to_buffer inside a pass");
        return;
    }
    const std::size_t needed = dst_offset + row_pitch * t->desc.height;
    if (needed > b->size || row_pitch < std::size_t{t->desc.width} * format_bytes_per_pixel(t->desc.format)) {
        ENGINE_LOG_ERROR("copy_texture_to_buffer: destination buffer too small");
        return;
    }
    [blit() copyFromTexture:t->texture
                     sourceSlice:0
                     sourceLevel:0
                    sourceOrigin:MTLOriginMake(0, 0, 0)
                      sourceSize:MTLSizeMake(t->desc.width, t->desc.height, 1)
                        toBuffer:b->buffer
               destinationOffset:dst_offset
          destinationBytesPerRow:row_pitch
        destinationBytesPerImage:row_pitch * t->desc.height];
}

void MetalCommandList::copy_buffer(BufferHandle src, std::size_t src_offset, BufferHandle dst, std::size_t dst_offset,
                                   std::size_t size) {
    const MetalBuffer* s = device_.buffer(src);
    const MetalBuffer* d = device_.buffer(dst);
    if (s == nullptr || d == nullptr || cb_ == nil || size == 0) return;
    if (encoder_ != nil || compute_ != nil) {
        ENGINE_LOG_ERROR("copy_buffer inside a pass");
        return;
    }
    if (src_offset + size > s->size || dst_offset + size > d->size) {
        ENGINE_LOG_ERROR("copy_buffer: range out of bounds");
        return;
    }
    [blit() copyFromBuffer:s->buffer sourceOffset:src_offset toBuffer:d->buffer destinationOffset:dst_offset size:size];
}

void MetalCommandList::copy_buffer_to_texture(BufferHandle src, std::size_t src_offset, std::size_t row_pitch,
                                              TextureHandle dst, std::uint32_t mip, std::uint32_t layer,
                                              std::uint32_t y, std::uint32_t height) {
    const MetalBuffer* s = device_.buffer(src);
    const MetalTexture* t = device_.texture(dst);
    if (s == nullptr || t == nullptr || cb_ == nil || height == 0) return;
    if (encoder_ != nil || compute_ != nil) {
        ENGINE_LOG_ERROR("copy_buffer_to_texture inside a pass");
        return;
    }
    const TextureDesc& desc = t->desc;
    const std::uint32_t w = std::max(1u, desc.width >> mip), h = std::max(1u, desc.height >> mip);
    const FormatBlock block = format_block(desc.format);
    const std::size_t rows = (std::size_t{height} + block.height - 1) / block.height;
    if (mip >= desc.mip_levels || layer >= desc.array_layers || y + height > h || y % block.height != 0 ||
        src_offset + row_pitch * rows > s->size) {
        ENGINE_LOG_ERROR("copy_buffer_to_texture: region out of range");
        return;
    }
    [blit() copyFromBuffer:s->buffer
               sourceOffset:src_offset
          sourceBytesPerRow:row_pitch
        sourceBytesPerImage:row_pitch * rows
                 sourceSize:MTLSizeMake(w, height, 1)
                  toTexture:t->texture
           destinationSlice:layer
           destinationLevel:mip
          destinationOrigin:MTLOriginMake(0, y, 0)];
}

void MetalCommandList::upscale(UpscalerHandle handle, const UpscaleParams& p) {
    MetalUpscaler* u = device_.upscaler(handle);
    const MetalTexture* color = device_.texture(p.color);
    const MetalTexture* depth = device_.texture(p.depth);
    const MetalTexture* motion = device_.texture(p.motion);
    const MetalTexture* output = device_.texture(p.output);
    if (u == nullptr || color == nullptr || depth == nullptr || motion == nullptr || output == nullptr || cb_ == nil) {
        return;
    }
    if (encoder_ != nil || compute_ != nil) {
        ENGINE_LOG_ERROR("upscale inside a pass");
        return;
    }
    id<MTLFXTemporalScaler> s = u->scaler;
    auto has = [](id<MTLTexture> t, MTLTextureUsage needed) { return (t.usage & needed) == needed; };
    if (!has(color->texture, s.colorTextureUsage) || !has(depth->texture, s.depthTextureUsage) ||
        !has(motion->texture, s.motionTextureUsage) || !has(output->texture, s.outputTextureUsage)) {
        if (!u->usage_error_logged) {
            ENGINE_LOG_ERROR("MetalFX: a texture lacks the usage the temporal scaler needs (color {:#x}, depth {:#x}, "
                             "motion {:#x}, output {:#x})",
                             static_cast<unsigned>(s.colorTextureUsage), static_cast<unsigned>(s.depthTextureUsage),
                             static_cast<unsigned>(s.motionTextureUsage), static_cast<unsigned>(s.outputTextureUsage));
            u->usage_error_logged = true;
        }
        return;
    }
    s.colorTexture = color->texture;
    s.depthTexture = depth->texture;
    s.motionTexture = motion->texture;
    s.outputTexture = output->texture;
    const MetalTexture* exposure = p.exposure.valid() ? device_.texture(p.exposure) : nullptr;
    s.exposureTexture = exposure != nullptr ? exposure->texture : nil;
    s.inputContentWidth = color->desc.width;
    s.inputContentHeight = color->desc.height;
    // MetalFX takes the projection's sub-pixel shift itself, in input pixels (x right, y
    // down). Verified empirically: with a static camera this sign gives the most stable
    // output (frame-to-frame difference half that of the negated jitter, and lower than
    // either mixed-sign combination).
    s.jitterOffsetX = p.jitter_x;
    s.jitterOffsetY = p.jitter_y;
    s.motionVectorScaleX = p.motion_scale_x;
    s.motionVectorScaleY = p.motion_scale_y;
    s.reset = p.reset ? YES : NO;
    [s encodeToCommandBuffer:cb_];
}

void MetalCommandList::push_debug_group(std::string_view name) {
    if (debug_depth_ >= debug_on_encoder_.size()) return;
    end_blit();
    NSString* s = label(name);
    const bool on_encoder = encoder_ != nil || compute_ != nil;
    if (encoder_ != nil) {
        [encoder_ pushDebugGroup:s];
    } else if (compute_ != nil) {
        [compute_ pushDebugGroup:s];
    } else if (cb_ != nil) {
        [cb_ pushDebugGroup:s];
    } else {
        return;
    }
    debug_on_encoder_[debug_depth_++] = on_encoder;
}

void MetalCommandList::pop_debug_group() {
    if (debug_depth_ == 0) return;
    end_blit();
    const bool on_encoder = debug_on_encoder_[--debug_depth_];
    if (on_encoder) {
        if (encoder_ != nil) {
            [encoder_ popDebugGroup];
        } else if (compute_ != nil) {
            [compute_ popDebugGroup];
        }
    } else if (cb_ != nil) {
        [cb_ popDebugGroup];
    }
}

// ---- MetalDevice implementation -----------------------------------------------------------

MetalDevice::~MetalDevice() {
    stop_acquire_thread();
    if (device_ != nil) wait_idle();
    if (background_submitted_ > 0) wait_background(background_submitted_);
    background_cbs_ = {};
    drawable_ = nil;
    offscreen_textures_ = {};
    frame_cbs_ = {};
    late_cb_ = nil;
    current_cb_ = nil;
    upscalers_.clear();
    acceleration_structures_.clear();
    pipelines_.clear();
    compute_pipelines_.clear();
    libraries_.clear();
    samplers_.clear();
    textures_.clear();
    heaps_.clear();
    buffers_.clear();
}

bool MetalDevice::init(const DeviceDesc& desc) {
    @autoreleasepool {
        device_ = MTLCreateSystemDefaultDevice();
        if (device_ == nil) {
            ENGINE_LOG_ERROR("Metal: no GPU device available");
            return false;
        }
        queue_ = [device_ newCommandQueue];
        frame_event_ = [device_ newSharedEvent];
        if (queue_ == nil || frame_event_ == nil) {
            ENGINE_LOG_ERROR("Metal: command queue or event creation failed");
            return false;
        }
        queue_.label = @"Main queue";
        background_queue_ = [device_ newCommandQueue];
        if (background_queue_ == nil) {
            ENGINE_LOG_ERROR("Metal: background command queue creation failed");
            return false;
        }
        background_queue_.label = @"Background queue (uploads, precomputation)";
        device_name_ = device_.name.UTF8String;
        unified_memory_ = device_.hasUnifiedMemory;
        shader_dir_ = desc.shader_dir;
        frames_in_flight_ = std::clamp<std::uint32_t>(desc.frames_in_flight, 1, kMaxFramesInFlight);

        // Reserve the swapchain texture slot up front so acquiring never touches the pool.
        swapchain_texture_ = textures_.insert(MetalTexture{});
        pass_ms_.fill(-1.0);
        init_pass_timing();
        if ([MTLFXTemporalScalerDescriptor supportsDevice:device_]) upscaler_kind_ = UpscalerKind::MetalFXTemporal;
        ray_tracing_ = device_.supportsRaytracing;

        ENGINE_LOG_INFO("Metal device: {} ({} memory, {} frames in flight, max buffer {} MB)", device_name_,
                        unified_memory_ ? "unified" : "discrete", frames_in_flight_,
                        device_.maxBufferLength / (1024 * 1024));
        return true;
    }
}

void MetalDevice::init_pass_timing() {
    if (![device_ supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
        ENGINE_LOG_INFO("Metal: GPU pass timing unavailable (no stage-boundary counter sampling)");
        return;
    }
    id<MTLCounterSet> timestamps = nil;
    for (id<MTLCounterSet> set in device_.counterSets) {
        if ([set.name isEqualToString:MTLCommonCounterSetTimestamp]) timestamps = set;
    }
    if (timestamps == nil) return;
    MTLCounterSampleBufferDescriptor* d = [MTLCounterSampleBufferDescriptor new];
    d.counterSet = timestamps;
    d.storageMode = MTLStorageModeShared;  // resolved on the CPU after the frame completes
    d.sampleCount = kMaxTimedPasses * 2;
    d.label = @"Pass timing";
    for (std::uint32_t i = 0; i < frames_in_flight_; ++i) {
        NSError* error = nil;
        timing_samples_[i] = [device_ newCounterSampleBufferWithDescriptor:d error:&error];
        if (timing_samples_[i] == nil) {
            ENGINE_LOG_WARN("Metal: GPU pass timing unavailable: {}",
                            error != nil ? error.localizedDescription.UTF8String : "allocation failed");
            timing_samples_ = {};
            return;
        }
    }
    [device_ sampleTimestamps:&calib_cpu_ gpuTimestamp:&calib_gpu_];
    timing_supported_ = true;
}

void MetalDevice::read_frame_timings(std::uint32_t slot) {
    const std::uint64_t mask = timing_masks_[slot];
    timing_masks_[slot] = 0;
    if (!timing_supported_ || mask == 0) return;
    // GPU ticks -> ns, calibrated over the whole run so far.
    MTLTimestamp cpu = 0, gpu = 0;
    [device_ sampleTimestamps:&cpu gpuTimestamp:&gpu];
    if (gpu > calib_gpu_ + 1000000 && cpu > calib_cpu_) {
        gpu_tick_ns_ = static_cast<double>(cpu - calib_cpu_) / static_cast<double>(gpu - calib_gpu_);
    }
    std::uint32_t count = 0;
    for (std::uint32_t i = 0; i < kMaxTimedPasses; ++i) {
        if (mask & (std::uint64_t{1} << i)) count = (i + 1) * 2;
    }
    NSData* data = [timing_samples_[slot] resolveCounterRange:NSMakeRange(0, count)];
    if (data == nil || data.length < count * sizeof(MTLCounterResultTimestamp)) return;
    const auto* r = static_cast<const MTLCounterResultTimestamp*>(data.bytes);
    // Passes overlap on a tile-based GPU (the next pass's vertex work starts while the
    // previous pass's fragments still run), so start-to-end spans double count. Report
    // exclusive times instead: each pass gets the time from the end of the previously
    // finishing timed pass (or its own start, for the first) to its own end. The sum is
    // the frame's timed span.
    struct Span {
        std::uint32_t slot;
        std::uint64_t begin, end;
    };
    std::array<Span, kMaxTimedPasses> spans{};
    std::uint32_t n = 0;
    pass_ms_.fill(-1.0);
    for (std::uint32_t i = 0; i < kMaxTimedPasses; ++i) {
        if ((mask & (std::uint64_t{1} << i)) == 0) continue;
        const std::uint64_t t0 = r[i * 2].timestamp, t1 = r[i * 2 + 1].timestamp;
        // A sample the GPU did not write reads as 0 (seen on the first encoder of a frame
        // with several frames in flight): it would turn into the GPU's uptime.
        if (t0 == MTLCounterErrorValue || t1 == MTLCounterErrorValue || t0 == 0 || t1 < t0) continue;
        spans[n++] = {i, t0, t1};
    }
    std::sort(spans.begin(), spans.begin() + n, [](const Span& a, const Span& b) { return a.end < b.end; });
    std::uint64_t previous_end = 0;
    for (std::uint32_t k = 0; k < n; ++k) {
        const std::uint64_t start = k == 0 ? spans[k].begin : previous_end;
        pass_ms_[spans[k].slot] = static_cast<double>(spans[k].end - start) * gpu_tick_ns_ * 1e-6;
        previous_end = spans[k].end;
    }
}

bool MetalDevice::upload_to_buffer(id<MTLBuffer> dst, const void* data, std::size_t size) {
    @autoreleasepool {
        id<MTLBuffer> staging = [device_ newBufferWithBytes:data length:size options:MTLResourceStorageModeShared];
        if (staging == nil) return false;
        id<MTLCommandBuffer> cb = [queue_ commandBuffer];
        cb.label = @"Buffer upload";
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:staging sourceOffset:0 toBuffer:dst destinationOffset:0 size:size];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return cb.status == MTLCommandBufferStatusCompleted;
    }
}

bool MetalDevice::upload_to_texture(id<MTLTexture> dst, const TextureDesc& desc,
                                    std::span<const TextureMipData> mips) {
    @autoreleasepool {
        const FormatBlock block = format_block(desc.format);
        // Pack every provided mip into one staging buffer (rows of whole blocks).
        std::size_t total = 0;
        for (std::size_t m = 0; m < mips.size(); ++m) {
            const std::uint32_t w = std::max(1u, desc.width >> m), h = std::max(1u, desc.height >> m);
            total += texture_level_bytes(desc.format, w, h);
        }
        id<MTLBuffer> staging = [device_ newBufferWithLength:total options:MTLResourceStorageModeShared];
        if (staging == nil) return false;
        auto* base = static_cast<std::uint8_t*>([staging contents]);
        id<MTLCommandBuffer> cb = [queue_ commandBuffer];
        cb.label = @"Texture upload";
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        std::size_t offset = 0;
        for (std::size_t m = 0; m < mips.size(); ++m) {
            const std::uint32_t w = std::max(1u, desc.width >> m), h = std::max(1u, desc.height >> m);
            const std::size_t rows = (h + block.height - 1) / block.height;
            const std::size_t row = (std::size_t{w} + block.width - 1) / block.width * block.bytes;
            const std::size_t src_pitch = mips[m].row_pitch != 0 ? mips[m].row_pitch : row;
            const auto* src = static_cast<const std::uint8_t*>(mips[m].data);
            for (std::size_t y = 0; y < rows; ++y) std::memcpy(base + offset + y * row, src + y * src_pitch, row);
            [blit copyFromBuffer:staging
                       sourceOffset:offset
                  sourceBytesPerRow:row
                sourceBytesPerImage:row * rows
                         sourceSize:MTLSizeMake(w, h, 1)
                          toTexture:dst
                   destinationSlice:0
                   destinationLevel:m
                  destinationOrigin:MTLOriginMake(0, 0, 0)];
            offset += row * rows;
        }
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return cb.status == MTLCommandBufferStatusCompleted;
    }
}

BufferHandle MetalDevice::create_buffer(const BufferDesc& desc, const void* initial_data) {
    @autoreleasepool {
        if (desc.size == 0) {
            ENGINE_LOG_ERROR("Metal: buffer '{}' has size 0", desc.debug_name);
            return {};
        }
        MTLResourceOptions options = MTLResourceStorageModePrivate;
        if (desc.memory == MemoryType::Upload) {
            options = MTLResourceStorageModeShared | MTLResourceCPUCacheModeWriteCombined;
        } else if (desc.memory == MemoryType::Readback) {
            options = MTLResourceStorageModeShared;
        }
        id<MTLBuffer> buffer = [device_ newBufferWithLength:desc.size options:options];
        if (buffer == nil) {
            ENGINE_LOG_ERROR("Metal: buffer '{}' ({} bytes) creation failed", desc.debug_name, desc.size);
            return {};
        }
        if (!desc.debug_name.empty()) buffer.label = to_ns(desc.debug_name);
        if (initial_data != nullptr) {
            if (desc.memory == MemoryType::GpuOnly) {
                if (!upload_to_buffer(buffer, initial_data, desc.size)) {
                    ENGINE_LOG_ERROR("Metal: upload to buffer '{}' failed", desc.debug_name);
                    return {};
                }
            } else {
                std::memcpy([buffer contents], initial_data, desc.size);
            }
        }
        return buffers_.insert(MetalBuffer{buffer, desc.memory, desc.size});
    }
}

MTLTextureDescriptor* MetalDevice::texture_descriptor(const TextureDesc& desc) const {
    const MTLPixelFormat pf = to_mtl_pixel(desc.format);
    if (pf == MTLPixelFormatInvalid || desc.width == 0 || desc.height == 0 || desc.depth == 0 ||
        desc.mip_levels == 0) {
        ENGINE_LOG_ERROR("Metal: texture '{}' has an invalid description", desc.debug_name);
        return nil;
    }
    const bool cube = desc.type == TextureType::TextureCube || desc.type == TextureType::TextureCubeArray;
    if (cube && (desc.array_layers % 6 != 0 || desc.width != desc.height)) {
        ENGINE_LOG_ERROR("Metal: cube texture '{}' needs square faces and 6 layers", desc.debug_name);
        return nil;
    }
    const bool single_layer = desc.type == TextureType::Texture2D || desc.type == TextureType::Texture3D;
    if (desc.array_layers == 0 || (single_layer && desc.array_layers != 1) ||
        (desc.type != TextureType::Texture3D && desc.depth != 1)) {
        ENGINE_LOG_ERROR("Metal: texture '{}' has an invalid layer count or depth", desc.debug_name);
        return nil;
    }
    if (!supports_format(desc.format)) {
        ENGINE_LOG_ERROR("Metal: texture '{}': format {} is not supported on this GPU", desc.debug_name,
                         format_name(desc.format));
        return nil;
    }
    MTLTextureDescriptor* td = [MTLTextureDescriptor new];
    td.pixelFormat = pf;
    td.width = desc.width;
    td.height = desc.height;
    td.depth = desc.type == TextureType::Texture3D ? desc.depth : 1;
    td.textureType = to_mtl(desc.type, desc.array_layers);
    td.arrayLength = cube ? desc.array_layers / 6 : desc.array_layers;
    td.mipmapLevelCount = desc.mip_levels;
    MTLTextureUsage usage = 0;
    if (has_flag(desc.usage, TextureUsage::Sampled)) usage |= MTLTextureUsageShaderRead;
    if (has_flag(desc.usage, TextureUsage::Storage)) usage |= MTLTextureUsageShaderWrite;
    if (has_flag(desc.usage, TextureUsage::RenderTarget) || has_flag(desc.usage, TextureUsage::DepthStencil)) {
        usage |= MTLTextureUsageRenderTarget;
    }
    td.usage = usage;
    td.storageMode = has_flag(desc.usage, TextureUsage::Transient) ? MTLStorageModeMemoryless : MTLStorageModePrivate;
    if (desc.heap.valid()) td.hazardTrackingMode = MTLHazardTrackingModeTracked;  // must match the heap
    return td;
}

MemoryRequirements MetalDevice::texture_memory_requirements(const TextureDesc& desc) const {
    @autoreleasepool {
        MTLTextureDescriptor* td = texture_descriptor(desc);
        if (td == nil) return {};
        td.hazardTrackingMode = MTLHazardTrackingModeTracked;
        const MTLSizeAndAlign sa = [device_ heapTextureSizeAndAlignWithDescriptor:td];
        return {sa.size, std::max<std::uint64_t>(sa.align, 1)};
    }
}

HeapHandle MetalDevice::create_heap(const HeapDesc& desc) {
    @autoreleasepool {
        if (desc.size == 0) {
            ENGINE_LOG_ERROR("Metal: heap '{}' has size 0", desc.debug_name);
            return {};
        }
        MTLHeapDescriptor* hd = [MTLHeapDescriptor new];
        hd.type = MTLHeapTypePlacement;
        hd.storageMode = MTLStorageModePrivate;
        // Tracked: Metal orders accesses to the heap's resources (at heap granularity),
        // which also protects aliased resources; the RHI's barriers stay no-ops.
        hd.hazardTrackingMode = MTLHazardTrackingModeTracked;
        hd.size = desc.size;
        id<MTLHeap> heap = [device_ newHeapWithDescriptor:hd];
        if (heap == nil) {
            ENGINE_LOG_ERROR("Metal: heap '{}' ({} bytes) creation failed", desc.debug_name, desc.size);
            return {};
        }
        if (!desc.debug_name.empty()) heap.label = to_ns(desc.debug_name);
        return heaps_.insert(MetalHeap{heap});
    }
}

TextureHandle MetalDevice::create_texture(const TextureDesc& desc, std::span<const TextureMipData> initial_data) {
    @autoreleasepool {
        if (initial_data.size() > desc.mip_levels) {
            ENGINE_LOG_ERROR("Metal: texture '{}': more initial mips than mip levels", desc.debug_name);
            return {};
        }
        MTLTextureDescriptor* td = texture_descriptor(desc);
        if (td == nil) return {};
        id<MTLTexture> tex = nil;
        if (desc.heap.valid()) {
            const MetalHeap* heap = heaps_.get(desc.heap);
            if (heap == nullptr || !initial_data.empty() || has_flag(desc.usage, TextureUsage::Transient)) {
                ENGINE_LOG_ERROR("Metal: placed texture '{}': invalid heap, initial data or memoryless usage",
                                 desc.debug_name);
                return {};
            }
            tex = [heap->heap newTextureWithDescriptor:td offset:desc.heap_offset];
        } else {
            tex = [device_ newTextureWithDescriptor:td];
        }
        if (tex == nil) {
            ENGINE_LOG_ERROR("Metal: texture '{}' ({}x{}x{} {}) creation failed", desc.debug_name, desc.width,
                             desc.height, desc.depth, format_name(desc.format));
            return {};
        }
        if (!desc.debug_name.empty()) tex.label = to_ns(desc.debug_name);
        if (!initial_data.empty() && !upload_to_texture(tex, desc, initial_data)) {
            ENGINE_LOG_ERROR("Metal: upload to texture '{}' failed", desc.debug_name);
            return {};
        }
        MetalTexture entry{tex, desc};
        entry.desc.debug_name = {};  // the caller's string may not outlive the call
        return textures_.insert(std::move(entry));
    }
}

AccelerationStructureHandle MetalDevice::create_bottom_level(const BottomLevelDesc& desc) {
    if (!ray_tracing_ || desc.geometry_count == 0 || desc.geometries == nullptr) return {};
    @autoreleasepool {
        NSMutableArray<MTLAccelerationStructureGeometryDescriptor*>* geometries =
            [NSMutableArray arrayWithCapacity:desc.geometry_count];
        for (std::uint32_t i = 0; i < desc.geometry_count; ++i) {
            const RayTracingGeometry& g = desc.geometries[i];
            const MetalBuffer* vb = buffers_.get(g.vertex_buffer);
            const MetalBuffer* ib = buffers_.get(g.index_buffer);
            if (vb == nullptr || ib == nullptr || g.triangle_count == 0 || g.vertex_stride < 12 ||
                g.index_offset % 4 != 0 || g.index_offset + std::size_t{g.triangle_count} * 12 > ib->size ||
                g.vertex_offset + std::size_t{g.vertex_count} * g.vertex_stride > vb->size) {
                ENGINE_LOG_ERROR("Metal: acceleration structure '{}': geometry {} is invalid", desc.debug_name, i);
                return {};
            }
            MTLAccelerationStructureTriangleGeometryDescriptor* t = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
            t.vertexBuffer = vb->buffer;
            t.vertexBufferOffset = g.vertex_offset;
            t.vertexStride = g.vertex_stride;
            t.vertexFormat = MTLAttributeFormatFloat3;
            t.indexBuffer = ib->buffer;
            t.indexBufferOffset = g.index_offset;
            t.indexType = MTLIndexTypeUInt32;
            t.triangleCount = g.triangle_count;
            t.opaque = g.opaque;
            // Alpha-tested geometry: each candidate is reported once (an any-hit test that
            // accepts by a random draw must not get a second chance).
            t.allowDuplicateIntersectionFunctionInvocation = NO;
            [geometries addObject:t];
        }
        MTLPrimitiveAccelerationStructureDescriptor* d = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
        d.geometryDescriptors = geometries;
        d.usage = MTLAccelerationStructureUsageNone;  // fast trace
        const MTLAccelerationStructureSizes sizes = [device_ accelerationStructureSizesWithDescriptor:d];
        MetalAccelerationStructure entry;
        entry.structure = [device_ newAccelerationStructureWithSize:sizes.accelerationStructureSize];
        entry.scratch = [device_ newBufferWithLength:std::max<NSUInteger>(sizes.buildScratchBufferSize, 16)
                                             options:MTLResourceStorageModePrivate];
        if (entry.structure == nil || entry.scratch == nil) {
            ENGINE_LOG_ERROR("Metal: acceleration structure '{}' ({} bytes) could not be allocated", desc.debug_name,
                             sizes.accelerationStructureSize);
            return {};
        }
        if (!desc.debug_name.empty()) entry.structure.label = to_ns(desc.debug_name);
        entry.descriptor = d;
        entry.bytes = sizes.accelerationStructureSize;
        return acceleration_structures_.insert(std::move(entry));
    }
}

AccelerationStructureHandle MetalDevice::create_top_level(const TopLevelDesc& desc) {
    if (!ray_tracing_ || desc.max_instances == 0) return {};
    @autoreleasepool {
        MetalAccelerationStructure entry;
        entry.top_level = true;
        entry.max_instances = desc.max_instances;
        NSMutableArray<id<MTLAccelerationStructure>>* list = [NSMutableArray arrayWithCapacity:desc.bottom_level_count];
        entry.bottom_levels.resize(desc.bottom_level_count);
        for (std::uint32_t i = 0; i < desc.bottom_level_count; ++i) {
            const MetalAccelerationStructure* b = acceleration_structures_.get(desc.bottom_levels[i]);
            id<MTLAccelerationStructure> s = b != nullptr && !b->top_level ? b->structure : nil;
            if (s == nil) {
                ENGINE_LOG_ERROR("Metal: top-level structure '{}': bottom-level structure {} is invalid", desc.debug_name, i);
                return {};
            }
            entry.bottom_levels[i] = s;
            entry.resident.push_back(s);
            [list addObject:s];
        }
        const std::size_t region = std::size_t{desc.max_instances} * sizeof(MTLAccelerationStructureUserIDInstanceDescriptor);
        entry.instances = [device_ newBufferWithLength:region * frames_in_flight_
                                               options:MTLResourceStorageModeShared | MTLResourceCPUCacheModeWriteCombined];
        MTLInstanceAccelerationStructureDescriptor* d = [MTLInstanceAccelerationStructureDescriptor descriptor];
        d.instancedAccelerationStructures = list;
        d.instanceCount = desc.max_instances;
        d.instanceDescriptorBuffer = entry.instances;
        d.instanceDescriptorBufferOffset = 0;
        d.instanceDescriptorStride = sizeof(MTLAccelerationStructureUserIDInstanceDescriptor);
        d.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeUserID;
        d.usage = MTLAccelerationStructureUsageNone;
        const MTLAccelerationStructureSizes sizes = [device_ accelerationStructureSizesWithDescriptor:d];
        entry.structure = [device_ newAccelerationStructureWithSize:sizes.accelerationStructureSize];
        entry.scratch = [device_ newBufferWithLength:std::max<NSUInteger>(sizes.buildScratchBufferSize, 16)
                                             options:MTLResourceStorageModePrivate];
        if (entry.structure == nil || entry.scratch == nil || entry.instances == nil) {
            ENGINE_LOG_ERROR("Metal: top-level structure '{}' could not be allocated", desc.debug_name);
            return {};
        }
        if (!desc.debug_name.empty()) entry.structure.label = to_ns(desc.debug_name);
        entry.descriptor = d;
        entry.bytes = sizes.accelerationStructureSize;
        return acceleration_structures_.insert(std::move(entry));
    }
}

TextureHandle MetalDevice::create_texture_view(const TextureViewDesc& desc) {
    @autoreleasepool {
        const MetalTexture* parent = textures_.get(desc.texture);
        if (parent == nullptr || parent->texture == nil) {
            ENGINE_LOG_ERROR("Metal: texture view '{}' of an invalid texture", desc.debug_name);
            return {};
        }
        const TextureDesc& p = parent->desc;
        if (desc.mip_count == 0 || desc.layer_count == 0 || desc.base_mip + desc.mip_count > p.mip_levels ||
            desc.base_layer + desc.layer_count > p.array_layers) {
            ENGINE_LOG_ERROR("Metal: texture view '{}' is out of range", desc.debug_name);
            return {};
        }
        id<MTLTexture> view = [parent->texture newTextureViewWithPixelFormat:parent->texture.pixelFormat
                                                                 textureType:to_mtl(desc.type, desc.layer_count)
                                                                      levels:NSMakeRange(desc.base_mip, desc.mip_count)
                                                                      slices:NSMakeRange(desc.base_layer,
                                                                                         desc.layer_count)];
        if (view == nil) {
            ENGINE_LOG_ERROR("Metal: texture view '{}' creation failed", desc.debug_name);
            return {};
        }
        if (!desc.debug_name.empty()) view.label = to_ns(desc.debug_name);
        MetalTexture entry{view, p};
        entry.desc.width = std::max(1u, p.width >> desc.base_mip);
        entry.desc.height = std::max(1u, p.height >> desc.base_mip);
        entry.desc.mip_levels = desc.mip_count;
        entry.desc.array_layers = desc.layer_count;
        entry.desc.type = desc.type;
        entry.desc.debug_name = {};
        return textures_.insert(std::move(entry));
    }
}

bool MetalDevice::supports_format(Format format) const {
    switch (format) {
        case Format::ASTC4x4Unorm:
        case Format::ASTC4x4Srgb: return [device_ supportsFamily:MTLGPUFamilyApple2];
        case Format::BC7Unorm:
        case Format::BC7Srgb:
        case Format::BC6HUfloat: return device_.supportsBCTextureCompression;
        case Format::RGB32Float:
        case Format::Undefined: return false;
        default: return true;
    }
}

CommandList& MetalDevice::begin_immediate() {
    @autoreleasepool {
        if (in_immediate_) ENGINE_LOG_ERROR("begin_immediate called twice without submit_immediate");
        in_immediate_ = true;
        id<MTLCommandBuffer> cb = [queue_ commandBuffer];
        cb.label = @"Load-time GPU work";
        immediate_cmd_.begin(cb);
        return immediate_cmd_;
    }
}

bool MetalDevice::submit_immediate(double* gpu_ms) {
    @autoreleasepool {
        if (!in_immediate_) return false;
        id<MTLCommandBuffer> cb = immediate_cmd_.command_buffer();
        immediate_cmd_.finish();
        in_immediate_ = false;
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            ENGINE_LOG_ERROR("Metal: load-time command buffer failed: {}",
                             cb.error != nil ? cb.error.localizedDescription.UTF8String : "unknown");
            return false;
        }
        if (gpu_ms != nullptr) *gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        return true;
    }
}

CommandList& MetalDevice::begin_background() {
    @autoreleasepool {
        if (in_background_) ENGINE_LOG_ERROR("begin_background called twice without submit_background");
        in_background_ = true;
        id<MTLCommandBuffer> cb = [background_queue_ commandBuffer];
        cb.label = @"Background GPU work";
        background_cmd_.begin(cb);
        return background_cmd_;
    }
}

std::uint64_t MetalDevice::submit_background() {
    @autoreleasepool {
        if (!in_background_) return 0;
        id<MTLCommandBuffer> cb = background_cmd_.command_buffer();
        background_cmd_.finish();
        in_background_ = false;
        const std::uint64_t ticket = background_submitted_ + 1;
        // The ring slot for this ticket must be free: wait for the submission 16 back
        // (only happens if the GPU is 16 background submits behind).
        if (ticket > kBackgroundSlots && background_completed_ < ticket - kBackgroundSlots) {
            ENGINE_PROFILE_SCOPE("Wait for background slot");
            wait_background(ticket - kBackgroundSlots);
        }
        [cb commit];
        background_cbs_[ticket % kBackgroundSlots] = cb;
        background_submitted_ = ticket;
        return ticket;
    }
}

void MetalDevice::poll_background() {
    // Submissions complete in order on one queue; advance over the finished prefix.
    while (background_completed_ < background_submitted_) {
        const std::uint64_t next = background_completed_ + 1;
        __strong id<MTLCommandBuffer>& cb = background_cbs_[next % kBackgroundSlots];
        if (cb != nil) {
            const MTLCommandBufferStatus status = cb.status;
            if (status != MTLCommandBufferStatusCompleted && status != MTLCommandBufferStatusError) return;
            if (status == MTLCommandBufferStatusError) {
                ENGINE_LOG_ERROR("Metal: background command buffer {} failed: {}", next,
                                 cb.error != nil ? cb.error.localizedDescription.UTF8String : "unknown");
                background_ms_[next % kBackgroundSlots] = -1.0;
            } else {
                background_ms_[next % kBackgroundSlots] = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            }
            cb = nil;
        }
        background_completed_ = next;
    }
}

bool MetalDevice::background_complete(std::uint64_t ticket) {
    if (ticket <= background_completed_) return true;
    poll_background();
    return ticket <= background_completed_;
}

void MetalDevice::wait_background(std::uint64_t ticket) {
    ticket = std::min(ticket, background_submitted_);
    while (background_completed_ < ticket) {
        if (id<MTLCommandBuffer> cb = background_cbs_[(background_completed_ + 1) % kBackgroundSlots]; cb != nil) {
            [cb waitUntilCompleted];
        }
        poll_background();
    }
}

ComputePipelineHandle MetalDevice::create_compute_pipeline(const ComputePipelineDesc& desc) {
    @autoreleasepool {
        std::string lib_name;
        id<MTLLibrary> library = library_object(desc.compute.library, &lib_name);
        if (library == nil) {
            ENGINE_LOG_ERROR("Metal: compute pipeline '{}' has no shader library", desc.debug_name);
            return {};
        }
        id<MTLFunction> f = [library newFunctionWithName:to_ns(desc.compute.entry_point)];
        if (f == nil) {
            ENGINE_LOG_ERROR("Metal: entry point '{}' not found in shader library '{}'", desc.compute.entry_point,
                             lib_name);
            return {};
        }
        MTLComputePipelineDescriptor* pd = [MTLComputePipelineDescriptor new];
        pd.computeFunction = f;
        if (!desc.debug_name.empty()) pd.label = to_ns(desc.debug_name);
        NSError* error = nil;
        id<MTLComputePipelineState> state = [device_ newComputePipelineStateWithDescriptor:pd
                                                                                   options:MTLPipelineOptionNone
                                                                                reflection:nil
                                                                                     error:&error];
        if (state == nil) {
            ENGINE_LOG_ERROR("Metal: compute pipeline '{}' creation failed: {}", desc.debug_name,
                             error != nil ? error.localizedDescription.UTF8String : "unknown error");
            return {};
        }
        const auto& g = desc.thread_group_size;
        if (std::size_t{g[0]} * g[1] * g[2] > state.maxTotalThreadsPerThreadgroup) {
            ENGINE_LOG_ERROR("Metal: compute pipeline '{}': thread group {}x{}x{} exceeds the limit of {}",
                             desc.debug_name, g[0], g[1], g[2], state.maxTotalThreadsPerThreadgroup);
            return {};
        }
        std::lock_guard lock(shader_mutex_);
        return compute_pipelines_.insert(MetalComputePipeline{state, MTLSizeMake(g[0], g[1], g[2])});
    }
}

SamplerHandle MetalDevice::create_sampler(const SamplerDesc& desc) {
    @autoreleasepool {
        MTLSamplerDescriptor* sd = [MTLSamplerDescriptor new];
        sd.minFilter = desc.min_filter == Filter::Linear ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
        sd.magFilter = desc.mag_filter == Filter::Linear ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
        sd.mipFilter = desc.mip_filter == Filter::Linear ? MTLSamplerMipFilterLinear : MTLSamplerMipFilterNearest;
        sd.sAddressMode = to_mtl(desc.address_u);
        sd.tAddressMode = to_mtl(desc.address_v);
        sd.rAddressMode = to_mtl(desc.address_w);
        sd.maxAnisotropy = static_cast<NSUInteger>(std::clamp(desc.max_anisotropy, 1.0f, 16.0f));
        if (desc.compare_enable) sd.compareFunction = to_mtl(desc.compare);
        if (!desc.debug_name.empty()) sd.label = to_ns(desc.debug_name);
        id<MTLSamplerState> s = [device_ newSamplerStateWithDescriptor:sd];
        if (s == nil) {
            ENGINE_LOG_ERROR("Metal: sampler '{}' creation failed", desc.debug_name);
            return {};
        }
        return samplers_.insert(MetalSampler{s});
    }
}

ShaderLibraryHandle MetalDevice::load_shader_library(std::string_view name) {
    @autoreleasepool {
        const std::string n(name);
        const std::filesystem::path lib_path = shader_dir_ / (n + ".metallib");
        NSError* error = nil;
        id<MTLLibrary> library = nil;
        // A .metallib older than the .metal next to it is stale: it was built when the Metal
        // toolchain was available and is no longer rebuilt (e.g. the toolchain was removed), so
        // it would silently run old shader code. Compile the current .metal instead.
        bool use_lib = fs::is_regular_file(lib_path);
        if (use_lib) {
            const std::filesystem::path src = shader_dir_ / (n + ".metal");
            std::error_code ec1, ec2;
            const auto lib_time = std::filesystem::last_write_time(lib_path, ec1);
            const auto src_time = std::filesystem::last_write_time(src, ec2);
            if (!ec1 && !ec2 && src_time > lib_time) {
                ENGINE_LOG_WARN("Metal: {} is older than {}; ignoring the stale library", lib_path.string(),
                                src.string());
                use_lib = false;
            }
        }
        if (use_lib) {
            NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:lib_path.c_str()]];
            library = [device_ newLibraryWithURL:url error:&error];
            if (library == nil) {
                ENGINE_LOG_ERROR("Metal: loading {} failed: {}", lib_path.string(),
                                 error != nil ? error.localizedDescription.UTF8String : "unknown error");
                return {};
            }
            ENGINE_LOG_DEBUG("Metal: loaded shader library {}", lib_path.string());
        } else {
            // Fallback for machines without the Metal toolchain: compile the MSL that Slang
            // emitted. Init time only, never during the frame loop.
            const std::filesystem::path src_path = shader_dir_ / (n + ".metal");
            std::string err;
            auto source = fs::read_text_file(src_path, err);
            if (!source) {
                ENGINE_LOG_ERROR("Metal: shader '{}' not found ({} and {} missing: {})", n, lib_path.string(),
                                 src_path.string(), err);
                return {};
            }
            ENGINE_LOG_WARN("Metal: {} is missing; compiling {} at startup (install the Metal toolchain to "
                            "precompile shaders)",
                            lib_path.string(), src_path.string());
            MTLCompileOptions* options = [MTLCompileOptions new];
            options.languageVersion = MTLLanguageVersion3_0;
            library = [device_ newLibraryWithSource:[NSString stringWithUTF8String:source->c_str()]
                                            options:options
                                              error:&error];
            if (library == nil) {
                ENGINE_LOG_ERROR("Metal: compiling {} failed: {}", src_path.string(),
                                 error != nil ? error.localizedDescription.UTF8String : "unknown error");
                return {};
            }
        }
        library.label = to_ns(name);
        return insert_library(library, n);
    }
}

ShaderLibraryHandle MetalDevice::insert_library(id<MTLLibrary> library, std::string name) {
    std::lock_guard lock(shader_mutex_);
    return libraries_.insert(MetalShaderLibrary{library, std::move(name)});
}

id<MTLLibrary> MetalDevice::library_object(ShaderLibraryHandle h, std::string* name) {
    std::lock_guard lock(shader_mutex_);
    const MetalShaderLibrary* lib = libraries_.get(h);
    if (lib == nullptr) return nil;
    if (name != nullptr) *name = lib->name;
    return lib->library;  // strong reference: stays alive if the library is destroyed meanwhile
}

ShaderLibraryHandle MetalDevice::load_shader_library_file(const std::filesystem::path& path) {
    @autoreleasepool {
        NSError* error = nil;
        id<MTLLibrary> library = nil;
        const std::string name = path.stem().string();
        if (path.extension() == ".metallib") {
            NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
            library = [device_ newLibraryWithURL:url error:&error];
        } else {
            std::string err;
            auto source = fs::read_text_file(path, err);
            if (!source) {
                ENGINE_LOG_ERROR("Metal: reading {} failed: {}", path.string(), err);
                return {};
            }
            MTLCompileOptions* options = [MTLCompileOptions new];
            options.languageVersion = MTLLanguageVersion3_0;
            library = [device_ newLibraryWithSource:[NSString stringWithUTF8String:source->c_str()]
                                            options:options
                                              error:&error];
        }
        if (library == nil) {
            ENGINE_LOG_ERROR("Metal: loading {} failed: {}", path.string(),
                             error != nil ? error.localizedDescription.UTF8String : "unknown error");
            return {};
        }
        library.label = to_ns(name);
        return insert_library(library, name);
    }
}

UpscalerHandle MetalDevice::create_upscaler(const UpscalerDesc& desc) {
    @autoreleasepool {
        if (upscaler_kind_ != UpscalerKind::MetalFXTemporal) {
            ENGINE_LOG_ERROR("Metal: this GPU has no MetalFX temporal scaler");
            return {};
        }
        if (desc.input_width == 0 || desc.input_height == 0 || desc.output_width < desc.input_width ||
            desc.output_height < desc.input_height) {
            ENGINE_LOG_ERROR("Metal: upscaler '{}': bad sizes {}x{} -> {}x{}", desc.debug_name, desc.input_width,
                             desc.input_height, desc.output_width, desc.output_height);
            return {};
        }
        MTLFXTemporalScalerDescriptor* d = [MTLFXTemporalScalerDescriptor new];
        d.colorTextureFormat = to_mtl_pixel(desc.color_format);
        d.depthTextureFormat = to_mtl_pixel(desc.depth_format);
        d.motionTextureFormat = to_mtl_pixel(desc.motion_format);
        d.outputTextureFormat = to_mtl_pixel(desc.output_format);
        d.inputWidth = desc.input_width;
        d.inputHeight = desc.input_height;
        d.outputWidth = desc.output_width;
        d.outputHeight = desc.output_height;
        d.autoExposureEnabled = NO;  // the renderer provides its exposure texture
        // Compile the final upscaler now (load/resize time) instead of running a slower
        // interim one while it compiles in the background during the first frames.
        d.requiresSynchronousInitialization = YES;
        const float scale = static_cast<float>(desc.output_width) / static_cast<float>(desc.input_width);
        const float min_scale = [MTLFXTemporalScalerDescriptor supportedInputContentMinScaleForDevice:device_];
        const float max_scale = [MTLFXTemporalScalerDescriptor supportedInputContentMaxScaleForDevice:device_];
        if (scale < min_scale - 1e-3f || scale > max_scale + 1e-3f) {
            ENGINE_LOG_ERROR("Metal: upscaler '{}': scale {:.2f} outside MetalFX's supported {:.2f}..{:.2f}",
                             desc.debug_name, scale, min_scale, max_scale);
            return {};
        }
        id<MTLFXTemporalScaler> scaler = [d newTemporalScalerWithDevice:device_];
        if (scaler == nil) {
            ENGINE_LOG_ERROR("Metal: MetalFX temporal scaler '{}' creation failed", desc.debug_name);
            return {};
        }
        scaler.depthReversed = desc.depth_reversed ? YES : NO;
        ENGINE_LOG_INFO("MetalFX temporal scaler: {}x{} -> {}x{} (x{:.2f}; supported x{:.2f}..x{:.2f})",
                        desc.input_width, desc.input_height, desc.output_width, desc.output_height, scale, min_scale,
                        max_scale);
        return upscalers_.insert(MetalUpscaler{scaler, false});
    }
}

GraphicsPipelineHandle MetalDevice::create_graphics_pipeline(const GraphicsPipelineDesc& desc) {
    @autoreleasepool {
        auto function = [&](const ShaderStageDesc& stage) -> id<MTLFunction> {
            std::string lib_name;
            id<MTLLibrary> library = library_object(stage.library, &lib_name);
            if (library == nil) return nil;
            id<MTLFunction> f = [library newFunctionWithName:to_ns(stage.entry_point)];
            if (f == nil) {
                ENGINE_LOG_ERROR("Metal: entry point '{}' not found in shader library '{}'", stage.entry_point,
                                 lib_name);
            }
            return f;
        };
        id<MTLFunction> vs = function(desc.vertex);
        const bool depth_only = !desc.fragment.library.valid();
        id<MTLFunction> fs = depth_only ? nil : function(desc.fragment);
        if (vs == nil || (fs == nil && !depth_only)) {
            ENGINE_LOG_ERROR("Metal: pipeline '{}' is missing shaders", desc.debug_name);
            return {};
        }

        MTLRenderPipelineDescriptor* pd = [MTLRenderPipelineDescriptor new];
        if (!desc.debug_name.empty()) pd.label = to_ns(desc.debug_name);
        pd.vertexFunction = vs;
        pd.fragmentFunction = fs;

        const VertexLayout& vl = desc.vertex_layout;
        if (vl.attribute_count > 0) {
            MTLVertexDescriptor* vd = [MTLVertexDescriptor vertexDescriptor];
            for (std::uint32_t i = 0; i < vl.attribute_count && i < kMaxVertexAttributes; ++i) {
                const VertexAttribute& a = vl.attributes[i];
                const MTLVertexFormat vf = to_mtl_vertex(a.format);
                if (vf == MTLVertexFormatInvalid || a.buffer_slot >= kMaxVertexBuffers) {
                    ENGINE_LOG_ERROR("Metal: pipeline '{}': bad vertex attribute {}", desc.debug_name, a.location);
                    return {};
                }
                vd.attributes[a.location].format = vf;
                vd.attributes[a.location].offset = a.offset;
                vd.attributes[a.location].bufferIndex = kVertexBufferIndexBase - a.buffer_slot;
            }
            for (std::uint32_t b = 0; b < vl.buffer_count && b < kMaxVertexBuffers; ++b) {
                MTLVertexBufferLayoutDescriptor* l = vd.layouts[kVertexBufferIndexBase - b];
                l.stride = vl.buffers[b].stride;
                l.stepFunction = vl.buffers[b].step_rate == VertexStepRate::PerInstance
                                     ? MTLVertexStepFunctionPerInstance
                                     : MTLVertexStepFunctionPerVertex;
                l.stepRate = 1;
            }
            pd.vertexDescriptor = vd;
        }

        for (std::uint32_t i = 0; i < desc.color_count && i < kMaxColorTargets; ++i) {
            MTLRenderPipelineColorAttachmentDescriptor* c = pd.colorAttachments[i];
            c.pixelFormat = to_mtl_pixel(desc.color_formats[i]);
            const BlendState& b = desc.blend[i];
            c.blendingEnabled = b.enable;
            c.sourceRGBBlendFactor = to_mtl(b.src_color);
            c.destinationRGBBlendFactor = to_mtl(b.dst_color);
            c.rgbBlendOperation = to_mtl(b.color_op);
            c.sourceAlphaBlendFactor = to_mtl(b.src_alpha);
            c.destinationAlphaBlendFactor = to_mtl(b.dst_alpha);
            c.alphaBlendOperation = to_mtl(b.alpha_op);
            MTLColorWriteMask mask = MTLColorWriteMaskNone;
            if (b.write_mask & 1) mask |= MTLColorWriteMaskRed;
            if (b.write_mask & 2) mask |= MTLColorWriteMaskGreen;
            if (b.write_mask & 4) mask |= MTLColorWriteMaskBlue;
            if (b.write_mask & 8) mask |= MTLColorWriteMaskAlpha;
            c.writeMask = mask;
        }
        if (desc.depth_format != Format::Undefined) pd.depthAttachmentPixelFormat = to_mtl_pixel(desc.depth_format);

        NSError* error = nil;
        id<MTLRenderPipelineState> state = [device_ newRenderPipelineStateWithDescriptor:pd error:&error];
        if (state == nil) {
            ENGINE_LOG_ERROR("Metal: pipeline '{}' creation failed: {}", desc.debug_name,
                             error != nil ? error.localizedDescription.UTF8String : "unknown error");
            return {};
        }

        MetalPipeline p;
        p.state = state;
        if (desc.depth_format != Format::Undefined) {
            MTLDepthStencilDescriptor* dd = [MTLDepthStencilDescriptor new];
            dd.depthCompareFunction = desc.depth.test ? to_mtl(desc.depth.compare) : MTLCompareFunctionAlways;
            dd.depthWriteEnabled = desc.depth.write;
            p.depth = [device_ newDepthStencilStateWithDescriptor:dd];
        }
        p.primitive = to_mtl(desc.topology);
        p.cull = desc.cull_mode == CullMode::None    ? MTLCullModeNone
                 : desc.cull_mode == CullMode::Front ? MTLCullModeFront
                                                     : MTLCullModeBack;
        p.winding = desc.front_face == FrontFace::CounterClockwise ? MTLWindingCounterClockwise : MTLWindingClockwise;
        p.depth_bias = desc.depth_bias;
        std::lock_guard lock(shader_mutex_);
        return pipelines_.insert(std::move(p));
    }
}

bool MetalDevice::create_offscreen_textures(std::uint32_t width, std::uint32_t height) {
    MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:to_mtl_pixel(swapchain_format_)
                                                                                  width:width
                                                                                 height:height
                                                                              mipmapped:NO];
    td.storageMode = MTLStorageModePrivate;
    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    for (std::uint32_t i = 0; i < frames_in_flight_; ++i) {
        id<MTLTexture> t = [device_ newTextureWithDescriptor:td];
        if (t == nil) {
            ENGINE_LOG_ERROR("Metal: offscreen swapchain texture creation failed ({}x{})", width, height);
            return false;
        }
        t.label = @"Offscreen swapchain";
        offscreen_textures_[i] = t;
    }
    return true;
}

bool MetalDevice::create_swapchain(const SwapchainDesc& desc) {
    @autoreleasepool {
        if (desc.format != Format::BGRA8Srgb && desc.format != Format::BGRA8Unorm &&
            desc.format != Format::RGBA16Float) {
            ENGINE_LOG_ERROR("Metal: unsupported swapchain format {}", format_name(desc.format));
            return false;
        }
        if (desc.native_surface == nullptr) {
            // Headless: render targets of the requested size instead of drawables. Nothing
            // presents, so nothing paces the loop except the frame slots (frames in flight).
            if (desc.width == 0 || desc.height == 0) {
                ENGINE_LOG_ERROR("Metal: an offscreen swapchain needs a size");
                return false;
            }
            offscreen_ = true;
            swapchain_format_ = desc.format;
            if (!create_offscreen_textures(desc.width, desc.height)) return false;
            swapchain_width_ = desc.width;
            swapchain_height_ = desc.height;
            ENGINE_LOG_INFO("Metal offscreen swapchain: {}x{} px, {}, {} textures (headless, nothing presented)",
                            swapchain_width_, swapchain_height_, format_name(desc.format), frames_in_flight_);
            return true;
        }
        layer_ = (__bridge CAMetalLayer*)desc.native_surface;
        layer_.device = device_;
        layer_.pixelFormat = to_mtl_pixel(desc.format);
        layer_.framebufferOnly = desc.allow_readback ? NO : YES;
        layer_.maximumDrawableCount = 3;
        layer_.displaySyncEnabled = desc.vsync ? YES : NO;
        layer_.allowsNextDrawableTimeout = YES;
        CGColorSpaceRef srgb = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        layer_.colorspace = srgb;
        CGColorSpaceRelease(srgb);
        swapchain_format_ = desc.format;
        if (!acquire_thread_.joinable()) acquire_thread_ = std::thread([this] { acquire_loop(); });
        resize_swapchain(desc.width, desc.height, desc.content_scale);
        ENGINE_LOG_INFO("Metal swapchain: {}x{} px, scale {:.1f}, {}, vsync {}, 3 drawables", swapchain_width_,
                        swapchain_height_, desc.content_scale, format_name(desc.format), desc.vsync ? "on" : "off");
        return true;
    }
}

void MetalDevice::resize_swapchain(std::uint32_t width, std::uint32_t height, float content_scale) {
    if (offscreen_) {
        // Not called in steady state (headless runs have no window to resize). Frames in
        // flight may still render into the old textures: the command buffers retain them.
        if (width == 0 || height == 0 || (width == swapchain_width_ && height == swapchain_height_)) return;
        @autoreleasepool {
            if (create_offscreen_textures(width, height)) {
                swapchain_width_ = width;
                swapchain_height_ = height;
            }
        }
        return;
    }
    if (layer_ == nil || width == 0 || height == 0) return;
    if (width == swapchain_width_ && height == swapchain_height_ && layer_.contentsScale == content_scale) return;
    layer_.contentsScale = content_scale;
    layer_.drawableSize = CGSizeMake(width, height);
    swapchain_width_ = width;
    swapchain_height_ = height;
}

void MetalDevice::read_frame_gpu_time(id<MTLCommandBuffer> cb) {
    if (cb.status == MTLCommandBufferStatusCompleted && cb.GPUEndTime > cb.GPUStartTime) {
        last_gpu_ms_ = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        // Consecutive frames overlap on the GPU when it is behind (the next one starts before
        // this one ends), which inflates the duration; the spacing of the end times is then
        // the real cost per frame.
        last_gpu_busy_ms_ = last_gpu_ms_;
        if (last_gpu_end_ > 0.0 && cb.GPUEndTime > last_gpu_end_) {
            last_gpu_busy_ms_ = std::min(last_gpu_ms_, (cb.GPUEndTime - last_gpu_end_) * 1000.0);
        }
        last_gpu_end_ = cb.GPUEndTime;
    } else if (cb.status == MTLCommandBufferStatusError) {
        ENGINE_LOG_ERROR("Metal: frame command buffer failed: {}",
                         cb.error != nil ? cb.error.localizedDescription.UTF8String : "unknown");
    }
}

CommandList& MetalDevice::begin_frame() {
    @autoreleasepool {
        ENGINE_PROFILE_SCOPE("rhi::begin_frame");
        if (in_frame_) ENGINE_LOG_ERROR("begin_frame called twice without end_frame");
        ++frame_number_;
        frame_index_ = static_cast<std::uint32_t>(frame_number_ % frames_in_flight_);
        if (frame_number_ > frames_in_flight_) {
            ENGINE_PROFILE_SCOPE("Wait for GPU (frame slot)");
            const std::uint64_t needed = frame_number_ - frames_in_flight_;
            while (![frame_event_ waitUntilSignaledValue:needed timeoutMS:kFrameWaitTimeoutMs]) {
                ENGINE_LOG_WARN("Metal: GPU frame {} has not completed after {} ms", needed, kFrameWaitTimeoutMs);
            }
        }
        // GPU time of finished frames. The frame event fires at the end of a command buffer,
        // a few microseconds before Metal marks it completed and sets its GPU times, so the
        // buffer that last used this slot may not be readable yet. Headless frames are
        // GPU-bound and hit that every frame: wait for it there. With a window, waiting would
        // add to the frame (and when the loop is in phase with the GPU it hits every frame
        // too, which left the reported GPU time frozen at an old value): keep the buffer and
        // read it at the next begin_frame instead, one frame late.
        if (late_cb_ != nil) {
            read_frame_gpu_time(late_cb_);
            if (late_cb_.status >= MTLCommandBufferStatusCompleted) late_cb_ = nil;
        }
        if (id<MTLCommandBuffer> done = frame_cbs_[frame_index_]; done != nil) {
            if (offscreen_ && done.status < MTLCommandBufferStatusCompleted) [done waitUntilCompleted];
            if (done.status < MTLCommandBufferStatusCompleted) {
                late_cb_ = done;  // replaces an older one that never completed (not expected)
            } else {
                read_frame_gpu_time(done);
            }
            frame_cbs_[frame_index_] = nil;
        }
        read_frame_timings(frame_index_);
        current_cb_ = [queue_ commandBuffer];
        cmd_.begin(current_cb_, timing_samples_[frame_index_]);
        cmd_.set_frame_slot(frame_index_);
        in_frame_ = true;
        return cmd_;
    }
}

TextureHandle MetalDevice::acquire_swapchain_texture() {
    @autoreleasepool {
        ENGINE_PROFILE_SCOPE("rhi::acquire_swapchain_texture");
        if (!in_frame_) return {};
        MetalTexture* t = textures_.get(swapchain_texture_);
        if (offscreen_) {
            t->texture = offscreen_textures_[frame_index_];
        } else {
            if (layer_ == nil) return {};
            // Two attempts: a drawable acquired before a resize has the old size and is dropped.
            for (int attempt = 0; attempt < 2 && drawable_ == nil; ++attempt) {
                std::unique_lock lock(acquire_mutex_);
                if (!acquire_requested_ && acquired_ == nil) {
                    acquire_requested_ = true;
                    acquire_requested_at_ = std::chrono::steady_clock::now();
                    acquire_cv_.notify_all();
                }
                {
                    ENGINE_PROFILE_SCOPE("Wait for drawable");
                    acquire_cv_.wait_until(lock, acquire_requested_at_ + kDrawableWaitTimeout,
                                           [this] { return acquired_ != nil || !acquire_requested_; });
                }
                drawable_ = acquired_;
                acquired_ = nil;
                if (drawable_ == nil) break;  // timed out: the request stays pending
                if (drawable_.texture.width != swapchain_width_ ||
                    drawable_.texture.height != swapchain_height_) {
                    drawable_ = nil;
                }
            }
            if (drawable_ == nil) {
                // Not presented; swapchain_visible() reports false until a drawable comes.
                if (presenting_) {
                    ENGINE_LOG_INFO("Metal: no drawable within {} ms (window not composited); "
                                    "skipping frames",
                                    kDrawableWaitTimeout.count());
                    presenting_ = false;
                }
                return {};
            }
            if (!presenting_) {
                ENGINE_LOG_INFO("Metal: drawables available again; presenting");
                presenting_ = true;
            }
            t->texture = drawable_.texture;
        }
        t->desc.width = static_cast<std::uint32_t>(t->texture.width);
        t->desc.height = static_cast<std::uint32_t>(t->texture.height);
        t->desc.format = swapchain_format_;
        t->desc.usage = TextureUsage::RenderTarget;
        return swapchain_texture_;
    }
}

bool MetalDevice::swapchain_visible() {
    if (offscreen_) return true;
    if (layer_ == nil) return false;
    std::lock_guard lock(acquire_mutex_);
    // A drawable is waiting, or none was asked for: render. A request older than the wait
    // timeout is still blocked in nextDrawable: the window is not composited, skip.
    return acquired_ != nil || !acquire_requested_ ||
           std::chrono::steady_clock::now() - acquire_requested_at_ < kDrawableWaitTimeout;
}

void MetalDevice::acquire_loop() {
    ENGINE_PROFILE_THREAD_NAME("Metal drawable acquire");
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);  // wakes the frame: no QoS delay
    std::unique_lock lock(acquire_mutex_);
    while (true) {
        acquire_cv_.wait(lock, [this] { return acquire_stop_ || acquire_requested_; });
        if (acquire_stop_) return;
        CAMetalLayer* layer = layer_;
        lock.unlock();
        // Keep asking until one comes (nextDrawable gives up after 1 s): the request stays
        // pending meanwhile, so swapchain_visible() stays false and the main thread idles.
        id<CAMetalDrawable> drawable = nil;
        bool stop = false;
        while (drawable == nil && !stop) {
            const auto t0 = std::chrono::steady_clock::now();
            @autoreleasepool {
                drawable = [layer nextDrawable];
            }
            if (drawable == nil) {
                // Returned at once (not a timeout, e.g. a zero drawable size): do not spin.
                if (std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(10)) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
                lock.lock();
                stop = acquire_stop_;
                lock.unlock();
            }
        }
        lock.lock();
        acquired_ = drawable;
        acquire_requested_ = false;
        acquire_cv_.notify_all();
    }
}

void MetalDevice::stop_acquire_thread() {
    if (!acquire_thread_.joinable()) return;
    {
        std::lock_guard lock(acquire_mutex_);
        acquire_stop_ = true;
    }
    acquire_cv_.notify_all();
    acquire_thread_.join();  // at most one nextDrawable timeout (1 s)
    acquired_ = nil;
}

void MetalDevice::end_frame() {
    @autoreleasepool {
        ENGINE_PROFILE_SCOPE("rhi::end_frame");
        if (!in_frame_) return;
        cmd_.finish();
        timing_masks_[frame_index_] = timing_supported_ ? cmd_.timed_mask() : 0;
        if (drawable_ != nil) {
            if (present_log_) {
                // Development only (ENGINE_FRAME_LOG): the block is copied to the heap per frame.
                std::shared_ptr<PresentLog> log = present_log_;
                const std::uint64_t frame_id = frame_number_;
                [drawable_ addPresentedHandler:^(id<MTLDrawable> d) {
                    PresentLog::Entry& e = log->entries[frame_id % PresentLog::kSize];
                    e.seconds.store(d.presentedTime, std::memory_order_relaxed);
                    e.id.store(frame_id, std::memory_order_release);
                }];
            }
            if (present_min_duration_ > 0.0 && layer_.displaySyncEnabled) {
                [current_cb_ presentDrawable:drawable_ afterMinimumDuration:present_min_duration_];
            } else {
                [current_cb_ presentDrawable:drawable_];
            }
        }
        [current_cb_ encodeSignalEvent:frame_event_ value:frame_number_];
        [current_cb_ commit];
        frame_cbs_[frame_index_] = current_cb_;
        current_cb_ = nil;
        drawable_ = nil;
        textures_.get(swapchain_texture_)->texture = nil;
        submitted_frames_ = frame_number_;
        in_frame_ = false;
    }
}

void MetalDevice::wait_idle() {
    if (frame_event_ == nil || submitted_frames_ == 0) return;
    while (![frame_event_ waitUntilSignaledValue:submitted_frames_ timeoutMS:kFrameWaitTimeoutMs]) {
        ENGINE_LOG_WARN("Metal: waiting for the GPU to finish frame {}", submitted_frames_);
    }
}

}  // namespace

std::unique_ptr<Device> create_metal_device(const DeviceDesc& desc) {
    auto device = std::make_unique<MetalDevice>();
    if (!device->init(desc)) return nullptr;
    return device;
}

}  // namespace engine::rhi
