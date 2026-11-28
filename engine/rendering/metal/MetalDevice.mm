// Metal backend for the RHI (rendering/rhi/Device.h). Objective-C++ with ARC.
//
// Mapping (see engine/rendering/README.md for the full rationale):
// - Handles index HandlePools of small structs that hold strong ARC references.
// - Frames in flight: a MTLSharedEvent signalled with the frame number at the end of each
//   frame's command buffer; begin_frame() waits for frame N - frames_in_flight.
// - Swapchain: CAMetalLayer with displaySyncEnabled (vsync) and 3 drawables. The current
//   drawable's texture lives in a reserved texture slot for the duration of the frame.
// - Bindings: uniform slot N -> [[buffer(N)]], texture slot N -> [[texture(N)]], sampler
//   slot N -> [[sampler(N)]], bound to both the vertex and fragment stage. Vertex buffer
//   slot N -> [[buffer(30 - N)]] so it never collides with uniform slots.
// - Barriers are no-ops: resources use Metal's automatic hazard tracking.
// - Destruction is immediate: command buffers retain the resources they reference, so
//   releasing our reference while a frame is in flight is safe.

#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <string>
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

// ---- Conversions --------------------------------------------------------------------------

MTLPixelFormat to_mtl_pixel(Format f) {
    switch (f) {
        case Format::R8Unorm: return MTLPixelFormatR8Unorm;
        case Format::RG8Unorm: return MTLPixelFormatRG8Unorm;
        case Format::RGBA8Unorm: return MTLPixelFormatRGBA8Unorm;
        case Format::RGBA8Srgb: return MTLPixelFormatRGBA8Unorm_sRGB;
        case Format::BGRA8Unorm: return MTLPixelFormatBGRA8Unorm;
        case Format::BGRA8Srgb: return MTLPixelFormatBGRA8Unorm_sRGB;
        case Format::RGBA16Float: return MTLPixelFormatRGBA16Float;
        case Format::R32Float: return MTLPixelFormatR32Float;
        case Format::RG32Float: return MTLPixelFormatRG32Float;
        case Format::RGBA32Float: return MTLPixelFormatRGBA32Float;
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
};

class MetalDevice;

// ---- Command list -------------------------------------------------------------------------

class MetalCommandList final : public CommandList {
public:
    explicit MetalCommandList(MetalDevice& device);

    void begin(id<MTLCommandBuffer> cb) {
        cb_ = cb;
        debug_depth_ = 0;
    }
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
    void draw(std::uint32_t vertex_count, std::uint32_t instance_count, std::uint32_t first_vertex,
              std::uint32_t first_instance) override;
    void draw_indexed(std::uint32_t index_count, std::uint32_t instance_count, std::uint32_t first_index,
                      std::int32_t vertex_offset, std::uint32_t first_instance) override;
    void barrier(TextureHandle, ResourceState, ResourceState) override {}  // automatic hazard tracking
    void copy_texture_to_buffer(TextureHandle src, BufferHandle dst, std::size_t dst_offset,
                                std::size_t row_pitch) override;
    void push_debug_group(std::string_view name) override;
    void pop_debug_group() override;

private:
    NSString* label(std::string_view s);

    MetalDevice& device_;
    id<MTLCommandBuffer> cb_ = nil;
    id<MTLRenderCommandEncoder> encoder_ = nil;
    MTLRenderPassDescriptor* pass_desc_ = nil;  // reused for every pass
    const MetalPipeline* pipeline_ = nullptr;
    id<MTLBuffer> index_buffer_ = nil;
    std::size_t index_offset_ = 0;
    MTLIndexType index_type_ = MTLIndexTypeUInt32;
    std::uint32_t index_size_ = 4;

    // Debug group nesting: true = pushed on the render encoder, false = on the command buffer.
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
    MetalDevice() : cmd_(*this) {}
    ~MetalDevice() override;

    bool init(const DeviceDesc& desc);

    DeviceInfo info() const override { return {"Metal", device_name_, unified_memory_}; }
    std::uint32_t frames_in_flight() const override { return frames_in_flight_; }
    std::size_t uniform_buffer_alignment() const override { return kUniformAlignment; }

    BufferHandle create_buffer(const BufferDesc& desc, const void* initial_data) override;
    TextureHandle create_texture(const TextureDesc& desc, std::span<const TextureMipData> initial_data) override;
    SamplerHandle create_sampler(const SamplerDesc& desc) override;
    ShaderLibraryHandle load_shader_library(std::string_view name) override;
    GraphicsPipelineHandle create_graphics_pipeline(const GraphicsPipelineDesc& desc) override;

    void destroy(BufferHandle h) override { remove(buffers_, h); }
    void destroy(TextureHandle h) override {
        if (h == swapchain_texture_) return;  // owned by the swapchain
        remove(textures_, h);
    }
    void destroy(SamplerHandle h) override { remove(samplers_, h); }
    void destroy(ShaderLibraryHandle h) override { remove(libraries_, h); }
    void destroy(GraphicsPipelineHandle h) override { remove(pipelines_, h); }

    void* mapped_data(BufferHandle h) override {
        MetalBuffer* b = buffers_.get(h);
        if (b == nullptr || b->memory == MemoryType::GpuOnly) return nullptr;
        return [b->buffer contents];
    }

    bool create_swapchain(const SwapchainDesc& desc) override;
    void resize_swapchain(std::uint32_t width, std::uint32_t height, float content_scale) override;
    Format swapchain_format() const override { return swapchain_format_; }

    CommandList& begin_frame() override;
    std::uint32_t frame_index() const override { return frame_index_; }
    TextureHandle acquire_swapchain_texture() override;
    std::uint32_t swapchain_width() const override { return swapchain_width_; }
    std::uint32_t swapchain_height() const override { return swapchain_height_; }
    void end_frame() override;
    void wait_idle() override;
    double last_gpu_frame_ms() const override { return last_gpu_ms_; }

    // Lookups for the command list.
    MetalBuffer* buffer(BufferHandle h) { return buffers_.get(h); }
    MetalTexture* texture(TextureHandle h) { return textures_.get(h); }
    MetalSampler* sampler(SamplerHandle h) { return samplers_.get(h); }
    MetalPipeline* pipeline(GraphicsPipelineHandle h) { return pipelines_.get(h); }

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

    // Swapchain
    CAMetalLayer* layer_ = nil;
    Format swapchain_format_ = Format::Undefined;
    std::uint32_t swapchain_width_ = 0;
    std::uint32_t swapchain_height_ = 0;
    TextureHandle swapchain_texture_;  // reserved slot, re-pointed at each drawable
    id<CAMetalDrawable> drawable_ = nil;

    // Frames
    MetalCommandList cmd_;
    std::uint32_t frames_in_flight_ = 3;
    std::uint32_t frame_index_ = 0;
    std::uint64_t frame_number_ = 0;     // frames begun; frame N signals N when it completes
    std::uint64_t submitted_frames_ = 0;
    std::array<id<MTLCommandBuffer>, kMaxFramesInFlight> frame_cbs_{};
    id<MTLCommandBuffer> current_cb_ = nil;
    bool in_frame_ = false;
    double last_gpu_ms_ = -1.0;
};

// ---- MetalCommandList implementation ------------------------------------------------------

MetalCommandList::MetalCommandList(MetalDevice& device) : device_(device) {
    pass_desc_ = [MTLRenderPassDescriptor renderPassDescriptor];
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

void MetalCommandList::finish() {
    if (encoder_ != nil) end_render_pass();
    while (debug_depth_ > 0) pop_debug_group();
    cb_ = nil;
}

void MetalCommandList::begin_render_pass(const RenderPassDesc& desc) {
    if (encoder_ != nil) {
        ENGINE_LOG_ERROR("begin_render_pass: a render pass is already open");
        end_render_pass();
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
    if (b == nullptr || encoder_ == nil || slot >= kMaxUniformBuffers) return;
    [encoder_ setVertexBuffer:b->buffer offset:offset atIndex:slot];
    [encoder_ setFragmentBuffer:b->buffer offset:offset atIndex:slot];
}

void MetalCommandList::set_texture(std::uint32_t slot, TextureHandle handle) {
    const MetalTexture* t = device_.texture(handle);
    if (t == nullptr || encoder_ == nil || slot >= kMaxTextures) return;
    [encoder_ setVertexTexture:t->texture atIndex:slot];
    [encoder_ setFragmentTexture:t->texture atIndex:slot];
}

void MetalCommandList::set_sampler(std::uint32_t slot, SamplerHandle handle) {
    const MetalSampler* s = device_.sampler(handle);
    if (s == nullptr || encoder_ == nil || slot >= kMaxSamplers) return;
    [encoder_ setVertexSamplerState:s->sampler atIndex:slot];
    [encoder_ setFragmentSamplerState:s->sampler atIndex:slot];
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

void MetalCommandList::copy_texture_to_buffer(TextureHandle src, BufferHandle dst, std::size_t dst_offset,
                                              std::size_t row_pitch) {
    const MetalTexture* t = device_.texture(src);
    const MetalBuffer* b = device_.buffer(dst);
    if (t == nullptr || b == nullptr || cb_ == nil) return;
    if (encoder_ != nil) {
        ENGINE_LOG_ERROR("copy_texture_to_buffer inside a render pass");
        return;
    }
    const std::size_t needed = dst_offset + row_pitch * t->desc.height;
    if (needed > b->size || row_pitch < std::size_t{t->desc.width} * format_bytes_per_pixel(t->desc.format)) {
        ENGINE_LOG_ERROR("copy_texture_to_buffer: destination buffer too small");
        return;
    }
    id<MTLBlitCommandEncoder> blit = [cb_ blitCommandEncoder];
    [blit copyFromTexture:t->texture
                     sourceSlice:0
                     sourceLevel:0
                    sourceOrigin:MTLOriginMake(0, 0, 0)
                      sourceSize:MTLSizeMake(t->desc.width, t->desc.height, 1)
                        toBuffer:b->buffer
               destinationOffset:dst_offset
          destinationBytesPerRow:row_pitch
        destinationBytesPerImage:row_pitch * t->desc.height];
    [blit endEncoding];
}

void MetalCommandList::push_debug_group(std::string_view name) {
    if (debug_depth_ >= debug_on_encoder_.size()) return;
    NSString* s = label(name);
    const bool on_encoder = encoder_ != nil;
    if (on_encoder) {
        [encoder_ pushDebugGroup:s];
    } else if (cb_ != nil) {
        [cb_ pushDebugGroup:s];
    } else {
        return;
    }
    debug_on_encoder_[debug_depth_++] = on_encoder;
}

void MetalCommandList::pop_debug_group() {
    if (debug_depth_ == 0) return;
    const bool on_encoder = debug_on_encoder_[--debug_depth_];
    if (on_encoder) {
        if (encoder_ != nil) [encoder_ popDebugGroup];
    } else if (cb_ != nil) {
        [cb_ popDebugGroup];
    }
}

// ---- MetalDevice implementation -----------------------------------------------------------

MetalDevice::~MetalDevice() {
    if (device_ != nil) wait_idle();
    drawable_ = nil;
    frame_cbs_ = {};
    current_cb_ = nil;
    pipelines_.clear();
    libraries_.clear();
    samplers_.clear();
    textures_.clear();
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
        device_name_ = device_.name.UTF8String;
        unified_memory_ = device_.hasUnifiedMemory;
        shader_dir_ = desc.shader_dir;
        frames_in_flight_ = std::clamp<std::uint32_t>(desc.frames_in_flight, 1, kMaxFramesInFlight);

        // Reserve the swapchain texture slot up front so acquiring never touches the pool.
        swapchain_texture_ = textures_.insert(MetalTexture{});

        ENGINE_LOG_INFO("Metal device: {} ({} memory, {} frames in flight, max buffer {} MB)", device_name_,
                        unified_memory_ ? "unified" : "discrete", frames_in_flight_,
                        device_.maxBufferLength / (1024 * 1024));
        return true;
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
        const std::uint32_t bpp = format_bytes_per_pixel(desc.format);
        // Pack every provided mip into one staging buffer.
        std::size_t total = 0;
        for (std::size_t m = 0; m < mips.size(); ++m) {
            const std::uint32_t w = std::max(1u, desc.width >> m), h = std::max(1u, desc.height >> m);
            total += std::size_t{w} * h * bpp;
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
            const std::size_t row = std::size_t{w} * bpp;
            const std::size_t src_pitch = mips[m].row_pitch != 0 ? mips[m].row_pitch : row;
            const auto* src = static_cast<const std::uint8_t*>(mips[m].data);
            for (std::uint32_t y = 0; y < h; ++y) std::memcpy(base + offset + y * row, src + y * src_pitch, row);
            [blit copyFromBuffer:staging
                       sourceOffset:offset
                  sourceBytesPerRow:row
                sourceBytesPerImage:row * h
                         sourceSize:MTLSizeMake(w, h, 1)
                          toTexture:dst
                   destinationSlice:0
                   destinationLevel:m
                  destinationOrigin:MTLOriginMake(0, 0, 0)];
            offset += row * h;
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

TextureHandle MetalDevice::create_texture(const TextureDesc& desc, std::span<const TextureMipData> initial_data) {
    @autoreleasepool {
        const MTLPixelFormat pf = to_mtl_pixel(desc.format);
        if (pf == MTLPixelFormatInvalid || desc.width == 0 || desc.height == 0 || desc.mip_levels == 0) {
            ENGINE_LOG_ERROR("Metal: texture '{}' has an invalid description", desc.debug_name);
            return {};
        }
        if (initial_data.size() > desc.mip_levels) {
            ENGINE_LOG_ERROR("Metal: texture '{}': more initial mips than mip levels", desc.debug_name);
            return {};
        }
        MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pf
                                                                                      width:desc.width
                                                                                     height:desc.height
                                                                                  mipmapped:NO];
        td.mipmapLevelCount = desc.mip_levels;
        MTLTextureUsage usage = 0;
        if (has_flag(desc.usage, TextureUsage::Sampled)) usage |= MTLTextureUsageShaderRead;
        if (has_flag(desc.usage, TextureUsage::Storage)) usage |= MTLTextureUsageShaderWrite;
        if (has_flag(desc.usage, TextureUsage::RenderTarget) || has_flag(desc.usage, TextureUsage::DepthStencil)) {
            usage |= MTLTextureUsageRenderTarget;
        }
        td.usage = usage;
        td.storageMode = has_flag(desc.usage, TextureUsage::Transient) ? MTLStorageModeMemoryless
                                                                       : MTLStorageModePrivate;
        id<MTLTexture> tex = [device_ newTextureWithDescriptor:td];
        if (tex == nil) {
            ENGINE_LOG_ERROR("Metal: texture '{}' ({}x{} {}) creation failed", desc.debug_name, desc.width,
                             desc.height, format_name(desc.format));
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
        if (fs::is_regular_file(lib_path)) {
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
        return libraries_.insert(MetalShaderLibrary{library, n});
    }
}

GraphicsPipelineHandle MetalDevice::create_graphics_pipeline(const GraphicsPipelineDesc& desc) {
    @autoreleasepool {
        auto function = [&](const ShaderStageDesc& stage) -> id<MTLFunction> {
            const MetalShaderLibrary* lib = libraries_.get(stage.library);
            if (lib == nullptr) return nil;
            id<MTLFunction> f = [lib->library newFunctionWithName:to_ns(stage.entry_point)];
            if (f == nil) {
                ENGINE_LOG_ERROR("Metal: entry point '{}' not found in shader library '{}'", stage.entry_point,
                                 lib->name);
            }
            return f;
        };
        id<MTLFunction> vs = function(desc.vertex);
        id<MTLFunction> fs = function(desc.fragment);
        if (vs == nil || fs == nil) {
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
        return pipelines_.insert(std::move(p));
    }
}

bool MetalDevice::create_swapchain(const SwapchainDesc& desc) {
    @autoreleasepool {
        if (desc.native_surface == nullptr) {
            ENGINE_LOG_ERROR("Metal: swapchain needs a CAMetalLayer");
            return false;
        }
        if (desc.format != Format::BGRA8Srgb && desc.format != Format::BGRA8Unorm &&
            desc.format != Format::RGBA16Float) {
            ENGINE_LOG_ERROR("Metal: unsupported swapchain format {}", format_name(desc.format));
            return false;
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
        resize_swapchain(desc.width, desc.height, desc.content_scale);
        ENGINE_LOG_INFO("Metal swapchain: {}x{} px, scale {:.1f}, {}, vsync {}, 3 drawables", swapchain_width_,
                        swapchain_height_, desc.content_scale, format_name(desc.format), desc.vsync ? "on" : "off");
        return true;
    }
}

void MetalDevice::resize_swapchain(std::uint32_t width, std::uint32_t height, float content_scale) {
    if (layer_ == nil || width == 0 || height == 0) return;
    if (width == swapchain_width_ && height == swapchain_height_ && layer_.contentsScale == content_scale) return;
    layer_.contentsScale = content_scale;
    layer_.drawableSize = CGSizeMake(width, height);
    swapchain_width_ = width;
    swapchain_height_ = height;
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
        // The command buffer that last used this slot has completed: read its GPU time.
        if (id<MTLCommandBuffer> done = frame_cbs_[frame_index_]; done != nil) {
            if (done.status == MTLCommandBufferStatusCompleted && done.GPUEndTime > done.GPUStartTime) {
                last_gpu_ms_ = (done.GPUEndTime - done.GPUStartTime) * 1000.0;
            } else if (done.status == MTLCommandBufferStatusError) {
                ENGINE_LOG_ERROR("Metal: frame command buffer failed: {}",
                                 done.error != nil ? done.error.localizedDescription.UTF8String : "unknown");
            }
            frame_cbs_[frame_index_] = nil;
        }
        current_cb_ = [queue_ commandBuffer];
        cmd_.begin(current_cb_);
        in_frame_ = true;
        return cmd_;
    }
}

TextureHandle MetalDevice::acquire_swapchain_texture() {
    @autoreleasepool {
        ENGINE_PROFILE_SCOPE("rhi::acquire_swapchain_texture");
        if (layer_ == nil || !in_frame_) return {};
        if (drawable_ == nil) drawable_ = [layer_ nextDrawable];
        if (drawable_ == nil) return {};
        MetalTexture* t = textures_.get(swapchain_texture_);
        t->texture = drawable_.texture;
        t->desc.width = static_cast<std::uint32_t>(t->texture.width);
        t->desc.height = static_cast<std::uint32_t>(t->texture.height);
        t->desc.format = swapchain_format_;
        t->desc.usage = TextureUsage::RenderTarget;
        return swapchain_texture_;
    }
}

void MetalDevice::end_frame() {
    @autoreleasepool {
        ENGINE_PROFILE_SCOPE("rhi::end_frame");
        if (!in_frame_) return;
        cmd_.finish();
        if (drawable_ != nil) [current_cb_ presentDrawable:drawable_];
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
