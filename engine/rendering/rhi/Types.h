#pragma once

// RHI value types: handles, formats and the descriptors used to create resources and
// pipelines. Portable C++ only: no Metal, Vulkan or Objective-C type may appear here.
// See engine/rendering/README.md for the design and the mapping to Metal and Vulkan.

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace engine::rhi {

// ---- Handles ------------------------------------------------------------------------
// Resources are referred to by small, trivially copyable handles into backend pools
// (index + generation). A handle with generation 0 is invalid. Using a destroyed handle
// is detected by the generation check in the backend.
template <typename Tag>
struct Handle {
    std::uint32_t index = 0;
    std::uint32_t generation = 0;

    bool valid() const { return generation != 0; }
    friend bool operator==(Handle, Handle) = default;
};

using BufferHandle = Handle<struct BufferTag>;
using TextureHandle = Handle<struct TextureTag>;
using SamplerHandle = Handle<struct SamplerTag>;
using ShaderLibraryHandle = Handle<struct ShaderLibraryTag>;
using GraphicsPipelineHandle = Handle<struct GraphicsPipelineTag>;
using ComputePipelineHandle = Handle<struct ComputePipelineTag>;
using UpscalerHandle = Handle<struct UpscalerTag>;
using HeapHandle = Handle<struct HeapTag>;
// Ray tracing (Phase 10a): a bottom-level structure (triangles of one model, object space) or
// a top-level one (instances of bottom-level structures). See "Ray tracing" in
// engine/rendering/README.md.
using AccelerationStructureHandle = Handle<struct AccelerationStructureTag>;

// ---- Limits and binding slots ---------------------------------------------------------
// Resources are bound to numbered slots per kind, visible to every stage of the current
// pipeline. Slang shaders declare both bindings explicitly (see shaders/README section in
// engine/rendering/README.md):
//   uniform buffer slot N : register(bN), [[vk::binding(N)]]
//   texture slot N        : register(tN), [[vk::binding(16 + N)]]
//   sampler slot N        : register(sN), [[vk::binding(32 + N)]]
//   storage texture slot N: register(uN), [[vk::binding(48 + N)]]
//   storage buffer slot N : register(tN, space1) read-only / register(uN, space1) read-write,
//                           [[vk::binding(64 + N)]], N in [kFirstStorageBufferSlot, 16)
// Metal uses the register index per kind; Vulkan uses one descriptor set (set 0) with the
// offsets above (push descriptors).
//
// Storage textures on Metal: MSL has one texture index space for sampled and writable
// textures, and Slang ignores `u` registers there: it gives each RW texture the lowest
// [[texture(n)]] index that no sampled texture uses. The rule that keeps both backends in
// step: a shader's sampled textures use slots t0..t(k-1) without gaps, and its storage
// textures use u(k), u(k+1), ... in declaration order. The RHI's storage slot N is then
// [[texture(N)]] on Metal and binding 48 + N on Vulkan.
inline constexpr std::uint32_t kMaxUniformBuffers = 8;
// Slots 16..19 (Phase 10b: baked lightmaps) are past the Vulkan sampler bindings: Vulkan binding
// 80 + (N - 16), after the storage buffers. Metal: [[texture(N)]] as for the others.
inline constexpr std::uint32_t kMaxTextures = 20;
inline constexpr std::uint32_t kVulkanHighTextureBindingOffset = 80;
inline constexpr std::uint32_t kMaxSamplers = 8;
inline constexpr std::uint32_t kVulkanTextureBindingOffset = 16;
inline constexpr std::uint32_t kVulkanSamplerBindingOffset = 32;
inline constexpr std::uint32_t kVulkanStorageTextureBindingOffset = 48;
// Storage buffers (StructuredBuffer / RWStructuredBuffer) share MSL's buffer index space
// with uniform buffers: Slang maps a buffer register tN / uN to [[buffer(N)]] whatever its
// space. Uniform buffers use slots 0..7, storage buffers 8..15 (Metal [[buffer(N)]],
// Vulkan binding 64 + N); vertex buffers count down from [[buffer(30)]].
inline constexpr std::uint32_t kFirstStorageBufferSlot = 8;
inline constexpr std::uint32_t kMaxStorageBufferSlots = 16;
inline constexpr std::uint32_t kVulkanStorageBufferBindingOffset = 64;
inline constexpr std::uint32_t kMaxVertexBuffers = 4;
inline constexpr std::uint32_t kMaxVertexAttributes = 8;
inline constexpr std::uint32_t kMaxColorTargets = 4;
inline constexpr std::uint32_t kMaxFramesInFlight = 3;
// GPU pass timing: passes may carry a timing slot (RenderPassDesc::timing_slot,
// begin_compute_pass); Device::read_pass_timings() returns each slot's GPU time.
inline constexpr std::uint32_t kMaxTimedPasses = 46;
inline constexpr std::uint32_t kNoTiming = ~0u;

// ---- Formats -----------------------------------------------------------------------------
// One enum for texture and vertex formats (Vulkan uses VkFormat for both). RGB32Float is a
// vertex format only. Block-compressed formats (BC7, ASTC 4x4) are sampled-only texture
// formats; check Device::supports_format() before creating them.
enum class Format : std::uint8_t {
    Undefined,
    R8Unorm,
    RG8Unorm,
    RGBA8Unorm,
    RGBA8Srgb,
    BGRA8Unorm,
    BGRA8Srgb,
    R16Float,
    RG16Float,
    RGBA16Float,
    RG11B10Float,  // packed unsigned float, renderable and blendable (bloom). Vulkan: B10G11R11_UFLOAT_PACK32
    R32Float,
    RG32Float,
    RGB32Float,
    RGBA32Float,
    D16Unorm,  // shadow maps
    D32Float,
    BC7Unorm,      // desktop GPUs (Vulkan textureCompressionBC); Apple Silicon also has it
    BC7Srgb,
    ASTC4x4Unorm,  // Apple GPUs and most mobile GPUs (Vulkan textureCompressionASTC_LDR)
    ASTC4x4Srgb,
    // Shared-exponent HDR color (sampled only; baked lightmaps). Metal: RGB9E5Float. Vulkan:
    // E5B9G9R9_UFLOAT_PACK32.
    RGB9E5Float,
    // BC6H unsigned half-float RGB, 4x4 blocks of 16 bytes (sampled only; compressed baked
    // lightmaps, assets/Bc6h.h). Metal: BC6H_RGBUfloat (supportsBCTextureCompression). Vulkan:
    // BC6H_UFLOAT_BLOCK (textureCompressionBC). Check supports_format(); the lightmap loader falls
    // back to RGB9E5 where it is missing.
    BC6HUfloat,
    // 32-bit unsigned integer (render target, sampled with Load, storage): the virtual geometry's
    // visibility buffer (README "Virtual geometry"). Not blendable, not filterable. Metal: R32Uint.
    // Vulkan: R32_UINT.
    R32Uint,
};

// Size of one texel block: 1x1 for uncompressed formats, 4x4 for BC7 and ASTC 4x4.
struct FormatBlock {
    std::uint32_t width = 1;
    std::uint32_t height = 1;
    std::uint32_t bytes = 0;  // bytes per block (= bytes per pixel when uncompressed)
};

FormatBlock format_block(Format format);
std::uint32_t format_bytes_per_pixel(Format format);  // 0 for block-compressed formats
bool format_is_depth(Format format);
bool format_is_compressed(Format format);
bool format_is_srgb(Format format);
std::string_view format_name(Format format);
// Bytes of one mip level, rows tightly packed (whole blocks for compressed formats).
std::size_t texture_level_bytes(Format format, std::uint32_t width, std::uint32_t height);

// ---- Buffers -----------------------------------------------------------------------------
enum class BufferUsage : std::uint32_t {
    None = 0,
    Vertex = 1u << 0,
    Index = 1u << 1,
    Uniform = 1u << 2,
    Storage = 1u << 3,
    CopySrc = 1u << 4,
    CopyDst = 1u << 5,
    Indirect = 1u << 6,  // draw arguments (CommandList::draw_indexed_indirect)
    // Read by acceleration structure builds (vertex and index data of bottom-level
    // structures). Metal: no flag needed. Vulkan:
    // ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | SHADER_DEVICE_ADDRESS_BIT.
    AccelerationStructureInput = 1u << 7,
};
constexpr BufferUsage operator|(BufferUsage a, BufferUsage b) {
    return static_cast<BufferUsage>(static_cast<std::uint32_t>(a) | static_cast<std::uint32_t>(b));
}
constexpr bool has_flag(BufferUsage set, BufferUsage flag) {
    return (static_cast<std::uint32_t>(set) & static_cast<std::uint32_t>(flag)) != 0;
}

// Where buffer memory lives and who may touch it.
//   GpuOnly:  device-local; initial data is uploaded once at creation (blocking).
//   Upload:   CPU writes through a persistent mapping, GPU reads (uniform rings, staging).
//   Readback: GPU writes (copies), CPU reads through a persistent mapping after the GPU
//             finished (screenshots).
// The CPU must not write Upload memory that a frame still in flight reads: partition such
// buffers per frame in flight (see rendering/FrameUniforms.h).
enum class MemoryType : std::uint8_t { GpuOnly, Upload, Readback };

struct BufferDesc {
    std::size_t size = 0;
    BufferUsage usage = BufferUsage::None;
    MemoryType memory = MemoryType::GpuOnly;
    std::string_view debug_name;
};

// ---- Textures ----------------------------------------------------------------------------
enum class TextureUsage : std::uint32_t {
    None = 0,
    Sampled = 1u << 0,
    RenderTarget = 1u << 1,
    DepthStencil = 1u << 2,
    Storage = 1u << 3,
    // Contents never leave on-chip tile memory: only valid with LoadOp Clear/DontCare and
    // StoreOp DontCare. Metal: memoryless storage. Vulkan: transient attachment on lazily
    // allocated memory. Saves memory and bandwidth for depth buffers nobody samples.
    Transient = 1u << 4,
};
constexpr TextureUsage operator|(TextureUsage a, TextureUsage b) {
    return static_cast<TextureUsage>(static_cast<std::uint32_t>(a) | static_cast<std::uint32_t>(b));
}
constexpr bool has_flag(TextureUsage set, TextureUsage flag) {
    return (static_cast<std::uint32_t>(set) & static_cast<std::uint32_t>(flag)) != 0;
}

// Texture2DArray: `array_layers` layers (cascaded shadow maps). TextureCube: six faces,
// array_layers must be 6; faces are ordered +X, -X, +Y, -Y, +Z, -Z with the same face
// orientation on Metal and Vulkan. Vulkan creates cubes with CUBE_COMPATIBLE so that
// they can also be viewed as 2D arrays (compute writes). Texture3D: `depth` slices, one
// layer (froxel volumes, 3D LUTs); sampled with trilinear filtering, written by compute.
// TextureCubeArray: array_layers = 6 x cubes, cube i is layers 6i .. 6i + 5 (local reflection
// probes; Metal MTLTextureTypeCubeArray, Vulkan VK_IMAGE_VIEW_TYPE_CUBE_ARRAY on a
// CUBE_COMPATIBLE image). Views of the 6 layers of one cube and mip as a Texture2DArray take
// compute writes.
enum class TextureType : std::uint8_t { Texture2D, Texture2DArray, TextureCube, Texture3D, TextureCubeArray };

struct TextureDesc {
    std::uint32_t width = 1;
    std::uint32_t height = 1;
    std::uint32_t depth = 1;  // Texture3D only
    std::uint32_t mip_levels = 1;
    std::uint32_t array_layers = 1;
    TextureType type = TextureType::Texture2D;
    Format format = Format::RGBA8Unorm;
    TextureUsage usage = TextureUsage::Sampled;
    // Placed resource: created in `heap` at `heap_offset` (a multiple of the alignment from
    // Device::texture_memory_requirements()) instead of in its own allocation. Textures
    // whose ranges overlap alias the same memory: only one of them may hold live data at a
    // time, and the first use of each must start from ResourceState::Undefined (render
    // graph transients; see Device::create_heap()). No initial data.
    HeapHandle heap;
    std::uint64_t heap_offset = 0;
    std::string_view debug_name;
};

// Size and alignment a texture needs when placed in a heap.
struct MemoryRequirements {
    std::uint64_t size = 0;
    std::uint64_t alignment = 1;
};

// A block of device memory for placed (aliasable) resources. GpuOnly memory.
struct HeapDesc {
    std::uint64_t size = 0;
    std::string_view debug_name;
};

// Initial contents of one mip level of layer 0, tightly packed rows unless row_pitch says
// otherwise. For block-compressed formats a "row" is one row of 4x4 blocks.
struct TextureMipData {
    const void* data = nullptr;
    std::size_t row_pitch = 0;  // bytes per row; 0 = tightly packed
};

// A view of a subresource range of a texture, reinterpreted as `type` (for example one
// mip of a cube as a 2D array for compute writes, or one layer of a shadow map array as
// a 2D depth attachment). Views are TextureHandles and can be used wherever a texture
// can. Metal: newTextureViewWithPixelFormat:textureType:levels:slices:. Vulkan: a
// VkImageView; barriers on a view transition only its subresource range.
// Destroy views before the texture they view.
struct TextureViewDesc {
    TextureHandle texture;
    TextureType type = TextureType::Texture2D;
    std::uint32_t base_mip = 0;
    std::uint32_t mip_count = 1;
    std::uint32_t base_layer = 0;
    std::uint32_t layer_count = 1;
    std::string_view debug_name;
};

// ---- Samplers ----------------------------------------------------------------------------
enum class CompareOp : std::uint8_t { Never, Less, LessEqual, Greater, GreaterEqual, Equal, NotEqual, Always };
enum class Filter : std::uint8_t { Nearest, Linear };
enum class AddressMode : std::uint8_t { Repeat, MirroredRepeat, ClampToEdge };

struct SamplerDesc {
    Filter min_filter = Filter::Linear;
    Filter mag_filter = Filter::Linear;
    Filter mip_filter = Filter::Linear;
    AddressMode address_u = AddressMode::Repeat;
    AddressMode address_v = AddressMode::Repeat;
    AddressMode address_w = AddressMode::Repeat;
    float max_anisotropy = 1.0f;  // 1 = off; clamped to the device limit (16)
    // Comparison sampler for depth textures (shadow maps, SamplerComparisonState in
    // Slang): the result is 1 where `reference <compare> texel` holds.
    bool compare_enable = false;
    CompareOp compare = CompareOp::GreaterEqual;
    std::string_view debug_name;
};

// ---- Pipelines ---------------------------------------------------------------------------
// A shader library is one compiled .slang file (all of its entry points). The backend loads
// the ahead-of-time output that matches it from the shader directory:
// <name>.metallib (Metal) or <name>.spv (Vulkan).
struct ShaderStageDesc {
    ShaderLibraryHandle library;
    std::string_view entry_point;
};

enum class VertexStepRate : std::uint8_t { PerVertex, PerInstance };

struct VertexBufferLayout {
    std::uint32_t stride = 0;
    VertexStepRate step_rate = VertexStepRate::PerVertex;
};

// `location` is the Slang vertex input index (declaration order in the input struct).
struct VertexAttribute {
    std::uint32_t location = 0;
    std::uint32_t buffer_slot = 0;
    Format format = Format::Undefined;
    std::uint32_t offset = 0;
};

struct VertexLayout {
    std::array<VertexBufferLayout, kMaxVertexBuffers> buffers{};
    std::uint32_t buffer_count = 0;
    std::array<VertexAttribute, kMaxVertexAttributes> attributes{};
    std::uint32_t attribute_count = 0;
};

enum class PrimitiveTopology : std::uint8_t { TriangleList, TriangleStrip, LineList, PointList };
enum class CullMode : std::uint8_t { None, Front, Back };
enum class FrontFace : std::uint8_t { CounterClockwise, Clockwise };
// The engine uses reverse Z (near = 1, far = 0): depth tests use Greater/GreaterEqual and
// depth attachments clear to 0.
struct DepthState {
    bool test = false;
    bool write = false;
    CompareOp compare = CompareOp::GreaterEqual;
};

enum class BlendFactor : std::uint8_t {
    Zero,
    One,
    SrcColor,
    OneMinusSrcColor,
    SrcAlpha,
    OneMinusSrcAlpha,
    DstColor,
    OneMinusDstColor,
    DstAlpha,
    OneMinusDstAlpha,
};
enum class BlendOp : std::uint8_t { Add, Subtract, ReverseSubtract, Min, Max };

struct BlendState {
    bool enable = false;
    BlendFactor src_color = BlendFactor::One;
    BlendFactor dst_color = BlendFactor::Zero;
    BlendOp color_op = BlendOp::Add;
    BlendFactor src_alpha = BlendFactor::One;
    BlendFactor dst_alpha = BlendFactor::Zero;
    BlendOp alpha_op = BlendOp::Add;
    std::uint8_t write_mask = 0xF;  // RGBA bits

    static BlendState alpha_blend() {
        return {true,          BlendFactor::SrcAlpha, BlendFactor::OneMinusSrcAlpha, BlendOp::Add, BlendFactor::One,
                BlendFactor::OneMinusSrcAlpha, BlendOp::Add, 0xF};
    }
};

// Fully baked pipeline: shaders, vertex input, fixed-function state and attachment formats.
// Created at load time only. Attachment formats instead of a render pass object: Vulkan
// uses dynamic rendering (core in 1.3), Metal has no render pass objects.
// A fragment stage with an invalid library makes a depth-only pipeline (shadow maps).
struct GraphicsPipelineDesc {
    ShaderStageDesc vertex;
    ShaderStageDesc fragment;
    VertexLayout vertex_layout;
    PrimitiveTopology topology = PrimitiveTopology::TriangleList;
    CullMode cull_mode = CullMode::Back;
    FrontFace front_face = FrontFace::CounterClockwise;  // glTF convention
    DepthState depth;
    // Enables depth bias; the values are dynamic state, set with
    // CommandList::set_depth_bias() (Vulkan: VK_DYNAMIC_STATE_DEPTH_BIAS).
    bool depth_bias = false;
    std::array<Format, kMaxColorTargets> color_formats{};
    std::array<BlendState, kMaxColorTargets> blend{};
    std::uint32_t color_count = 0;
    Format depth_format = Format::Undefined;
    std::string_view debug_name;
};

// Compute pipeline. `thread_group_size` must equal the shader's [numthreads(x, y, z)]:
// Vulkan reads it from the SPIR-V, Metal needs it at every dispatch.
struct ComputePipelineDesc {
    ShaderStageDesc compute;
    std::array<std::uint32_t, 3> thread_group_size{8, 8, 1};
    std::string_view debug_name;
};

// ---- Render passes -------------------------------------------------------------------------
enum class LoadOp : std::uint8_t { Load, Clear, DontCare };
enum class StoreOp : std::uint8_t { Store, DontCare };

struct ClearColor {
    float r = 0.0f, g = 0.0f, b = 0.0f, a = 1.0f;
};

struct ColorAttachment {
    TextureHandle texture;
    LoadOp load = LoadOp::Clear;
    StoreOp store = StoreOp::Store;
    ClearColor clear;
};

struct DepthAttachment {
    TextureHandle texture;  // invalid = no depth attachment
    LoadOp load = LoadOp::Clear;
    StoreOp store = StoreOp::DontCare;
    float clear_depth = 0.0f;  // reverse Z: 0 is the far plane
};

struct RenderPassDesc {
    std::array<ColorAttachment, kMaxColorTargets> colors{};
    std::uint32_t color_count = 0;
    DepthAttachment depth;
    std::string_view label;
    // Measure this pass's GPU time into this slot (< kMaxTimedPasses), or kNoTiming.
    // A slot is used by at most one pass per frame.
    std::uint32_t timing_slot = kNoTiming;
};

// ---- Resource states -------------------------------------------------------------------------
// Textures are transitioned explicitly with CommandList::barrier(). Vulkan turns this into
// image layout transitions and pipeline barriers; Metal tracks hazards itself, so the Metal
// backend treats barriers as no-ops. Code must still issue them so that Vulkan is correct.
// Vulkan tracks each texture's layout per mip and layer, so `before` only matters when it is
// Undefined (contents discarded). A texture created without initial data, outside a heap and
// not Transient starts in its read layout, so sampling it before anything wrote it (a
// history buffer on its first frame) is valid, as on Metal.
enum class ResourceState : std::uint8_t {
    Undefined,     // contents may be discarded
    RenderTarget,  // color attachment
    DepthWrite,    // depth attachment, read/write
    DepthRead,     // depth attachment read-only, or sampled depth
    ShaderRead,    // sampled in a shader
    ShaderWrite,   // storage texture written (and possibly read) by compute shaders
    CopySrc,
    CopyDst,
    Present,       // swapchain image handed to the display
    IndirectArgument,  // buffers only: read as draw arguments (CommandList::buffer_barrier)
};

// Origin top-left, y down, in pixels.
struct Viewport {
    float x = 0.0f, y = 0.0f, width = 0.0f, height = 0.0f;
    float min_depth = 0.0f, max_depth = 1.0f;
};

struct ScissorRect {
    std::int32_t x = 0, y = 0;
    std::uint32_t width = 0, height = 0;
};

enum class IndexType : std::uint8_t { Uint16, Uint32 };

// ---- Ray tracing (Phase 10a) ---------------------------------------------------------------
// Hardware ray tracing through inline ray queries in compute shaders (Slang RayQuery: Metal
// intersection_query, Vulkan VK_KHR_ray_query); no ray tracing pipelines or shader tables.
// Check Device::supports_ray_tracing() first. Structures are created at load time (sized
// from their geometry) and built on the GPU by CommandList::build_*(); see README "Ray
// tracing".

// One triangle geometry of a bottom-level structure: positions (three floats at the start of
// each `vertex_stride`-byte vertex) and 32-bit indices. Buffers need
// BufferUsage::AccelerationStructureInput. Ray queries report its index in the structure
// (CommittedGeometryIndex). `opaque = false` lets shaders accept or reject candidate hits
// (alpha-tested materials); each candidate is reported at most once.
struct RayTracingGeometry {
    BufferHandle vertex_buffer;
    std::size_t vertex_offset = 0;   // bytes to the first vertex
    std::uint32_t vertex_stride = 12;
    std::uint32_t vertex_count = 0;  // highest index + 1
    BufferHandle index_buffer;
    std::size_t index_offset = 0;    // bytes, multiple of 4
    std::uint32_t triangle_count = 0;
    bool opaque = true;
};

struct BottomLevelDesc {
    const RayTracingGeometry* geometries = nullptr;
    std::uint32_t geometry_count = 0;
    std::string_view debug_name;
};

// A top-level structure holds up to `max_instances` instances of the bottom-level structures
// listed here (fixed at creation; RayTracingInstance::blas_index points into the list). The
// backend keeps its own instance memory (one region per frame in flight) and scratch space,
// so building it every frame allocates nothing.
struct TopLevelDesc {
    std::uint32_t max_instances = 0;
    const AccelerationStructureHandle* bottom_levels = nullptr;
    std::uint32_t bottom_level_count = 0;
    std::string_view debug_name;
};

// One instance of a top-level build: object-to-world transform as three rows of a 3x4
// row-major matrix (Vulkan VkTransformMatrixKHR; Metal stores it column-major, converted by
// the backend), the bottom-level structure, a 24-bit user id (CommittedInstanceID) and an
// 8-bit visibility mask (ANDed with the ray's mask).
struct RayTracingInstance {
    std::array<float, 12> transform{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
    std::uint32_t blas_index = 0;
    std::uint32_t user_id = 0;
    std::uint8_t mask = 0xFF;
};

// ---- Temporal upscaling ---------------------------------------------------------------------
// A temporal upscaler turns a jittered, aliased color image at the internal resolution into
// an anti-aliased image at the output resolution, using depth, motion vectors and its own
// history. It replaces TAA when active. Backends: MetalFX temporal scaler (Apple). The
// Vulkan backend has none yet (UpscalerKind::None): the plan is AMD FidelityFX FSR (2.x/3.x
// upscaler, Vulkan backend of the FidelityFX SDK), ffxFsr*ContextCreate at create time and
// ffxFsr*ContextDispatch on the frame's VkCommandBuffer at upscale(). Creation may compile
// pipelines and allocate internal history: load or resize time only.
enum class UpscalerKind : std::uint8_t { None, MetalFXTemporal, FidelityFXSuperResolution };

struct UpscalerDesc {
    std::uint32_t input_width = 0;  // internal (render) resolution
    std::uint32_t input_height = 0;
    std::uint32_t output_width = 0;
    std::uint32_t output_height = 0;
    Format color_format = Format::RGBA16Float;  // linear HDR scene color
    Format depth_format = Format::D32Float;
    Format motion_format = Format::RG16Float;
    Format output_format = Format::RGBA16Float;
    bool depth_reversed = true;  // the engine's convention (near = 1)
    std::string_view debug_name;
};

// Inputs of one upscale. Recorded outside passes. States: color, depth, motion and
// exposure in ShaderRead, output in ShaderWrite. Texture usage: inputs Sampled, output
// Sampled | Storage | RenderTarget (MetalFX writes it from its own render and compute work).
struct UpscaleParams {
    TextureHandle color;
    TextureHandle depth;
    TextureHandle motion;
    TextureHandle exposure;  // optional 1x1 R16Float: exposure the tone mapper applies
    TextureHandle output;
    // Sub-pixel jitter of this frame's projection in input pixels (x right, y down): the
    // offset by which the rasterized image was shifted. Both MetalFX and FSR take it in
    // pixels; the backend applies its API's sign convention.
    float jitter_x = 0.0f;
    float jitter_y = 0.0f;
    // Multiplies the motion texture to give input pixels (x right, y down), pointing from
    // the current position to the previous frame's position.
    float motion_scale_x = 1.0f;
    float motion_scale_y = 1.0f;
    bool reset = false;  // drop history (first frame, camera cut, resize)
    // No timing slot: MetalFX's passes cannot carry counter samples, and a marker pass is
    // not reliably ordered after its work. Time the first pass that reads the output
    // instead (exclusive accounting then charges it the upscaler's time).
};

}  // namespace engine::rhi
