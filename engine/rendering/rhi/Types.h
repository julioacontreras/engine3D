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

// ---- Limits and binding slots ---------------------------------------------------------
// Resources are bound to numbered slots per kind, visible to every stage of the current
// pipeline. Slang shaders declare both bindings explicitly (see shaders/README section in
// engine/rendering/README.md):
//   uniform buffer slot N : register(bN), [[vk::binding(N)]]
//   texture slot N        : register(tN), [[vk::binding(16 + N)]]
//   sampler slot N        : register(sN), [[vk::binding(32 + N)]]
// Metal uses the register index per kind; Vulkan uses one descriptor set (set 0) with the
// offsets above (push descriptors).
inline constexpr std::uint32_t kMaxUniformBuffers = 8;
inline constexpr std::uint32_t kMaxTextures = 16;
inline constexpr std::uint32_t kMaxSamplers = 8;
inline constexpr std::uint32_t kVulkanTextureBindingOffset = 16;
inline constexpr std::uint32_t kVulkanSamplerBindingOffset = 32;
inline constexpr std::uint32_t kMaxVertexBuffers = 4;
inline constexpr std::uint32_t kMaxVertexAttributes = 8;
inline constexpr std::uint32_t kMaxColorTargets = 4;
inline constexpr std::uint32_t kMaxFramesInFlight = 3;

// ---- Formats -----------------------------------------------------------------------------
// One enum for texture and vertex formats (Vulkan uses VkFormat for both). RGB32Float is a
// vertex format only.
enum class Format : std::uint8_t {
    Undefined,
    R8Unorm,
    RG8Unorm,
    RGBA8Unorm,
    RGBA8Srgb,
    BGRA8Unorm,
    BGRA8Srgb,
    RGBA16Float,
    R32Float,
    RG32Float,
    RGB32Float,
    RGBA32Float,
    D32Float,
};

std::uint32_t format_bytes_per_pixel(Format format);
bool format_is_depth(Format format);
std::string_view format_name(Format format);

// ---- Buffers -----------------------------------------------------------------------------
enum class BufferUsage : std::uint32_t {
    None = 0,
    Vertex = 1u << 0,
    Index = 1u << 1,
    Uniform = 1u << 2,
    Storage = 1u << 3,
    CopySrc = 1u << 4,
    CopyDst = 1u << 5,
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

struct TextureDesc {
    std::uint32_t width = 1;
    std::uint32_t height = 1;
    std::uint32_t mip_levels = 1;
    Format format = Format::RGBA8Unorm;
    TextureUsage usage = TextureUsage::Sampled;
    std::string_view debug_name;
};

// Initial contents of one mip level, tightly packed rows unless row_pitch says otherwise.
struct TextureMipData {
    const void* data = nullptr;
    std::size_t row_pitch = 0;  // bytes per row; 0 = width * bytes per pixel
};

// ---- Samplers ----------------------------------------------------------------------------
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
enum class CompareOp : std::uint8_t { Never, Less, LessEqual, Greater, GreaterEqual, Equal, NotEqual, Always };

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
struct GraphicsPipelineDesc {
    ShaderStageDesc vertex;
    ShaderStageDesc fragment;
    VertexLayout vertex_layout;
    PrimitiveTopology topology = PrimitiveTopology::TriangleList;
    CullMode cull_mode = CullMode::Back;
    FrontFace front_face = FrontFace::CounterClockwise;  // glTF convention
    DepthState depth;
    std::array<Format, kMaxColorTargets> color_formats{};
    std::array<BlendState, kMaxColorTargets> blend{};
    std::uint32_t color_count = 0;
    Format depth_format = Format::Undefined;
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
};

// ---- Resource states -------------------------------------------------------------------------
// Textures are transitioned explicitly with CommandList::barrier(). Vulkan turns this into
// image layout transitions and pipeline barriers; Metal tracks hazards itself, so the Metal
// backend treats barriers as no-ops. Code must still issue them so that Vulkan is correct.
enum class ResourceState : std::uint8_t {
    Undefined,     // contents may be discarded
    RenderTarget,  // color attachment
    DepthWrite,    // depth attachment, read/write
    DepthRead,     // depth attachment read-only, or sampled depth
    ShaderRead,    // sampled in a shader
    CopySrc,
    CopyDst,
    Present,       // swapchain image handed to the display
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

}  // namespace engine::rhi
