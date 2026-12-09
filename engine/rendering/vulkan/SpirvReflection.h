#pragma once

// Minimal SPIR-V reflection for the Vulkan backend: which descriptor bindings each entry point
// of a module uses, and of what kind. The backend builds one push-descriptor set layout per
// pipeline from it, holding only the bindings that pipeline's shaders reference, which keeps
// layouts under VkPhysicalDevicePushDescriptorProperties::maxPushDescriptors (32 on most
// desktop drivers) even though the RHI's binding space (Types.h) spans bindings 0..83.
//
// Portable C++ (no Vulkan headers), so it is unit tested without a GPU. It reads only what
// Slang emits: SPIR-V 1.4+ modules, whose OpEntryPoint interface lists every global variable
// an entry point uses, with explicit DescriptorSet/Binding decorations.

#include <array>
#include <cstdint>
#include <span>
#include <string_view>
#include <string>
#include <vector>

namespace engine::rhi::spirv {

enum class Stage : std::uint8_t { Vertex, Fragment, Compute, Other };

enum class DescriptorKind : std::uint8_t {
    UniformBuffer,          // ConstantBuffer<T> / cbuffer
    StorageBuffer,          // StructuredBuffer, RWStructuredBuffer, ByteAddressBuffer
    SampledImage,           // Texture*
    StorageImage,           // RWTexture*
    Sampler,                // SamplerState, SamplerComparisonState
    AccelerationStructure,  // RaytracingAccelerationStructure
};

// OpTypeImage dimensionality (SPIR-V Dim): 1D, 2D, 3D, Cube.
enum class ImageDim : std::uint8_t { Dim1D, Dim2D, Dim3D, Cube, Other };
// Component type the shader reads from an image.
enum class ScalarKind : std::uint8_t { Float, Int, Uint };

struct Binding {
    std::uint32_t set = 0;
    std::uint32_t binding = 0;
    DescriptorKind kind = DescriptorKind::UniformBuffer;
    std::uint32_t count = 1;  // array size (1 for non-arrays)
    // Images only.
    ImageDim dim = ImageDim::Dim2D;
    bool arrayed = false;
    ScalarKind scalar = ScalarKind::Float;

    friend bool operator==(const Binding&, const Binding&) = default;
};

struct EntryPoint {
    std::string name;
    Stage stage = Stage::Other;
    std::vector<Binding> bindings;  // sorted by (set, binding)
    std::array<std::uint32_t, 3> local_size{1, 1, 1};  // compute: [numthreads]
};

struct Module {
    std::vector<EntryPoint> entry_points;
    std::vector<std::string> capabilities;  // capability names this module declares (known ones)

    const EntryPoint* find(std::string_view name) const {
        for (const EntryPoint& e : entry_points) {
            if (e.name == name) return &e;
        }
        return nullptr;
    }
};

// Parses `words` (a whole SPIR-V module). Returns false and sets `error` when the module is
// malformed or uses a resource type this reflection does not know.
bool reflect(std::span<const std::uint32_t> words, Module& out, std::string& error);

// Merges `add` into `into` (both sorted by binding): bindings present in both must agree on
// kind. Returns false and sets `error` on a conflict.
bool merge_bindings(std::vector<Binding>& into, const std::vector<Binding>& add, std::string& error);

}  // namespace engine::rhi::spirv
