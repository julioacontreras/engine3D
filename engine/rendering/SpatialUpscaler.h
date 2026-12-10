// FSR 1-style spatial upscaling (README "Spatial upscaling (FSR 1)"; shaders/fsr_upscale.slang):
// edge-adaptive upsampling (EASU) of TAA's anti-aliased image from the render resolution to the
// output resolution, then robust contrast-adaptive sharpening (RCAS). The engine's own
// implementation of the algorithm AMD published as FidelityFX Super Resolution 1; plain compute
// passes through the RHI, so it runs on every backend. It is the "FSR" mapping of the plan's
// upscaling on Vulkan, which has no vendor temporal upscaler (rhi::UpscalerKind::None).
//
// The renderer owns the textures (the EASU result is a frame graph transient, the RCAS result a
// persistent texture that becomes the resolved image); this class owns the two pipelines.

#pragma once

#include <cstdint>

#include <glm/glm.hpp>

#include "rendering/ShaderHotReload.h"
#include "rendering/UniformRing.h"
#include "rendering/rhi/Device.h"

namespace engine {

namespace gpu {
struct FsrParams {
    glm::vec4 input;   // xy input size, zw reciprocal
    glm::vec4 output;  // xy output size, zw reciprocal
    glm::vec4 params;  // x exposure (linear, fixed part), y automatic exposure (1: x 2^state.x), z RCAS sharpness
};
static_assert(sizeof(FsrParams) == 48);
}  // namespace gpu

namespace fsr {

// Render scales the upscaler accepts (render / output size per axis). Below 0.5 EASU's 12-tap
// footprint no longer covers the output pixel's input neighbourhood.
inline constexpr float kMinScale = 0.5f;
inline constexpr float kMaxScale = 1.0f;

// Default RCAS sharpness (0 none .. 1 strongest), chosen by PSNR against native rendering
// (README "Spatial upscaling (FSR 1)").
inline constexpr float kDefaultSharpness = 0.2f;

// Render size for an output size and a render scale (clamped to [kMinScale, kMaxScale]), at
// least 1 pixel per axis.
glm::uvec2 render_size(std::uint32_t output_width, std::uint32_t output_height, float scale);

// The pass constants. `exposure` is the fixed (linear) part of the exposure, `auto_exposure`
// multiplies it by the GPU adaptation state; `sharpness` is clamped to [0, 1].
gpu::FsrParams make_params(std::uint32_t input_width, std::uint32_t input_height, std::uint32_t output_width,
                           std::uint32_t output_height, float exposure, bool auto_exposure, float sharpness);

// Thread groups (8 x 8) covering an image.
inline std::uint32_t groups(std::uint32_t pixels) { return (pixels + 7u) / 8u; }

}  // namespace fsr

class SpatialUpscaler {
public:
    // Format of the EASU result (compressed color in [0, 1), read by RCAS) and of the output
    // (decompressed HDR, the resolved image).
    static constexpr rhi::Format kIntermediateFormat = rhi::Format::RGBA16Float;

    bool init(rhi::Device& device, PipelineRegistry& pipelines);
    void shutdown(rhi::Device& device);
    bool ready() const { return easu_.valid() && rcas_.valid(); }

    // Pushes this frame's constants (once per frame, before recording).
    void prepare(UniformRing& uniforms, const gpu::FsrParams& params);
    // EASU: `input` (render size, ShaderRead) -> `intermediate` (output size, Storage/ShaderWrite).
    void record_easu(rhi::CommandList& cmd, rhi::TextureHandle input, rhi::TextureHandle intermediate,
                     rhi::BufferHandle exposure_state, std::uint32_t timing_slot = rhi::kNoTiming);
    // RCAS: `intermediate` (ShaderRead) -> `output` (output size, Storage/ShaderWrite).
    void record_rcas(rhi::CommandList& cmd, rhi::TextureHandle intermediate, rhi::TextureHandle output,
                     rhi::BufferHandle exposure_state, std::uint32_t timing_slot = rhi::kNoTiming);

private:
    rhi::ComputePipelineHandle easu_, rcas_;
    UniformRing::Allocation params_;
    std::uint32_t output_width_ = 0, output_height_ = 0;
};

}  // namespace engine
