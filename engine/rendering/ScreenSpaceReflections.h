#pragma once

// Screen-space reflections (README "Screen-space reflections"). Render-graph passes after
// the forward pass, which then also writes the SSR inputs (octahedral normal; specular
// weight and roughness):
//   Hi-Z:      closest-depth pyramid at half the internal resolution (ssr_hiz.slang);
//   trace:     one hierarchical ray per half-resolution pixel into last frame's resolved
//              image, mirror or GGX-sampled by roughness, with a cutoff (ssr_trace.slang);
//   temporal:  reprojected, neighbourhood-clamped accumulation (ssr_temporal.slang);
//   composite: depth-aware upsample; replaces the prefiltered environment by the reflection
//              by its confidence, additively onto the HDR color (ssr_composite.slang).
// Where a ray finds nothing (off screen, behind a surface, too rough) the IBL stays.
// Needs last frame's resolved color: TAA or the temporal upscaler (off without them).

#include <array>
#include <cstdint>

#include <glm/glm.hpp>

#include "rendering/ShaderHotReload.h"
#include "rendering/UniformRing.h"
#include "rendering/rhi/Device.h"

namespace engine {

namespace gpu {
struct SsrParams {
    glm::vec4 size;    // xy trace resolution, zw 1 / size
    glm::vec4 params;  // x max roughness, y thickness (m), z max distance (m), w intensity
    glm::vec4 frame;   // x frame index, y history valid, z near plane, w history weight
    glm::vec4 hiz;     // x Hi-Z mips, y max iterations, zw full-resolution size
};
}  // namespace gpu

class ScreenSpaceReflections {
public:
    // Five levels (1/2 .. 1/32 of the internal resolution): each mip is a compute pass with a
    // fixed cost, and rays rarely skip more than 16 Hi-Z texels at once.
    static constexpr std::uint32_t kMaxHizMips = 5;
    static constexpr rhi::Format kNormalFormat = rhi::Format::RG16Float;
    static constexpr rhi::Format kReflectionFormat = rhi::Format::RGBA8Unorm;

    bool init(rhi::Device& device, PipelineRegistry& pipelines, rhi::Format hdr_format);
    void shutdown(rhi::Device& device);
    // History textures and sizes for an internal resolution (load or resize time).
    bool resize(rhi::Device& device, std::uint32_t render_width, std::uint32_t render_height);

    std::uint32_t width() const { return width_; }    // trace resolution
    std::uint32_t height() const { return height_; }
    std::uint32_t hiz_mips() const { return hiz_mips_; }
    std::uint32_t hiz_width(std::uint32_t mip) const { return std::max(1u, width_ >> mip); }
    std::uint32_t hiz_height(std::uint32_t mip) const { return std::max(1u, height_ >> mip); }
    rhi::TextureHandle current() const { return history_[index_]; }
    rhi::TextureHandle previous() const { return history_[1 - index_]; }
    void swap() { index_ ^= 1u; }

    UniformRing::Allocation prepare(UniformRing& uniforms, const gpu::SsrParams& params);
    void record_hiz(rhi::CommandList& cmd, std::uint32_t mip, rhi::TextureHandle source, rhi::TextureHandle target);
    void record_trace(rhi::CommandList& cmd, const UniformRing::Allocation& frame, rhi::TextureHandle depth,
                      rhi::TextureHandle normals, rhi::TextureHandle reflection, rhi::TextureHandle hiz,
                      rhi::TextureHandle motion, rhi::TextureHandle previous_color, rhi::TextureHandle target,
                      rhi::SamplerHandle linear_clamp, std::uint32_t timing_slot);
    void record_temporal(rhi::CommandList& cmd, rhi::TextureHandle trace, rhi::TextureHandle motion,
                         rhi::SamplerHandle linear_clamp);
    // `probes` / `probe_cubes`: the light probes' uniforms and reflection cube array (Phase 10a),
    // so the environment the composite replaces is the forward pass's (local probes, then sky).
    void record_composite(rhi::CommandList& cmd, const UniformRing::Allocation& frame, rhi::TextureHandle hdr,
                          rhi::TextureHandle normals, rhi::TextureHandle reflection, rhi::TextureHandle depth,
                          rhi::TextureHandle prefiltered, rhi::TextureHandle fog, rhi::SamplerHandle linear_clamp,
                          std::uint32_t timing_slot, const UniformRing::Allocation& probes,
                          rhi::TextureHandle probe_cubes);

private:
    rhi::ComputePipelineHandle hiz_pipeline_, trace_pipeline_, temporal_pipeline_;
    rhi::GraphicsPipelineHandle composite_pipeline_;
    std::array<rhi::TextureHandle, 2> history_{};
    std::uint32_t index_ = 0;
    std::uint32_t width_ = 0, height_ = 0, hiz_mips_ = 0;
    UniformRing::Allocation params_;
};

}  // namespace engine
