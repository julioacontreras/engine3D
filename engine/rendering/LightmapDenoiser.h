#pragma once

// GPU denoiser of a lightmap bake (Phase 10b; README "Baked lightmaps"): the edge-aware a-trous
// filter of LightmapBake.h (atrous_filter: 4 passes at steps 1, 2, 4, 8, guided by the texels'
// world positions and normals and by the estimated noise of each mean) as compute dispatches
// (shaders/lightmap_denoise.slang), one immediate submission per page. The CPU filter remains the
// reference and the fallback (no device, or ENGINE_LIGHTMAP_GPU_DENOISE=0). Bake time only:
// buffers are created per call.

#include <cstdint>
#include <span>
#include <vector>

#include <glm/glm.hpp>

#include "rendering/LightmapBake.h"
#include "rendering/ShaderHotReload.h"
#include "rendering/UniformRing.h"
#include "rendering/rhi/Device.h"

namespace engine {

class LightmapDenoiser {
public:
    bool init(rhi::Device& device, PipelineRegistry& pipelines);
    void shutdown();
    bool ready() const { return atrous_.valid(); }

    // Filters `texels` (size x size, lightmap::resolve_means' output) in place with the page's
    // G-buffer as the guide. Blocks until the GPU is done; false (texels unchanged) on failure.
    // `gpu_ms`: GPU time of the passes.
    bool filter(std::span<const lightmap::Texel> gbuffer, std::uint32_t size, std::span<lightmap::FilterTexel> texels,
                double* gpu_ms = nullptr);

    // Reads layer `layer` of a size x size texture array back as float4 per texel (tests: what the
    // GPU samples from a lightmap page, e.g. a BC6H one). Blocks.
    bool read_page(rhi::TextureHandle page, std::uint32_t size, std::uint32_t layer, std::vector<glm::vec4>& out);

private:
    rhi::Device* device_ = nullptr;
    rhi::ComputePipelineHandle atrous_, read_;
    UniformRing uniforms_;
};

}  // namespace engine
