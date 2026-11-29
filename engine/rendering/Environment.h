#pragma once

// Image-based lighting environment: everything derived from one equirectangular HDR
// image, computed once at load time on the GPU (compute shaders, ibl_*.slang) and never
// in the frame loop:
//   - environment cube (full mip chain): the background and the prefiltering source
//   - diffuse irradiance cube (32x32, stores E / pi)
//   - GGX-prefiltered specular cube (mip m = roughness m / (mips - 1))
//   - split-sum BRDF LUT (RGBA16F, rg = DFG scale and bias)
//
// The sun: a clear-sky HDRI holds most of its energy in a handful of sun pixels, which
// would light shadowed areas through the (unshadowed) IBL and cause fireflies in the
// prefiltered maps. extract_sun() moves that energy from the image into an analytic
// directional light (direction, RGB illuminance) that gets cascaded shadows, and clamps
// the sun pixels to the surrounding sky level. IBL and sun stay in the same units.

#include <cstdint>
#include <filesystem>
#include <string>

#include <glm/glm.hpp>

#include "assets/EnvironmentImage.h"
#include "rendering/rhi/Device.h"

namespace engine {

class Environment {
public:
    // Runs the GPU precomputation and blocks until it has finished. `image` is the
    // equirectangular radiance after extract_sun().
    bool init(rhi::Device& device, const ImageRgbF& image);
    void shutdown(rhi::Device& device);

    rhi::TextureHandle environment_cube() const { return environment_; }
    rhi::TextureHandle irradiance_cube() const { return irradiance_; }
    rhi::TextureHandle prefiltered_cube() const { return prefiltered_; }
    rhi::TextureHandle brdf_lut() const { return brdf_lut_; }
    std::uint32_t prefiltered_mip_count() const { return prefiltered_mips_; }
    std::uint64_t gpu_bytes() const { return gpu_bytes_; }
    double precompute_gpu_ms() const { return gpu_ms_; }

private:
    rhi::TextureHandle environment_;
    rhi::TextureHandle irradiance_;
    rhi::TextureHandle prefiltered_;
    rhi::TextureHandle brdf_lut_;
    std::uint32_t prefiltered_mips_ = 0;
    std::uint64_t gpu_bytes_ = 0;
    double gpu_ms_ = 0.0;
};

}  // namespace engine
