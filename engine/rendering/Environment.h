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

#include "rendering/Image.h"
#include "rendering/rhi/Device.h"

namespace engine {

// Direction for equirectangular coordinates (u, v in [0, 1], v = 0 is +Y): u = 0.5 looks
// toward -Z, u = 0.75 toward +X. Must match directionToEquirect() in common.slang.
glm::vec3 equirect_direction(float u, float v);

struct SunEstimate {
    bool found = false;
    glm::vec3 direction{0.0f, -1.0f, 0.0f};  // the direction sunlight travels (normalized)
    glm::vec3 illuminance{0.0f};             // RGB illuminance on a surface facing the sun
    float peak_luminance = 0.0f;
    float clamp_luminance = 0.0f;  // sun pixels were clamped to this luminance
    float sky_luminance = 0.0f;    // solid-angle-weighted mean luminance after extraction
};

// Rotates an equirectangular image about +Y by `degrees` (a direction's azimuth
// atan2(x, z) grows by `degrees`), to the nearest whole column.
void rotate_environment(ImageRgbF& image, float degrees);

// Finds a sun (a small region much brighter than the sky), removes its energy from
// `image` and returns it as a directional light. Leaves the image unchanged when the
// brightest region is not distinct enough to count as a sun (overcast skies, studios).
SunEstimate extract_sun(ImageRgbF& image);

// A neutral built-in sky (blue-gray gradient over a dark ground) for games without an
// environment map.
ImageRgbF make_default_sky(std::uint32_t width = 256, std::uint32_t height = 128);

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
