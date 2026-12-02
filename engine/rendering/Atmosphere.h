#pragma once

// Physically based sky (Hillaire 2020), used when a scene's environment has
// "sky": "atmosphere" (README "Atmosphere and procedural sky"):
//   - transmittance LUT (256 x 64) and multiple-scattering LUT (32 x 32): computed once at
//     init (they depend only on the planet and its atmosphere, which are fixed: Earth);
//   - sky-view LUT (192 x 108): every frame, a render-graph compute pass, for the background;
//   - image-based lighting: the sky is captured into an environment cube on the background
//     queue and convolved with the same banded IBL code as an HDRI (Environment), into one
//     of two preallocated slots. When the sun moves more than kIblRegenerateDegrees (or its
//     illuminance changes by more than 2%), the other slot is rebuilt over a few frames
//     within the GPU headroom budget, then swapped in: no allocation, no stall;
//   - aerial perspective: the atmosphere's own medium (Rayleigh + Mie at the froxel's
//     altitude) is added to the froxel volume (VolumetricFog), so it is shadowed by the sun's
//     cascades like the fog; beyond the volume's range only the sky itself has it.
//
// Units: distances in km inside the atmosphere model; the sun's illuminance at the top of
// the atmosphere is kSunIlluminance environment units (README "Lights and exposure"), so
// sky and sun stay balanced and the exposure calibration works as for an HDRI.
//
// The CPU functions below mirror the shader code (shaders/include/atmosphere.slang) and are
// unit tested: the sun's color at the ground comes from transmittance() each frame, and the
// exposure calibration from sky_mean_luminance().

#include <array>
#include <cstdint>

#include <glm/glm.hpp>

#include "rendering/Environment.h"
#include "rendering/ShaderHotReload.h"
#include "rendering/ShaderTypes.h"
#include "rendering/UniformRing.h"
#include "rendering/rhi/Device.h"

namespace engine {

class UploadQueue;

namespace atmosphere {

struct Parameters {
    float bottom_radius = 6360.0f;  // km
    float top_radius = 6460.0f;
    glm::vec3 rayleigh_scattering{5.802e-3f, 13.558e-3f, 33.1e-3f};  // 1/km
    float rayleigh_height = 8.0f;                                     // km
    float mie_scattering = 3.996e-3f;
    float mie_extinction = 4.40e-3f;
    float mie_height = 1.2f;
    float mie_g = 0.8f;
    glm::vec3 ozone_absorption{0.650e-3f, 1.881e-3f, 0.085e-3f};
    float ozone_center = 25.0f;
    float ozone_half_width = 15.0f;
    glm::vec3 ground_albedo{0.3f};
    float sun_angular_radius = 0.004675f;  // radians (0.2678 degrees)
    // km above the ground for the scene's y = 0; at least a few metres, because float
    // positions 6360 km from the planet centre resolve ~0.5 m.
    float scene_altitude = 0.005f;
};

// Sun illuminance at the top of the atmosphere, in environment units: a white Lambertian
// surface under a clear zenith sun then has a radiance of about 1.
inline constexpr float kSunIlluminance = 3.14159265f;

// Transmittance from `altitude_km` toward cos zenith `mu` to the top of the atmosphere;
// zero when the ray hits the planet.
glm::vec3 transmittance(const Parameters& p, float altitude_km, float mu);
// Bruneton's LUT mapping (r = distance to the planet centre, km) and its inverse.
glm::vec2 transmittance_uv(const Parameters& p, float r, float mu);
void transmittance_r_mu(const Parameters& p, glm::vec2 uv, float& r, float& mu);
// Single-scattered sky radiance (per unit sun illuminance) seen from the ground along
// `view` (unit, world, +Y up) with the sun toward `to_sun`.
glm::vec3 sky_radiance(const Parameters& p, const glm::vec3& view, const glm::vec3& to_sun);
// Mean luminance of the upper hemisphere (per unit sun illuminance), with an allowance for
// multiple scattering; for the exposure calibration.
float sky_mean_luminance(const Parameters& p, const glm::vec3& to_sun);
// Mean sky radiance (RGB, per unit sun illuminance, with the same multiple-scattering
// allowance) over a band of elevations [min, max] degrees above the horizon, all azimuths:
// the clouds' ambient light from above (0..90) and the haze at the horizon (0..10).
glm::vec3 sky_mean_radiance(const Parameters& p, const glm::vec3& to_sun, float min_elevation_degrees,
                            float max_elevation_degrees);

gpu::AtmosphereData pack(const Parameters& p, const glm::vec3& to_sun, const glm::vec3& sun_illuminance,
                         const glm::vec3& camera_world, float world_to_km);

}  // namespace atmosphere

class Atmosphere {
public:
    static constexpr std::uint32_t kTransmittanceWidth = 256, kTransmittanceHeight = 64;
    static constexpr std::uint32_t kMultiScatteringSize = 32;
    static constexpr std::uint32_t kSkyViewWidth = 192, kSkyViewHeight = 108;
    static constexpr std::uint32_t kIblFaceSize = 128;
    static constexpr float kIblRegenerateDegrees = 0.5f;

    // Pipelines, the static LUTs (computed here, blocking: renderer init only).
    bool init(rhi::Device& device, PipelineRegistry& pipelines, rhi::Format hdr_format, rhi::Format motion_format,
              rhi::Format depth_format);
    void shutdown(rhi::Device& device);

    const atmosphere::Parameters& parameters() const { return params_; }
    rhi::TextureHandle transmittance_lut() const { return transmittance_; }
    rhi::TextureHandle multi_scattering_lut() const { return multi_scattering_; }
    rhi::ComputePipelineHandle sky_view_pipeline() const { return sky_view_pipeline_; }
    rhi::GraphicsPipelineHandle sky_pipeline() const { return sky_pipeline_; }
    // Variant for a forward pass with the screen-space reflection targets.
    rhi::GraphicsPipelineHandle sky_ssr_pipeline() const { return sky_ssr_pipeline_; }

    // Records the sky-view LUT into `target` (a compute pass).
    void record_sky_view(rhi::CommandList& cmd, const UniformRing::Allocation& data, rhi::TextureHandle target,
                         rhi::SamplerHandle linear_clamp) const;

    // ---- Image-based lighting from the sky -----------------------------------------------------
    // Starts building the IBL for `data` in the free slot (creates the slots' textures on
    // first use). `hdri_cube`: blend source (atmosphere.hdri.x > 0), may be invalid.
    // Returns false when a build is running or the free slot may still be read by frames in
    // flight (`frame` = the renderer's frame counter).
    // `clouds`: a cloud layer the capture marches too (README "Volumetric clouds").
    bool begin_ibl(rhi::Device& device, const IblShared& shared, const gpu::AtmosphereData& data,
                   rhi::TextureHandle hdri_cube, std::uint64_t frame, const ProceduralClouds& clouds = {});
    // Records the next IBL dispatches (background queue), at most `max_samples`. Returns the
    // samples recorded.
    double record_ibl(UploadQueue& queue, const IblShared& shared, double max_samples);
    bool ibl_building() const { return building_ >= 0; }
    // Every dispatch recorded and finished on the GPU (UploadQueue idle): swap it in.
    // Returns true when the active IBL changed.
    bool finish_ibl(rhi::Device& device, bool gpu_done, std::uint64_t frame);
    // The IBL in use (null before the first build finished).
    const Environment* active_ibl() const { return active_ >= 0 ? &ibl_[static_cast<std::size_t>(active_)] : nullptr; }
    // Sun direction and illuminance the active (or building) IBL was made for.
    const gpu::AtmosphereData& ibl_data() const { return ibl_data_; }
    bool ibl_matches(const gpu::AtmosphereData& data) const;
    void drop_ibl(rhi::Device& device);

private:
    atmosphere::Parameters params_;
    rhi::TextureHandle transmittance_, multi_scattering_;
    rhi::ComputePipelineHandle transmittance_pipeline_, multi_scattering_pipeline_, sky_view_pipeline_;
    rhi::GraphicsPipelineHandle sky_pipeline_, sky_ssr_pipeline_;

    std::array<Environment, 2> ibl_;
    int active_ = -1, building_ = -1;
    std::uint64_t retired_frame_ = 0;  // frame when the free slot stopped being active
    gpu::AtmosphereData ibl_data_{};    // of the active IBL, or the one being built
    bool have_ibl_data_ = false;
};

}  // namespace engine
