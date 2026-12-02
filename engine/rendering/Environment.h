#pragma once

// Image-based lighting environment: everything derived from one equirectangular HDR
// image, computed on the GPU (compute shaders, ibl_*.slang) when an environment is loaded
// and never per frame:
//   - environment cube (full mip chain): the background and the prefiltering source
//   - diffuse irradiance cube (32x32, stores E / pi)
//   - GGX-prefiltered specular cube (mip m = roughness m / (mips - 1))
//   - split-sum BRDF LUT (RGBA16F, rg = DFG scale and bias): independent of the image,
//     computed once at renderer start (IblShared)
//
// The precomputation is asynchronous (Phase 5): begin() creates the textures and
// enqueues the source image on the UploadQueue; record() then adds the next dispatches
// (by cube face and band of rows) to that frame's background command list, a fixed amount
// of work per frame, so loading an environment never stalls a frame. The renderer
// keeps drawing with the previous environment until the new one's last submission has
// finished on the GPU, then swaps them.
//
// The sun: a clear-sky HDRI holds most of its energy in a handful of sun pixels, which
// would light shadowed areas through the (unshadowed) IBL and cause fireflies in the
// prefiltered maps. extract_sun() (asset pipeline) moves that energy from the image into
// an analytic directional light (direction, RGB illuminance) that gets cascaded shadows,
// and clamps the sun pixels to the surrounding sky level. IBL and sun stay in the same units.

#include <cstdint>
#include <vector>

#include <glm/glm.hpp>

#include "assets/EnvironmentImage.h"
#include "rendering/ShaderTypes.h"
#include "rendering/rhi/Device.h"

namespace engine {

class UploadQueue;

// Created once at renderer start: the precomputation pipelines (no pipeline is created
// when an environment loads), the sampler and the BRDF LUT.
struct IblShared {
    rhi::ShaderLibraryHandle lib_equirect, lib_convolve, lib_sky_capture;
    rhi::ComputePipelineHandle equirect, irradiance, prefilter, sky_capture;
    rhi::SamplerHandle sampler;
    rhi::TextureHandle brdf_lut;

    // Compiles nothing: loads the precompiled libraries, creates the pipelines and
    // computes the BRDF LUT (blocking; renderer init only).
    bool create(rhi::Device& device);
    void destroy(rhi::Device& device);
};

// A cloud layer in a procedural sky capture (CloudRenderer::capture(); README "Volumetric
// clouds"): its data and textures, bound to the capture dispatches.
struct ProceduralClouds {
    bool enabled = false;
    gpu::CloudData data{};
    rhi::TextureHandle weather, base, detail;
    rhi::SamplerHandle sampler;
};

class Environment {
public:
    Environment() = default;
    Environment(Environment&&) noexcept;
    Environment& operator=(Environment&&) noexcept;
    Environment(const Environment&) = delete;
    Environment& operator=(const Environment&) = delete;

    // Creates the textures and enqueues the source upload (tagged `owner`). `image` (the
    // equirectangular radiance after extract_sun) must stay alive until recorded() is true.
    bool begin(rhi::Device& device, const IblShared& shared, const ImageRgbF& image, UploadQueue& queue,
               std::uint32_t owner);
    // Procedural source (the atmosphere, Atmosphere::begin_ibl): the first step captures the
    // sky into the cube (ibl_sky_capture.slang) instead of converting an image; no upload.
    // Reuses this object's textures, views and step list when the face size is unchanged, so
    // rebuilding allocates nothing; finish() then keeps them. Fewer convolution samples (the
    // sky is smooth).
    bool begin_procedural(rhi::Device& device, const IblShared& shared, std::uint32_t face_size,
                          const gpu::AtmosphereData& data, rhi::TextureHandle transmittance,
                          rhi::TextureHandle multi_scattering, rhi::TextureHandle hdri_cube,
                          const ProceduralClouds& clouds = {});
    // Records the next dispatches into the queue's background command list: bands of
    // rows totalling about `max_samples` (output texels x samples per texel; at least one
    // band of 8 rows). Does nothing until the source upload has been recorded. Returns
    // the samples recorded.
    double record(UploadQueue& queue, const IblShared& shared, double max_samples);
    // Every dispatch has been recorded (the GPU may still be running them).
    bool recorded() const { return state_ == State::Recorded || state_ == State::Ready; }
    // The GPU finished the last submission: releases the source image and the views.
    void finish(rhi::Device& device);
    bool ready() const { return state_ == State::Ready; }
    std::uint32_t owner() const { return owner_; }  // its UploadQueue tasks
    void shutdown(rhi::Device& device);

    rhi::TextureHandle environment_cube() const { return environment_; }
    rhi::TextureHandle irradiance_cube() const { return irradiance_; }
    rhi::TextureHandle prefiltered_cube() const { return prefiltered_; }
    rhi::TextureHandle brdf_lut() const { return brdf_lut_; }
    std::uint32_t prefiltered_mip_count() const { return prefiltered_mips_; }
    std::uint64_t gpu_bytes() const { return gpu_bytes_; }
    std::uint32_t face_size() const { return face_; }

private:
    enum class State : std::uint8_t { Empty, Uploading, Recording, Recorded, Ready };
    enum class Pass : std::uint8_t { Equirect, Mips, Irradiance, Prefilter };
    struct Step {
        Pass pass = Pass::Equirect;
        std::uint32_t mip = 0, face = 0;
        std::uint32_t size = 0, samples = 1;
        float roughness = 0.0f;
    };
    void destroy_temporaries(rhi::Device& device);

    void create_cubes(rhi::Device& device, std::uint32_t prefilter_size, bool* ok);
    void build_steps(std::uint32_t prefilter_size, std::uint32_t source_samples, std::uint32_t irradiance_samples,
                     std::uint32_t prefilter_samples);

    State state_ = State::Empty;
    // Procedural source (begin_procedural).
    bool procedural_ = false;
    gpu::AtmosphereData atmosphere_{};
    rhi::TextureHandle transmittance_, multi_scattering_, hdri_cube_;
    ProceduralClouds clouds_;
    std::uint32_t irradiance_samples_ = 0, prefilter_samples_ = 0;
    std::uint32_t owner_ = 0;
    rhi::TextureHandle environment_;
    rhi::TextureHandle irradiance_;
    rhi::TextureHandle prefiltered_;
    rhi::TextureHandle brdf_lut_;  // IblShared's (not owned)
    rhi::TextureHandle equirect_;  // source, released by finish()
    rhi::TextureHandle env_view_, irradiance_view_;
    std::vector<rhi::TextureHandle> prefilter_views_;
    std::vector<Step> steps_;
    std::size_t next_step_ = 0;
    std::uint32_t next_row_ = 0;  // within steps_[next_step_]
    std::uint32_t source_width_ = 0;
    std::uint32_t face_ = 0, env_mips_ = 0;
    std::uint32_t prefiltered_mips_ = 0;
    std::uint64_t gpu_bytes_ = 0;
};

}  // namespace engine
