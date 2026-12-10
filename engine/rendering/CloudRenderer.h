#pragma once

// Volumetric clouds (Phase 9c; README "Volumetric clouds"). A raymarched layer of a spherical
// planet between two altitudes, shaped by a weather map and two 3D noise textures generated on
// the GPU at init, lit by the sun (a short march toward it, multiple-scattering approximation,
// powder term) and the sky, drifting with the scene's wind.
//
// Per frame, three compute passes of the render graph (only when the committed scene has
// clouds; README "The frame"):
//   cloud shadow map  256^2 R16F: the sun's transmittance through the layer over ~16 km around
//                     the camera (sun lighting, fog shafts, lit particles; cloud_shadow.slang);
//   clouds (march)    1/4 of the internal resolution per axis (1/2 at high quality): one ray per
//                     texel with a start offset that changes every frame;
//   clouds temporal   the march blended into a reprojected history (ping-pong, persistent), so
//                     each texel integrates ~10 frames of offsets.
// The sky shader composites the history over the sky before the fog (sky_atmosphere.slang).
// The sky capture of the image-based lighting marches the layer too (capture bindings below),
// so the ambient light and reflections see the clouds.
//
// Nothing is allocated per frame: textures and pipelines are created at init, the history when
// the internal resolution or the quality changes (load time, resize).

#include <array>
#include <cstdint>

#include <glm/glm.hpp>

#include "rendering/Environment.h"
#include "rendering/RenderWorld.h"
#include "rendering/ShaderHotReload.h"
#include "rendering/ShaderTypes.h"
#include "rendering/UniformRing.h"
#include "rendering/rhi/Device.h"

namespace engine {

class CloudRenderer {
public:
    static constexpr rhi::Format kColorFormat = rhi::Format::RGBA16Float;    // rgb scattering, a transmittance
    static constexpr rhi::Format kDistanceFormat = rhi::Format::R32Float;    // cloud distance (m)
    static constexpr rhi::Format kShadowFormat = rhi::Format::R16Float;      // transmittance
    static constexpr std::uint32_t kShadowResolution = 256;
    static constexpr float kShadowExtent = 16000.0f;  // m covered by the shadow map
    static constexpr std::uint32_t kWeatherSize = 512, kBaseSize = 128, kDetailSize = 32;
    static constexpr double kBaseTile = 4096.0, kDetailTile = 512.0;  // m at size 1 (kTilePeriod: weather map)

    bool init(rhi::Device& device, PipelineRegistry& pipelines);
    void shutdown(rhi::Device& device);
    // History targets for an internal resolution and quality (load time, resize).
    bool configure(rhi::Device& device, std::uint32_t render_width, std::uint32_t render_height,
                   clouds::Quality quality);
    clouds::Quality quality() const { return quality_; }

    rhi::TextureDesc march_desc() const;     // graph transient: this frame's march
    rhi::TextureDesc distance_desc() const;  // graph transient: its cloud distance
    rhi::TextureDesc shadow_desc() const;    // graph transient: the cloud shadow map

    struct FrameInputs {
        RenderClouds clouds;          // this frame's layer (enabled, description, drift)
        float dt = 0.0f;              // seconds since last frame (shape evolution)
        std::uint64_t frame = 0;      // frame counter (march offsets)
        glm::vec3 camera{0.0f};
        glm::mat4 inv_view_proj{1.0f};   // unjittered, this frame
        glm::mat4 prev_view_proj{1.0f};  // unjittered, last frame
        glm::vec3 to_sun{0.0f, 1.0f, 0.0f};
        glm::vec3 sun_illuminance{0.0f};  // reaching the clouds (environment units)
        glm::vec3 sky_radiance{0.0f};     // mean sky radiance of the upper hemisphere
        glm::vec3 horizon_radiance{0.0f}; // mean sky radiance near the horizon
        float ground_albedo = 0.3f;
        float sky_scale = 1.0f;           // the weather's sky multiplier
        float lightning = 0.0f;           // flash brightness (0..~1.5)
        glm::vec2 lightning_xz{0.0f};     // world x, z of the flash
        bool reset_history = false;       // camera cut, scene switch
        bool image_sky = false;           // HDR environment sky: no sky-view LUT; the composite draws the sky's clouds
    };
    // Fills this frame's CloudData (and the capture's). Returns whether clouds are drawn.
    bool prepare(UniformRing& uniforms, const FrameInputs& in);
    bool active() const { return active_; }
    bool shadows_active() const { return active_ && shadow_strength_ > 0.0f; }
    // FrameData::cloud_shadow / cloud_shadow2 for this frame (zero strength when inactive).
    glm::vec4 frame_shadow() const;
    glm::vec4 frame_shadow2() const;

    // Pass bodies (the graph issues the barriers). `timing_slot` on the last of them.
    void record_shadow(rhi::CommandList& cmd, rhi::TextureHandle target, std::uint32_t timing_slot) const;
    void record_march(rhi::CommandList& cmd, rhi::TextureHandle color, rhi::TextureHandle distance,
                      rhi::TextureHandle depth, const UniformRing::Allocation& atmosphere, rhi::TextureHandle sky_view,
                      rhi::SamplerHandle linear_clamp, std::uint32_t timing_slot) const;
    void record_temporal(rhi::CommandList& cmd, rhi::TextureHandle color, rhi::TextureHandle distance,
                         rhi::SamplerHandle linear_clamp, std::uint32_t timing_slot) const;
    // The accumulated clouds over the scene geometry (and over an image sky), blended onto `hdr`
    // after the opaque scene (clouds_composite.slang). Needs init_composite().
    bool init_composite(rhi::Device& device, PipelineRegistry& pipelines, rhi::Format hdr_format);
    void record_composite(rhi::CommandList& cmd, rhi::TextureHandle hdr, rhi::TextureHandle distance,
                          rhi::TextureHandle depth, rhi::SamplerHandle linear_clamp, std::uint32_t timing_slot) const;

    // This frame's accumulated clouds (write) and last frame's (read); swap() after the frame.
    rhi::TextureHandle current() const { return history_[index_]; }
    rhi::TextureHandle previous() const { return history_[1 - index_]; }
    void swap();
    // Bound where a shader declares the clouds but they are off (not read then).
    rhi::TextureHandle dummy_clouds() const { return dummy_clouds_; }
    rhi::TextureHandle dummy_shadow() const { return dummy_shadow_; }

    // ---- Sky capture (image-based lighting; Environment::begin_procedural) --------------------
    // The layer as the sky capture marches it (base shapes, fewer steps), for this frame's sun;
    // disabled when no clouds are drawn.
    ProceduralClouds capture() const;
    // A measure of how far the clouds have changed since `reference` (coverage, density,
    // darkness, drift): the IBL is rebuilt when it passes 1.
    static float capture_change(const gpu::CloudData& reference, const gpu::CloudData& now);

private:
    bool generate_noise(rhi::Device& device);

    rhi::ComputePipelineHandle weather_pipeline_, base_pipeline_, detail_pipeline_;
    rhi::ComputePipelineHandle shadow_pipeline_, march_pipeline_, temporal_pipeline_;
    rhi::GraphicsPipelineHandle composite_pipeline_;
    rhi::TextureHandle weather_, base_, detail_;
    rhi::TextureHandle dummy_clouds_, dummy_shadow_;
    rhi::SamplerHandle repeat_;
    std::array<rhi::TextureHandle, 2> history_{};
    std::uint32_t index_ = 0;
    bool history_valid_ = false;
    std::uint32_t width_ = 0, height_ = 0;  // march target
    clouds::Quality quality_ = clouds::Quality::Medium;

    bool active_ = false;
    float shadow_strength_ = 0.0f;
    gpu::CloudData data_{};
    gpu::CloudData capture_data_{};
    UniformRing::Allocation alloc_;
    double time_ = 0.0;                // evolution clock (s x evolution)
    glm::vec2 last_drift_{0.0f};
    bool have_last_drift_ = false;
};

}  // namespace engine
