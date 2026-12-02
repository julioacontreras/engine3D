#pragma once

// Froxel volumetric fog (README "Volumetric fog"): a view-aligned grid of 16 x 16-pixel
// cells by 64 exponential depth slices. Two render-graph compute passes per frame:
//   inject:    medium + light per froxel (sun through the cascaded shadow map, sky,
//              punctual lights; the atmosphere's air in sky mode), jittered within the cell
//              and blended with last frame's volume reprojected (fog_inject.slang);
//   integrate: front-to-back scattering integral per column (fog_integrate.slang).
// The forward pass and the sky apply the integrated volume per pixel (fog_apply.slang).
// The two history volumes are persistent (ping-pong, created on resize); the scattering
// result of the current frame IS this frame's history, so nothing is copied.

#include <array>
#include <cstdint>

#include <glm/glm.hpp>

#include "rendering/ShaderHotReload.h"
#include "rendering/ShaderTypes.h"
#include "rendering/UniformRing.h"
#include "rendering/rhi/Device.h"

namespace engine {

class VolumetricFog {
public:
    static constexpr std::uint32_t kTile = 16;    // pixels per froxel (internal resolution)
    static constexpr std::uint32_t kSlices = 64;
    static constexpr float kNear = 0.25f;         // first slice boundary (m)

    bool init(rhi::Device& device, PipelineRegistry& pipelines);
    void shutdown(rhi::Device& device);
    // Creates the history volumes for an internal resolution (load or resize time).
    bool resize(rhi::Device& device, std::uint32_t render_width, std::uint32_t render_height);
    glm::uvec3 grid() const { return grid_; }
    rhi::TextureDesc volume_desc() const;  // RGBA16F 3D, storage + sampled

    // This frame's history volumes: write `current()`, read `previous()`.
    rhi::TextureHandle current() const { return history_[index_]; }
    rhi::TextureHandle previous() const { return history_[1 - index_]; }
    // A 1x1x1 volume bound when fog is off (the shaders do not read it then).
    rhi::TextureHandle dummy() const { return dummy_; }

    // Fills this frame's FogData. `history_valid`: last frame's volume holds this view's fog.
    UniformRing::Allocation prepare(UniformRing& uniforms, const gpu::FogData& data);
    void record_inject(rhi::CommandList& cmd, const UniformRing::Allocation& frame, rhi::TextureHandle shadow_map,
                       rhi::TextureHandle irradiance, rhi::TextureHandle cloud_shadow, rhi::SamplerHandle linear_clamp,
                       rhi::SamplerHandle shadow_sampler);
    void record_integrate(rhi::CommandList& cmd, rhi::TextureHandle integrated, std::uint32_t timing_slot);
    // After the frame's passes: the current volume becomes next frame's history.
    void swap() { index_ ^= 1u; }

private:
    rhi::ComputePipelineHandle inject_pipeline_, integrate_pipeline_;
    std::array<rhi::TextureHandle, 2> history_{};
    rhi::TextureHandle dummy_;
    glm::uvec3 grid_{0};
    std::uint32_t index_ = 0;
    UniformRing::Allocation data_;
};

}  // namespace engine
