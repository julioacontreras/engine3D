#pragma once

// Grass interaction (README "Vegetation", "Grass interaction"): a displacement texture around the
// camera that characters and moving bodies push the grass blades into. Each frame a compute pass
// (grass_trail.slang) scrolls last frame's texture with the camera, lets it relax back toward
// zero (the blades stand up again over a few seconds), and stamps every bender: blades within
// 1.6 x its radius are pushed away from its centre, more the closer they are. The grass vertex
// shader (grass.slang) reads the push at each blade's root and leans the blade by it. RG16F,
// kResolution^2 texels over kExtent metres; t3 of the grass draws; FrameData::grass_trail.
// Nothing is allocated per frame.

#include <array>
#include <cstdint>
#include <span>

#include <glm/glm.hpp>

#include "rendering/ShaderHotReload.h"
#include "rendering/UniformRing.h"
#include "rendering/rhi/Device.h"

namespace engine {

class GrassTrail {
public:
    static constexpr std::uint32_t kResolution = 256;
    static constexpr float kExtent = 64.0f;          // m
    static constexpr std::uint32_t kMaxBenders = 16;
    static constexpr float kRecoverySeconds = 2.5f;  // e-folding time of the blades standing up

    struct Data {  // grass_trail.slang GrassTrailData
        glm::vec4 corner{0.0f};    // xy this frame's corner (world x z), zw last frame's
        glm::vec4 params{0.0f};    // x keep factor (decay), y bender count, z texel size (m), w 1 = history valid
        std::array<glm::vec4, kMaxBenders> benders{};  // xyz centre at the ground (world), w radius (m)
    };

    bool init(rhi::Device& device, PipelineRegistry& pipelines);
    void shutdown(rhi::Device& device);

    // This frame's corner and benders (`benders`: xyz feet, w radius; the nearest kMaxBenders to
    // `camera` are used). `enabled` false: no pass, the dummy is bound and frame_params() is off.
    void prepare(UniformRing& uniforms, std::span<const glm::vec4> benders, const glm::vec3& camera, float dt,
                 bool enabled);
    // FrameData::grass_trail: xy corner, z 1 / extent, w 1 = on.
    glm::vec4 frame_params() const;
    bool active() const { return active_; }
    // The texture the grass reads this frame (a zero 1x1 texture when off).
    rhi::TextureHandle texture() const { return active_ ? targets_[index_] : dummy_; }
    // The compute pass (transitions its own textures: a side-effect pass in the graph).
    void record(rhi::CommandList& cmd);

private:
    rhi::ComputePipelineHandle pipeline_;
    std::array<rhi::TextureHandle, 2> targets_{};
    rhi::TextureHandle dummy_;
    std::uint32_t index_ = 0;    // written this frame
    bool history_ = false;       // targets_[1 - index_] holds last frame's
    bool initialized_ = false;   // the targets were transitioned once
    bool active_ = false;
    glm::vec2 corner_{0.0f}, prev_corner_{0.0f};
    UniformRing::Allocation alloc_;
};

}  // namespace engine
