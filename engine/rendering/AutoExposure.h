#pragma once

// Automatic exposure (eye adaptation; README "Automatic exposure", shaders/auto_exposure.slang).
// One small compute dispatch at the end of each frame (after the tone mapper): a center-weighted
// log2-luminance histogram of the resolved HDR image on a 128-cell-wide grid; the last thread
// group to finish averages it between two percentiles and adapts the exposure toward the target
// over time. The result stays on the GPU (a state buffer the next frame's TAA and tone mapper
// read); a copy per frame in flight is read by the CPU once that frame has finished (overlay,
// Lua), so nothing ever waits. GPU cost ~0.07 ms at 1440p (README "Automatic exposure").
//
// Frame-loop guarantees: buffers and pipelines are created in init(); per frame one uniform
// block and one dispatch.

#include <array>
#include <cstdint>

#include <glm/glm.hpp>

#include "rendering/ExposureDesc.h"
#include "rendering/ShaderHotReload.h"
#include "rendering/UniformRing.h"
#include "rendering/rhi/Device.h"

namespace engine {

namespace gpu {
// auto_exposure.slang ExposureParams.
struct ExposureParams {
    glm::vec4 meter;   // xy metering grid size, zw 1 / size
    glm::vec4 range;   // x histogram min log2, y bins per stop, z aspect, w fixed exposure (linear)
    glm::vec4 adapt;   // x dt, y speed up, z speed down, w reset
    glm::vec4 limits;  // x min EV, y max EV, z log2 target
    glm::vec4 clip;    // x low percentile, y high percentile, z center sigma, w floor weight
    glm::uvec4 slot;   // x readback slot
};
}  // namespace gpu

class AutoExposure {
public:
    static constexpr std::uint32_t kBins = 128;
    static constexpr float kHistogramMinLog2 = -14.0f;  // bins cover [2^-14, 2^+6) in exposed units
    static constexpr float kBinsPerStop = 6.4f;         // 128 bins over 20 stops
    static constexpr std::uint32_t kMeterWidth = 128;  // metering cells across (4 bilinear taps each)
    // The darkest 40% and the brightest 5% of the (weighted) frame are left out of the average.
    static constexpr float kLowPercentile = 0.40f;
    static constexpr float kHighPercentile = 0.95f;
    static constexpr float kCenterSigma = 0.4f;   // Gaussian center weight, in frame heights
    static constexpr float kFloorWeight = 0.1f;   // weight of the frame's corners

    bool init(rhi::Device& device, PipelineRegistry& pipelines);
    void shutdown(rhi::Device& device);

    struct FrameInputs {
        exposure::AutoExposureDesc desc;
        float fixed_ev = 0.0f;  // calibration + compensation + weather + script offset (stops)
        float dt = 0.0f;
        bool reset = false;     // jump to the target (scene start, switched on)
        std::uint32_t frame_index = 0;
        std::uint32_t input_width = 1, input_height = 1;  // the metered image
    };
    // Reads what the frame that last used `in.frame_index` measured (it has finished: the device
    // waited for it in begin_frame), then writes this frame's parameters.
    void prepare(UniformRing& uniforms, const FrameInputs& in);
    // The frame graph's last pass: histogram and adaptation (one dispatch). `resolved` must be in
    // ShaderRead state.
    void record(rhi::CommandList& cmd, rhi::TextureHandle resolved, rhi::SamplerHandle linear_clamp,
                std::uint32_t timing_slot);

    // The state the tone mapper and TAA read (StructuredBuffer<float4>, x = adaptation EV).
    rhi::BufferHandle state() const { return state_; }
    // What the last finished frame measured (valid once a frame with the pass has finished).
    const exposure::ExposureFeedback& feedback() const { return feedback_; }

private:
    rhi::ComputePipelineHandle pipeline_;
    rhi::BufferHandle histogram_, state_, readback_;
    rhi::Device* device_ = nullptr;
    UniformRing::Allocation params_;
    std::uint32_t groups_x_ = 0, groups_y_ = 0;
    std::array<bool, rhi::kMaxFramesInFlight> slot_written_{};
    exposure::ExposureFeedback feedback_;
};

}  // namespace engine
