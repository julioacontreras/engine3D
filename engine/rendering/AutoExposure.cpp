#include "rendering/AutoExposure.h"

#include <algorithm>
#include <cmath>

#include "core/Log.h"
#include "core/Profiler.h"

namespace engine {

bool AutoExposure::init(rhi::Device& device, PipelineRegistry& pipelines) {
    device_ = &device;
    const rhi::ShaderLibraryHandle lib = pipelines.load(device, "auto_exposure");
    if (!lib.valid()) return false;
    rhi::ComputePipelineDesc d;
    d.compute = {lib, "meter"};
    d.thread_group_size = {16, 16, 1};
    d.debug_name = "Automatic exposure";
    const bool ok = pipelines.add(device, d, pipeline_);

    const std::array<std::uint32_t, kBins + 4> zeros{};  // the bins, the group counter, padding
    rhi::BufferDesc bd;
    bd.size = sizeof(zeros);
    bd.usage = rhi::BufferUsage::Storage;
    bd.debug_name = "Exposure histogram";
    histogram_ = device.create_buffer(bd, zeros.data());
    const std::array<glm::vec4, rhi::kMaxFramesInFlight> state{};
    bd.size = sizeof(glm::vec4);
    bd.debug_name = "Exposure state";
    state_ = device.create_buffer(bd, state.data());
    bd.size = sizeof(state);
    bd.memory = rhi::MemoryType::Readback;
    bd.debug_name = "Exposure readback";
    readback_ = device.create_buffer(bd);
    if (void* p = readback_.valid() ? device.mapped_data(readback_) : nullptr; p != nullptr) {
        std::fill_n(static_cast<glm::vec4*>(p), rhi::kMaxFramesInFlight, glm::vec4(0.0f));
    }
    return ok && histogram_.valid() && state_.valid() && readback_.valid();
}

void AutoExposure::shutdown(rhi::Device& device) {
    for (rhi::BufferHandle* b : {&histogram_, &state_, &readback_}) {
        if (b->valid()) device.destroy(*b);
        *b = {};
    }
    device_ = nullptr;
}

void AutoExposure::prepare(UniformRing& uniforms, const FrameInputs& in) {
    params_ = {};
    const std::uint32_t slot = in.frame_index % rhi::kMaxFramesInFlight;
    if (device_ != nullptr && readback_.valid() && slot_written_[slot]) {
        if (const auto* r = static_cast<const glm::vec4*>(device_->mapped_data(readback_)); r != nullptr) {
            const glm::vec4 v = r[slot];
            if (v.w > 0.0f) {
                feedback_.valid = true;
                feedback_.adaptation_ev = v.x;
                feedback_.metered = std::exp2(v.y);
            }
        }
    }
    slot_written_[slot] = false;
    if (!in.desc.enabled) {
        feedback_.valid = false;
        feedback_.adaptation_ev = 0.0f;
        return;
    }
    const float w = static_cast<float>(std::max(in.input_width, 1u));
    const float h = static_cast<float>(std::max(in.input_height, 1u));
    const float meter_w = static_cast<float>(kMeterWidth);
    const float meter_h = std::max(1.0f, std::round(meter_w * h / w));
    groups_x_ = (kMeterWidth + 15u) / 16u;
    groups_y_ = (static_cast<std::uint32_t>(meter_h) + 15u) / 16u;
    gpu::ExposureParams p{};
    p.meter = glm::vec4(meter_w, meter_h, 1.0f / meter_w, 1.0f / meter_h);
    p.range = glm::vec4(kHistogramMinLog2, kBinsPerStop, w / h, std::exp2(in.fixed_ev));
    p.adapt = glm::vec4(std::clamp(in.dt, 0.0f, 0.25f), std::max(in.desc.speed_up, 0.0f),
                        std::max(in.desc.speed_down, 0.0f), in.reset ? 1.0f : 0.0f);
    const float lo = std::min(in.desc.min_ev, in.desc.max_ev), hi = std::max(in.desc.min_ev, in.desc.max_ev);
    p.limits = glm::vec4(lo, hi, std::log2(std::max(in.desc.target, 1e-4f)), 0.0f);
    p.clip = glm::vec4(kLowPercentile, kHighPercentile, kCenterSigma, kFloorWeight);
    p.slot = glm::uvec4(slot, groups_x_ * groups_y_, 0u, 0u);
    params_ = uniforms.push(p);
    if (params_) slot_written_[slot] = true;
}

void AutoExposure::record(rhi::CommandList& cmd, rhi::TextureHandle resolved, rhi::SamplerHandle linear_clamp,
                          std::uint32_t timing_slot) {
    if (!params_ || !resolved.valid()) return;
    ENGINE_PROFILE_SCOPE("Record auto exposure");
    // Vulkan: this frame's TAA and tone mapper read the state; the adaptation writes it.
    cmd.buffer_barrier(state_, rhi::ResourceState::ShaderRead, rhi::ResourceState::ShaderWrite);
    cmd.begin_compute_pass("Automatic exposure", timing_slot);
    cmd.set_compute_pipeline(pipeline_);
    cmd.set_uniform_buffer(0, params_.buffer, params_.offset);
    cmd.set_texture(0, resolved);
    cmd.set_sampler(0, linear_clamp);
    cmd.set_storage_buffer(8, histogram_, 0);
    cmd.set_storage_buffer(9, state_, 0);
    cmd.set_storage_buffer(10, readback_, 0);
    cmd.dispatch(groups_x_, groups_y_, 1);
    cmd.end_compute_pass();
    // The next frame's TAA and tone mapper read the state.
    cmd.buffer_barrier(state_, rhi::ResourceState::ShaderWrite, rhi::ResourceState::ShaderRead);
}

}  // namespace engine
