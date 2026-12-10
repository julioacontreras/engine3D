#include "rendering/SpatialUpscaler.h"

#include <algorithm>
#include <cmath>

#include "core/Profiler.h"

namespace engine {

namespace fsr {

glm::uvec2 render_size(std::uint32_t output_width, std::uint32_t output_height, float scale) {
    const float s = std::clamp(std::isfinite(scale) ? scale : kMaxScale, kMinScale, kMaxScale);
    const auto axis = [s](std::uint32_t n) {
        return std::max(1u, static_cast<std::uint32_t>(std::lround(static_cast<double>(n) * s)));
    };
    return {axis(output_width), axis(output_height)};
}

gpu::FsrParams make_params(std::uint32_t input_width, std::uint32_t input_height, std::uint32_t output_width,
                           std::uint32_t output_height, float exposure, bool auto_exposure, float sharpness) {
    const auto size = [](std::uint32_t w, std::uint32_t h) {
        const float fw = static_cast<float>(std::max(w, 1u)), fh = static_cast<float>(std::max(h, 1u));
        return glm::vec4(fw, fh, 1.0f / fw, 1.0f / fh);
    };
    gpu::FsrParams p{};
    p.input = size(input_width, input_height);
    p.output = size(output_width, output_height);
    const float e = std::isfinite(exposure) && exposure > 0.0f ? exposure : 1.0f;
    const float s = std::isfinite(sharpness) ? std::clamp(sharpness, 0.0f, 1.0f) : 0.0f;
    p.params = glm::vec4(e, auto_exposure ? 1.0f : 0.0f, s, 0.0f);
    return p;
}

}  // namespace fsr

bool SpatialUpscaler::init(rhi::Device& device, PipelineRegistry& pipelines) {
    const rhi::ShaderLibraryHandle lib = pipelines.load(device, "fsr_upscale");
    if (!lib.valid()) return false;
    rhi::ComputePipelineDesc d;
    d.thread_group_size = {8, 8, 1};
    d.compute = {lib, "easu"};
    d.debug_name = "FSR EASU";
    bool ok = pipelines.add(device, d, easu_);
    d.compute = {lib, "rcas"};
    d.debug_name = "FSR RCAS";
    ok = pipelines.add(device, d, rcas_) && ok;
    return ok;
}

void SpatialUpscaler::shutdown(rhi::Device&) {
    // The pipelines belong to the registry (destroyed with it).
    easu_ = {};
    rcas_ = {};
    params_ = {};
}

void SpatialUpscaler::prepare(UniformRing& uniforms, const gpu::FsrParams& params) {
    params_ = uniforms.push(params);
    output_width_ = static_cast<std::uint32_t>(params.output.x);
    output_height_ = static_cast<std::uint32_t>(params.output.y);
}

void SpatialUpscaler::record_easu(rhi::CommandList& cmd, rhi::TextureHandle input, rhi::TextureHandle intermediate,
                                  rhi::BufferHandle exposure_state, std::uint32_t timing_slot) {
    if (!params_ || !ready() || !input.valid() || !intermediate.valid() || !exposure_state.valid()) return;
    ENGINE_PROFILE_SCOPE("Record FSR EASU");
    cmd.begin_compute_pass("FSR EASU", timing_slot);
    cmd.set_compute_pipeline(easu_);
    cmd.set_uniform_buffer(0, params_.buffer, params_.offset);
    cmd.set_texture(0, input);
    cmd.set_storage_texture(1, intermediate);
    cmd.set_storage_buffer(8, exposure_state, 0);
    cmd.dispatch(fsr::groups(output_width_), fsr::groups(output_height_));
    cmd.end_compute_pass();
}

void SpatialUpscaler::record_rcas(rhi::CommandList& cmd, rhi::TextureHandle intermediate, rhi::TextureHandle output,
                                  rhi::BufferHandle exposure_state, std::uint32_t timing_slot) {
    if (!params_ || !ready() || !intermediate.valid() || !output.valid() || !exposure_state.valid()) return;
    ENGINE_PROFILE_SCOPE("Record FSR RCAS");
    cmd.begin_compute_pass("FSR RCAS", timing_slot);
    cmd.set_compute_pipeline(rcas_);
    cmd.set_uniform_buffer(0, params_.buffer, params_.offset);
    cmd.set_texture(0, intermediate);
    cmd.set_storage_texture(1, output);
    cmd.set_storage_buffer(8, exposure_state, 0);
    cmd.dispatch(fsr::groups(output_width_), fsr::groups(output_height_));
    cmd.end_compute_pass();
}

}  // namespace engine
