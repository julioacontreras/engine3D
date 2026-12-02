#include "rendering/VolumetricFog.h"

#include <algorithm>

#include "core/Log.h"
#include "core/Profiler.h"

namespace engine {
namespace {
std::uint32_t groups8(std::uint32_t n) { return (n + 7) / 8; }
}  // namespace

bool VolumetricFog::init(rhi::Device& device, PipelineRegistry& pipelines) {
    const rhi::ShaderLibraryHandle inject = pipelines.load(device, "fog_inject");
    const rhi::ShaderLibraryHandle integrate = pipelines.load(device, "fog_integrate");
    if (!inject.valid() || !integrate.valid()) return false;
    auto compute = [](rhi::ShaderLibraryHandle lib, std::string_view name) {
        rhi::ComputePipelineDesc d;
        d.compute = {lib, "computeMain"};
        d.thread_group_size = {8, 8, 1};
        d.debug_name = name;
        return d;
    };
    bool ok = pipelines.add(device, compute(inject, "Fog inject"), inject_pipeline_);
    ok = pipelines.add(device, compute(integrate, "Fog integrate"), integrate_pipeline_) && ok;
    rhi::TextureDesc d;
    d.type = rhi::TextureType::Texture3D;
    d.format = rhi::Format::RGBA16Float;
    d.usage = rhi::TextureUsage::Sampled;
    d.debug_name = "Fog volume (off)";
    dummy_ = device.create_texture(d);
    return ok && dummy_.valid();
}

void VolumetricFog::shutdown(rhi::Device& device) {
    for (auto& h : history_) {
        if (h.valid()) device.destroy(h);
        h = {};
    }
    if (dummy_.valid()) device.destroy(dummy_);
    dummy_ = {};
}

rhi::TextureDesc VolumetricFog::volume_desc() const {
    rhi::TextureDesc d;
    d.type = rhi::TextureType::Texture3D;
    d.width = grid_.x;
    d.height = grid_.y;
    d.depth = grid_.z;
    d.format = rhi::Format::RGBA16Float;
    d.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::Storage;
    return d;
}

bool VolumetricFog::resize(rhi::Device& device, std::uint32_t render_width, std::uint32_t render_height) {
    const glm::uvec3 grid((render_width + kTile - 1) / kTile, (render_height + kTile - 1) / kTile, kSlices);
    if (grid == grid_ && history_[0].valid()) return true;
    for (auto& h : history_) {
        if (h.valid()) device.destroy(h);
    }
    grid_ = grid;
    rhi::TextureDesc d = volume_desc();
    d.debug_name = "Fog scattering history";
    bool ok = true;
    for (auto& h : history_) {
        h = device.create_texture(d);
        ok = ok && h.valid();
    }
    return ok;
}

UniformRing::Allocation VolumetricFog::prepare(UniformRing& uniforms, const gpu::FogData& data) {
    data_ = uniforms.push(data);
    return data_;
}

void VolumetricFog::record_inject(rhi::CommandList& cmd, const UniformRing::Allocation& frame,
                                  rhi::TextureHandle shadow_map, rhi::TextureHandle irradiance,
                                  rhi::TextureHandle cloud_shadow, rhi::SamplerHandle linear_clamp,
                                  rhi::SamplerHandle shadow_sampler) {
    if (!data_ || !frame) return;
    cmd.begin_compute_pass("Fog inject");
    cmd.set_compute_pipeline(inject_pipeline_);
    cmd.set_uniform_buffer(0, frame.buffer, frame.offset);
    cmd.set_uniform_buffer(1, data_.buffer, data_.offset);
    cmd.set_texture(0, shadow_map);
    cmd.set_texture(1, irradiance);
    cmd.set_texture(2, previous());
    cmd.set_texture(4, cloud_shadow);
    cmd.set_sampler(0, linear_clamp);
    cmd.set_sampler(1, shadow_sampler);
    cmd.set_storage_texture(3, current());
    cmd.dispatch(groups8(grid_.x), groups8(grid_.y), grid_.z);
    cmd.end_compute_pass();
}

void VolumetricFog::record_integrate(rhi::CommandList& cmd, rhi::TextureHandle integrated, std::uint32_t timing_slot) {
    if (!data_) return;
    cmd.begin_compute_pass("Fog integrate", timing_slot);
    cmd.set_compute_pipeline(integrate_pipeline_);
    cmd.set_uniform_buffer(1, data_.buffer, data_.offset);
    cmd.set_texture(0, current());
    cmd.set_storage_texture(1, integrated);
    cmd.dispatch(groups8(grid_.x), groups8(grid_.y), 1);
    cmd.end_compute_pass();
}

}  // namespace engine
