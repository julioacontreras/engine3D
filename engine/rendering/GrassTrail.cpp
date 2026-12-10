#include "rendering/GrassTrail.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include "core/Profiler.h"

namespace engine {

bool GrassTrail::init(rhi::Device& device, PipelineRegistry& pipelines) {
    using namespace rhi;
    const ShaderLibraryHandle lib = pipelines.load(device, "grass_trail");
    if (!lib.valid()) return false;
    ComputePipelineDesc d;
    d.compute = {lib, "computeMain"};
    d.thread_group_size = {8, 8, 1};
    d.debug_name = "Grass trail";
    if (!pipelines.add(device, d, pipeline_)) return false;
    TextureDesc t;
    t.width = t.height = kResolution;
    t.format = Format::RG16Float;
    t.usage = TextureUsage::Sampled | TextureUsage::Storage;
    for (std::uint32_t i = 0; i < 2; ++i) {
        t.debug_name = i == 0 ? "Grass trail A" : "Grass trail B";
        targets_[i] = device.create_texture(t);
        if (!targets_[i].valid()) return false;
    }
    TextureDesc z;
    z.width = z.height = 1;
    z.format = Format::RG16Float;
    z.debug_name = "Grass trail (off)";
    const std::uint16_t zero[2] = {0, 0};
    const rhi::TextureMipData mip{zero, 0};
    dummy_ = device.create_texture(z, std::span<const rhi::TextureMipData>(&mip, 1));
    return dummy_.valid();
}

void GrassTrail::shutdown(rhi::Device& device) {
    for (auto& t : targets_) {
        if (t.valid()) device.destroy(t);
        t = {};
    }
    if (dummy_.valid()) device.destroy(dummy_);
    dummy_ = {};
}

void GrassTrail::prepare(UniformRing& uniforms, std::span<const glm::vec4> benders, const glm::vec3& camera, float dt,
                         bool enabled) {
    active_ = enabled && pipeline_.valid() && targets_[0].valid();
    alloc_ = {};
    if (!active_) {
        history_ = false;
        return;
    }
    ENGINE_PROFILE_SCOPE("Grass trail");
    index_ = 1 - index_;
    // The corner snaps to whole texels so the scroll is an integer shift (no blur).
    const float texel = kExtent / static_cast<float>(kResolution);
    prev_corner_ = corner_;
    corner_ = glm::floor((glm::vec2(camera.x, camera.z) - 0.5f * kExtent) / texel) * texel;
    Data d;
    d.corner = glm::vec4(corner_, prev_corner_);
    d.params = glm::vec4(std::exp(-std::max(dt, 0.0f) / kRecoverySeconds), 0.0f, texel, history_ ? 1.0f : 0.0f);
    // The nearest benders to the camera.
    std::array<std::pair<float, std::uint32_t>, 64> near{};
    std::size_t n = 0;
    for (std::uint32_t i = 0; i < benders.size() && n < near.size(); ++i) {
        const glm::vec2 off = glm::vec2(benders[i].x, benders[i].z) - glm::vec2(camera.x, camera.z);
        if (std::abs(off.x) > 0.5f * kExtent || std::abs(off.y) > 0.5f * kExtent || !(benders[i].w > 0.0f)) continue;
        near[n++] = {glm::dot(off, off), i};
    }
    std::sort(near.begin(), near.begin() + static_cast<std::ptrdiff_t>(n));
    const std::size_t count = std::min<std::size_t>(n, kMaxBenders);
    for (std::size_t i = 0; i < count; ++i) d.benders[i] = benders[near[i].second];
    d.params.y = static_cast<float>(count);
    alloc_ = uniforms.push(d);
    history_ = true;
}

glm::vec4 GrassTrail::frame_params() const {
    return active_ ? glm::vec4(corner_, 1.0f / kExtent, 1.0f) : glm::vec4(0.0f);
}

void GrassTrail::record(rhi::CommandList& cmd) {
    if (!active_ || !alloc_) return;
    using S = rhi::ResourceState;
    const rhi::TextureHandle out = targets_[index_];
    const rhi::TextureHandle prev = targets_[1 - index_];
    if (!initialized_) {
        cmd.barrier(prev, S::Undefined, S::ShaderRead);
        cmd.barrier(out, S::Undefined, S::ShaderRead);
        initialized_ = true;
    }
    cmd.barrier(out, S::ShaderRead, S::ShaderWrite);
    cmd.begin_compute_pass("Grass trail");
    cmd.set_compute_pipeline(pipeline_);
    cmd.set_uniform_buffer(0, alloc_.buffer, alloc_.offset);
    cmd.set_texture(0, prev);
    cmd.set_storage_texture(1, out);
    cmd.dispatch(kResolution / 8, kResolution / 8, 1);
    cmd.end_compute_pass();
    cmd.barrier(out, S::ShaderWrite, S::ShaderRead);
}

}  // namespace engine
