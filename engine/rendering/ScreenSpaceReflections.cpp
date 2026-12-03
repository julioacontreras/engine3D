#include "rendering/ScreenSpaceReflections.h"

#include <algorithm>

namespace engine {
namespace {
std::uint32_t groups8(std::uint32_t n) { return (n + 7) / 8; }
}  // namespace

bool ScreenSpaceReflections::init(rhi::Device& device, PipelineRegistry& pipelines, rhi::Format hdr_format) {
    const rhi::ShaderLibraryHandle hiz = pipelines.load(device, "ssr_hiz");
    const rhi::ShaderLibraryHandle trace = pipelines.load(device, "ssr_trace");
    const rhi::ShaderLibraryHandle temporal = pipelines.load(device, "ssr_temporal");
    const rhi::ShaderLibraryHandle composite = pipelines.load(device, "ssr_composite");
    if (!hiz.valid() || !trace.valid() || !temporal.valid() || !composite.valid()) return false;
    auto compute = [](rhi::ShaderLibraryHandle lib, std::string_view entry, std::string_view name) {
        rhi::ComputePipelineDesc d;
        d.compute = {lib, entry};
        d.thread_group_size = {8, 8, 1};
        d.debug_name = name;
        return d;
    };
    bool ok = pipelines.add(device, compute(hiz, "hizDownMain", "SSR Hi-Z"), hiz_pipeline_);
    ok = pipelines.add(device, compute(trace, "computeMain", "SSR trace"), trace_pipeline_) && ok;
    ok = pipelines.add(device, compute(temporal, "computeMain", "SSR temporal"), temporal_pipeline_) && ok;
    rhi::GraphicsPipelineDesc d;
    d.debug_name = "SSR composite";
    d.vertex = {composite, "vertexMain"};
    d.fragment = {composite, "fragmentMain"};
    d.cull_mode = rhi::CullMode::None;
    d.color_count = 1;
    d.color_formats[0] = hdr_format;
    d.blend[0].enable = true;  // adds the (possibly negative) difference to the HDR color
    d.blend[0].src_color = rhi::BlendFactor::One;
    d.blend[0].dst_color = rhi::BlendFactor::One;
    d.blend[0].src_alpha = rhi::BlendFactor::Zero;
    d.blend[0].dst_alpha = rhi::BlendFactor::One;
    ok = pipelines.add(device, d, composite_pipeline_) && ok;
    return ok;
}

void ScreenSpaceReflections::shutdown(rhi::Device& device) {
    for (auto& h : history_) {
        if (h.valid()) device.destroy(h);
        h = {};
    }
}

bool ScreenSpaceReflections::resize(rhi::Device& device, std::uint32_t render_width, std::uint32_t render_height) {
    const std::uint32_t w = std::max(1u, (render_width + 1) / 2), h = std::max(1u, (render_height + 1) / 2);
    if (w == width_ && h == height_ && history_[0].valid()) return true;
    shutdown(device);
    width_ = w;
    height_ = h;
    hiz_mips_ = 1;
    while (hiz_mips_ < kMaxHizMips && (w >> hiz_mips_) >= 4 && (h >> hiz_mips_) >= 4) ++hiz_mips_;
    rhi::TextureDesc d;
    d.width = w;
    d.height = h;
    d.format = rhi::Format::RGBA16Float;
    d.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::Storage;
    d.debug_name = "SSR history";
    bool ok = true;
    for (auto& t : history_) {
        t = device.create_texture(d);
        ok = ok && t.valid();
    }
    return ok;
}

UniformRing::Allocation ScreenSpaceReflections::prepare(UniformRing& uniforms, const gpu::SsrParams& params) {
    params_ = uniforms.push(params);
    return params_;
}

void ScreenSpaceReflections::record_hiz(rhi::CommandList& cmd, std::uint32_t mip, rhi::TextureHandle source,
                                        rhi::TextureHandle target) {
    cmd.begin_compute_pass("SSR Hi-Z");
    cmd.set_compute_pipeline(hiz_pipeline_);
    cmd.set_texture(0, source);
    cmd.set_storage_texture(1, target);
    cmd.dispatch(groups8(hiz_width(mip)), groups8(hiz_height(mip)));
    cmd.end_compute_pass();
}

void ScreenSpaceReflections::record_trace(rhi::CommandList& cmd, const UniformRing::Allocation& frame,
                                          rhi::TextureHandle depth, rhi::TextureHandle normals,
                                          rhi::TextureHandle reflection, rhi::TextureHandle hiz,
                                          rhi::TextureHandle motion, rhi::TextureHandle previous_color,
                                          rhi::TextureHandle target, rhi::SamplerHandle linear_clamp,
                                          std::uint32_t timing_slot) {
    if (!params_ || !frame) return;
    cmd.begin_compute_pass("SSR trace", timing_slot);
    cmd.set_compute_pipeline(trace_pipeline_);
    cmd.set_uniform_buffer(0, frame.buffer, frame.offset);
    cmd.set_uniform_buffer(1, params_.buffer, params_.offset);
    cmd.set_texture(0, depth);
    cmd.set_texture(1, normals);
    cmd.set_texture(2, reflection);
    cmd.set_texture(3, hiz);
    cmd.set_texture(4, motion);
    cmd.set_texture(5, previous_color);
    cmd.set_sampler(0, linear_clamp);
    cmd.set_storage_texture(6, target);
    cmd.dispatch(groups8(width_), groups8(height_));
    cmd.end_compute_pass();
}

void ScreenSpaceReflections::record_temporal(rhi::CommandList& cmd, rhi::TextureHandle trace,
                                             rhi::TextureHandle motion, rhi::SamplerHandle linear_clamp) {
    if (!params_) return;
    cmd.begin_compute_pass("SSR temporal");
    cmd.set_compute_pipeline(temporal_pipeline_);
    cmd.set_uniform_buffer(1, params_.buffer, params_.offset);
    cmd.set_texture(0, trace);
    cmd.set_texture(1, previous());
    cmd.set_texture(2, motion);
    cmd.set_sampler(0, linear_clamp);
    cmd.set_storage_texture(3, current());
    cmd.dispatch(groups8(width_), groups8(height_));
    cmd.end_compute_pass();
}

void ScreenSpaceReflections::record_composite(rhi::CommandList& cmd, const UniformRing::Allocation& frame,
                                              rhi::TextureHandle hdr, rhi::TextureHandle normals,
                                              rhi::TextureHandle reflection, rhi::TextureHandle depth,
                                              rhi::TextureHandle prefiltered, rhi::TextureHandle fog,
                                              rhi::SamplerHandle linear_clamp, std::uint32_t timing_slot,
                                              const UniformRing::Allocation& probes, rhi::TextureHandle probe_cubes) {
    rhi::RenderPassDesc pass;
    pass.label = "SSR composite";
    pass.timing_slot = timing_slot;
    pass.color_count = 1;
    pass.colors[0] = {hdr, rhi::LoadOp::Load, rhi::StoreOp::Store, {}};
    cmd.begin_render_pass(pass);
    if (params_ && frame && probes) {
        cmd.set_pipeline(composite_pipeline_);
        cmd.set_uniform_buffer(2, probes.buffer, probes.offset);
        cmd.set_texture(6, probe_cubes);
        cmd.set_uniform_buffer(0, frame.buffer, frame.offset);
        cmd.set_uniform_buffer(1, params_.buffer, params_.offset);
        cmd.set_texture(0, current());
        cmd.set_texture(1, normals);
        cmd.set_texture(2, reflection);
        cmd.set_texture(3, depth);
        cmd.set_texture(4, prefiltered);
        cmd.set_texture(5, fog);
        cmd.set_sampler(0, linear_clamp);
        cmd.draw(3);
    }
    cmd.end_render_pass();
}

}  // namespace engine
