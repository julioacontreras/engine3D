#include "rendering/LightmapDenoiser.h"

#include <cstring>

#include "core/Log.h"
#include "core/Profiler.h"

namespace engine {
namespace {

struct DenoiseParams {
    glm::uvec4 size{0u};    // x page size, y step, z layer
    glm::vec4 scale{1.0f};  // x sigma scale
};

}  // namespace

bool LightmapDenoiser::init(rhi::Device& device, PipelineRegistry& pipelines) {
    device_ = &device;
    const rhi::ShaderLibraryHandle lib = pipelines.load(device, "lightmap_denoise", false);
    if (!lib.valid()) return false;
    rhi::ComputePipelineDesc d;
    d.compute = {lib, "atrous"};
    d.thread_group_size = {8, 8, 1};
    d.debug_name = "Lightmap denoise";
    bool ok = pipelines.add(device, d, atrous_);
    d.compute = {lib, "readPage"};
    d.debug_name = "Lightmap page readback";
    ok = pipelines.add(device, d, read_) && ok;
    ok = uniforms_.init(device, 4096, "Lightmap denoise uniforms") && ok;
    if (!ok) {
        atrous_ = {};
        read_ = {};
    }
    return ok;
}

void LightmapDenoiser::shutdown() {
    if (device_ != nullptr) uniforms_.shutdown(*device_);
    atrous_ = {};
    read_ = {};
    device_ = nullptr;
}

bool LightmapDenoiser::filter(std::span<const lightmap::Texel> gbuffer, std::uint32_t size,
                              std::span<lightmap::FilterTexel> texels, double* gpu_ms) {
    ENGINE_PROFILE_FUNCTION();
    const std::size_t n = std::size_t{size} * size;
    if (!ready() || size == 0 || gbuffer.size() < n || texels.size() < n) return false;
    device_->wait_idle();
    rhi::BufferDesc bd;
    bd.usage = rhi::BufferUsage::Storage;
    bd.size = n * sizeof(lightmap::Texel);
    bd.debug_name = "Lightmap denoise G-buffer";
    const rhi::BufferHandle guide = device_->create_buffer(bd, gbuffer.data());
    // Ping-pong buffers the CPU can read: an even number of passes ends in `a`.
    bd.size = n * sizeof(lightmap::FilterTexel);
    bd.memory = rhi::MemoryType::Readback;
    bd.debug_name = "Lightmap denoise A";
    const rhi::BufferHandle a = device_->create_buffer(bd);
    bd.debug_name = "Lightmap denoise B";
    const rhi::BufferHandle b = device_->create_buffer(bd);
    void* mapped_a = a.valid() ? device_->mapped_data(a) : nullptr;
    bool ok = guide.valid() && mapped_a != nullptr && b.valid();
    double ms = 0.0;
    static_assert(std::size(lightmap::kAtrousSteps) % 2 == 0);
    if (ok) {
        std::memcpy(mapped_a, texels.data(), n * sizeof(lightmap::FilterTexel));
        uniforms_.begin_frame(0);
        rhi::CommandList& cmd = device_->begin_immediate();
        const std::uint32_t groups = (size + 7) / 8;
        float scale = 1.0f;
        rhi::BufferHandle src = a, dst = b;
        for (int step : lightmap::kAtrousSteps) {
            DenoiseParams p;
            p.size = glm::uvec4(size, static_cast<std::uint32_t>(step), 0u, 0u);
            p.scale = glm::vec4(scale, 0.0f, 0.0f, 0.0f);
            const UniformRing::Allocation u = uniforms_.push(p);
            cmd.begin_compute_pass("Lightmap denoise", rhi::kNoTiming);
            cmd.set_compute_pipeline(atrous_);
            cmd.set_uniform_buffer(0, u.buffer, u.offset);
            cmd.set_storage_buffer(8, guide, 0);
            cmd.set_storage_buffer(9, src, 0);
            cmd.set_storage_buffer(10, dst, 0);
            cmd.dispatch(groups, groups, 1);
            cmd.end_compute_pass();
            cmd.buffer_barrier(dst, rhi::ResourceState::ShaderWrite, rhi::ResourceState::ShaderRead);
            cmd.buffer_barrier(src, rhi::ResourceState::ShaderRead, rhi::ResourceState::ShaderWrite);
            std::swap(src, dst);
            scale *= 0.5f;
        }
        ok = device_->submit_immediate(&ms);
    }
    if (ok) std::memcpy(texels.data(), mapped_a, n * sizeof(lightmap::FilterTexel));
    if (gpu_ms != nullptr) *gpu_ms = ms;
    for (rhi::BufferHandle h : {guide, a, b}) {
        if (h.valid()) device_->destroy(h);
    }
    if (!ok) ENGINE_LOG_ERROR("Lightmap bake: the GPU denoiser failed");
    return ok;
}

bool LightmapDenoiser::read_page(rhi::TextureHandle page, std::uint32_t size, std::uint32_t layer,
                                 std::vector<glm::vec4>& out) {
    const std::size_t n = std::size_t{size} * size;
    if (!read_.valid() || !page.valid() || n == 0) return false;
    device_->wait_idle();
    rhi::BufferDesc bd;
    bd.usage = rhi::BufferUsage::Storage;
    bd.memory = rhi::MemoryType::Readback;
    bd.size = n * sizeof(glm::vec4);
    bd.debug_name = "Lightmap page readback";
    const rhi::BufferHandle buffer = device_->create_buffer(bd);
    if (!buffer.valid()) return false;
    uniforms_.begin_frame(0);
    DenoiseParams p;
    p.size = glm::uvec4(size, 0u, layer, 0u);
    const UniformRing::Allocation u = uniforms_.push(p);
    rhi::CommandList& cmd = device_->begin_immediate();
    cmd.begin_compute_pass("Lightmap page readback", rhi::kNoTiming);
    cmd.set_compute_pipeline(read_);
    cmd.set_uniform_buffer(0, u.buffer, u.offset);
    cmd.set_texture(0, page);
    cmd.set_storage_buffer(10, buffer, 0);
    cmd.dispatch((size + 7) / 8, (size + 7) / 8, 1);
    cmd.end_compute_pass();
    const bool ok = device_->submit_immediate();
    const void* mapped = ok ? device_->mapped_data(buffer) : nullptr;
    if (mapped != nullptr) {
        out.resize(n);
        std::memcpy(out.data(), mapped, n * sizeof(glm::vec4));
    }
    device_->destroy(buffer);
    return mapped != nullptr;
}

}  // namespace engine
