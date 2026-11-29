#include "rendering/Environment.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <vector>

#include <glm/gtc/packing.hpp>

#include "core/Log.h"
#include "core/Profiler.h"
#include "rendering/ShaderTypes.h"

namespace engine {
namespace {

constexpr float kHalfMax = 65000.0f;

constexpr std::uint32_t kIrradianceSize = 32;
constexpr std::uint32_t kIrradianceSamples = 512;
constexpr std::uint32_t kPrefilterMips = 6;
constexpr std::uint32_t kPrefilterSamples = 1024;
constexpr std::uint32_t kBrdfLutSize = 256;
constexpr std::uint32_t kBrdfLutSamples = 1024;

std::uint32_t next_pow2(std::uint32_t v) {
    std::uint32_t p = 1;
    while (p < v) p <<= 1;
    return p;
}

std::uint32_t mip_count(std::uint32_t size) {
    std::uint32_t n = 1;
    while (size > 1) {
        size >>= 1;
        ++n;
    }
    return n;
}

std::uint32_t groups(std::uint32_t n) { return (n + 7) / 8; }

}  // namespace

bool Environment::init(rhi::Device& device, const ImageRgbF& image) {
    ENGINE_PROFILE_FUNCTION();
    using namespace rhi;

    // ---- Source: equirectangular RGBA16F (filterable on every GPU) ----------------------
    std::vector<std::uint16_t> half(std::size_t{image.width} * image.height * 4);
    for (std::size_t i = 0, n = std::size_t{image.width} * image.height; i < n; ++i) {
        for (std::size_t c = 0; c < 3; ++c) {
            const float v = image.pixels[i * 3 + c];
            half[i * 4 + c] = glm::packHalf1x16(std::isfinite(v) ? std::clamp(v, 0.0f, kHalfMax) : 0.0f);
        }
        half[i * 4 + 3] = glm::packHalf1x16(1.0f);
    }
    TextureDesc ed;
    ed.width = image.width;
    ed.height = image.height;
    ed.format = Format::RGBA16Float;
    ed.usage = TextureUsage::Sampled;
    ed.debug_name = "Environment (equirectangular)";
    const TextureMipData equirect_mip{half.data(), 0};
    const TextureHandle equirect = device.create_texture(ed, std::span(&equirect_mip, 1));

    // ---- Targets ------------------------------------------------------------------------------
    // Cube faces match the source's resolution at the equator (width / 4).
    const std::uint32_t face = std::clamp(next_pow2(image.width / 4), 64u, 2048u);
    const std::uint32_t env_mips = mip_count(face);
    const std::uint32_t prefilter_size = std::min(face, 512u);
    prefiltered_mips_ = std::min(kPrefilterMips, mip_count(prefilter_size));

    auto cube = [&](std::uint32_t size, std::uint32_t mips, std::string_view name) {
        TextureDesc d;
        d.width = d.height = size;
        d.mip_levels = mips;
        d.array_layers = 6;
        d.type = TextureType::TextureCube;
        d.format = Format::RGBA16Float;
        d.usage = TextureUsage::Sampled | TextureUsage::Storage;
        d.debug_name = name;
        gpu_bytes_ += texture_level_bytes(d.format, size, size) * 6 * 4 / 3;
        return device.create_texture(d);
    };
    environment_ = cube(face, env_mips, "Environment cube");
    irradiance_ = cube(kIrradianceSize, 1, "Irradiance cube");
    prefiltered_ = cube(prefilter_size, prefiltered_mips_, "Prefiltered specular cube");
    TextureDesc ld;
    ld.width = ld.height = kBrdfLutSize;
    ld.format = Format::RGBA16Float;
    ld.usage = TextureUsage::Sampled | TextureUsage::Storage;
    ld.debug_name = "BRDF LUT";
    brdf_lut_ = device.create_texture(ld);
    gpu_bytes_ += texture_level_bytes(ld.format, kBrdfLutSize, kBrdfLutSize);

    // Storage views: one 2D-array view per written cube mip.
    auto array_view = [&](TextureHandle tex, std::uint32_t mip) {
        TextureViewDesc v;
        v.texture = tex;
        v.type = TextureType::Texture2DArray;
        v.base_mip = mip;
        v.layer_count = 6;
        v.debug_name = "IBL storage view";
        return device.create_texture_view(v);
    };
    std::vector<TextureHandle> views;
    const TextureHandle env_view = array_view(environment_, 0);
    const TextureHandle irradiance_view = array_view(irradiance_, 0);
    views.push_back(env_view);
    views.push_back(irradiance_view);
    std::vector<TextureHandle> prefilter_views;
    for (std::uint32_t m = 0; m < prefiltered_mips_; ++m) prefilter_views.push_back(array_view(prefiltered_, m));
    views.insert(views.end(), prefilter_views.begin(), prefilter_views.end());

    // ---- Pipelines and parameters (load time; released after the precomputation) ----------
    const ShaderLibraryHandle lib_equirect = device.load_shader_library("ibl_equirect");
    const ShaderLibraryHandle lib_convolve = device.load_shader_library("ibl_convolve");
    const ShaderLibraryHandle lib_lut = device.load_shader_library("ibl_brdf_lut");
    auto pipeline = [&](ShaderLibraryHandle lib, std::string_view entry, std::string_view name) {
        ComputePipelineDesc d;
        d.compute = {lib, entry};
        d.thread_group_size = {8, 8, 1};
        d.debug_name = name;
        return device.create_compute_pipeline(d);
    };
    const ComputePipelineHandle p_equirect = pipeline(lib_equirect, "equirectToCubeMain", "IBL equirect to cube");
    const ComputePipelineHandle p_irradiance = pipeline(lib_convolve, "irradianceMain", "IBL irradiance");
    const ComputePipelineHandle p_prefilter = pipeline(lib_convolve, "prefilterMain", "IBL prefilter");
    const ComputePipelineHandle p_lut = pipeline(lib_lut, "brdfLutMain", "IBL BRDF LUT");

    SamplerDesc sd;
    sd.address_u = AddressMode::Repeat;  // equirect wraps horizontally
    sd.address_v = sd.address_w = AddressMode::ClampToEdge;
    sd.debug_name = "IBL sampler";
    const SamplerHandle sampler = device.create_sampler(sd);

    const std::size_t align = device.uniform_buffer_alignment();
    const std::size_t slots = 3 + prefiltered_mips_;
    BufferDesc bd;
    bd.size = slots * align;
    bd.usage = BufferUsage::Uniform;
    bd.memory = MemoryType::Upload;
    bd.debug_name = "IBL parameters";
    const BufferHandle params = device.create_buffer(bd);
    auto* param_base = static_cast<std::uint8_t*>(device.mapped_data(params));

    bool ok = equirect.valid() && environment_.valid() && irradiance_.valid() && prefiltered_.valid() &&
              brdf_lut_.valid() && p_equirect.valid() && p_irradiance.valid() && p_prefilter.valid() &&
              p_lut.valid() && sampler.valid() && param_base != nullptr;
    for (TextureHandle v : views) ok = ok && v.valid();

    if (ok) {
        std::size_t slot = 0;
        auto set_params = [&](CommandList& cmd, const gpu::IblParams& p) {
            std::memcpy(param_base + slot * align, &p, sizeof(p));
            cmd.set_uniform_buffer(0, params, slot * align);
            ++slot;
        };
        CommandList& cmd = device.begin_immediate();
        cmd.push_debug_group("IBL precomputation");

        // 1. Equirect -> cube mip 0, then the mip chain for filtered importance sampling.
        cmd.barrier(env_view, ResourceState::Undefined, ResourceState::ShaderWrite);
        cmd.begin_compute_pass("IBL: equirect to cube");
        cmd.set_compute_pipeline(p_equirect);
        set_params(cmd, {{face, image.width, 0, 1}, {}});
        cmd.set_texture(0, equirect);
        cmd.set_sampler(0, sampler);
        cmd.set_storage_texture(1, env_view);
        cmd.dispatch(groups(face), groups(face), 6);
        cmd.end_compute_pass();
        cmd.barrier(environment_, ResourceState::ShaderWrite, ResourceState::CopyDst);
        cmd.generate_mips(environment_);
        cmd.barrier(environment_, ResourceState::CopyDst, ResourceState::ShaderRead);

        // 2. Irradiance and prefiltered specular (independent outputs: one pass).
        cmd.barrier(irradiance_, ResourceState::Undefined, ResourceState::ShaderWrite);
        cmd.barrier(prefiltered_, ResourceState::Undefined, ResourceState::ShaderWrite);
        cmd.begin_compute_pass("IBL: irradiance and prefilter");
        cmd.set_compute_pipeline(p_irradiance);
        set_params(cmd, {{kIrradianceSize, face, kIrradianceSamples, env_mips}, {}});
        cmd.set_texture(0, environment_);
        cmd.set_sampler(0, sampler);
        cmd.set_storage_texture(1, irradiance_view);
        cmd.dispatch(groups(kIrradianceSize), groups(kIrradianceSize), 6);
        cmd.set_compute_pipeline(p_prefilter);
        for (std::uint32_t m = 0; m < prefiltered_mips_; ++m) {
            const std::uint32_t size = std::max(1u, prefilter_size >> m);
            const float roughness = static_cast<float>(m) / static_cast<float>(prefiltered_mips_ - 1);
            set_params(cmd, {{size, face, kPrefilterSamples, env_mips}, {roughness, 0.0f, 0.0f, 0.0f}});
            cmd.set_texture(0, environment_);
            cmd.set_sampler(0, sampler);
            cmd.set_storage_texture(1, prefilter_views[m]);
            cmd.dispatch(groups(size), groups(size), 6);
        }
        cmd.end_compute_pass();

        // 3. BRDF LUT.
        cmd.barrier(brdf_lut_, ResourceState::Undefined, ResourceState::ShaderWrite);
        cmd.begin_compute_pass("IBL: BRDF LUT");
        cmd.set_compute_pipeline(p_lut);
        set_params(cmd, {{kBrdfLutSize, 0, kBrdfLutSamples, 0}, {}});
        cmd.set_storage_texture(0, brdf_lut_);
        cmd.dispatch(groups(kBrdfLutSize), groups(kBrdfLutSize), 1);
        cmd.end_compute_pass();

        cmd.barrier(irradiance_, ResourceState::ShaderWrite, ResourceState::ShaderRead);
        cmd.barrier(prefiltered_, ResourceState::ShaderWrite, ResourceState::ShaderRead);
        cmd.barrier(brdf_lut_, ResourceState::ShaderWrite, ResourceState::ShaderRead);
        cmd.pop_debug_group();
        ok = device.submit_immediate(&gpu_ms_);
    }

    for (TextureHandle v : views) {
        if (v.valid()) device.destroy(v);
    }
    auto destroy = [&](auto h) {
        if (h.valid()) device.destroy(h);
    };
    destroy(equirect);
    destroy(params);
    destroy(sampler);
    destroy(p_equirect);
    destroy(p_irradiance);
    destroy(p_prefilter);
    destroy(p_lut);
    destroy(lib_equirect);
    destroy(lib_convolve);
    destroy(lib_lut);
    if (!ok) {
        ENGINE_LOG_ERROR("Environment precomputation failed");
        shutdown(device);
        return false;
    }
    ENGINE_LOG_INFO("Environment: {}x{} source, cube {} ({} mips), irradiance {}, prefiltered {} ({} mips), "
                    "BRDF LUT {}; {:.1f} MB; GPU precomputation {:.1f} ms",
                    image.width, image.height, face, env_mips, kIrradianceSize, prefilter_size, prefiltered_mips_,
                    kBrdfLutSize, static_cast<double>(gpu_bytes_) / (1024.0 * 1024.0), gpu_ms_);
    return true;
}

void Environment::shutdown(rhi::Device& device) {
    for (rhi::TextureHandle* t : {&environment_, &irradiance_, &prefiltered_, &brdf_lut_}) {
        if (t->valid()) device.destroy(*t);
        *t = {};
    }
    gpu_bytes_ = 0;
}

}  // namespace engine
