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

constexpr float kPi = 3.14159265358979f;
constexpr float kHalfMax = 65000.0f;

constexpr std::uint32_t kIrradianceSize = 32;
constexpr std::uint32_t kIrradianceSamples = 512;
constexpr std::uint32_t kPrefilterMips = 6;
constexpr std::uint32_t kPrefilterSamples = 1024;
constexpr std::uint32_t kBrdfLutSize = 256;
constexpr std::uint32_t kBrdfLutSamples = 1024;

// Sun detection: the peak must be this many times brighter than the mean sky; pixels
// within kSunConeDegrees of the peak are clamped to the mean of the ring around it.
constexpr float kSunPeakRatio = 50.0f;
constexpr float kSunConeDegrees = 6.0f;
constexpr float kSunRingDegrees = 12.0f;

float luminance(const float* c) { return 0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2]; }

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

glm::vec3 equirect_direction(float u, float v) {
    const float phi = (u - 0.5f) * 2.0f * kPi;
    const float theta = v * kPi;
    return {std::sin(theta) * std::sin(phi), std::cos(theta), -std::sin(theta) * std::cos(phi)};
}

void rotate_environment(ImageRgbF& image, float degrees) {
    const std::uint32_t w = image.width;
    if (w == 0) return;
    const long shift = std::lround(static_cast<double>(degrees) / 360.0 * w);
    const std::uint32_t s = static_cast<std::uint32_t>(((shift % static_cast<long>(w)) + static_cast<long>(w)) % static_cast<long>(w));
    if (s == 0) return;
    // Rotating directions by R about +Y adds R to the azimuth atan2(x, z). The image's
    // longitude is atan2(x, -z) = 180 deg - azimuth, so content moves from u to
    // u - R / 360: a left rotation of every row by s columns.
    for (std::uint32_t y = 0; y < image.height; ++y) {
        float* row = &image.pixels[std::size_t{y} * w * 3];
        std::rotate(row, row + std::size_t{s} * 3, row + std::size_t{w} * 3);
    }
}

SunEstimate extract_sun(ImageRgbF& image) {
    ENGINE_PROFILE_FUNCTION();
    SunEstimate sun;
    const std::uint32_t w = image.width, h = image.height;
    if (w == 0 || h == 0 || image.pixels.size() < std::size_t{w} * h * 3) return sun;

    auto solid_angle = [&](std::uint32_t y) {
        const float theta = (static_cast<float>(y) + 0.5f) / static_cast<float>(h) * kPi;
        return (2.0f * kPi / static_cast<float>(w)) * (kPi / static_cast<float>(h)) * std::sin(theta);
    };
    auto direction = [&](std::uint32_t x, std::uint32_t y) {
        return equirect_direction((static_cast<float>(x) + 0.5f) / static_cast<float>(w),
                                  (static_cast<float>(y) + 0.5f) / static_cast<float>(h));
    };

    double weighted = 0.0;
    float peak = 0.0f;
    std::uint32_t px = 0, py = 0;
    for (std::uint32_t y = 0; y < h; ++y) {
        const float d_omega = solid_angle(y);
        for (std::uint32_t x = 0; x < w; ++x) {
            const float l = luminance(&image.pixels[(std::size_t{y} * w + x) * 3]);
            weighted += static_cast<double>(l) * d_omega;
            if (l > peak) {
                peak = l;
                px = x;
                py = y;
            }
        }
    }
    const float mean = static_cast<float>(weighted / (4.0 * kPi));
    sun.peak_luminance = peak;
    sun.sky_luminance = mean;
    if (!(peak > kSunPeakRatio * mean) || !std::isfinite(peak)) return sun;

    const glm::vec3 peak_dir = direction(px, py);
    const float cos_cone = std::cos(kSunConeDegrees * kPi / 180.0f);
    const float cos_ring = std::cos(kSunRingDegrees * kPi / 180.0f);

    // Mean luminance of the ring around the sun: the level the sun region is clamped to.
    double ring_sum = 0.0, ring_weight = 0.0;
    for (std::uint32_t y = 0; y < h; ++y) {
        const float d_omega = solid_angle(y);
        for (std::uint32_t x = 0; x < w; ++x) {
            const float c = glm::dot(direction(x, y), peak_dir);
            if (c < cos_ring || c >= cos_cone) continue;
            ring_sum += static_cast<double>(luminance(&image.pixels[(std::size_t{y} * w + x) * 3])) * d_omega;
            ring_weight += d_omega;
        }
    }
    // (Not the global mean: that includes the sun's own energy.)
    const float clamp_level = ring_weight > 0.0 ? static_cast<float>(ring_sum / ring_weight) : mean;

    glm::dvec3 energy(0.0), dir_sum(0.0);
    double remaining = weighted;
    for (std::uint32_t y = 0; y < h; ++y) {
        const float d_omega = solid_angle(y);
        for (std::uint32_t x = 0; x < w; ++x) {
            const glm::vec3 d = direction(x, y);
            if (glm::dot(d, peak_dir) < cos_cone) continue;
            float* c = &image.pixels[(std::size_t{y} * w + x) * 3];
            const float l = luminance(c);
            if (l <= clamp_level) continue;
            const float keep = clamp_level / l;
            const glm::vec3 removed = glm::vec3(c[0], c[1], c[2]) * (1.0f - keep);
            for (int i = 0; i < 3; ++i) c[i] *= keep;
            energy += glm::dvec3(removed) * static_cast<double>(d_omega);
            const double removed_l = static_cast<double>(l - clamp_level) * d_omega;
            dir_sum += glm::dvec3(d) * removed_l;
            remaining -= removed_l;
        }
    }
    if (glm::length(dir_sum) <= 0.0) return sun;
    sun.found = true;
    sun.direction = -glm::normalize(glm::vec3(dir_sum));
    sun.illuminance = glm::vec3(energy);
    sun.clamp_luminance = clamp_level;
    sun.sky_luminance = static_cast<float>(remaining / (4.0 * kPi));
    return sun;
}

ImageRgbF make_default_sky(std::uint32_t width, std::uint32_t height) {
    ImageRgbF img;
    img.width = width;
    img.height = height;
    img.pixels.resize(std::size_t{width} * height * 3);
    const glm::vec3 zenith(0.32f, 0.46f, 0.75f), horizon(0.80f, 0.85f, 0.92f), ground(0.16f, 0.14f, 0.12f);
    for (std::uint32_t y = 0; y < height; ++y) {
        const float elevation = 0.5f - (static_cast<float>(y) + 0.5f) / static_cast<float>(height);  // +0.5 up
        glm::vec3 c;
        if (elevation >= 0.0f) {
            c = glm::mix(horizon, zenith, std::pow(elevation * 2.0f, 0.6f));
        } else {
            c = glm::mix(horizon * 0.5f, ground, std::min(1.0f, -elevation * 8.0f));
        }
        for (std::uint32_t x = 0; x < width; ++x) {
            float* p = &img.pixels[(std::size_t{y} * width + x) * 3];
            p[0] = c.r;
            p[1] = c.g;
            p[2] = c.b;
        }
    }
    return img;
}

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
