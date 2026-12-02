#include "rendering/Environment.h"

#include <algorithm>
#include <cstring>
#include <utility>

#include "core/Log.h"
#include "core/Profiler.h"
#include "rendering/ShaderTypes.h"
#include "rendering/UploadQueue.h"

namespace engine {
namespace {

constexpr std::uint32_t kIrradianceSize = 32;
constexpr std::uint32_t kIrradianceSamples = 512;
constexpr std::uint32_t kPrefilterMips = 6;
constexpr std::uint32_t kPrefilterSamples = 1024;
constexpr std::uint32_t kBrdfLutSize = 256;
constexpr std::uint32_t kBrdfLutSamples = 1024;
constexpr std::uint32_t kGroup = 8;  // thread group edge of every IBL kernel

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

std::uint32_t groups(std::uint32_t n) { return (n + kGroup - 1) / kGroup; }

}  // namespace

// ---- IblShared -------------------------------------------------------------------------------

bool IblShared::create(rhi::Device& device) {
    ENGINE_PROFILE_FUNCTION();
    using namespace rhi;
    lib_equirect = device.load_shader_library("ibl_equirect");
    lib_convolve = device.load_shader_library("ibl_convolve");
    lib_sky_capture = device.load_shader_library("ibl_sky_capture");
    const ShaderLibraryHandle lib_lut = device.load_shader_library("ibl_brdf_lut");
    auto pipeline = [&](ShaderLibraryHandle lib, std::string_view entry, std::string_view name) {
        ComputePipelineDesc d;
        d.compute = {lib, entry};
        d.thread_group_size = {kGroup, kGroup, 1};
        d.debug_name = name;
        return device.create_compute_pipeline(d);
    };
    equirect = pipeline(lib_equirect, "equirectToCubeMain", "IBL equirect to cube");
    irradiance = pipeline(lib_convolve, "irradianceMain", "IBL irradiance");
    prefilter = pipeline(lib_convolve, "prefilterMain", "IBL prefilter");
    sky_capture = pipeline(lib_sky_capture, "computeMain", "IBL sky capture");
    const ComputePipelineHandle p_lut = pipeline(lib_lut, "brdfLutMain", "IBL BRDF LUT");

    SamplerDesc sd;
    sd.address_u = AddressMode::Repeat;  // equirect wraps horizontally
    sd.address_v = sd.address_w = AddressMode::ClampToEdge;
    sd.debug_name = "IBL sampler";
    sampler = device.create_sampler(sd);

    TextureDesc ld;
    ld.width = ld.height = kBrdfLutSize;
    ld.format = Format::RGBA16Float;
    ld.usage = TextureUsage::Sampled | TextureUsage::Storage;
    ld.debug_name = "BRDF LUT";
    brdf_lut = device.create_texture(ld);

    BufferDesc bd;
    bd.size = sizeof(gpu::IblParams);
    bd.usage = BufferUsage::Uniform;
    bd.memory = MemoryType::Upload;
    bd.debug_name = "BRDF LUT parameters";
    const BufferHandle params = device.create_buffer(bd);
    void* mapped = device.mapped_data(params);

    bool ok = equirect.valid() && irradiance.valid() && prefilter.valid() && sky_capture.valid() && p_lut.valid() &&
              sampler.valid() &&
              brdf_lut.valid() && mapped != nullptr;
    double gpu_ms = 0.0;
    if (ok) {
        const gpu::IblParams p{{kBrdfLutSize, 0, kBrdfLutSamples, 0}, {}, {}};
        std::memcpy(mapped, &p, sizeof(p));
        CommandList& cmd = device.begin_immediate();
        cmd.barrier(brdf_lut, ResourceState::Undefined, ResourceState::ShaderWrite);
        cmd.begin_compute_pass("IBL: BRDF LUT");
        cmd.set_compute_pipeline(p_lut);
        cmd.set_uniform_buffer(0, params, 0);
        cmd.set_storage_texture(0, brdf_lut);
        cmd.dispatch(groups(kBrdfLutSize), groups(kBrdfLutSize), 1);
        cmd.end_compute_pass();
        cmd.barrier(brdf_lut, ResourceState::ShaderWrite, ResourceState::ShaderRead);
        ok = device.submit_immediate(&gpu_ms);
    }
    if (params.valid()) device.destroy(params);
    if (p_lut.valid()) device.destroy(p_lut);
    if (lib_lut.valid()) device.destroy(lib_lut);
    if (!ok) {
        ENGINE_LOG_ERROR("IBL pipelines or BRDF LUT creation failed");
        destroy(device);
        return false;
    }
    ENGINE_LOG_INFO("IBL: pipelines ready, BRDF LUT {}x{} in {:.1f} ms GPU", kBrdfLutSize, kBrdfLutSize, gpu_ms);
    return true;
}

void IblShared::destroy(rhi::Device& device) {
    auto d = [&](auto& h) {
        if (h.valid()) device.destroy(h);
        h = {};
    };
    d(equirect);
    d(irradiance);
    d(prefilter);
    d(sky_capture);
    d(lib_equirect);
    d(lib_convolve);
    d(lib_sky_capture);
    d(sampler);
    d(brdf_lut);
}

// ---- Environment -----------------------------------------------------------------------------

Environment::Environment(Environment&& o) noexcept { *this = std::move(o); }

Environment& Environment::operator=(Environment&& o) noexcept {
    if (this == &o) return *this;
    state_ = std::exchange(o.state_, State::Empty);
    owner_ = o.owner_;
    environment_ = std::exchange(o.environment_, {});
    irradiance_ = std::exchange(o.irradiance_, {});
    prefiltered_ = std::exchange(o.prefiltered_, {});
    brdf_lut_ = std::exchange(o.brdf_lut_, {});
    equirect_ = std::exchange(o.equirect_, {});
    env_view_ = std::exchange(o.env_view_, {});
    irradiance_view_ = std::exchange(o.irradiance_view_, {});
    prefilter_views_ = std::move(o.prefilter_views_);
    o.prefilter_views_.clear();
    steps_ = std::move(o.steps_);
    o.steps_.clear();
    next_step_ = std::exchange(o.next_step_, 0);
    next_row_ = std::exchange(o.next_row_, 0);
    source_width_ = o.source_width_;
    face_ = o.face_;
    env_mips_ = o.env_mips_;
    prefiltered_mips_ = std::exchange(o.prefiltered_mips_, 0);
    gpu_bytes_ = std::exchange(o.gpu_bytes_, 0);
    procedural_ = o.procedural_;
    atmosphere_ = o.atmosphere_;
    transmittance_ = o.transmittance_;
    multi_scattering_ = o.multi_scattering_;
    hdri_cube_ = o.hdri_cube_;
    clouds_ = o.clouds_;
    irradiance_samples_ = o.irradiance_samples_;
    prefilter_samples_ = o.prefilter_samples_;
    return *this;
}

bool Environment::begin(rhi::Device& device, const IblShared& shared, const ImageRgbF& image, UploadQueue& queue,
                        std::uint32_t owner) {
    ENGINE_PROFILE_FUNCTION();
    using namespace rhi;
    owner_ = owner;
    brdf_lut_ = shared.brdf_lut;
    source_width_ = image.width;

    TextureDesc ed;
    ed.width = image.width;
    ed.height = image.height;
    ed.format = Format::RGBA16Float;  // filterable on every GPU
    ed.usage = TextureUsage::Sampled;
    ed.debug_name = "Environment (equirectangular)";
    equirect_ = device.create_texture(ed);

    // Cube faces match the source's resolution at the equator (width / 4).
    face_ = std::clamp(next_pow2(image.width / 4), 64u, 2048u);
    procedural_ = false;
    const std::uint32_t prefilter_size = std::min(face_, 512u);
    bool ok = equirect_.valid();
    create_cubes(device, prefilter_size, &ok);
    if (!ok) {
        ENGINE_LOG_ERROR("Environment: texture creation failed");
        shutdown(device);
        return false;
    }
    build_steps(prefilter_size, 1, kIrradianceSamples, kPrefilterSamples);

    queue.enqueue_texture_rgb32f_as_rgba16f(owner, equirect_, image.width, image.height, image.pixels.data());
    state_ = State::Uploading;
    return true;
}

void Environment::create_cubes(rhi::Device& device, std::uint32_t prefilter_size, bool* ok) {
    using namespace rhi;
    env_mips_ = mip_count(face_);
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
    environment_ = cube(face_, env_mips_, "Environment cube");
    irradiance_ = cube(kIrradianceSize, 1, "Irradiance cube");
    prefiltered_ = cube(prefilter_size, prefiltered_mips_, "Prefiltered specular cube");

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
    *ok = *ok && environment_.valid() && irradiance_.valid() && prefiltered_.valid();
    if (*ok) {
        env_view_ = array_view(environment_, 0);
        irradiance_view_ = array_view(irradiance_, 0);
        for (std::uint32_t m = 0; m < prefiltered_mips_; ++m) prefilter_views_.push_back(array_view(prefiltered_, m));
        *ok = env_view_.valid() && irradiance_view_.valid();
        for (TextureHandle v : prefilter_views_) *ok = *ok && v.valid();
    }
}

void Environment::build_steps(std::uint32_t prefilter_size, std::uint32_t source_samples,
                              std::uint32_t irradiance_samples, std::uint32_t prefilter_samples) {
    // The work, in GPU order. Each step runs one face; record() splits big ones into bands.
    // clear() keeps the capacity: rebuilding a procedural environment allocates nothing.
    irradiance_samples_ = irradiance_samples;
    prefilter_samples_ = prefilter_samples;
    steps_.clear();
    next_step_ = 0;
    next_row_ = 0;
    for (std::uint32_t f = 0; f < 6; ++f) steps_.push_back({Pass::Equirect, 0, f, face_, source_samples, 0.0f});
    steps_.push_back({Pass::Mips, 0, 0, face_, 1, 0.0f});
    for (std::uint32_t f = 0; f < 6; ++f) {
        steps_.push_back({Pass::Irradiance, 0, f, kIrradianceSize, irradiance_samples, 0.0f});
    }
    for (std::uint32_t m = 0; m < prefiltered_mips_; ++m) {
        const std::uint32_t size = std::max(1u, prefilter_size >> m);
        const float roughness = static_cast<float>(m) / static_cast<float>(prefiltered_mips_ - 1);
        for (std::uint32_t f = 0; f < 6; ++f) {
            steps_.push_back({Pass::Prefilter, m, f, size, m == 0 ? 1u : prefilter_samples, roughness});
        }
    }
}

bool Environment::begin_procedural(rhi::Device& device, const IblShared& shared, std::uint32_t face_size,
                                   const gpu::AtmosphereData& data, rhi::TextureHandle transmittance,
                                   rhi::TextureHandle multi_scattering, rhi::TextureHandle hdri_cube,
                                   const ProceduralClouds& clouds) {
    if (!procedural_ || face_ != face_size || !environment_.valid()) {
        shutdown(device);
        face_ = face_size;
        source_width_ = 0;
        bool ok = true;
        create_cubes(device, face_size, &ok);
        if (!ok) {
            ENGINE_LOG_ERROR("Environment: procedural sky texture creation failed");
            shutdown(device);
            return false;
        }
        procedural_ = true;
        steps_.reserve(64);
    }
    // After the shutdown() above, which clears it (a first capture used to keep no BRDF LUT:
    // every PBR surface of an atmosphere scene then sampled an unbound LUT).
    brdf_lut_ = shared.brdf_lut;
    atmosphere_ = data;
    transmittance_ = transmittance;
    multi_scattering_ = multi_scattering;
    hdri_cube_ = hdri_cube;
    clouds_ = clouds;
    // Cost weight of the capture: ~48 atmosphere steps per texel, ~150 more samples with a cloud
    // layer (README "Volumetric clouds"). A smooth sky needs far fewer convolution samples than a
    // photographed one (filtered importance sampling).
    build_steps(face_, clouds.enabled ? 200 : 48, 128, 128);
    state_ = State::Recording;
    return true;
}

double Environment::record(UploadQueue& queue, const IblShared& shared, double max_samples) {
    using namespace rhi;
    if (state_ == State::Uploading && !queue.has_tasks(owner_)) state_ = State::Recording;
    if (state_ != State::Recording) return 0.0;

    const double budget_samples = std::max(1.0, max_samples);
    double recorded = 0.0;
    bool in_pass = false;
    CommandList& cmd = queue.commands();
    auto end_pass = [&] {
        if (in_pass) cmd.end_compute_pass();
        in_pass = false;
    };
    cmd.push_debug_group("IBL precomputation");
    while (next_step_ < steps_.size()) {
        const Step& s = steps_[next_step_];
        const bool first_of_pass = next_row_ == 0 && (next_step_ == 0 || steps_[next_step_ - 1].pass != s.pass);
        if (s.pass == Pass::Mips) {
            end_pass();
            cmd.barrier(environment_, ResourceState::ShaderWrite, ResourceState::CopyDst);
            cmd.generate_mips(environment_);
            cmd.barrier(environment_, ResourceState::CopyDst, ResourceState::ShaderRead);
            recorded += static_cast<double>(face_) * face_ * 6 / 3;  // a blit: a nominal cost
            ++next_step_;
            continue;
        }
        if (first_of_pass) {
            end_pass();
            const TextureHandle target = s.pass == Pass::Equirect     ? environment_
                                         : s.pass == Pass::Irradiance ? irradiance_
                                                                      : prefiltered_;
            if (s.pass != Pass::Prefilter || s.mip == 0) {
                cmd.barrier(target, ResourceState::Undefined, ResourceState::ShaderWrite);
            }
        }
        // A band of rows within the remaining budget (at least one row of thread groups).
        const double per_row = static_cast<double>(s.size) * s.samples;
        const double left = budget_samples - recorded;
        if (recorded > 0.0 && left < per_row * kGroup) break;
        auto rows = static_cast<std::uint32_t>(std::max(1.0, left / per_row));
        rows = std::max(kGroup, rows / kGroup * kGroup);
        rows = std::min(rows, s.size - next_row_);

        UploadQueue::Span params;
        if (!queue.allocate(sizeof(gpu::IblParams), params)) break;  // staging ring full: next frame
        gpu::IblParams p{};
        TextureHandle out;
        ComputePipelineHandle pipeline;
        TextureHandle source;
        switch (s.pass) {
            case Pass::Equirect:
                p = {{face_, source_width_, 0, 1},
                     {0.0f, procedural_ && clouds_.enabled && clouds_.weather.valid() ? 1.0f : 0.0f, 0.0f, 0.0f},
                     {s.face, next_row_, 0, 0}};
                pipeline = procedural_ ? shared.sky_capture : shared.equirect;
                source = equirect_;
                out = env_view_;
                break;
            case Pass::Irradiance:
                p = {{kIrradianceSize, face_, irradiance_samples_, env_mips_}, {}, {s.face, next_row_, 0, 0}};
                pipeline = shared.irradiance;
                source = environment_;
                out = irradiance_view_;
                break;
            case Pass::Prefilter:
                p = {{s.size, face_, prefilter_samples_, env_mips_},
                     {s.roughness, 0.0f, 0.0f, 0.0f},
                     {s.face, next_row_, 0, 0}};
                pipeline = shared.prefilter;
                source = environment_;
                out = prefilter_views_[s.mip];
                break;
            case Pass::Mips: break;
        }
        std::memcpy(params.data, &p, sizeof(p));
        if (!in_pass) {
            cmd.begin_compute_pass("IBL precomputation band");
            in_pass = true;
        }
        cmd.set_compute_pipeline(pipeline);
        cmd.set_uniform_buffer(0, params.buffer, params.offset);
        if (procedural_ && s.pass == Pass::Equirect) {
            // Sky capture: atmosphere parameters (b1), its LUTs and the optional HDRI.
            UploadQueue::Span atmo;
            if (!queue.allocate(sizeof(gpu::AtmosphereData), atmo)) break;
            std::memcpy(atmo.data, &atmosphere_, sizeof(atmosphere_));
            cmd.set_uniform_buffer(1, atmo.buffer, atmo.offset);
            cmd.set_texture(0, transmittance_);
            cmd.set_texture(1, multi_scattering_);
            cmd.set_texture(2, hdri_cube_.valid() ? hdri_cube_ : transmittance_);
            cmd.set_sampler(0, shared.sampler);
            // Cloud layer (b2, t4..t6, s1): bound whenever the renderer has its textures; the
            // shader marches it only when IblParams::values.y is set.
            if (clouds_.weather.valid()) {
                UploadQueue::Span cd;
                if (!queue.allocate(sizeof(gpu::CloudData), cd)) break;
                std::memcpy(cd.data, &clouds_.data, sizeof(clouds_.data));
                cmd.set_uniform_buffer(2, cd.buffer, cd.offset);
                cmd.set_texture(4, clouds_.weather);
                cmd.set_texture(5, clouds_.base);
                cmd.set_texture(6, clouds_.detail);
                cmd.set_sampler(1, clouds_.sampler);
            }
            cmd.set_storage_texture(3, out);
        } else {
            cmd.set_texture(0, source);
            cmd.set_sampler(0, shared.sampler);
            cmd.set_storage_texture(1, out);
        }
        cmd.dispatch(groups(s.size), groups(rows), 1);
        recorded += per_row * rows;
        next_row_ += rows;
        if (next_row_ >= s.size) {
            next_row_ = 0;
            ++next_step_;
        }
    }
    end_pass();
    if (next_step_ == steps_.size()) {
        cmd.barrier(irradiance_, ResourceState::ShaderWrite, ResourceState::ShaderRead);
        cmd.barrier(prefiltered_, ResourceState::ShaderWrite, ResourceState::ShaderRead);
        state_ = State::Recorded;
    }
    cmd.pop_debug_group();
    return recorded;
}

void Environment::destroy_temporaries(rhi::Device& device) {
    auto d = [&](rhi::TextureHandle& h) {
        if (h.valid()) device.destroy(h);
        h = {};
    };
    for (rhi::TextureHandle& v : prefilter_views_) d(v);
    prefilter_views_.clear();
    d(env_view_);
    d(irradiance_view_);
    d(equirect_);
    steps_.clear();
    steps_.shrink_to_fit();
}

void Environment::finish(rhi::Device& device) {
    if (state_ != State::Recorded) return;
    if (procedural_) {  // keeps its views and step list for the next rebuild
        state_ = State::Ready;
        return;
    }
    destroy_temporaries(device);
    state_ = State::Ready;
    ENGINE_LOG_INFO("Environment: {} source, cube {} ({} mips), irradiance {}, prefiltered {} mips; {:.1f} MB",
                    source_width_, face_, env_mips_, kIrradianceSize, prefiltered_mips_,
                    static_cast<double>(gpu_bytes_) / (1024.0 * 1024.0));
}

void Environment::shutdown(rhi::Device& device) {
    destroy_temporaries(device);
    for (rhi::TextureHandle* t : {&environment_, &irradiance_, &prefiltered_}) {
        if (t->valid()) device.destroy(*t);
        *t = {};
    }
    brdf_lut_ = {};
    gpu_bytes_ = 0;
    prefiltered_mips_ = 0;
    next_step_ = 0;
    next_row_ = 0;
    state_ = State::Empty;
}

}  // namespace engine
