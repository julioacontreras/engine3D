#include "rendering/Atmosphere.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "core/Log.h"
#include "core/Profiler.h"
#include "rendering/UploadQueue.h"

namespace engine {
namespace atmosphere {
namespace {

constexpr float kPi = 3.14159265358979f;

float ray_sphere(const glm::vec3& o, const glm::vec3& d, float radius) {
    const float b = glm::dot(o, d);
    const float c = glm::dot(o, o) - radius * radius;
    const float disc = b * b - c;
    if (disc < 0.0f) return -1.0f;
    const float s = std::sqrt(disc);
    if (-b - s >= 0.0f) return -b - s;
    if (-b + s >= 0.0f) return -b + s;
    return -1.0f;
}

glm::vec3 extinction_at(const Parameters& p, float altitude) {
    altitude = std::max(altitude, 0.0f);
    const float dr = std::exp(-altitude / p.rayleigh_height);
    const float dm = std::exp(-altitude / p.mie_height);
    const float doz = std::max(0.0f, 1.0f - std::abs(altitude - p.ozone_center) / p.ozone_half_width);
    return p.rayleigh_scattering * dr + glm::vec3(p.mie_extinction * dm) + p.ozone_absorption * doz;
}

glm::vec3 transmittance_from(const Parameters& p, const glm::vec3& pos, const glm::vec3& d) {
    if (ray_sphere(pos, d, p.bottom_radius) > 0.0f) return glm::vec3(0.0f);
    const float t_top = ray_sphere(pos, d, p.top_radius);
    if (t_top <= 0.0f) return glm::vec3(1.0f);
    constexpr int kSteps = 40;
    const float dt = t_top / kSteps;
    glm::vec3 depth(0.0f);
    for (int i = 0; i < kSteps; ++i) {
        const glm::vec3 x = pos + d * ((static_cast<float>(i) + 0.5f) * dt);
        depth += extinction_at(p, glm::length(x) - p.bottom_radius) * dt;
    }
    return glm::exp(-depth);
}

}  // namespace

glm::vec3 transmittance(const Parameters& p, float altitude_km, float mu) {
    const glm::vec3 pos(0.0f, p.bottom_radius + std::max(altitude_km, 1e-4f), 0.0f);
    mu = std::clamp(mu, -1.0f, 1.0f);
    const glm::vec3 d(std::sqrt(std::max(1.0f - mu * mu, 0.0f)), mu, 0.0f);
    return transmittance_from(p, pos, d);
}

glm::vec2 transmittance_uv(const Parameters& p, float r, float mu) {
    const float H = std::sqrt(p.top_radius * p.top_radius - p.bottom_radius * p.bottom_radius);
    const float rho = std::sqrt(std::max(r * r - p.bottom_radius * p.bottom_radius, 0.0f));
    const float disc = r * r * (mu * mu - 1.0f) + p.top_radius * p.top_radius;
    const float d = std::max(0.0f, -r * mu + std::sqrt(std::max(disc, 0.0f)));
    const float d_min = p.top_radius - r, d_max = rho + H;
    return {(d - d_min) / std::max(d_max - d_min, 1e-6f), rho / H};
}

void transmittance_r_mu(const Parameters& p, glm::vec2 uv, float& r, float& mu) {
    const float H = std::sqrt(p.top_radius * p.top_radius - p.bottom_radius * p.bottom_radius);
    const float rho = H * uv.y;
    r = std::sqrt(rho * rho + p.bottom_radius * p.bottom_radius);
    const float d_min = p.top_radius - r, d_max = rho + H;
    const float d = d_min + uv.x * (d_max - d_min);
    mu = d == 0.0f ? 1.0f : (H * H - rho * rho - d * d) / (2.0f * r * d);
    mu = std::clamp(mu, -1.0f, 1.0f);
}

glm::vec3 sky_radiance(const Parameters& p, const glm::vec3& view, const glm::vec3& to_sun) {
    const glm::vec3 pos(0.0f, p.bottom_radius + p.scene_altitude, 0.0f);
    const float t_ground = ray_sphere(pos, view, p.bottom_radius);
    const float t_end = t_ground > 0.0f ? t_ground : ray_sphere(pos, view, p.top_radius);
    if (t_end <= 0.0f) return glm::vec3(0.0f);
    const float c = glm::dot(view, to_sun);
    const float phase_r = 3.0f / (16.0f * kPi) * (1.0f + c * c);
    const float g = p.mie_g, g2 = g * g;
    const float phase_m = 3.0f / (8.0f * kPi) * (1.0f - g2) / (2.0f + g2) * (1.0f + c * c) /
                          std::pow(std::max(1.0f + g2 - 2.0f * g * c, 1e-4f), 1.5f);
    constexpr int kSteps = 24;
    const float dt = t_end / kSteps;
    glm::vec3 T(1.0f), L(0.0f);
    for (int i = 0; i < kSteps; ++i) {
        const glm::vec3 x = pos + view * ((static_cast<float>(i) + 0.5f) * dt);
        const float h = glm::length(x) - p.bottom_radius;
        const glm::vec3 sr = p.rayleigh_scattering * std::exp(-h / p.rayleigh_height);
        const float sm = p.mie_scattering * std::exp(-h / p.mie_height);
        const glm::vec3 ext = extinction_at(p, h);
        const glm::vec3 t_sun = transmittance_from(p, x, to_sun);
        L += T * (sr * phase_r + glm::vec3(sm * phase_m)) * t_sun * dt;
        T *= glm::exp(-ext * dt);
    }
    return L;
}

float sky_mean_luminance(const Parameters& p, const glm::vec3& to_sun) {
    // Upper hemisphere, cosine-free mean of radiance over 8 x 4 directions.
    float sum = 0.0f;
    int n = 0;
    for (int e = 0; e < 4; ++e) {
        const float elevation = (static_cast<float>(e) + 0.5f) / 4.0f * (kPi * 0.5f);
        for (int a = 0; a < 8; ++a) {
            const float azimuth = (static_cast<float>(a) + 0.5f) / 8.0f * 2.0f * kPi;
            const glm::vec3 v(std::cos(elevation) * std::sin(azimuth), std::sin(elevation),
                              std::cos(elevation) * std::cos(azimuth));
            const glm::vec3 L = sky_radiance(p, v, to_sun);
            sum += 0.2126f * L.r + 0.7152f * L.g + 0.0722f * L.b;
            ++n;
        }
    }
    // Multiple scattering adds roughly a third at the ground for a clear sky.
    return 1.3f * sum / static_cast<float>(n);
}

glm::vec3 sky_mean_radiance(const Parameters& p, const glm::vec3& to_sun, float min_elevation_degrees,
                            float max_elevation_degrees) {
    glm::vec3 sum(0.0f);
    int n = 0;
    const float lo = glm::radians(min_elevation_degrees), hi = glm::radians(max_elevation_degrees);
    for (int e = 0; e < 3; ++e) {
        const float elevation = lo + (static_cast<float>(e) + 0.5f) / 3.0f * (hi - lo);
        for (int a = 0; a < 8; ++a) {
            const float azimuth = (static_cast<float>(a) + 0.5f) / 8.0f * 2.0f * kPi;
            const glm::vec3 v(std::cos(elevation) * std::sin(azimuth), std::sin(elevation),
                              std::cos(elevation) * std::cos(azimuth));
            sum += sky_radiance(p, v, to_sun);
            ++n;
        }
    }
    return 1.3f * sum / static_cast<float>(n);
}

gpu::AtmosphereData pack(const Parameters& p, const glm::vec3& to_sun, const glm::vec3& sun_illuminance,
                         const glm::vec3& camera_world, float world_to_km) {
    gpu::AtmosphereData a{};
    const float altitude = std::max(camera_world.y * world_to_km + p.scene_altitude, 1e-4f);
    a.radii = glm::vec4(p.bottom_radius, p.top_radius, altitude, world_to_km);
    a.rayleigh = glm::vec4(p.rayleigh_scattering, -1.0f / p.rayleigh_height);
    a.mie = glm::vec4(p.mie_scattering, p.mie_extinction, -1.0f / p.mie_height, p.mie_g);
    a.ozone = glm::vec4(p.ozone_absorption, p.ozone_center);
    a.ozone_albedo = glm::vec4(p.ozone_half_width, p.ground_albedo);
    a.sun_direction = glm::vec4(glm::normalize(to_sun), std::cos(p.sun_angular_radius));
    a.sun_illuminance = glm::vec4(sun_illuminance, 1.0f);
    a.camera = glm::vec4(camera_world.x * world_to_km, p.bottom_radius + altitude, camera_world.z * world_to_km, 0.0f);
    a.lut = glm::vec4(static_cast<float>(Atmosphere::kSkyViewWidth), static_cast<float>(Atmosphere::kSkyViewHeight),
                      0.0f, 0.0f);
    a.hdri = glm::vec4(0.0f, 1.0f, 1.0f, 0.0f);
    a.inv_view_proj = glm::mat4(1.0f);
    return a;
}

}  // namespace atmosphere

namespace {
std::uint32_t groups8(std::uint32_t n) { return (n + 7) / 8; }
}  // namespace

bool Atmosphere::init(rhi::Device& device, PipelineRegistry& pipelines, rhi::Format hdr_format,
                      rhi::Format motion_format, rhi::Format depth_format) {
    ENGINE_PROFILE_FUNCTION();
    using namespace rhi;
    const ShaderLibraryHandle lib_t = pipelines.load(device, "atmosphere_transmittance");
    const ShaderLibraryHandle lib_m = pipelines.load(device, "atmosphere_multiscatter");
    const ShaderLibraryHandle lib_s = pipelines.load(device, "atmosphere_skyview");
    const ShaderLibraryHandle lib_sky = pipelines.load(device, "sky_atmosphere");
    if (!lib_t.valid() || !lib_m.valid() || !lib_s.valid() || !lib_sky.valid()) return false;
    auto compute = [](ShaderLibraryHandle lib, std::string_view name) {
        ComputePipelineDesc d;
        d.compute = {lib, "computeMain"};
        d.thread_group_size = {8, 8, 1};
        d.debug_name = name;
        return d;
    };
    bool ok = pipelines.add(device, compute(lib_t, "Atmosphere transmittance LUT"), transmittance_pipeline_);
    ok = pipelines.add(device, compute(lib_m, "Atmosphere multi-scattering LUT"), multi_scattering_pipeline_) && ok;
    ok = pipelines.add(device, compute(lib_s, "Atmosphere sky-view LUT"), sky_view_pipeline_) && ok;
    GraphicsPipelineDesc sky;
    sky.debug_name = "Sky (atmosphere)";
    sky.vertex = {lib_sky, "vertexMain"};
    sky.fragment = {lib_sky, "fragmentMain"};
    sky.cull_mode = CullMode::None;
    sky.depth = {true, false, CompareOp::GreaterEqual};  // only where depth is still the far plane
    sky.color_count = 2;
    sky.color_formats[0] = hdr_format;
    sky.color_formats[1] = motion_format;
    sky.depth_format = depth_format;
    ok = pipelines.add(device, sky, sky_pipeline_) && ok;
    GraphicsPipelineDesc sky_ssr = sky;
    sky_ssr.debug_name = "Sky (atmosphere, SSR targets)";
    sky_ssr.fragment = {lib_sky, "fragmentMainSsr"};
    sky_ssr.color_count = 4;
    sky_ssr.color_formats[2] = Format::RG16Float;
    sky_ssr.color_formats[3] = Format::RGBA8Unorm;
    ok = pipelines.add(device, sky_ssr, sky_ssr_pipeline_) && ok;
    if (!ok) return false;

    auto lut = [&](std::uint32_t w, std::uint32_t h, std::string_view name) {
        TextureDesc d;
        d.width = w;
        d.height = h;
        d.format = Format::RGBA16Float;
        d.usage = TextureUsage::Sampled | TextureUsage::Storage;
        d.debug_name = name;
        return device.create_texture(d);
    };
    transmittance_ = lut(kTransmittanceWidth, kTransmittanceHeight, "Atmosphere transmittance LUT");
    multi_scattering_ = lut(kMultiScatteringSize, kMultiScatteringSize, "Atmosphere multi-scattering LUT");
    SamplerDesc sd;
    sd.address_u = sd.address_v = sd.address_w = AddressMode::ClampToEdge;
    sd.debug_name = "Atmosphere LUT sampler";
    const SamplerHandle sampler = device.create_sampler(sd);
    BufferDesc bd;
    bd.size = sizeof(gpu::AtmosphereData);
    bd.usage = BufferUsage::Uniform;
    bd.memory = MemoryType::Upload;
    bd.debug_name = "Atmosphere parameters (init)";
    const gpu::AtmosphereData data =
        atmosphere::pack(params_, glm::vec3(0.0f, 1.0f, 0.0f), glm::vec3(1.0f), glm::vec3(0.0f), 0.001f);
    const BufferHandle params = device.create_buffer(bd, &data);
    ok = transmittance_.valid() && multi_scattering_.valid() && sampler.valid() && params.valid();
    double gpu_ms = 0.0;
    if (ok) {
        CommandList& cmd = device.begin_immediate();
        cmd.barrier(transmittance_, ResourceState::Undefined, ResourceState::ShaderWrite);
        cmd.begin_compute_pass("Atmosphere transmittance LUT");
        cmd.set_compute_pipeline(transmittance_pipeline_);
        cmd.set_uniform_buffer(0, params, 0);
        cmd.set_storage_texture(0, transmittance_);
        cmd.dispatch(groups8(kTransmittanceWidth), groups8(kTransmittanceHeight));
        cmd.end_compute_pass();
        cmd.barrier(transmittance_, ResourceState::ShaderWrite, ResourceState::ShaderRead);
        cmd.barrier(multi_scattering_, ResourceState::Undefined, ResourceState::ShaderWrite);
        cmd.begin_compute_pass("Atmosphere multi-scattering LUT");
        cmd.set_compute_pipeline(multi_scattering_pipeline_);
        cmd.set_uniform_buffer(0, params, 0);
        cmd.set_texture(0, transmittance_);
        cmd.set_sampler(0, sampler);
        cmd.set_storage_texture(1, multi_scattering_);
        cmd.dispatch(groups8(kMultiScatteringSize), groups8(kMultiScatteringSize));
        cmd.end_compute_pass();
        cmd.barrier(multi_scattering_, ResourceState::ShaderWrite, ResourceState::ShaderRead);
        ok = device.submit_immediate(&gpu_ms);
    }
    if (params.valid()) device.destroy(params);
    if (sampler.valid()) device.destroy(sampler);
    if (!ok) {
        ENGINE_LOG_ERROR("Atmosphere: LUT creation failed");
        return false;
    }
    ENGINE_LOG_INFO("Atmosphere: transmittance and multi-scattering LUTs in {:.2f} ms GPU", gpu_ms);
    return true;
}

void Atmosphere::shutdown(rhi::Device& device) {
    drop_ibl(device);
    if (transmittance_.valid()) device.destroy(transmittance_);
    if (multi_scattering_.valid()) device.destroy(multi_scattering_);
    transmittance_ = multi_scattering_ = {};
}

void Atmosphere::record_sky_view(rhi::CommandList& cmd, const UniformRing::Allocation& data, rhi::TextureHandle target,
                                 rhi::SamplerHandle linear_clamp) const {
    if (!data) return;
    cmd.begin_compute_pass("Atmosphere sky-view LUT");
    cmd.set_compute_pipeline(sky_view_pipeline_);
    cmd.set_uniform_buffer(0, data.buffer, data.offset);
    cmd.set_texture(0, transmittance_);
    cmd.set_texture(1, multi_scattering_);
    cmd.set_sampler(0, linear_clamp);
    cmd.set_storage_texture(2, target);
    cmd.dispatch(groups8(kSkyViewWidth), groups8(kSkyViewHeight));
    cmd.end_compute_pass();
}

bool Atmosphere::ibl_matches(const gpu::AtmosphereData& data) const {
    if (!have_ibl_data_) return false;
    const glm::vec3 a(ibl_data_.sun_direction), b(data.sun_direction);
    const float cos_limit = std::cos(kIblRegenerateDegrees * 3.14159265f / 180.0f);
    if (glm::dot(a, b) < cos_limit) return false;
    const glm::vec3 ea(ibl_data_.sun_illuminance), eb(data.sun_illuminance);
    const float la = ea.r + ea.g + ea.b, lb = eb.r + eb.g + eb.b;
    if (std::abs(la - lb) > 0.02f * std::max(la, lb)) return false;
    if (glm::length(glm::vec4(ibl_data_.hdri) - glm::vec4(data.hdri)) > 1e-3f) return false;
    return std::abs(ibl_data_.radii.z - data.radii.z) < 0.05f;  // camera altitude, km
}

bool Atmosphere::begin_ibl(rhi::Device& device, const IblShared& shared, const gpu::AtmosphereData& data,
                           rhi::TextureHandle hdri_cube, std::uint64_t frame, const ProceduralClouds& clouds) {
    if (building_ >= 0) return false;
    const int slot = active_ == 0 ? 1 : 0;
    // The free slot was the active IBL until `retired_frame_`: frames in flight may still
    // read it (no cross-queue synchronization), so wait until they have completed.
    if (active_ >= 0 && frame < retired_frame_ + rhi::kMaxFramesInFlight + 1) return false;
    if (!ibl_[static_cast<std::size_t>(slot)].begin_procedural(device, shared, kIblFaceSize, data, transmittance_,
                                                               multi_scattering_, hdri_cube, clouds)) {
        return false;
    }
    building_ = slot;
    ibl_data_ = data;
    have_ibl_data_ = true;
    return true;
}

double Atmosphere::record_ibl(UploadQueue& queue, const IblShared& shared, double max_samples) {
    if (building_ < 0) return 0.0;
    return ibl_[static_cast<std::size_t>(building_)].record(queue, shared, max_samples);
}

bool Atmosphere::finish_ibl(rhi::Device& device, bool gpu_done, std::uint64_t frame) {
    if (building_ < 0) return false;
    Environment& e = ibl_[static_cast<std::size_t>(building_)];
    if (!e.recorded() || !gpu_done) return false;
    e.finish(device);
    active_ = building_;
    building_ = -1;
    retired_frame_ = frame;
    return true;
}

void Atmosphere::drop_ibl(rhi::Device& device) {
    for (Environment& e : ibl_) e.shutdown(device);
    active_ = building_ = -1;
    have_ibl_data_ = false;
}

}  // namespace engine
