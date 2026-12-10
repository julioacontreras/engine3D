#include "rendering/CloudRenderer.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "core/Log.h"
#include "core/Profiler.h"

namespace engine {
namespace {

std::uint32_t groups(std::uint32_t n, std::uint32_t g) { return (n + g - 1) / g; }

constexpr float kPlanetRadius = 6360000.0f;  // m (atmosphere::Parameters::bottom_radius)
constexpr float kExtinction = 0.06f;          // 1/m at density 1 (cumulus: visibility ~25-75 m)
constexpr float kHazeDistance = 30000.0f;     // m: distant clouds fade into the sky

struct NoiseParams {
    glm::uvec4 size;
};

// Steps per quality: march target divisor, min / max steps, light steps.
struct QualitySteps {
    std::uint32_t divisor;
    float min_steps, max_steps, light_steps;
};
QualitySteps quality_steps(clouds::Quality q) {
    switch (q) {
        case clouds::Quality::Low: return {4, 32.0f, 64.0f, 4.0f};
        case clouds::Quality::High: return {2, 64.0f, 128.0f, 6.0f};
        case clouds::Quality::Medium: break;
    }
    return {4, 48.0f, 96.0f, 6.0f};
}

float wrap(double v, double period) {
    double r = std::fmod(v, period);
    if (r < 0.0) r += period;
    return static_cast<float>(r);
}

float wrap_signed(float v, float period) {
    return v - period * std::floor(v / period + 0.5f);
}

}  // namespace

bool CloudRenderer::init(rhi::Device& device, PipelineRegistry& pipelines) {
    ENGINE_PROFILE_FUNCTION();
    using namespace rhi;
    const ShaderLibraryHandle noise = pipelines.load(device, "clouds_noise");
    const ShaderLibraryHandle shadow = pipelines.load(device, "clouds_shadow");
    const ShaderLibraryHandle march = pipelines.load(device, "clouds_march");
    const ShaderLibraryHandle temporal = pipelines.load(device, "clouds_temporal");
    if (!noise.valid() || !shadow.valid() || !march.valid() || !temporal.valid()) return false;
    auto compute = [](ShaderLibraryHandle lib, std::string_view entry, std::string_view name, std::uint32_t gx,
                      std::uint32_t gy, std::uint32_t gz) {
        ComputePipelineDesc d;
        d.compute = {lib, entry};
        d.thread_group_size = {gx, gy, gz};
        d.debug_name = name;
        return d;
    };
    bool ok = pipelines.add(device, compute(noise, "weatherMain", "Cloud weather map", 8, 8, 1), weather_pipeline_);
    ok = pipelines.add(device, compute(noise, "baseMain", "Cloud base noise", 4, 4, 4), base_pipeline_) && ok;
    ok = pipelines.add(device, compute(noise, "detailMain", "Cloud detail noise", 4, 4, 4), detail_pipeline_) && ok;
    ok = pipelines.add(device, compute(shadow, "computeMain", "Cloud shadow map", 8, 8, 1), shadow_pipeline_) && ok;
    ok = pipelines.add(device, compute(march, "computeMain", "Clouds (march)", 8, 8, 1), march_pipeline_) && ok;
    ok = pipelines.add(device, compute(temporal, "computeMain", "Clouds (temporal)", 8, 8, 1), temporal_pipeline_) && ok;
    if (!ok) return false;

    SamplerDesc sd;
    sd.address_u = sd.address_v = sd.address_w = AddressMode::Repeat;
    sd.debug_name = "Cloud noise sampler (repeat)";
    repeat_ = device.create_sampler(sd);

    TextureDesc d;
    d.width = d.height = 1;
    d.format = kColorFormat;
    d.debug_name = "Clouds (off)";
    dummy_clouds_ = device.create_texture(d);
    d.format = kShadowFormat;
    d.debug_name = "Cloud shadow map (off)";
    dummy_shadow_ = device.create_texture(d);
    if (!repeat_.valid() || !dummy_clouds_.valid() || !dummy_shadow_.valid()) return false;
    return generate_noise(device);
}

bool CloudRenderer::generate_noise(rhi::Device& device) {
    using namespace rhi;
    TextureDesc w;
    w.width = w.height = kWeatherSize;
    w.format = Format::RGBA8Unorm;
    w.usage = TextureUsage::Sampled | TextureUsage::Storage;
    w.debug_name = "Cloud weather map";
    weather_ = device.create_texture(w);
    TextureDesc b;
    b.type = TextureType::Texture3D;
    b.width = b.height = b.depth = kBaseSize;
    b.format = Format::RGBA8Unorm;
    b.usage = TextureUsage::Sampled | TextureUsage::Storage;
    b.debug_name = "Cloud base noise";
    base_ = device.create_texture(b);
    b.width = b.height = b.depth = kDetailSize;
    b.debug_name = "Cloud detail noise";
    detail_ = device.create_texture(b);

    // One uniform record per dispatch, 256 bytes apart.
    std::array<std::uint8_t, 768> records{};
    const std::array<NoiseParams, 3> params = {NoiseParams{{kWeatherSize, 1u, 0u, 0u}},
                                               NoiseParams{{kBaseSize, 2u, 0u, 0u}},
                                               NoiseParams{{kDetailSize, 3u, 0u, 0u}}};
    for (std::size_t i = 0; i < params.size(); ++i) std::memcpy(records.data() + i * 256, &params[i], sizeof(NoiseParams));
    BufferDesc bd;
    bd.size = records.size();
    bd.usage = BufferUsage::Uniform;
    bd.memory = MemoryType::Upload;
    bd.debug_name = "Cloud noise parameters (init)";
    const BufferHandle buffer = device.create_buffer(bd, records.data());
    bool ok = weather_.valid() && base_.valid() && detail_.valid() && buffer.valid();
    double gpu_ms = 0.0;
    if (ok) {
        CommandList& cmd = device.begin_immediate();
        cmd.barrier(weather_, ResourceState::Undefined, ResourceState::ShaderWrite);
        cmd.barrier(base_, ResourceState::Undefined, ResourceState::ShaderWrite);
        cmd.barrier(detail_, ResourceState::Undefined, ResourceState::ShaderWrite);
        cmd.begin_compute_pass("Cloud noise");
        cmd.set_compute_pipeline(weather_pipeline_);
        cmd.set_uniform_buffer(0, buffer, 0);
        cmd.set_storage_texture(0, weather_);
        cmd.dispatch(groups(kWeatherSize, 8), groups(kWeatherSize, 8), 1);
        cmd.set_compute_pipeline(base_pipeline_);
        cmd.set_uniform_buffer(0, buffer, 256);
        cmd.set_storage_texture(1, base_);
        cmd.dispatch(groups(kBaseSize, 4), groups(kBaseSize, 4), groups(kBaseSize, 4));
        cmd.set_compute_pipeline(detail_pipeline_);
        cmd.set_uniform_buffer(0, buffer, 512);
        cmd.set_storage_texture(1, detail_);
        cmd.dispatch(groups(kDetailSize, 4), groups(kDetailSize, 4), groups(kDetailSize, 4));
        cmd.end_compute_pass();
        cmd.barrier(weather_, ResourceState::ShaderWrite, ResourceState::ShaderRead);
        cmd.barrier(base_, ResourceState::ShaderWrite, ResourceState::ShaderRead);
        cmd.barrier(detail_, ResourceState::ShaderWrite, ResourceState::ShaderRead);
        ok = device.submit_immediate(&gpu_ms);
    }
    if (buffer.valid()) device.destroy(buffer);
    if (!ok) {
        ENGINE_LOG_ERROR("Clouds: noise texture generation failed");
        return false;
    }
    ENGINE_LOG_INFO("Clouds: weather map {}^2, base noise {}^3, detail noise {}^3 generated in {:.2f} ms GPU",
                    kWeatherSize, kBaseSize, kDetailSize, gpu_ms);
    return true;
}

void CloudRenderer::shutdown(rhi::Device& device) {
    auto d = [&](rhi::TextureHandle& h) {
        if (h.valid()) device.destroy(h);
        h = {};
    };
    for (auto& h : history_) d(h);
    d(weather_);
    d(base_);
    d(detail_);
    d(dummy_clouds_);
    d(dummy_shadow_);
    if (repeat_.valid()) device.destroy(repeat_);
    repeat_ = {};
    width_ = height_ = 0;
}

bool CloudRenderer::configure(rhi::Device& device, std::uint32_t render_width, std::uint32_t render_height,
                              clouds::Quality quality) {
    const std::uint32_t div = quality_steps(quality).divisor;
    const std::uint32_t w = std::max(render_width / div, 1u), h = std::max(render_height / div, 1u);
    if (w == width_ && h == height_ && history_[0].valid()) {
        quality_ = quality;
        return true;
    }
    for (auto& t : history_) {
        if (t.valid()) device.destroy(t);
        t = {};
    }
    width_ = w;
    height_ = h;
    quality_ = quality;
    rhi::TextureDesc d = march_desc();
    d.debug_name = "Cloud history";
    bool ok = true;
    for (auto& t : history_) {
        t = device.create_texture(d);
        ok = ok && t.valid();
    }
    history_valid_ = false;
    return ok;
}

rhi::TextureDesc CloudRenderer::march_desc() const {
    rhi::TextureDesc d;
    d.width = std::max(width_, 1u);
    d.height = std::max(height_, 1u);
    d.format = kColorFormat;
    d.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::Storage;
    return d;
}

rhi::TextureDesc CloudRenderer::distance_desc() const {
    rhi::TextureDesc d = march_desc();
    d.format = kDistanceFormat;
    return d;
}

rhi::TextureDesc CloudRenderer::shadow_desc() const {
    rhi::TextureDesc d;
    d.width = d.height = kShadowResolution;
    d.format = kShadowFormat;
    d.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::Storage;
    return d;
}

bool CloudRenderer::prepare(UniformRing& uniforms, const FrameInputs& in) {
    const clouds::CloudsDesc& c = in.clouds.desc;
    const bool was_active = active_;
    active_ = in.clouds.enabled && c.coverage > 0.001f && width_ > 0 && history_[0].valid();
    alloc_ = {};
    if (!active_) {
        have_last_drift_ = false;
        shadow_strength_ = 0.0f;
        return false;
    }
    const QualitySteps q = quality_steps(quality_);
    const double size = std::clamp(static_cast<double>(c.size), 0.25, 4.0);
    const double weather_tile = clouds::kTilePeriod * size, base_tile = kBaseTile * size, detail_tile = kDetailTile * size;
    time_ += static_cast<double>(std::max(in.dt, 0.0f)) * std::clamp(c.evolution, 0.0f, 4.0f);
    if (time_ > 1.0e7) time_ = 0.0;  // ~115 days of evolution: one jump in the shapes

    // Sample positions are world positions minus the drift (the field moves downwind), plus a
    // slow evolution of the base shapes against the weather map and of the details against both.
    const glm::dvec2 drift(in.clouds.offset);
    gpu::CloudData& d = data_;
    const float bottom = std::max(c.bottom, 0.0f);
    const float top = std::max(c.top, bottom + 100.0f);
    d.layer = glm::vec4(bottom, top, kPlanetRadius, 1.0f / (top - bottom));
    d.shape = glm::vec4(std::clamp(c.coverage, 0.0f, 1.0f), kExtinction * std::clamp(c.density, 0.05f, 4.0f),
                        std::clamp(c.type, 0.0f, 1.0f), std::clamp(c.darkness, 0.0f, 1.0f));
    d.scale = glm::vec4(static_cast<float>(1.0 / weather_tile), static_cast<float>(1.0 / base_tile),
                        static_cast<float>(1.0 / detail_tile), 0.45f);
    d.offset = glm::vec4(wrap(-drift.x, weather_tile), wrap(-drift.y, weather_tile),
                         wrap(-drift.x * 1.2 - time_ * 1.3, detail_tile), wrap(-drift.y * 1.2 + time_ * 0.9, detail_tile));
    d.detail_offset = glm::vec4(wrap(-time_ * 2.5, detail_tile), 1.0f, wrap(-drift.x - time_ * 2.2, base_tile),
                                wrap(-drift.y - time_ * 1.4, base_tile));
    d.sun_color = glm::vec4(in.sun_illuminance, 0.0f);
    d.sun_direction = glm::vec4(glm::normalize(in.to_sun), 0.0f);
    const glm::vec3 sky = in.sky_radiance * in.sky_scale;
    d.ambient_top = glm::vec4(sky * 1.1f, 1.2f);
    // Mean transmittance of the layer (shadows outside the map; the ground's light from below).
    const float cover = std::pow(d.shape.x, 1.3f) * std::clamp(0.45f + 0.3f * c.density, 0.3f, 0.97f);
    const float mean_t = std::max(1.0f - cover, 0.05f);
    const float sun_up = std::max(d.sun_direction.y, 0.0f);
    const glm::vec3 ground = in.ground_albedo * (in.sun_illuminance * sun_up * mean_t + 3.14159265f * sky) / 3.14159265f;
    d.ambient_bottom = glm::vec4(ground, 0.0f);
    d.march = glm::vec4(q.min_steps, q.max_steps, 40000.0f, q.light_steps);
    d.camera = glm::vec4(in.camera, std::max(in.camera.y, 1.0f));
    d.lightning = glm::vec4(in.lightning_xz.x, bottom + (top - bottom) * 0.3f, in.lightning_xz.y,
                            8.0f * std::max(in.lightning, 0.0f));
    // Shadow map around where the sun's ray through the camera crosses the plane.
    const float plane = bottom + (top - bottom) * 0.35f;
    const float sy = std::max(d.sun_direction.y, 0.08f);
    const glm::vec2 centre = glm::vec2(in.camera.x, in.camera.z) +
                             glm::vec2(d.sun_direction.x, d.sun_direction.z) * ((plane - in.camera.y) / sy);
    const float texel = kShadowExtent / static_cast<float>(kShadowResolution);
    const glm::vec2 corner = glm::floor(centre / texel) * texel - glm::vec2(kShadowExtent * 0.5f);
    shadow_strength_ = c.shadows && d.sun_direction.y > 0.0f ? std::clamp(c.shadow_strength, 0.0f, 1.0f) : 0.0f;
    d.shadow = glm::vec4(corner, 1.0f / kShadowExtent, shadow_strength_ > 0.0f ? 1.0f : 0.0f);
    d.shadow2 = glm::vec4(plane, mean_t, static_cast<float>(kShadowResolution), 16.0f);
    // History: 10% of the new frame (about ten march offsets per texel).
    const bool history = history_valid_ && was_active && !in.reset_history;
    d.frame = glm::vec4(static_cast<float>(in.frame % 4096), 0.1f, history ? 1.0f : 0.0f, kHazeDistance);
    d.size = glm::vec4(static_cast<float>(width_), static_cast<float>(height_), 1.0f / static_cast<float>(width_),
                       1.0f / static_cast<float>(height_));
    glm::vec2 delta(0.0f);
    if (have_last_drift_) {
        const auto period = static_cast<float>(weather_tile);
        delta = glm::vec2(wrap_signed(static_cast<float>(drift.x) - last_drift_.x, period),
                          wrap_signed(static_cast<float>(drift.y) - last_drift_.y, period));
    }
    last_drift_ = glm::vec2(drift);
    have_last_drift_ = true;
    d.motion = glm::vec4(delta.x, 0.0f, delta.y, 0.0f);
    d.sky = glm::vec4(in.horizon_radiance * in.sky_scale, in.image_sky ? 1.0f : 0.0f);
    d.inv_view_proj = in.inv_view_proj;
    d.prev_view_proj = in.prev_view_proj;
    alloc_ = uniforms.push(d);

    // The sky capture: base shapes, fewer steps, no flash; the same haze.
    capture_data_ = d;
    capture_data_.march = glm::vec4(16.0f, 32.0f, 40000.0f, 4.0f);
    capture_data_.detail_offset.y = 0.0f;
    capture_data_.lightning.w = 0.0f;
    return active_ && static_cast<bool>(alloc_);
}

glm::vec4 CloudRenderer::frame_shadow() const {
    if (!active_ || shadow_strength_ <= 0.0f) return glm::vec4(0.0f);
    return glm::vec4(data_.shadow.x, data_.shadow.y, data_.shadow.z, shadow_strength_);
}

glm::vec4 CloudRenderer::frame_shadow2() const { return glm::vec4(data_.shadow2.x, data_.shadow2.y, 0.0f, 0.0f); }

void CloudRenderer::record_shadow(rhi::CommandList& cmd, rhi::TextureHandle target, std::uint32_t timing_slot) const {
    if (!active_ || !alloc_ || shadow_strength_ <= 0.0f) return;
    cmd.begin_compute_pass("Cloud shadow map", timing_slot);
    cmd.set_compute_pipeline(shadow_pipeline_);
    cmd.set_uniform_buffer(0, alloc_.buffer, alloc_.offset);
    cmd.set_texture(0, weather_);
    cmd.set_texture(1, base_);
    cmd.set_texture(2, detail_);
    cmd.set_sampler(0, repeat_);
    cmd.set_storage_texture(3, target);
    cmd.dispatch(groups(kShadowResolution, 8), groups(kShadowResolution, 8), 1);
    cmd.end_compute_pass();
}

void CloudRenderer::record_march(rhi::CommandList& cmd, rhi::TextureHandle color, rhi::TextureHandle distance,
                                 rhi::TextureHandle depth, const UniformRing::Allocation& atmosphere,
                                 rhi::TextureHandle sky_view, rhi::SamplerHandle linear_clamp,
                                 std::uint32_t timing_slot) const {
    if (!active_ || !alloc_ || !atmosphere) return;
    cmd.begin_compute_pass("Clouds (march)", timing_slot);
    cmd.set_compute_pipeline(march_pipeline_);
    cmd.set_uniform_buffer(0, alloc_.buffer, alloc_.offset);
    cmd.set_uniform_buffer(1, atmosphere.buffer, atmosphere.offset);
    cmd.set_texture(0, weather_);
    cmd.set_texture(1, base_);
    cmd.set_texture(2, detail_);
    cmd.set_texture(3, depth);
    cmd.set_texture(4, sky_view);
    cmd.set_sampler(0, repeat_);
    cmd.set_sampler(1, linear_clamp);
    cmd.set_storage_texture(5, color);
    cmd.set_storage_texture(6, distance);
    cmd.dispatch(groups(width_, 8), groups(height_, 8), 1);
    cmd.end_compute_pass();
}

bool CloudRenderer::init_composite(rhi::Device& device, PipelineRegistry& pipelines, rhi::Format hdr_format) {
    using namespace rhi;
    const ShaderLibraryHandle lib = pipelines.load(device, "clouds_composite");
    if (!lib.valid()) return false;
    GraphicsPipelineDesc d;
    d.debug_name = "Clouds (composite)";
    d.vertex = {lib, "vertexMain"};
    d.fragment = {lib, "fragmentMain"};
    d.cull_mode = CullMode::None;
    d.color_count = 1;
    d.color_formats[0] = hdr_format;
    d.blend[0].enable = true;  // color x transmittance + scattering
    d.blend[0].src_color = BlendFactor::One;
    d.blend[0].dst_color = BlendFactor::SrcAlpha;
    d.blend[0].src_alpha = BlendFactor::Zero;
    d.blend[0].dst_alpha = BlendFactor::One;
    return pipelines.add(device, d, composite_pipeline_);
}

void CloudRenderer::record_composite(rhi::CommandList& cmd, rhi::TextureHandle hdr, rhi::TextureHandle distance,
                                     rhi::TextureHandle depth, rhi::SamplerHandle linear_clamp,
                                     std::uint32_t timing_slot) const {
    rhi::RenderPassDesc pass;
    pass.label = "Clouds (composite)";
    pass.timing_slot = timing_slot;
    pass.color_count = 1;
    pass.colors[0] = {hdr, rhi::LoadOp::Load, rhi::StoreOp::Store, {}};
    cmd.begin_render_pass(pass);
    if (active_ && alloc_ && composite_pipeline_.valid()) {
        cmd.set_pipeline(composite_pipeline_);
        cmd.set_uniform_buffer(0, alloc_.buffer, alloc_.offset);
        cmd.set_texture(0, current());
        cmd.set_texture(1, distance);
        cmd.set_texture(2, depth);
        cmd.set_sampler(1, linear_clamp);
        cmd.draw(3);
    }
    cmd.end_render_pass();
}

void CloudRenderer::record_temporal(rhi::CommandList& cmd, rhi::TextureHandle color, rhi::TextureHandle distance,
                                    rhi::SamplerHandle linear_clamp, std::uint32_t timing_slot) const {
    if (!active_ || !alloc_) return;
    cmd.begin_compute_pass("Clouds (temporal)", timing_slot);
    cmd.set_compute_pipeline(temporal_pipeline_);
    cmd.set_uniform_buffer(0, alloc_.buffer, alloc_.offset);
    cmd.set_texture(0, color);
    cmd.set_texture(1, distance);
    cmd.set_texture(2, previous());
    cmd.set_sampler(1, linear_clamp);
    cmd.set_storage_texture(3, current());
    cmd.dispatch(groups(width_, 8), groups(height_, 8), 1);
    cmd.end_compute_pass();
}

void CloudRenderer::swap() {
    if (!active_) {
        history_valid_ = false;
        return;
    }
    index_ ^= 1u;
    history_valid_ = true;
}

ProceduralClouds CloudRenderer::capture() const {
    ProceduralClouds p;
    p.enabled = active_;
    p.data = capture_data_;
    p.weather = weather_;
    p.base = base_;
    p.detail = detail_;
    p.sampler = repeat_;
    return p;
}

float CloudRenderer::capture_change(const gpu::CloudData& a, const gpu::CloudData& b) {
    float change = std::abs(a.shape.x - b.shape.x) / 0.04f;
    change = std::max(change, std::abs(a.shape.y - b.shape.y) / (0.12f * kExtinction));
    change = std::max(change, std::abs(a.shape.w - b.shape.w) / 0.08f);
    const float period = b.scale.x > 0.0f ? 1.0f / b.scale.x : 1.0f;
    const glm::vec2 moved(wrap_signed(a.offset.x - b.offset.x, period), wrap_signed(a.offset.y - b.offset.y, period));
    change = std::max(change, glm::length(moved) / 700.0f);
    change = std::max(change, glm::length(glm::vec3(a.ambient_top) - glm::vec3(b.ambient_top)) /
                                  std::max(0.05f * glm::length(glm::vec3(b.ambient_top)), 1e-4f));
    return change;
}

}  // namespace engine
