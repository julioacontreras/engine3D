// The renderer's side of the procedural sky (README "Atmosphere and procedural sky"):
// calibration at scene commit, the per-frame AtmosphereData and sun color, and IBL rebuilds
// on the background queue when the sun moves.

#include <algorithm>
#include <cmath>

#include "core/Log.h"
#include "core/Profiler.h"
#include "rendering/Renderer.h"

namespace engine {
namespace {

float lum(const glm::vec3& c) { return 0.2126f * c.r + 0.7152f * c.g + 0.0722f * c.b; }

constexpr float kWorldToKm = 0.001f;  // scenes are in metres

}  // namespace

const Environment& Renderer::lighting_environment() const {
    if (atmosphere_mode_) {
        if (const Environment* e = atmosphere_.active_ibl(); e != nullptr && e->ready()) return *e;
    }
    return environment_;
}

glm::vec3 Renderer::initial_sun_direction(const RenderEnvironment& env) const {
    if (env.has_sun_direction) return glm::normalize(env.sun_direction);
    if (upload_.env_data && upload_.env_data->sun.found) return upload_.env_data->sun.direction;
    if (image_sun_found_) return image_sun_direction_;
    return glm::normalize(glm::vec3(-0.35f, -0.85f, -0.4f));
}

void Renderer::apply_atmosphere_lighting(const glm::vec3& sun_direction) {
    // The atmosphere's units: kSunIlluminance at the top of the atmosphere. The calibration
    // sun is that, through the atmosphere, for the scene's starting sun direction; the sky's
    // mean luminance comes from the CPU model (single scattering + an allowance).
    const atmosphere::Parameters& p = atmosphere_.parameters();
    const glm::vec3 to_sun = -glm::normalize(sun_direction);
    const glm::vec3 T = atmosphere::transmittance(p, p.scene_altitude, to_sun.y);
    const float sun = atmosphere::kSunIlluminance * std::max(lum(T), 1e-3f);
    env_sun_direction_ = glm::normalize(sun_direction);
    env_sun_illuminance_ = glm::vec3(sun);  // white: the atmosphere colors the sun per frame
    atmosphere_sky_luminance_ = atmosphere::kSunIlluminance * atmosphere::sky_mean_luminance(p, to_sun);
    env_sky_luminance_ = atmosphere_sky_luminance_;
    ENGINE_LOG_INFO("Atmosphere sky: sun elevation {:.1f} deg, transmittance ({:.2f}, {:.2f}, {:.2f}), sky mean "
                    "luminance {:.3f} (sun at the ground {:.3f})",
                    glm::degrees(std::asin(std::clamp(to_sun.y, -1.0f, 1.0f))), T.r, T.g, T.b,
                    atmosphere_sky_luminance_, sun);
}

gpu::AtmosphereData Renderer::atmosphere_data(const glm::vec3& sun_direction) const {
    // Illuminance at the top of the atmosphere: kSunIlluminance white for the calibration sun,
    // scaled by the scene light's color and intensity relative to it.
    const float env_sun = std::max(lum(env_sun_illuminance_), 1e-6f);
    const glm::vec3 top = atmosphere::kSunIlluminance * (sun_illuminance_ * light_scale_) / env_sun *
                          settings_.sun_intensity;
    gpu::AtmosphereData d = atmosphere::pack(atmosphere_.parameters(), -glm::normalize(sun_direction), top,
                                             view_.position, kWorldToKm);
    // HDRI blend: the image scaled to the atmosphere's mean sky luminance.
    const float scale = hdri_sky_luminance_ > 0.0f ? atmosphere_sky_luminance_ / hdri_sky_luminance_ : 1.0f;
    d.hdri = glm::vec4(hdri_blend_, scale, settings_.ibl_intensity, 0.0f);
    d.inv_view_proj = glm::inverse(unjittered_proj_ * view_.view);
    return d;
}

void Renderer::update_atmosphere(const glm::vec3& sun_direction) {
    ENGINE_PROFILE_SCOPE("Atmosphere");
    gpu::AtmosphereData d = atmosphere_data(sun_direction);
    // The weather's sky multiplier dims the background with the sky's light (the clouds composited
    // over it too); a lightning flash brightens it.
    d.hdri.z *= weather_.sky * (1.0f + 2.5f * std::max(weather_.lightning, 0.0f));
    const atmosphere::Parameters& p = atmosphere_.parameters();
    const glm::vec3 top(d.sun_illuminance);
    atmosphere_sun_color_ = top * atmosphere::transmittance(p, d.radii.z, d.sun_direction.y);
    atmosphere_alloc_ = uniforms_.push(d);
    atmosphere_frame_ = d;
}

void Renderer::update_atmosphere_ibl() {
    const gpu::AtmosphereData& d = atmosphere_frame_;
    // IBL: rebuild in the free slot when the sun moved or changed, or the clouds changed; record
    // a slice of the work on the background queue within the frame's GPU headroom. Not while a
    // scene upload records its own work (it builds the new scene's IBL itself).
    if (warming_up_ || upload_.active) return;
    const ProceduralClouds pc = clouds_.capture();
    const bool clouds = pc.enabled && graph_built_.clouds;
    const bool clouds_changed =
        clouds != ibl_has_clouds_ || (clouds && CloudRenderer::capture_change(ibl_clouds_, pc.data) >= 1.0f);
    if (!atmosphere_.ibl_building() && (!atmosphere_.ibl_matches(d) || clouds_changed)) {
        ProceduralClouds capture = pc;
        capture.enabled = clouds;
        if (atmosphere_.begin_ibl(*device_, ibl_, d, environment_.environment_cube(), frames_rendered_, capture)) {
            ibl_clouds_ = pc.data;
            ibl_has_clouds_ = clouds;
        }
    }
    if (atmosphere_.ibl_building()) {
        const double headroom = smoothed_interval_ms_ - smoothed_gpu_ms_ - 1.0;
        const double gpu_ms = std::clamp(headroom, 0.3, 2.5);
        atmosphere_.record_ibl(uploads_, ibl_, gpu_ms / 2e-7);
        uploads_.submit();
        if (atmosphere_.finish_ibl(*device_, uploads_.idle(), frames_rendered_)) {
            ENGINE_LOG_DEBUG("Atmosphere: IBL rebuilt for sun elevation {:.2f} deg",
                             glm::degrees(std::asin(std::clamp(d.sun_direction.y, -1.0f, 1.0f))));
        }
    }
}

void Renderer::prepare_clouds(const glm::vec3& sun_direction) {
    if (!graph_built_.clouds) {
        CloudRenderer::FrameInputs off;
        clouds_.prepare(uniforms_, off);
        return;
    }
    ENGINE_PROFILE_SCOPE("Clouds");
    const atmosphere::Parameters& p = atmosphere_.parameters();
    const glm::vec3 to_sun = -glm::normalize(sun_direction);
    if (!atmosphere_mode_) {
        // Image sky (README "Volumetric clouds"): lit by the scene's sun as surfaces are, and by
        // the image's mean sky luminance in the units the sky shader draws it; no sky-view LUT
        // (the march fades distant clouds into that luminance).
        CloudRenderer::FrameInputs in;
        in.clouds = world_clouds_;
        in.clouds.enabled = world_clouds_.enabled && settings_.clouds;
        in.dt = frame_dt_;
        in.frame = frame_counter_;
        in.camera = view_.position;
        in.inv_view_proj = glm::inverse(unjittered_proj_ * view_.view);
        in.prev_view_proj = frame_.prev_unjittered_view_proj;
        in.to_sun = to_sun;
        in.sun_illuminance = sun_illuminance_ * (light_scale_ * settings_.sun_intensity);
        const glm::vec3 sky(std::max(env_sky_luminance_, 0.0f) * settings_.ibl_intensity);
        in.sky_radiance = sky;
        in.horizon_radiance = sky;
        in.sky_scale = weather_.sky;
        in.lightning = weather_.lightning;
        in.lightning_xz = weather_.lightning_position;
        in.reset_history = view_reset_;
        in.image_sky = true;
        clouds_.prepare(uniforms_, in);
        atmosphere_alloc_ = uniforms_.push(gpu::AtmosphereData{});  // bound by the march, unread
        return;
    }
    // The sky's light on the clouds (per unit sun illuminance at the top of the atmosphere), from
    // the CPU model: recomputed when the sun moved by more than half a degree.
    if (glm::dot(to_sun, cloud_sky_sun_) < std::cos(glm::radians(0.5f))) {
        cloud_sky_radiance_ = atmosphere::sky_mean_radiance(p, to_sun, 0.0f, 90.0f);
        cloud_horizon_radiance_ = atmosphere::sky_mean_radiance(p, to_sun, 0.0f, 8.0f);
        cloud_sky_sun_ = to_sun;
    }
    const glm::vec3 top(atmosphere_frame_.sun_illuminance);
    CloudRenderer::FrameInputs in;
    in.clouds = world_clouds_;
    in.clouds.enabled = world_clouds_.enabled && settings_.clouds;
    in.dt = frame_dt_;
    in.frame = frame_counter_;
    in.camera = view_.position;
    in.inv_view_proj = glm::inverse(unjittered_proj_ * view_.view);
    in.prev_view_proj = frame_.prev_unjittered_view_proj;
    in.to_sun = to_sun;
    // Above the haze of the lower atmosphere: the transmittance at the cloud base.
    const float base_km = std::max(world_clouds_.desc.bottom, 0.0f) * kWorldToKm + p.scene_altitude;
    in.sun_illuminance = top * atmosphere::transmittance(p, base_km, to_sun.y) * settings_.sun_intensity;
    in.sky_radiance = cloud_sky_radiance_ * top;
    in.horizon_radiance = cloud_horizon_radiance_ * top;
    in.ground_albedo = p.ground_albedo.g;
    in.sky_scale = weather_.sky;
    in.lightning = weather_.lightning;
    in.lightning_xz = weather_.lightning_position;
    in.reset_history = view_reset_;
    clouds_.prepare(uniforms_, in);
}

rhi::TextureHandle Renderer::cloud_shadow_texture() const {
    return graph_built_.clouds && cloud_shadow_.valid() && clouds_.shadows_active() ? cloud_shadow_
                                                                                     : clouds_.dummy_shadow();
}

float Renderer::exposure_ev() const {
    return base_exposure_ev_ + settings_.exposure_ev + weather_.exposure_ev + exposure_control_.offset_ev;
}

}  // namespace engine
