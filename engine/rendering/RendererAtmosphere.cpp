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
    const atmosphere::Parameters& p = atmosphere_.parameters();
    const glm::vec3 top(d.sun_illuminance);
    atmosphere_sun_color_ = top * atmosphere::transmittance(p, d.radii.z, d.sun_direction.y);
    atmosphere_alloc_ = uniforms_.push(d);

    // IBL: rebuild in the free slot when the sun moved or changed; record a slice of the
    // work on the background queue within the frame's GPU headroom. Not while a scene
    // upload records its own work (it builds the new scene's IBL itself).
    if (warming_up_ || upload_.active) return;
    if (!atmosphere_.ibl_building() && !atmosphere_.ibl_matches(d)) {
        atmosphere_.begin_ibl(*device_, ibl_, d, environment_.environment_cube(), frames_rendered_);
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

}  // namespace engine
