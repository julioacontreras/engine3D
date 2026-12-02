#include "simulation/Weather.h"

#include <algorithm>
#include <cmath>

namespace engine::weather {
namespace {

constexpr std::array<std::string_view, kStateCount> kStateNames = {"clear", "cloudy", "rain", "fog", "storm", "snow"};

constexpr std::array<ParamInfo, kParamCount> kParams = {{
    {"cloud_coverage", 0.0f, 1.0f},
    {"cloud_density", 0.1f, 4.0f},
    {"cloud_darkness", 0.0f, 1.0f},
    {"sun", 0.0f, 2.0f},
    {"sky", 0.0f, 2.0f},
    {"exposure", -4.0f, 4.0f},
    {"fog", 0.0f, 0.1f},
    {"wind_speed", 0.0f, 60.0f},
    {"gusts", 0.0f, 1.0f},
    {"turbulence", 0.0f, 1.0f},
    {"rain", 0.0f, 1.5f},
    {"snow", 0.0f, 1.5f},
    {"lightning", 0.0f, 30.0f},
}};

// Presets, in Param order: coverage, density, darkness, sun, sky, exposure, fog, wind speed,
// gusts, turbulence, rain, snow, lightning (flashes per minute).
constexpr std::array<Values, kStateCount> kPresets = {{
    /* clear  */ {0.22f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 2.5f, 0.3f, 0.2f, 0.0f, 0.0f, 0.0f},
    /* cloudy */ {0.5f, 1.1f, 0.15f, 1.0f, 1.0f, 0.2f, 0.0f, 4.5f, 0.4f, 0.3f, 0.0f, 0.0f, 0.0f},
    /* rain   */ {0.88f, 1.5f, 0.6f, 0.8f, 0.85f, 0.9f, 0.0005f, 6.5f, 0.5f, 0.4f, 0.75f, 0.0f, 0.0f},
    /* fog    */ {0.55f, 1.0f, 0.25f, 0.8f, 0.9f, 0.4f, 0.006f, 1.0f, 0.15f, 0.1f, 0.0f, 0.0f, 0.0f},
    /* storm  */ {0.97f, 2.2f, 0.9f, 0.6f, 0.65f, 1.4f, 0.0008f, 13.0f, 0.85f, 0.55f, 1.0f, 0.0f, 5.0f},
    /* snow   */ {0.85f, 1.3f, 0.35f, 0.8f, 0.95f, 0.5f, 0.0012f, 3.0f, 0.3f, 0.35f, 0.0f, 0.8f, 0.0f},
}};

float smooth(float t) {
    t = std::clamp(t, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

float clamp_param(std::size_t i, float v) { return std::clamp(v, kParams[i].min, kParams[i].max); }

}  // namespace

std::string_view state_name(State s) { return kStateNames[static_cast<std::size_t>(s)]; }

std::optional<State> parse_state(std::string_view name) {
    for (std::size_t i = 0; i < kStateCount; ++i) {
        if (kStateNames[i] == name) return static_cast<State>(i);
    }
    return std::nullopt;
}

std::string_view state_names() { return "clear, cloudy, rain, fog, storm, snow"; }

const std::array<ParamInfo, kParamCount>& params() { return kParams; }

std::optional<Param> parse_param(std::string_view name) {
    for (std::size_t i = 0; i < kParamCount; ++i) {
        if (kParams[i].name == name) return static_cast<Param>(i);
    }
    return std::nullopt;
}

std::string_view param_names() {
    return "cloud_coverage, cloud_density, cloud_darkness, sun, sky, exposure, fog, wind_speed, gusts, turbulence, "
           "rain, snow, lightning";
}

Values preset(State s) { return kPresets[static_cast<std::size_t>(s)]; }

void WeatherSystem::reset(const WeatherDesc& desc) {
    state_ = desc.state;
    drive_wind_ = desc.drive_wind;
    to_ = preset(desc.state);
    for (std::size_t i = 0; i < kParamCount; ++i) {
        if (desc.has_override[i]) to_[i] = clamp_param(i, desc.overrides[i]);
    }
    from_ = current_ = to_;
    elapsed_.fill(0.0f);
    duration_.fill(0.0f);
    const float rain = value(Param::Rain), snow = value(Param::Snow);
    wetness_ = desc.wetness >= 0.0f ? std::min(desc.wetness, 1.0f) : (rain > 0.05f ? 1.0f : 0.0f);
    snow_cover_ = desc.snow_cover >= 0.0f ? std::min(desc.snow_cover, 1.0f) : (snow > 0.05f ? 1.0f : 0.0f);
    rng_ = 0x9E3779B97F4A7C15ull ^ (static_cast<std::uint64_t>(desc.seed) * 0xBF58476D1CE4E5B9ull);
    flash_scheduled_ = false;
    until_next_flash_ = 0.0;
    strokes_ = 0;
    burst_age_ = 1e9;
    flash_ = 0.0f;
    flash_offset_ = glm::vec2(0.0f);
    flash_count_ = 0;
}

void WeatherSystem::recompute(std::size_t i) {
    const float t = duration_[i] > 0.0f ? smooth(elapsed_[i] / duration_[i]) : 1.0f;
    current_[i] = t >= 1.0f ? to_[i] : from_[i] + (to_[i] - from_[i]) * t;
}

void WeatherSystem::set_state(State s, float seconds) {
    state_ = s;
    const Values target = preset(s);
    for (std::size_t i = 0; i < kParamCount; ++i) {
        from_[i] = current_[i];
        to_[i] = target[i];
        elapsed_[i] = 0.0f;
        duration_[i] = std::max(seconds, 0.0f);
        recompute(i);
    }
}

void WeatherSystem::set(Param p, float value, float seconds) {
    const auto i = static_cast<std::size_t>(p);
    from_[i] = current_[i];
    to_[i] = clamp_param(i, value);
    elapsed_[i] = 0.0f;
    duration_[i] = std::max(seconds, 0.0f);
    recompute(i);
}

float WeatherSystem::progress() const {
    float p = 1.0f;
    for (std::size_t i = 0; i < kParamCount; ++i) {
        if (duration_[i] > 0.0f) p = std::min(p, std::clamp(elapsed_[i] / duration_[i], 0.0f, 1.0f));
    }
    return p;
}

void WeatherSystem::set_wetness(float w) { wetness_ = std::clamp(w, 0.0f, 1.0f); }
void WeatherSystem::set_snow_cover(float s) { snow_cover_ = std::clamp(s, 0.0f, 1.0f); }

float WeatherSystem::random01() {
    // splitmix64
    std::uint64_t z = (rng_ += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return static_cast<float>(z >> 40) * (1.0f / 16777216.0f);
}

void WeatherSystem::start_burst() {
    // Two or three strokes within ~0.4 s, the first the brightest; somewhere 1.5-7 km away.
    strokes_ = random01() < 0.55f ? 3u : 2u;
    float t = 0.0f;
    for (std::uint32_t s = 0; s < strokes_; ++s) {
        stroke_time_[s] = t;
        stroke_peak_[s] = s == 0 ? 0.8f + 0.2f * random01() : 0.35f + 0.5f * random01();
        t += 0.07f + 0.16f * random01();
    }
    burst_age_ = 0.0;
    const float angle = random01() * 6.2831853f;
    const float distance = 1500.0f + 5500.0f * random01();
    flash_offset_ = glm::vec2(std::cos(angle), std::sin(angle)) * distance;
    ++flash_count_;
}

void WeatherSystem::flash_now() { start_burst(); }

void WeatherSystem::update(double dt_seconds) {
    const auto dt = static_cast<float>(std::max(dt_seconds, 0.0));
    for (std::size_t i = 0; i < kParamCount; ++i) {
        if (duration_[i] > 0.0f && elapsed_[i] < duration_[i]) elapsed_[i] = std::min(elapsed_[i] + dt, duration_[i]);
        recompute(i);
    }

    // Wetness follows the rain; snow settles and melts. Snow keeps surfaces from drying fast.
    const float rain = value(Param::Rain), snow = value(Param::Snow);
    if (rain > 0.02f) {
        wetness_ = std::min(1.0f, wetness_ + dt * std::min(rain, 1.0f) / kSoakSeconds);
    } else {
        wetness_ = std::max(0.0f, wetness_ - dt / kDrySeconds);
    }
    if (snow > 0.02f) {
        snow_cover_ = std::min(1.0f, snow_cover_ + dt * std::min(snow, 1.0f) / kSettleSeconds);
    } else {
        snow_cover_ = std::max(0.0f, snow_cover_ - dt / kMeltSeconds);
    }

    // Lightning: exponential waiting times at the current rate (at least 2.5 s apart).
    const float rate = value(Param::Lightning);
    if (rate > 0.05f) {
        if (!flash_scheduled_) {
            until_next_flash_ = 2.5 - std::log(std::max(1.0f - random01(), 1e-6f)) * 60.0 / rate;
            flash_scheduled_ = true;
        }
        until_next_flash_ -= dt;
        if (until_next_flash_ <= 0.0) {
            start_burst();
            flash_scheduled_ = false;
        }
    } else {
        flash_scheduled_ = false;
    }
    burst_age_ += dt;
    float f = 0.0f;
    for (std::uint32_t s = 0; s < strokes_; ++s) {
        const double age = burst_age_ - stroke_time_[s];
        if (age < 0.0) continue;
        // A fast rise (15 ms) and an exponential fade (~60 ms) with a little flicker.
        const float a = static_cast<float>(age);
        const float rise = std::min(a / 0.015f, 1.0f);
        f += stroke_peak_[s] * rise * std::exp(-std::max(a - 0.015f, 0.0f) / 0.06f);
    }
    flash_ = std::min(f, 1.5f);
    if (burst_age_ > 2.0) strokes_ = 0;
}

}  // namespace engine::weather
