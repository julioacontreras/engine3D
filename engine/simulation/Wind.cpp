#include "simulation/Wind.h"

#include <algorithm>
#include <cmath>

namespace engine::wind {
namespace {

// Integer hash of a lattice point (lowbias32 of a combined key); wind.slang has the same.
std::uint32_t hash3(std::uint32_t x, std::uint32_t y, std::uint32_t seed) {
    std::uint32_t h = x * 0x8da6b343u ^ y * 0xd8163841u ^ seed * 0xcb1ab31fu;
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    h ^= h >> 16;
    return h;
}

float lattice(std::int32_t x, std::int32_t y, std::uint32_t seed) {
    const auto m = static_cast<std::int32_t>(kLatticePeriod - 1);
    return static_cast<float>(hash3(static_cast<std::uint32_t>(x & m), static_cast<std::uint32_t>(y & m), seed) >> 8) *
           (1.0f / 16777216.0f);
}

float smooth(float t) { return t * t * (3.0f - 2.0f * t); }

float smoothstep(float a, float b, float x) {
    const float t = std::clamp((x - a) / (b - a), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

double wrap(double v) {
    const double p = static_cast<double>(kLatticePeriod);
    v = std::fmod(v, p);
    return v < 0.0 ? v + p : v;
}

}  // namespace

glm::vec2 direction_vector(float direction_degrees) {
    const float yaw = glm::radians(direction_degrees);
    return glm::vec2(-std::sin(yaw), -std::cos(yaw));
}

float value_noise(float x, float y, std::uint32_t seed) {
    const float fx = std::floor(x), fy = std::floor(y);
    const auto ix = static_cast<std::int32_t>(fx), iy = static_cast<std::int32_t>(fy);
    const float tx = smooth(x - fx), ty = smooth(y - fy);
    const float a = lattice(ix, iy, seed), b = lattice(ix + 1, iy, seed);
    const float c = lattice(ix, iy + 1, seed), d = lattice(ix + 1, iy + 1, seed);
    return (a + (b - a) * tx) + ((c + (d - c) * tx) - (a + (b - a) * tx)) * ty;
}

void advance(WindPhase& phase, const WindDesc& w, double dt) {
    if (!(dt > 0.0)) return;
    const double size = std::clamp(static_cast<double>(w.gust_size), 5.0, 1000.0);
    phase.gust = wrap(phase.gust + static_cast<double>(std::max(w.speed, 0.0f)) * dt / size);
    phase.swirl = wrap(phase.swirl + kSwirlRate * dt);
}

float gust_factor(const WindDesc& w, const WindPhase& phase, const glm::vec3& p) {
    const float gusts = std::clamp(w.gusts, 0.0f, 1.0f);
    if (gusts <= 0.0f) return 1.0f;
    const glm::vec2 d = direction_vector(w.direction);
    const float size = std::clamp(w.gust_size, 5.0f, 1000.0f);
    // Along the wind (fronts travel downwind: subtract the phase) and across it (longer patches).
    const float u = (p.x * d.x + p.z * d.y) / size - static_cast<float>(phase.gust);
    const float v = (p.z * d.x - p.x * d.y) / (size * 2.0f);
    const float g = 0.65f * value_noise(u, v, 11u) + 0.35f * value_noise(2.1f * u + 17.0f, 2.1f * v + 5.0f, 12u);
    return 1.0f + gusts * (2.0f * smoothstep(0.35f, 0.85f, g) - 0.5f);
}

glm::vec3 wind_at(const WindDesc& w, const WindPhase& phase, const glm::vec3& p) {
    const float speed = std::max(w.speed, 0.0f);
    glm::vec2 d = direction_vector(w.direction);
    float scale = speed * gust_factor(w, phase, p);
    const float turbulence = std::clamp(w.turbulence, 0.0f, 1.0f);
    if (turbulence > 0.0f) {
        const float s = static_cast<float>(phase.swirl);
        const float x = p.x / kSwirlSize, z = p.z / kSwirlSize;
        const float a = value_noise(x + s, z - 0.7f * s, 21u) - 0.5f;
        const float b = value_noise(x - 0.6f * s + 31.0f, z + s, 22u) - 0.5f;
        const float angle = turbulence * a * 1.2f;
        const float c = std::cos(angle), sn = std::sin(angle);
        d = glm::vec2(d.x * c - d.y * sn, d.x * sn + d.y * c);
        scale *= 1.0f + turbulence * b * 0.8f;
    }
    return glm::vec3(d.x * scale, w.updraft, d.y * scale);
}

glm::vec3 mean_velocity(const WindDesc& w) {
    const glm::vec2 d = direction_vector(w.direction);
    const float s = std::max(w.speed, 0.0f);
    return glm::vec3(d.x * s, w.updraft, d.y * s);
}

void set_from_velocity(WindDesc& w, const glm::vec3& v) {
    const float horizontal = std::sqrt(v.x * v.x + v.z * v.z);
    w.speed = horizontal;
    w.updraft = v.y;
    // direction_vector(yaw) = (-sin yaw, -cos yaw): yaw = atan2(-x, -z).
    if (horizontal > 1e-6f) w.direction = glm::degrees(std::atan2(-v.x, -v.z));
}

}  // namespace engine::wind
