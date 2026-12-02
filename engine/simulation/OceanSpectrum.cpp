#include "simulation/OceanSpectrum.h"

#include <algorithm>
#include <cmath>

// Keep in step with rendering/shaders/include/ocean_spectrum.slang: same constants, same
// operations in the same order (the GPU evaluates every mode with these functions).

namespace engine::ocean {

glm::vec2 wind_vector(float wind_direction_degrees) {
    const float yaw = glm::radians(wind_direction_degrees);
    return glm::vec2(-std::sin(yaw), -std::cos(yaw));
}

Band cascade_band(std::uint32_t c) {
    Band b;
    b.size = kCascadeSize[c];
    // Wavelength of 4 GPU texels.
    b.k_max = kPi * static_cast<float>(kGpuResolution) / (2.0f * b.size);
    b.k_min = c == 0 ? 0.0f : kPi * static_cast<float>(kGpuResolution) / (2.0f * kCascadeSize[c - 1]);
    return b;
}

SpectrumParams make_spectrum_params(const WaveDesc& w) {
    SpectrumParams p;
    const float u = std::max(w.wind_speed, 0.0f);
    const float fetch = std::clamp(w.fetch, 1000.0f, 1.0e7f);
    p.calm = u < 0.5f || w.wave_scale <= 0.0f;
    const float uu = std::max(u, 0.5f);
    // JONSWAP fetch relations (Hasselmann et al. 1973, as in Horvath 2015).
    p.alpha = 0.076f * std::pow(uu * uu / (fetch * kGravity), 0.22f);
    p.peak_omega = 22.0f * std::pow(kGravity * kGravity / (uu * fetch), 1.0f / 3.0f);
    p.gamma = 3.3f;
    p.scale = std::clamp(w.wave_scale, 0.0f, 4.0f);
    p.wind = wind_vector(w.wind_direction);
    p.spread = std::clamp(w.spread, 0.0f, 1.0f);
    p.choppiness = std::clamp(w.choppiness, 0.0f, 2.0f);
    p.seed = w.seed;
    return p;
}

std::uint32_t frequency_quantum(float k) {
    const float omega = std::sqrt(kGravity * k);
    return static_cast<std::uint32_t>(std::floor(omega / kOmegaStep));
}

float jonswap(const SpectrumParams& p, float omega) {
    if (omega <= 0.0f) return 0.0f;
    const float r = p.peak_omega / omega;
    const float r2 = r * r;
    const float sigma = omega <= p.peak_omega ? 0.07f : 0.09f;
    const float d = omega - p.peak_omega;
    const float peak = std::exp(-(d * d) / (2.0f * sigma * sigma * p.peak_omega * p.peak_omega));
    const float o2 = omega * omega;
    return p.alpha * kGravity * kGravity / (o2 * o2 * omega) * std::exp(-1.25f * r2 * r2) * std::pow(p.gamma, peak);
}

float spreading(const SpectrumParams& p, float omega, float theta) {
    // Donelan-Banner: narrow around the peak frequency, wider away from it.
    const float ratio = omega / p.peak_omega;
    float beta = 0.0f;
    if (ratio < 0.95f) {
        beta = 2.61f * std::pow(ratio, 1.3f);
    } else if (ratio < 1.6f) {
        beta = 2.28f * std::pow(ratio, -1.3f);
    } else {
        const float e = -0.4f + 0.8393f * std::exp(-0.567f * std::log(ratio * ratio));
        beta = std::pow(10.0f, e);
    }
    const float x = std::min(std::abs(beta * theta), 15.0f);
    const float sech = 2.0f / (std::exp(x) + std::exp(-x));
    const float d = beta / (2.0f * std::tanh(beta * kPi)) * sech * sech;
    return (1.0f - p.spread) * d + p.spread * (0.5f / kPi);
}

std::uint32_t mode_hash(std::uint32_t seed, std::uint32_t cascade, std::int32_t nx, std::int32_t nz) {
    std::uint32_t h = static_cast<std::uint32_t>(nx) * 0x8da6b343u;
    h ^= static_cast<std::uint32_t>(nz) * 0xd8163841u;
    h ^= (seed + cascade * 0x9e3779b9u) * 0xcb1ab31fu;
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    h ^= h >> 16;
    return h;
}

glm::vec2 mode_gaussian(std::uint32_t h) {
    std::uint32_t g = h ^ 0x5bd1e995u;
    g ^= g >> 16;
    g *= 0x7feb352du;
    g ^= g >> 15;
    g *= 0x846ca68bu;
    g ^= g >> 16;
    // Box-Muller from two 24-bit uniforms (u1 in (0, 1], never 0).
    const float u1 = (static_cast<float>(h >> 8) + 0.5f) * (1.0f / 16777216.0f);
    const float u2 = static_cast<float>(g >> 8) * (1.0f / 16777216.0f);
    const float r = std::sqrt(-2.0f * std::log(u1));
    const float a = 2.0f * kPi * u2;
    return glm::vec2(r * std::cos(a), r * std::sin(a));
}

glm::vec2 initial_amplitude(const SpectrumParams& p, std::uint32_t cascade, std::int32_t nx, std::int32_t nz) {
    if (p.calm) return glm::vec2(0.0f);
    const Band band = cascade_band(cascade);
    const float dk = 2.0f * kPi / band.size;
    const float kx = static_cast<float>(nx) * dk;
    const float kz = static_cast<float>(nz) * dk;
    const float k = std::sqrt(kx * kx + kz * kz);
    if (k <= 0.0f || k < band.k_min || k >= band.k_max) return glm::vec2(0.0f);
    const float omega = std::sqrt(kGravity * k);
    const float domega = kGravity / (2.0f * omega);
    const float theta = std::atan2(kx * p.wind.y - kz * p.wind.x, kx * p.wind.x + kz * p.wind.y);
    const float s = jonswap(p, omega) * spreading(p, omega, theta) * domega / k;
    const float amplitude = 0.5f * dk * std::sqrt(s) * p.scale;
    return mode_gaussian(mode_hash(p.seed, cascade, nx, nz)) * amplitude;
}

namespace {

// Integral over k in [k0, k1) of k^power S(w(k)) w'(k), Simpson's rule in log k.
double integrate(const SpectrumParams& p, float k0, float k1, int power) {
    if (p.calm || k1 <= k0) return 0.0;
    k0 = std::max(k0, 1e-4f);
    constexpr int kSteps = 256;  // even
    const double a = std::log(static_cast<double>(k0)), b = std::log(static_cast<double>(k1));
    const double h = (b - a) / kSteps;
    double sum = 0.0;
    for (int i = 0; i <= kSteps; ++i) {
        const double lk = a + h * i;
        const double k = std::exp(lk);
        const double omega = std::sqrt(kGravity * k);
        const double f = std::pow(k, power) * jonswap(p, static_cast<float>(omega)) * (kGravity / (2.0 * omega)) * k;
        const double w = (i == 0 || i == kSteps) ? 1.0 : (i % 2 == 1 ? 4.0 : 2.0);
        sum += w * f;
    }
    return sum * h / 3.0 * static_cast<double>(p.scale) * static_cast<double>(p.scale);
}

}  // namespace

double height_variance(const SpectrumParams& p, float k0, float k1) { return integrate(p, k0, k1, 0); }
double slope_variance(const SpectrumParams& p, float k0, float k1) { return integrate(p, k0, k1, 2); }

float significant_wave_height(const SpectrumParams& p) {
    double v = 0.0;
    for (std::uint32_t c = 0; c < kCascades; ++c) {
        const Band b = cascade_band(c);
        v += height_variance(p, c == 0 ? 2.0f * kPi / b.size : b.k_min, b.k_max);
    }
    return static_cast<float>(4.0 * std::sqrt(v));
}

SlopeVarianceTable slope_variance_table(const SpectrumParams& p) {
    SlopeVarianceTable t;
    for (std::uint32_t c = 0; c < kCascades; ++c) {
        const Band b = cascade_band(c);
        for (std::uint32_t m = 0; m < kVarianceMips; ++m) {
            // Mip m keeps the waves longer than 4 of its texels.
            const float texel = b.size * static_cast<float>(1u << m) / static_cast<float>(kGpuResolution);
            const float cut = std::max(2.0f * kPi / (4.0f * texel), b.k_min);
            t.lost[c][m] = static_cast<float>(0.5 * slope_variance(p, cut, b.k_max));
        }
    }
    const Band last = cascade_band(kCascades - 1);
    const float detail_max = last.k_max * kDetailScale;
    for (std::uint32_t m = 0; m < kVarianceMips; ++m) {
        const float texel = last.size / kDetailScale * static_cast<float>(1u << m) / static_cast<float>(kGpuResolution);
        const float cut = std::max(2.0f * kPi / (4.0f * texel), last.k_max);
        t.detail[m] = static_cast<float>(0.5 * slope_variance(p, cut, detail_max));
    }
    t.unresolved = static_cast<float>(0.5 * slope_variance(p, detail_max, 2.0f * kPi / 0.02f));
    return t;
}

FoamThresholds foam_thresholds(const SpectrumParams& p, float wind_speed, float foam_amount) {
    FoamThresholds f;
    const double amount = std::clamp(static_cast<double>(foam_amount), 0.0, 1.0);
    const double coverage =
        std::clamp(2.0 * amount * 3.84e-6 * std::pow(std::max(static_cast<double>(wind_speed), 0.0), 3.41), 1e-7, 0.3);
    f.coverage = static_cast<float>(coverage);
    // Quantile of the standard normal for the upper tail `coverage` (Abramowitz-Stegun 26.2.23).
    const double t = std::sqrt(-2.0 * std::log(coverage));
    const double k = t - (2.515517 + 0.802853 * t + 0.010328 * t * t) / (1.0 + 1.432788 * t + 0.189269 * t * t + 0.001308 * t * t * t);
    double total = 0.0;
    for (std::uint32_t c = 0; c < kCascades; ++c) {
        const Band b = cascade_band(c);
        const double v = slope_variance(p, c == 0 ? 2.0f * kPi / b.size : b.k_min, b.k_max);
        total += v;
        const double sigma = std::max(static_cast<double>(p.choppiness) * std::sqrt(v), 1e-4);
        f.threshold[c] = amount <= 0.0 ? -1.0f : static_cast<float>(1.0 - k * sigma);
        f.gain[c] = static_cast<float>(2.0 / sigma);
    }
    const double sigma = std::max(static_cast<double>(p.choppiness) * std::sqrt(total), 1e-4);
    f.total_threshold = amount <= 0.0 ? -1.0f : static_cast<float>(1.0 - k * sigma);
    f.total_gain = static_cast<float>(2.0 / sigma);
    return f;
}

std::array<GerstnerWave, kGerstnerWaves> gerstner_waves(const SpectrumParams& p, std::uint32_t cascade) {
    std::array<GerstnerWave, kGerstnerWaves> out{};
    if (p.calm) return out;
    const Band b = cascade_band(cascade);
    const float dk = 2.0f * kPi / b.size;
    // The part of the band with energy: from two lattice steps (or the band start) to the band end.
    const float ka = std::max(b.k_min, 2.0f * dk);
    const float kb = b.k_max * 0.95f;
    const float wind_angle = std::atan2(p.wind.y, p.wind.x);
    for (std::uint32_t j = 0; j < kGerstnerWaves; ++j) {
        const float t0 = static_cast<float>(j) / kGerstnerWaves, t1 = static_cast<float>(j + 1) / kGerstnerWaves;
        const float k0 = ka * std::pow(kb / ka, t0), k1 = ka * std::pow(kb / ka, t1);
        const float k = std::sqrt(k0 * k1);
        const std::uint32_t h = mode_hash(p.seed, cascade + 16u, static_cast<std::int32_t>(j), 7);
        const glm::vec2 g = mode_gaussian(h);
        // Directions within about +-35 degrees of the wind (wider with spread).
        const float angle = wind_angle + g.x * (0.6f + 0.8f * p.spread) * 0.5f;
        glm::vec2 n = glm::round(glm::vec2(std::cos(angle), std::sin(angle)) * (k / dk));
        if (n == glm::vec2(0.0f)) n = glm::vec2(1.0f, 0.0f);
        GerstnerWave& w = out[j];
        w.k = n * dk;
        w.amplitude = static_cast<float>(std::sqrt(2.0 * height_variance(p, k0, k1)));
        w.quantum = frequency_quantum(glm::length(w.k));
        w.phase = 2.0f * kPi * (static_cast<float>(h & 0xFFFFu) / 65536.0f);
    }
    return out;
}

}  // namespace engine::ocean
