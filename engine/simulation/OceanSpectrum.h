#pragma once

// The ocean's wave spectrum (Phase 9b): which waves exist, how big they are and how fast they
// move. Shared by the CPU wave model (OceanWaves.h) and mirrored line for line on the GPU
// (rendering/shaders/include/ocean_spectrum.slang): both draw each wave's random amplitude
// from the same integer hash, so the long waves the CPU evaluates are the GPU's.
//
// Model: JONSWAP frequency spectrum (wind speed and fetch, Hasselmann et al. 1973) with
// Donelan-Banner directional spreading around the wind (as in Horvath 2015, "Empirical
// directional wave spectra for computer graphics"), deep-water dispersion. Each cascade c
// is a periodic tile of kCascadeSize[c] metres holding the waves of its wavenumber band;
// mode (nx, nz) of cascade c has the wave vector 2 pi (nx, nz) / size.
//
// Normalization: a mode's complex amplitude is h0 = (a + i b) / 2 * dk * sqrt(S(k)) with a, b
// standard normal, so the variance of the surface height is the integral of the spectrum.
// The waves evolve as h(k, t) = h0(k) e^(-i w t) + conj(h0(-k)) e^(i w t): they travel along
// +k (downwind for the spreading's main lobe).

#include <array>
#include <cstdint>

#include <glm/glm.hpp>

#include "simulation/OceanDesc.h"

namespace engine::ocean {

inline constexpr float kGravity = 9.81f;
inline constexpr float kPi = 3.14159265358979f;

// Wavenumbers (rad/m) cascade c carries: [k_min, k_max). k_max is a wavelength of 4 texels of
// the GPU tile; the next cascade starts there.
struct Band {
    float size = 0.0f;  // tile size (m)
    float k_min = 0.0f;
    float k_max = 0.0f;
};
Band cascade_band(std::uint32_t c);

// The spectrum's parameters as the GPU reads them (OceanSpectrumParams in ocean_spectrum.slang).
struct SpectrumParams {
    float alpha = 0.0f;        // JONSWAP energy scale
    float peak_omega = 1.0f;   // rad/s
    float gamma = 3.3f;        // peak enhancement
    float scale = 1.0f;        // WaveDesc::wave_scale
    glm::vec2 wind{0.0f, -1.0f};
    float spread = 0.15f;
    float choppiness = 1.0f;
    std::uint32_t seed = 1;
    bool calm = true;          // no waves (wind under 0.5 m/s or scale 0)
};
SpectrumParams make_spectrum_params(const WaveDesc& w);

// Angular frequency of the wavenumber k quantized to kRepeatSeconds: an integer multiple
// `quantum` of 2 pi / kRepeatSeconds. The phase at time t (wrapped to [0, kRepeatSeconds)) is
// 2 pi frac(quantum * t / kRepeatSeconds), which both sides compute the same way.
std::uint32_t frequency_quantum(float k);
inline constexpr float kOmegaStep = static_cast<float>(2.0 * 3.14159265358979323846 / kRepeatSeconds);

// JONSWAP S(w) (m^2 s) and the directional spreading D(w, theta) (1/rad, integrates to 1 over
// the circle), theta measured from the wind.
float jonswap(const SpectrumParams& p, float omega);
float spreading(const SpectrumParams& p, float omega, float theta);

// Hash of mode (nx, nz) of cascade c and the two standard normal numbers drawn from it.
std::uint32_t mode_hash(std::uint32_t seed, std::uint32_t cascade, std::int32_t nx, std::int32_t nz);
glm::vec2 mode_gaussian(std::uint32_t hash);

// h0 of mode (nx, nz) of cascade c (complex, metres); 0 outside the cascade's band.
glm::vec2 initial_amplitude(const SpectrumParams& p, std::uint32_t cascade, std::int32_t nx, std::int32_t nz);

// Integrals over wavenumbers [k0, k1) (the spreading integrates to 1): the height variance
// (m^2) and the slope variance summed over both axes. Numerical, a few hundred evaluations.
double height_variance(const SpectrumParams& p, float k0, float k1);
double slope_variance(const SpectrumParams& p, float k0, float k1);
// 4 x the standard deviation of the height of all three cascades' waves (m).
float significant_wave_height(const SpectrumParams& p);

// Slope variance per axis that cascade c's mip m no longer shows (its texels average the
// waves shorter than 4 texels of that mip), and that of the waves shorter than the finest
// cascade down to 2 cm. The shader adds them to the roughness, so distant and small waves
// still widen the sun's reflection into a glitter path instead of vanishing (LEAN-style).
// The shader also draws a detail layer: the finest cascade sampled kDetailScale times smaller
// (ripples down to about 4 cm near the camera); `detail` is its lost variance per mip (as the
// cascades', for the band it stands for), `unresolved` starts where it ends.
inline constexpr std::uint32_t kVarianceMips = 9;  // mips of a 256 texel tile
inline constexpr float kDetailScale = 4.7f;
struct SlopeVarianceTable {
    std::array<std::array<float, kVarianceMips>, kCascades> lost{};
    std::array<float, kVarianceMips> detail{};
    float unresolved = 0.0f;
};
SlopeVarianceTable slope_variance_table(const SpectrumParams& p);

// Whitecaps: the Jacobian of the horizontal displacement (1 on a flat sea, smaller where crests
// fold) below which foam forms, per cascade (its own waves) and for the sum of the cascades. The
// share of the sea covered by fresh whitecaps follows Monahan and Muircheartaigh (1980),
// 3.84e-6 U^3.41 at foam_amount 0.5 (twice that at 1, none at 0), and the threshold is the
// matching quantile of the Jacobian (Gaussian, standard deviation choppiness x the slope
// standard deviation). `gain`: 1 / (half a standard deviation): foam reaches full strength
// that far below the threshold.
struct FoamThresholds {
    std::array<float, kCascades> threshold{};
    std::array<float, kCascades> gain{};
    float total_threshold = 0.0f;
    float total_gain = 1.0f;
    float coverage = 0.0f;  // the share of fresh whitecaps it aims at
};
FoamThresholds foam_thresholds(const SpectrumParams& p, float wind_speed, float foam_amount);

// The cheap mode: kGerstnerWaves Gerstner waves per cascade, picked from the same spectrum
// (log-spaced wavenumbers across the band, each with the energy of its part of the band,
// directions spread around the wind, snapped to the tile's lattice so the tile still wraps).
inline constexpr std::uint32_t kGerstnerWaves = 8;
struct GerstnerWave {
    glm::vec2 k{0.0f};        // wave vector (rad/m)
    float amplitude = 0.0f;   // m
    std::uint32_t quantum = 0;  // frequency (frequency_quantum)
    float phase = 0.0f;       // radians
};
std::array<GerstnerWave, kGerstnerWaves> gerstner_waves(const SpectrumParams& p, std::uint32_t cascade);

}  // namespace engine::ocean
