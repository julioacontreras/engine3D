// Ocean (Phase 9b) on the CPU: the spectrum is deterministic and has the energy its integral
// says, the CPU FFT is the direct sum of the modes (sign conventions), heights invert the choppy
// displacement, the waves repeat exactly, and the default CPU subset (what buoyancy and Lua use)
// stays close to the full cascades (what the GPU draws: tests/simulation/OceanGpuTests.cpp shows
// the GPU equals the full CPU cascades).

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <chrono>
#include <cmath>
#include <complex>

#include "simulation/OceanSpectrum.h"
#include "simulation/OceanWaves.h"

using namespace engine;
using namespace engine::ocean;

namespace {

WaveDesc test_waves() {
    WaveDesc w;
    w.wind_speed = 9.0f;
    w.wind_direction = 30.0f;
    w.fetch = 120000.0f;
    w.choppiness = 1.0f;
    w.seed = 7;
    return w;
}

// Everything of every cascade on the CPU: the GPU's surface.
OceanWaves::Config full_config() {
    OceanWaves::Config c;
    c.grid = {256, 256, 256};
    c.modes = {128, 128, 128};
    return c;
}

}  // namespace

TEST_CASE("ocean spectrum: modes are deterministic and depend on the seed", "[ocean]") {
    const SpectrumParams p = make_spectrum_params(test_waves());
    REQUIRE_FALSE(p.calm);
    const glm::vec2 a = initial_amplitude(p, 0, 5, -3);
    CHECK(a == initial_amplitude(p, 0, 5, -3));
    CHECK(a != glm::vec2(0.0f));
    CHECK(initial_amplitude(p, 0, 0, 0) == glm::vec2(0.0f));  // no mean level
    // Outside the cascade's band: nothing (cascade 1 starts where cascade 0 ends).
    CHECK(initial_amplitude(p, 1, 1, 0) == glm::vec2(0.0f));
    WaveDesc other = test_waves();
    other.seed = 8;
    CHECK(initial_amplitude(make_spectrum_params(other), 0, 5, -3) != a);
    // Downwind waves are much bigger than upwind ones (directional spreading).
    const glm::vec2 wind = wind_vector(30.0f);
    double down = 0.0, up = 0.0;
    for (int i = 1; i < 30; ++i) {
        const glm::vec2 n = glm::round(wind * static_cast<float>(i));
        down += glm::dot(initial_amplitude(p, 0, static_cast<int>(n.x), static_cast<int>(n.y)),
                         initial_amplitude(p, 0, static_cast<int>(n.x), static_cast<int>(n.y)));
        up += glm::dot(initial_amplitude(p, 0, -static_cast<int>(n.x), -static_cast<int>(n.y)),
                       initial_amplitude(p, 0, -static_cast<int>(n.x), -static_cast<int>(n.y)));
    }
    CHECK(down > 5.0 * up);
    // Calm: no waves.
    WaveDesc calm = test_waves();
    calm.wind_speed = 0.0f;
    CHECK(initial_amplitude(make_spectrum_params(calm), 0, 5, -3) == glm::vec2(0.0f));
}

TEST_CASE("ocean spectrum: wave height grows with the wind and matches the variance integral", "[ocean]") {
    WaveDesc w = test_waves();
    const float hs9 = significant_wave_height(make_spectrum_params(w));
    w.wind_speed = 4.0f;
    const float hs4 = significant_wave_height(make_spectrum_params(w));
    w.wind_speed = 15.0f;
    const float hs15 = significant_wave_height(make_spectrum_params(w));
    INFO("Hs at 4, 9, 15 m/s: " << hs4 << ", " << hs9 << ", " << hs15 << " m");
    CHECK(hs4 < hs9);
    CHECK(hs9 < hs15);
    CHECK(hs9 > 0.5f);
    CHECK(hs9 < 5.0f);

    // The variance of the generated surface (cascade 0, every mode) is the spectrum's integral
    // over the band (a random field: within 30%).
    OceanWaves waves;
    OceanWaves::Config c;
    c.grid = {256, 0, 0};
    c.modes = {128, 0, 0};
    waves.configure(test_waves(), 0.0f, c);
    waves.set_time(12.5);
    double sum = 0.0, sum2 = 0.0;
    for (std::uint32_t j = 0; j < 256; ++j) {
        for (std::uint32_t i = 0; i < 256; ++i) {
            const double y = waves.grid_displacement(0, i, j).y;
            sum += y;
            sum2 += y * y;
        }
    }
    const double n = 256.0 * 256.0;
    const double variance = sum2 / n - (sum / n) * (sum / n);
    const SpectrumParams p = make_spectrum_params(test_waves());
    const Band b = cascade_band(0);
    const double expected = height_variance(p, 2.0f * kPi / b.size, b.k_max);
    INFO("surface variance " << variance << " m^2, integral " << expected << " m^2");
    CHECK(std::abs(sum / n) < 0.01);
    CHECK(variance > 0.7 * expected);
    CHECK(variance < 1.3 * expected);
}

TEST_CASE("ocean CPU waves: the FFT grid is the direct sum of the modes", "[ocean]") {
    const WaveDesc w = test_waves();
    const SpectrumParams p = make_spectrum_params(w);
    OceanWaves waves;
    OceanWaves::Config c;
    c.grid = {16, 0, 0};
    c.modes = {6, 0, 0};
    waves.configure(w, 0.0f, c);
    const double t = 41.75;
    waves.set_time(t);
    const float size = kCascadeSize[0];
    const float tf = static_cast<float>(t / kRepeatSeconds);
    double max_diff = 0.0;
    for (std::uint32_t j = 0; j < 16; j += 3) {
        for (std::uint32_t i = 0; i < 16; i += 3) {
            const double x = i * size / 16.0, z = j * size / 16.0;
            std::complex<double> dy = 0.0, dx = 0.0;
            for (int nz = -5; nz <= 5; ++nz) {
                for (int nx = -5; nx <= 5; ++nx) {
                    if (nx == 0 && nz == 0) continue;
                    const glm::vec2 h0 = initial_amplitude(p, 0, nx, nz);
                    const glm::vec2 hm = initial_amplitude(p, 0, -nx, -nz);
                    const double k = 2.0 * kPi / size * std::sqrt(double(nx * nx + nz * nz));
                    const float q = static_cast<float>(frequency_quantum(static_cast<float>(k))) * tf;
                    const double phase = 2.0 * kPi * (q - std::floor(q));
                    const std::complex<double> e = std::polar(1.0, -phase);
                    const std::complex<double> h =
                        std::complex<double>(h0.x, h0.y) * e + std::conj(std::complex<double>(hm.x, hm.y)) * std::conj(e);
                    const std::complex<double> wave = std::polar(1.0, 2.0 * kPi / size * (nx * x + nz * z));
                    dy += h * wave;
                    dx += std::complex<double>(0.0, nx / std::sqrt(double(nx * nx + nz * nz))) * h * wave;
                }
            }
            const glm::vec3 g = waves.grid_displacement(0, i, j);
            CHECK(std::abs(dy.imag()) < 1e-5);
            max_diff = std::max({max_diff, std::abs(g.y - dy.real()), std::abs(g.x - dx.real())});
        }
    }
    INFO("max difference " << max_diff << " m");
    CHECK(max_diff < 1e-3);
}

TEST_CASE("ocean CPU waves: heights invert the displacement, repeat, and are deterministic", "[ocean]") {
    OceanWaves a, b;
    a.configure(test_waves(), 2.5f);
    b.configure(test_waves(), 2.5f);
    a.set_time(33.3);
    b.set_time(33.3 + kRepeatSeconds);  // the waves repeat exactly after the period
    double max_inverse = 0.0;
    for (int i = 0; i < 40; ++i) {
        const float x = -700.0f + 37.3f * static_cast<float>(i);
        const float z = 120.0f - 23.9f * static_cast<float>(i);
        CHECK(a.height(x, z) == b.height(x, z));
        // The surface point that rests at (x, z) is carried to (x, z) + d: the height there is its.
        const glm::vec3 d = a.displacement(x, z);
        max_inverse = std::max(max_inverse, static_cast<double>(std::abs(a.height(x + d.x, z + d.z) - (2.5f + d.y))));
        const glm::vec3 n = a.normal(x, z);
        CHECK(std::abs(glm::length(n) - 1.0f) < 1e-4f);
        CHECK(n.y > 0.5f);
    }
    INFO("max inversion error " << max_inverse << " m");
    CHECK(max_inverse < 0.02);
    // Lazy evaluation: one FFT per new time, however many queries.
    const std::uint64_t before = a.evaluations();
    (void)a.height(1.0f, 2.0f);
    CHECK(a.evaluations() == before);
    a.set_time(34.0);
    (void)a.height(1.0f, 2.0f);
    CHECK(a.evaluations() == before + 1);
}

TEST_CASE("ocean CPU waves: the default subset stays close to the full cascades (the GPU surface)", "[ocean]") {
    OceanWaves subset, full;
    subset.configure(test_waves(), 0.0f);
    full.configure(test_waves(), 0.0f, full_config());
    const float hs = significant_wave_height(make_spectrum_params(test_waves()));
    double sum2 = 0.0, max_diff = 0.0, vsum2 = 0.0;
    int count = 0;
    for (double t : {3.0, 47.0, 151.5}) {
        subset.set_time(t);
        full.set_time(t);
        for (int i = 0; i < 200; ++i) {
            const float x = -1500.0f + 15.1f * static_cast<float>(i);
            const float z = 800.0f - 9.7f * static_cast<float>(i);
            const OceanWaves::Sample s = subset.sample(x, z), f = full.sample(x, z);
            const double d = s.height - f.height;
            sum2 += d * d;
            vsum2 += glm::dot(s.velocity - f.velocity, s.velocity - f.velocity);
            max_diff = std::max(max_diff, std::abs(d));
            ++count;
        }
    }
    const double rms = std::sqrt(sum2 / count);
    const double sigma = hs / 4.0;
    INFO("Hs " << hs << " m; CPU subset vs full cascades: height RMS " << rms << " m (" << rms / sigma
               << " sigma), max " << max_diff << " m, velocity RMS " << std::sqrt(vsum2 / count) << " m/s");
    CHECK(rms < 0.25 * sigma);
    CHECK(max_diff < 0.5 * hs);

    // Cost of one evaluation (the FFT at a new time) and of a height query (for the log).
    const auto start = std::chrono::steady_clock::now();
    float sink = 0.0f;
    for (int i = 0; i < 50; ++i) {
        subset.set_time(200.0 + i * 0.016);
        sink += subset.height(1.0f, 2.0f);
    }
    const auto mid = std::chrono::steady_clock::now();
    for (int i = 0; i < 2000; ++i) sink += subset.height(static_cast<float>(i), 3.0f);
    const auto end = std::chrono::steady_clock::now();
    const double eval_ms = std::chrono::duration<double, std::milli>(mid - start).count() / 50.0;
    const double query_us = std::chrono::duration<double, std::micro>(end - mid).count() / 2000.0;
    INFO("CPU waves: " << eval_ms << " ms per evaluation, " << query_us << " us per height query" << (sink > 1e9f ? "" : ""));
    CHECK(eval_ms < 50.0);  // only catches something badly wrong (Debug builds are slow)
}

TEST_CASE("ocean CPU waves: the Gerstner mode is exact, periodic and calm without wind", "[ocean]") {
    WaveDesc w = test_waves();
    w.model = WaveModel::Gerstner;
    OceanWaves a;
    a.configure(w, 1.0f);
    a.set_time(10.0);
    // The waves sit on each tile's lattice: shifting by the least common tile... each cascade
    // separately repeats with its own size, so a shift by all three sizes' product is too far;
    // check one cascade's periodicity instead through the wave list.
    const SpectrumParams p = make_spectrum_params(w);
    for (std::uint32_t c = 0; c < kCascades; ++c) {
        for (const GerstnerWave& g : gerstner_waves(p, c)) {
            const glm::vec2 n = g.k * (kCascadeSize[c] / (2.0f * kPi));
            CHECK(std::abs(n.x - std::round(n.x)) < 1e-3f);
            CHECK(std::abs(n.y - std::round(n.y)) < 1e-3f);
            CHECK(g.amplitude >= 0.0f);
        }
    }
    const float h = a.height(12.0f, -40.0f);
    CHECK(std::abs(h - 1.0f) < 3.0f);
    CHECK(h != 1.0f);
    OceanWaves b;
    b.configure(w, 1.0f);
    b.set_time(10.0 + kRepeatSeconds);
    CHECK(b.height(12.0f, -40.0f) == h);
    w.wind_speed = 0.0f;
    OceanWaves calm;
    calm.configure(w, 1.0f);
    calm.set_time(5.0);
    CHECK(calm.height(3.0f, 4.0f) == 1.0f);
}
