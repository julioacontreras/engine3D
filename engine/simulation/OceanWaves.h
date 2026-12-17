#pragma once

// The ocean surface on the CPU (Phase 9b): what physics (buoyancy, swimming) and Lua
// (ocean.height, ocean.normal) see. Evaluates the same deterministic spectrum as the GPU
// (OceanSpectrum.h) for the longer waves of the first two cascades, which carry nearly all
// of the height: an inverse FFT of the modes |nx|, |nz| < Config::modes on a grid of
// Config::grid samples per tile side, sampled with bicubic interpolation. In Gerstner mode
// it sums exactly the GPU's waves. Short waves (centimetres to a few metres) only exist on
// the GPU; the difference is measured in tests/simulation/OceanGpuTests.cpp.
//
// Heights: the waves move the surface sideways too (choppy crests), so the surface point
// above (x, z) came from somewhere else: height() finds it by fixed-point iteration
// (p = (x, z) - D(p), four steps) and returns its height.
//
// Evaluation is lazy: set_time() only stores the clock; the first query at a new time (or
// after configure) runs the FFT (about 0.1-0.3 ms for the default grids). Nothing allocates
// after configure(). Not thread-safe (main thread: the session's fixed steps and Lua).

#include <array>
#include <cstdint>
#include <vector>

#include <glm/glm.hpp>

#include "simulation/OceanDesc.h"
#include "simulation/OceanSpectrum.h"

namespace engine::ocean {

class OceanWaves {
public:
    struct Config {
        // FFT grid per tile side (power of two, 0 = the cascade is not evaluated) and the
        // modes it includes (|n| < modes; at most grid / 2). grid >= 4 x modes keeps the
        // bicubic interpolation within a percent.
        std::array<std::uint32_t, kCascades> grid{128, 64, 0};
        std::array<std::uint32_t, kCascades> modes{32, 16, 0};
    };
    struct Sample {
        float height = 0.0f;       // world height of the surface (m)
        glm::vec3 velocity{0.0f};  // of the water at the surface (m/s): the waves' orbital motion
    };

    void configure(const WaveDesc& waves, float sea_level, const Config& config);
    void configure(const WaveDesc& waves, float sea_level) { configure(waves, sea_level, Config{}); }
    bool configured() const { return configured_; }
    const WaveDesc& waves() const { return waves_; }
    float sea_level() const { return sea_level_; }
    // A new calm level (a tide, a flood): only an offset, the waves are kept (no FFT rebuild).
    void set_sea_level(float sea_level) { sea_level_ = sea_level; }
    const SpectrumParams& spectrum() const { return params_; }

    // The wave clock in seconds (any value; it wraps at kRepeatSeconds).
    void set_time(double seconds);
    double time() const { return time_; }

    float height(float x, float z);
    // Unit normal of the surface at (x, z) (central differences of height over 0.25 m).
    glm::vec3 normal(float x, float z);
    Sample sample(float x, float z);
    // Displacement of the surface point that rests at (x, z) (no inversion): (dx, dy, dz),
    // dy relative to the sea level.
    glm::vec3 displacement(float x, float z);
    // Cascade c's grid at sample (i, j) (position (i, j) * size / grid): displacement.
    // Evaluates first if needed. For tests.
    glm::vec3 grid_displacement(std::uint32_t cascade, std::uint32_t i, std::uint32_t j);
    std::uint32_t grid_size(std::uint32_t cascade) const { return cascades_[cascade].grid; }

    // Statistics: number of evaluations (FFT runs) since configure.
    std::uint64_t evaluations() const { return evaluations_; }

private:
    struct Complex {
        float re = 0.0f, im = 0.0f;
    };
    struct Mode {
        std::int32_t nx = 0, nz = 0;
        glm::vec2 h0{0.0f};       // h0(k)
        glm::vec2 h0_minus{0.0f};  // conj(h0(-k))
        float kx_k = 0.0f, kz_k = 0.0f;  // k / |k|
        std::uint32_t quantum = 0;
    };
    struct Cascade {
        std::uint32_t grid = 0;
        std::uint32_t modes = 0;
        float size = 0.0f;
        std::vector<Mode> list;  // nonzero modes
        std::vector<Complex> c0, c1, c2;  // Dx + i Dz, Dy + i Vy, Vx + i Vz
        std::vector<Complex> twiddles;
        std::vector<std::uint32_t> bitrev;
        std::vector<Complex> column;  // scratch
        std::vector<float> dx, dy, dz, vx, vy, vz;
        std::array<GerstnerWave, kGerstnerWaves> gerstner{};
    };

    void evaluate();
    void evaluate_fft(Cascade& c, float t);
    // Displacement and velocity of the point resting at (x, z).
    void lagrangian(float x, float z, glm::vec3& d, glm::vec3* v);
    void sample_grids(const Cascade& c, float x, float z, glm::vec3& d, glm::vec3* v) const;
    void sample_gerstner(const Cascade& c, float x, float z, glm::vec3& d, glm::vec3* v) const;

    WaveDesc waves_;
    SpectrumParams params_;
    float sea_level_ = 0.0f;
    bool configured_ = false;
    double time_ = 0.0;
    float wrapped_ = 0.0f;  // time_ wrapped to [0, kRepeatSeconds)
    bool dirty_ = true;
    std::uint64_t evaluations_ = 0;
    std::array<Cascade, kCascades> cascades_;
};

// Bicubic (Catmull-Rom) sample of a periodic n x n grid at grid coordinates (u, v).
float sample_periodic_bicubic(const float* grid, std::uint32_t n, float u, float v);

}  // namespace engine::ocean
