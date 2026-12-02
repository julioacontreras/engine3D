#include "simulation/OceanWaves.h"

#include <algorithm>
#include <cmath>

#include "core/Profiler.h"

namespace engine::ocean {
namespace {

std::uint32_t log2_of(std::uint32_t n) {
    std::uint32_t l = 0;
    while ((1u << l) < n) ++l;
    return l;
}

// Catmull-Rom weights for fraction t.
void catmull_rom(float t, float w[4]) {
    const float t2 = t * t, t3 = t2 * t;
    w[0] = 0.5f * (-t3 + 2.0f * t2 - t);
    w[1] = 0.5f * (3.0f * t3 - 5.0f * t2 + 2.0f);
    w[2] = 0.5f * (-3.0f * t3 + 4.0f * t2 + t);
    w[3] = 0.5f * (t3 - t2);
}

}  // namespace

float sample_periodic_bicubic(const float* grid, std::uint32_t n, float u, float v) {
    const float fu = std::floor(u), fv = std::floor(v);
    float wu[4], wv[4];
    catmull_rom(u - fu, wu);
    catmull_rom(v - fv, wv);
    const auto mask = static_cast<std::int64_t>(n) - 1;  // n is a power of two
    const auto iu = static_cast<std::int64_t>(fu), iv = static_cast<std::int64_t>(fv);
    float sum = 0.0f;
    for (int j = 0; j < 4; ++j) {
        const float* row = grid + static_cast<std::size_t>((iv + j - 1) & mask) * n;
        float r = 0.0f;
        for (int i = 0; i < 4; ++i) r += wu[i] * row[(iu + i - 1) & mask];
        sum += wv[j] * r;
    }
    return sum;
}

void OceanWaves::configure(const WaveDesc& waves, float sea_level, const Config& config) {
    waves_ = waves;
    params_ = make_spectrum_params(waves);
    sea_level_ = sea_level;
    configured_ = true;
    dirty_ = true;
    evaluations_ = 0;
    for (std::uint32_t ci = 0; ci < kCascades; ++ci) {
        Cascade& c = cascades_[ci];
        c.size = kCascadeSize[ci];
        c.list.clear();
        c.gerstner = {};
        if (waves.model == WaveModel::Gerstner) {
            c.grid = 0;
            c.modes = 0;
            c.gerstner = gerstner_waves(params_, ci);
            continue;
        }
        std::uint32_t g = config.grid[ci];
        if (g != 0 && (g & (g - 1)) != 0) g = 1u << log2_of(g);  // round up to a power of two
        c.grid = g < 4 ? 0 : g;
        c.modes = c.grid == 0 ? 0 : std::min(config.modes[ci], c.grid / 2);
        if (c.grid == 0 || c.modes == 0 || params_.calm) {
            c.grid = 0;
            continue;
        }
        const auto m = static_cast<std::int32_t>(c.modes);
        for (std::int32_t nz = -m + 1; nz < m; ++nz) {
            for (std::int32_t nx = -m + 1; nx < m; ++nx) {
                Mode mode;
                mode.nx = nx;
                mode.nz = nz;
                mode.h0 = initial_amplitude(params_, ci, nx, nz);
                const glm::vec2 minus = initial_amplitude(params_, ci, -nx, -nz);
                mode.h0_minus = glm::vec2(minus.x, -minus.y);
                if (mode.h0 == glm::vec2(0.0f) && mode.h0_minus == glm::vec2(0.0f)) continue;
                const float len = std::sqrt(static_cast<float>(nx * nx + nz * nz));
                mode.kx_k = static_cast<float>(nx) / len;
                mode.kz_k = static_cast<float>(nz) / len;
                mode.quantum = frequency_quantum(2.0f * kPi / c.size * len);
                c.list.push_back(mode);
            }
        }
        const std::size_t cells = std::size_t{c.grid} * c.grid;
        for (std::vector<Complex>* v : {&c.c0, &c.c1, &c.c2}) v->assign(cells, Complex{});
        for (std::vector<float>* v : {&c.dx, &c.dy, &c.dz, &c.vx, &c.vy, &c.vz}) v->assign(cells, 0.0f);
        c.column.assign(c.grid, Complex{});
        // Inverse transform: twiddles e^(+2 pi i k / n).
        c.twiddles.resize(c.grid / 2);
        for (std::uint32_t k = 0; k < c.grid / 2; ++k) {
            const double a = 2.0 * 3.14159265358979323846 * k / c.grid;
            c.twiddles[k] = {static_cast<float>(std::cos(a)), static_cast<float>(std::sin(a))};
        }
        const std::uint32_t bits = log2_of(c.grid);
        c.bitrev.resize(c.grid);
        for (std::uint32_t i = 0; i < c.grid; ++i) {
            std::uint32_t r = 0;
            for (std::uint32_t b = 0; b < bits; ++b) r |= ((i >> b) & 1u) << (bits - 1 - b);
            c.bitrev[i] = r;
        }
    }
}

void OceanWaves::set_time(double seconds) {
    time_ = seconds;
    double w = std::fmod(seconds, kRepeatSeconds);
    if (w < 0.0) w += kRepeatSeconds;
    const auto wf = static_cast<float>(w);
    if (wf != wrapped_) {
        wrapped_ = wf;
        dirty_ = true;
    }
}

namespace {

// In-place inverse FFT (no 1/n) of n complex values `stride` apart.
template <typename C>
void inverse_fft(C* a, std::uint32_t n, const C* twiddles, const std::uint32_t* bitrev) {
    for (std::uint32_t i = 0; i < n; ++i) {
        const std::uint32_t j = bitrev[i];
        if (j > i) std::swap(a[i], a[j]);
    }
    for (std::uint32_t len = 2; len <= n; len <<= 1) {
        const std::uint32_t half = len >> 1, step = n / len;
        for (std::uint32_t i = 0; i < n; i += len) {
            for (std::uint32_t j = 0; j < half; ++j) {
                const C w = twiddles[j * step];
                C& u = a[i + j];
                C& v = a[i + j + half];
                const float vr = v.re * w.re - v.im * w.im;
                const float vi = v.re * w.im + v.im * w.re;
                v.re = u.re - vr;
                v.im = u.im - vi;
                u.re += vr;
                u.im += vi;
            }
        }
    }
}

// In-place inverse FFT of every column of an n x n grid of interleaved complex values (re, im):
// rows are swapped for the bit reversal, then each butterfly combines two whole rows.
template <typename C>
void inverse_fft_columns(float* data, std::uint32_t n, const C* twiddles, const std::uint32_t* bitrev, C* scratch) {
    const std::size_t row = std::size_t{n} * 2;  // floats per row
    for (std::uint32_t i = 0; i < n; ++i) {
        const std::uint32_t j = bitrev[i];
        if (j <= i) continue;
        float* a = data + i * row;
        float* b = data + j * row;
        for (std::size_t x = 0; x < row; ++x) std::swap(a[x], b[x]);
    }
    (void)scratch;
    for (std::uint32_t len = 2; len <= n; len <<= 1) {
        const std::uint32_t half = len >> 1, step = n / len;
        for (std::uint32_t i = 0; i < n; i += len) {
            for (std::uint32_t j = 0; j < half; ++j) {
                const float wr = twiddles[j * step].re, wi = twiddles[j * step].im;
                float* __restrict u = data + (i + j) * row;
                float* __restrict v = data + (i + j + half) * row;
                for (std::size_t x = 0; x < row; x += 2) {
                    const float vr = v[x] * wr - v[x + 1] * wi;
                    const float vi = v[x] * wi + v[x + 1] * wr;
                    v[x] = u[x] - vr;
                    v[x + 1] = u[x + 1] - vi;
                    u[x] += vr;
                    u[x + 1] += vi;
                }
            }
        }
    }
}

}  // namespace

void OceanWaves::evaluate_fft(Cascade& c, float t) {
    const std::uint32_t g = c.grid;
    const std::uint32_t half = g / 2;
    for (std::vector<Complex>* v : {&c.c0, &c.c1, &c.c2}) std::fill(v->begin(), v->end(), Complex{});
    const float tf = t / static_cast<float>(kRepeatSeconds);
    const float chop = params_.choppiness;
    for (const Mode& m : c.list) {
        const float q = static_cast<float>(m.quantum) * tf;
        const float phase = 2.0f * kPi * (q - std::floor(q));
        const float cs = std::cos(phase), sn = std::sin(phase);
        // a = h0 e^(-i phase), b = conj(h0(-k)) e^(i phase)
        const float ar = m.h0.x * cs + m.h0.y * sn, ai = m.h0.y * cs - m.h0.x * sn;
        const float br = m.h0_minus.x * cs - m.h0_minus.y * sn, bi = m.h0_minus.y * cs + m.h0_minus.x * sn;
        const float hr = ar + br, hi = ai + bi;
        // dh/dt = -i w (a - b)
        const float omega = static_cast<float>(m.quantum) * kOmegaStep;
        const float vr = omega * (ai - bi), vi = -omega * (ar - br);
        // D = i (k / |k|) h * choppiness
        const float dxr = -chop * m.kx_k * hi, dxi = chop * m.kx_k * hr;
        const float dzr = -chop * m.kz_k * hi, dzi = chop * m.kz_k * hr;
        const float uxr = -chop * m.kx_k * vi, uxi = chop * m.kx_k * vr;
        const float uzr = -chop * m.kz_k * vi, uzi = chop * m.kz_k * vr;
        const std::size_t index = std::size_t{static_cast<std::uint32_t>(m.nz + static_cast<std::int32_t>(half))} * g +
                                  static_cast<std::uint32_t>(m.nx + static_cast<std::int32_t>(half));
        c.c0[index] = {dxr - dzi, dxi + dzr};
        c.c1[index] = {hr - vi, hi + vr};
        c.c2[index] = {uxr - uzi, uxi + uzr};
    }
    // Rows that hold modes, then every column: the column transforms run on all columns at
    // once (whole rows per butterfly, contiguous, so the compiler vectorizes them).
    for (std::vector<Complex>* v : {&c.c0, &c.c1, &c.c2}) {
        Complex* data = v->data();
        for (std::uint32_t r = half - c.modes + 1; r < half + c.modes; ++r) {
            inverse_fft(data + std::size_t{r} * g, g, c.twiddles.data(), c.bitrev.data());
        }
        inverse_fft_columns(reinterpret_cast<float*>(data), g, c.twiddles.data(), c.bitrev.data(), c.column.data());
    }
    // The modes are indexed from -g/2: sample (i, j) carries a factor (-1)^(i + j).
    for (std::uint32_t j = 0; j < g; ++j) {
        for (std::uint32_t i = 0; i < g; ++i) {
            const std::size_t k = std::size_t{j} * g + i;
            const float s = ((i + j) & 1u) != 0 ? -1.0f : 1.0f;
            c.dx[k] = s * c.c0[k].re;
            c.dz[k] = s * c.c0[k].im;
            c.dy[k] = s * c.c1[k].re;
            c.vy[k] = s * c.c1[k].im;
            c.vx[k] = s * c.c2[k].re;
            c.vz[k] = s * c.c2[k].im;
        }
    }
}

void OceanWaves::evaluate() {
    if (!dirty_) return;
    dirty_ = false;
    if (waves_.model == WaveModel::Gerstner) return;  // analytic per query
    ENGINE_PROFILE_SCOPE("Ocean CPU waves");
    for (Cascade& c : cascades_) {
        if (c.grid != 0) evaluate_fft(c, wrapped_);
    }
    ++evaluations_;
}

void OceanWaves::sample_grids(const Cascade& c, float x, float z, glm::vec3& d, glm::vec3* v) const {
    const float scale = static_cast<float>(c.grid) / c.size;
    const float u = (x - c.size * std::floor(x / c.size)) * scale;
    const float w = (z - c.size * std::floor(z / c.size)) * scale;
    d.x += sample_periodic_bicubic(c.dx.data(), c.grid, u, w);
    d.y += sample_periodic_bicubic(c.dy.data(), c.grid, u, w);
    d.z += sample_periodic_bicubic(c.dz.data(), c.grid, u, w);
    if (v != nullptr) {
        v->x += sample_periodic_bicubic(c.vx.data(), c.grid, u, w);
        v->y += sample_periodic_bicubic(c.vy.data(), c.grid, u, w);
        v->z += sample_periodic_bicubic(c.vz.data(), c.grid, u, w);
    }
}

void OceanWaves::sample_gerstner(const Cascade& c, float x, float z, glm::vec3& d, glm::vec3* v) const {
    // Positions wrapped to the tile (the waves are periodic in it) keep the phases precise.
    const float px = x - c.size * std::floor(x / c.size);
    const float pz = z - c.size * std::floor(z / c.size);
    const float tf = wrapped_ / static_cast<float>(kRepeatSeconds);
    const float chop = params_.choppiness;
    for (const GerstnerWave& w : c.gerstner) {
        if (w.amplitude <= 0.0f) continue;
        const float q = static_cast<float>(w.quantum) * tf;
        const float time_phase = 2.0f * kPi * (q - std::floor(q));
        const float theta = w.k.x * px + w.k.y * pz - time_phase + w.phase;
        const float cs = std::cos(theta), sn = std::sin(theta);
        const float k = glm::length(w.k);
        const float kx = w.k.x / k, kz = w.k.y / k;
        d.y += w.amplitude * cs;
        d.x -= chop * kx * w.amplitude * sn;
        d.z -= chop * kz * w.amplitude * sn;
        if (v != nullptr) {
            const float omega = static_cast<float>(w.quantum) * kOmegaStep;
            v->y += w.amplitude * omega * sn;
            v->x += chop * kx * w.amplitude * omega * cs;
            v->z += chop * kz * w.amplitude * omega * cs;
        }
    }
}

void OceanWaves::lagrangian(float x, float z, glm::vec3& d, glm::vec3* v) {
    d = glm::vec3(0.0f);
    if (v != nullptr) *v = glm::vec3(0.0f);
    if (!configured_) return;
    evaluate();
    for (const Cascade& c : cascades_) {
        if (waves_.model == WaveModel::Gerstner) {
            sample_gerstner(c, x, z, d, v);
        } else if (c.grid != 0) {
            sample_grids(c, x, z, d, v);
        }
    }
}

glm::vec3 OceanWaves::displacement(float x, float z) {
    glm::vec3 d;
    lagrangian(x, z, d, nullptr);
    return d;
}

OceanWaves::Sample OceanWaves::sample(float x, float z) {
    // The point that the waves carried over (x, z): p + D(p) = (x, z).
    float px = x, pz = z;
    glm::vec3 d(0.0f);
    for (int i = 0; i < 4; ++i) {
        lagrangian(px, pz, d, nullptr);
        px = x - d.x;
        pz = z - d.z;
    }
    Sample s;
    lagrangian(px, pz, d, &s.velocity);
    s.height = sea_level_ + d.y;
    return s;
}

float OceanWaves::height(float x, float z) {
    float px = x, pz = z;
    glm::vec3 d(0.0f);
    for (int i = 0; i < 4; ++i) {
        lagrangian(px, pz, d, nullptr);
        px = x - d.x;
        pz = z - d.z;
    }
    lagrangian(px, pz, d, nullptr);
    return sea_level_ + d.y;
}

glm::vec3 OceanWaves::normal(float x, float z) {
    constexpr float e = 0.25f;
    const float hx = height(x + e, z) - height(x - e, z);
    const float hz = height(x, z + e) - height(x, z - e);
    return glm::normalize(glm::vec3(-hx, 2.0f * e, -hz));
}

glm::vec3 OceanWaves::grid_displacement(std::uint32_t cascade, std::uint32_t i, std::uint32_t j) {
    evaluate();
    const Cascade& c = cascades_[cascade];
    if (c.grid == 0) return glm::vec3(0.0f);
    const std::size_t k = std::size_t{j % c.grid} * c.grid + i % c.grid;
    return glm::vec3(c.dx[k], c.dy[k], c.dz[k]);
}

}  // namespace engine::ocean
