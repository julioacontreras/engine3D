// CPU side of the terrain height function. Mirrored by
// rendering/shaders/include/terrain_noise.slang: keep the operations and their order the
// same in both (see TerrainNoise.h). This file is compiled with optimization in every
// build type (engine/CMakeLists.txt): a 4097^2 terrain evaluates ~370M noise lattice cells.

#include "simulation/TerrainNoise.h"

#include <algorithm>
#include <cmath>

namespace engine::terrain {
namespace {

constexpr float kGradientScale = 3.0518043793392844e-5f;  // 1 / 32767.5

struct Grad {
    float x, y;
};

inline Grad gradient(std::uint32_t h) {
    return {static_cast<float>(h & 0xFFFFu) * kGradientScale - 1.0f,
            static_cast<float>(h >> 16) * kGradientScale - 1.0f};
}

inline float clamp01(float v) { return std::min(std::max(v, 0.0f), 1.0f); }

inline float smoothstep(float e0, float e1, float x) {
    const float t = clamp01((x - e0) / (e1 - e0));
    return t * t * (3.0f - 2.0f * t);
}

// fBm of plain gradient noise for the domain warp: 3 octaves, rotated, lacunarity 2.
float warp_fbm(float x, float y, std::uint32_t seed) {
    float sum = 0.0f;
    float amp = 0.5f;
    for (std::uint32_t o = 0; o < 3; ++o) {
        sum += amp * gradient_noise(x, y, seed + o);
        const float nx = 2.0f * (0.8f * x - 0.6f * y);
        const float ny = 2.0f * (0.6f * x + 0.8f * y);
        x = nx;
        y = ny;
        amp *= 0.5f;
    }
    return sum;
}

}  // namespace

NoiseParams make_noise_params(const TerrainShape& s) {
    NoiseParams p;
    p.inv_feature = 1.0f / std::max(s.feature_size, 1.0f);
    p.lacunarity = s.lacunarity;
    p.gain = s.gain;
    p.ridges = s.ridges;
    p.warp = s.warp;
    p.erosion = s.erosion;
    p.valley_shape = s.valley_shape;
    p.height = s.height;
    p.spacing = s.spacing();
    p.size = s.size;
    p.border = s.border;
    p.island = s.island;
    p.octaves = std::clamp<std::uint32_t>(s.octaves, 1u, 12u);
    // Ridges carry the large mountain shapes; three fewer octaves than the base (they are
    // damped by the previous octave anyway).
    p.ridge_octaves = std::max<std::uint32_t>(p.octaves > 3 ? p.octaves - 3 : 1u, 1u);
    p.seed = s.seed;
    return p;
}

std::uint32_t lattice_hash(std::int32_t x, std::int32_t y, std::uint32_t seed) {
    std::uint32_t h = static_cast<std::uint32_t>(x) * 0x8da6b343u;
    h ^= static_cast<std::uint32_t>(y) * 0xd8163841u;
    h ^= seed * 0xcb1ab31fu;
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    h ^= h >> 16;
    return h;
}

float gradient_noise_d(float x, float y, std::uint32_t seed, float& dx_out, float& dy_out) {
    const float fx = std::floor(x);
    const float fy = std::floor(y);
    const auto ix = static_cast<std::int32_t>(fx);
    const auto iy = static_cast<std::int32_t>(fy);
    const float u = x - fx;
    const float v = y - fy;
    const float su = u * u * u * (u * (u * 6.0f - 15.0f) + 10.0f);
    const float sv = v * v * v * (v * (v * 6.0f - 15.0f) + 10.0f);
    const float dsu = 30.0f * u * u * (u * (u - 2.0f) + 1.0f);
    const float dsv = 30.0f * v * v * (v * (v - 2.0f) + 1.0f);
    const Grad ga = gradient(lattice_hash(ix, iy, seed));
    const Grad gb = gradient(lattice_hash(ix + 1, iy, seed));
    const Grad gc = gradient(lattice_hash(ix, iy + 1, seed));
    const Grad gd = gradient(lattice_hash(ix + 1, iy + 1, seed));
    const float va = ga.x * u + ga.y * v;
    const float vb = gb.x * (u - 1.0f) + gb.y * v;
    const float vc = gc.x * u + gc.y * (v - 1.0f);
    const float vd = gd.x * (u - 1.0f) + gd.y * (v - 1.0f);
    const float k1 = vb - va;
    const float k2 = vc - va;
    const float k4 = va - vb - vc + vd;
    dx_out = ga.x + (gb.x - ga.x) * su + (gc.x - ga.x) * sv + (ga.x - gb.x - gc.x + gd.x) * su * sv +
             dsu * (k1 + k4 * sv);
    dy_out = ga.y + (gb.y - ga.y) * su + (gc.y - ga.y) * sv + (ga.y - gb.y - gc.y + gd.y) * su * sv +
             dsv * (k2 + k4 * su);
    return va + k1 * su + k2 * sv + k4 * su * sv;
}

float gradient_noise(float x, float y, std::uint32_t seed) {
    const float fx = std::floor(x);
    const float fy = std::floor(y);
    const auto ix = static_cast<std::int32_t>(fx);
    const auto iy = static_cast<std::int32_t>(fy);
    const float u = x - fx;
    const float v = y - fy;
    const float su = u * u * u * (u * (u * 6.0f - 15.0f) + 10.0f);
    const float sv = v * v * v * (v * (v * 6.0f - 15.0f) + 10.0f);
    const Grad ga = gradient(lattice_hash(ix, iy, seed));
    const Grad gb = gradient(lattice_hash(ix + 1, iy, seed));
    const Grad gc = gradient(lattice_hash(ix, iy + 1, seed));
    const Grad gd = gradient(lattice_hash(ix + 1, iy + 1, seed));
    const float va = ga.x * u + ga.y * v;
    const float vb = gb.x * (u - 1.0f) + gb.y * v;
    const float vc = gc.x * u + gc.y * (v - 1.0f);
    const float vd = gd.x * (u - 1.0f) + gd.y * (v - 1.0f);
    const float k1 = vb - va;
    const float k2 = vc - va;
    const float k4 = va - vb - vc + vd;
    return va + k1 * su + k2 * sv + k4 * su * sv;
}

float height(const NoiseParams& p, float x, float z) {
    const float px = x * p.inv_feature;
    const float pz = z * p.inv_feature;

    // 1. Domain warp.
    const float wx = warp_fbm(px * 0.5f + 5.2f, pz * 0.5f + 1.3f, p.seed ^ 0x51u);
    const float wz = warp_fbm(px * 0.5f + 1.7f, pz * 0.5f + 9.2f, p.seed ^ 0xA7u);
    const float qx = px + p.warp * wx;
    const float qz = pz + p.warp * wz;

    // 2. Base: fBm with slope-damped octaves.
    float a = 0.0f, b = 1.0f, norm = 0.0f, ddx = 0.0f, ddz = 0.0f;
    float nx = qx, nz = qz;
    for (std::uint32_t o = 0; o < p.octaves; ++o) {
        float dx = 0.0f, dz = 0.0f;
        const float n = gradient_noise_d(nx, nz, p.seed + 17u * o, dx, dz);
        ddx += dx;
        ddz += dz;
        a += b * n / (1.0f + p.erosion * (ddx * ddx + ddz * ddz));
        norm += b;
        b *= p.gain;
        const float rx = p.lacunarity * (0.8f * nx - 0.6f * nz);
        const float rz = p.lacunarity * (0.6f * nx + 0.8f * nz);
        nx = rx;
        nz = rz;
    }
    // 3. Normalized base height with widened valleys.
    float h = clamp01(0.5f + 1.1f * a / norm);
    h = std::pow(h, p.valley_shape);

    // 4. Ridged mountains under a low-frequency mask.
    float r = 0.0f, amp = 0.5f, prev = 1.0f;
    float rx = qx * 1.7f + 3.1f, rz = qz * 1.7f + 7.7f;
    for (std::uint32_t o = 0; o < p.ridge_octaves; ++o) {
        const float n = gradient_noise(rx, rz, p.seed + 101u + 13u * o);
        float t = clamp01(1.0f - 1.6f * std::abs(n));
        t = t * t;
        r += t * amp * prev;
        prev = t;
        amp *= p.gain;
        const float sx = p.lacunarity * (0.8f * rx - 0.6f * rz);
        const float sz = p.lacunarity * (0.6f * rx + 0.8f * rz);
        rx = sx;
        rz = sz;
    }
    float mask = smoothstep(-0.12f, 0.38f, gradient_noise(qx * 0.45f + 11.5f, qz * 0.45f + 4.2f, p.seed + 211u));
    // 5. Rim: within `border` of an edge the ground rises and the ridges take over.
    float rim = 0.0f;
    if (p.border > 0.0f) {
        const float wobble = 0.12f * p.border * (wx + wz);
        const float ex = std::min(x, p.size - x) / p.size + wobble;
        const float ez = std::min(z, p.size - z) / p.size - wobble;
        const float rx = smoothstep(p.border, 0.0f, ex);
        const float rz = smoothstep(p.border, 0.0f, ez);
        rim = std::min(rx * rx + rz * rz, 1.0f);  // rounded corners
        mask = std::max(mask, rim);
    }
    h += p.ridges * mask * r * (0.35f + 0.65f * h);
    h += rim * (0.25f + 0.55f * r);
    // 6. Island: radial falloff toward the edges (the coast wobbles with the warp), the inside
    // lifted to at least 20% of the height.
    if (p.island > 0.0f) {
        const float cx = x / p.size - 0.5f;
        const float cz = z / p.size - 0.5f;
        const float radius = 2.0f * std::sqrt(cx * cx + cz * cz) + 0.18f * p.island * (wx - wz);
        const float fall = smoothstep(1.0f, 1.0f - p.island, radius);
        h = (0.2f + 0.8f * h) * fall;
    }
    return h * p.height;
}

}  // namespace engine::terrain
