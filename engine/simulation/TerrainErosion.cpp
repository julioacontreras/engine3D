#include "simulation/TerrainErosion.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>

#include "core/JobSystem.h"
#include "core/Profiler.h"

namespace engine::terrain {

namespace {

constexpr std::uint32_t kChunks = 32;  // fixed row partition of the thermal passes
constexpr float kGravity = 4.0f;
constexpr float kMinSlope = 0.01f;

std::uint32_t mix32(std::uint32_t x) {  // lowbias32
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

float unit_float(std::uint32_t h) { return static_cast<float>(h >> 8) * (1.0f / 16777216.0f); }

template <typename Body>
void run_chunks(JobSystem* jobs, std::uint32_t count, Body&& body) {
    if (jobs != nullptr && jobs->worker_count() > 0) {
        jobs->parallel_for(count, body, JobPriority::Background);
    } else {
        for (std::uint32_t c = 0; c < count; ++c) body(c);
    }
}

struct BrushTap {
    int dx, dy;
    float weight;
};

// Height (cell units) and gradient at a position inside the grid (bilinear over the cell).
struct HeightGrad {
    float h, gx, gy;
};

HeightGrad height_grad(const float* h, std::uint32_t n, float inv_spacing, float x, float y) {
    const int ix = static_cast<int>(x), iy = static_cast<int>(y);
    const float fx = x - static_cast<float>(ix), fy = y - static_cast<float>(iy);
    const std::size_t i = static_cast<std::size_t>(iy) * n + static_cast<std::size_t>(ix);
    const float h00 = h[i] * inv_spacing, h10 = h[i + 1] * inv_spacing;
    const float h01 = h[i + n] * inv_spacing, h11 = h[i + n + 1] * inv_spacing;
    HeightGrad r;
    r.gx = (h10 - h00) * (1.0f - fy) + (h11 - h01) * fy;
    r.gy = (h01 - h00) * (1.0f - fx) + (h11 - h10) * fx;
    r.h = h00 * (1.0f - fx) * (1.0f - fy) + h10 * fx * (1.0f - fy) + h01 * (1.0f - fx) * fy + h11 * fx * fy;
    return r;
}

void hydraulic(std::vector<float>& heights, std::uint32_t n, float spacing, const TerrainErosion& e, std::uint32_t seed,
               JobSystem* jobs, ErosionStats& stats) {
    if (!(e.droplets_per_km2 > 0.0f)) return;
    const float inv_spacing = 1.0f / spacing;
    const float scale = spacing * std::clamp(e.strength, 0.0f, 4.0f);  // cell units -> metres
    const float inertia = std::clamp(e.inertia, 0.0f, 0.95f);
    const float erode_rate = std::clamp(e.erode, 0.0f, 1.0f);
    const float deposit_rate = std::clamp(e.deposit, 0.0f, 1.0f);
    const float keep_water = 1.0f - std::clamp(e.evaporate, 0.0f, 0.5f);
    const std::uint32_t steps = std::clamp(e.steps, 8u, 256u);

    // Erosion brush.
    const float radius = std::clamp(e.radius, 1.0f, 8.0f);
    const int r = static_cast<int>(std::ceil(radius));
    std::vector<BrushTap> brush;
    float wsum = 0.0f;
    for (int dy = -r; dy <= r; ++dy) {
        for (int dx = -r; dx <= r; ++dx) {
            const float w = radius - std::sqrt(static_cast<float>(dx * dx + dy * dy));
            if (w > 0.0f) {
                brush.push_back({dx, dy, w});
                wsum += w;
            }
        }
    }
    for (BrushTap& t : brush) t.weight /= wsum;

    // Tiles: a droplet moves one cell per step, so it never gets further than steps + r + 1
    // cells from its tile. Tiles of one checkerboard colour are a whole tile apart, so with
    // tiles of at least 2 (steps + r + 2) cells droplets of different tiles of a colour never
    // touch the same sample: each tile runs its droplets in sequence, in place, on any worker.
    const std::uint32_t cells = n - 1;
    const std::uint32_t tile = std::max<std::uint32_t>(64, 2 * (steps + static_cast<std::uint32_t>(r) + 2));
    const std::uint32_t tiles = (cells + tile - 1) / tile;
    const float limit = static_cast<float>(n - 2);
    const std::uint32_t mixed_seed = mix32(seed * 0x9E3779B9u + e.seed * 0x85EBCA6Bu + 0x5bd1e995u);
    const double droplets_per_cell = e.droplets_per_km2 * static_cast<double>(spacing) * spacing * 1.0e-6;
    float* h = heights.data();
    std::array<std::uint64_t, 4> phase_droplets{};

    auto run_tile = [&](std::uint32_t tx, std::uint32_t ty) -> std::uint64_t {
        const std::uint32_t x0 = tx * tile, y0 = ty * tile;
        const std::uint32_t x1 = std::min(x0 + tile, cells), y1 = std::min(y0 + tile, cells);
        const auto count = static_cast<std::uint32_t>(
            std::llround(droplets_per_cell * static_cast<double>(x1 - x0) * static_cast<double>(y1 - y0)));
        const std::uint32_t tile_seed = mix32(mixed_seed ^ mix32(ty * 65537u + tx + 1u));
        for (std::uint32_t k = 0; k < count; ++k) {
            const std::uint32_t h1 = mix32(k ^ tile_seed);
            const std::uint32_t h2 = mix32(h1 + 0x68e31da4u);
            float x = std::clamp(static_cast<float>(x0) + unit_float(h1) * static_cast<float>(x1 - x0), 1.0f, limit - 1.0f);
            float y = std::clamp(static_cast<float>(y0) + unit_float(h2) * static_cast<float>(y1 - y0), 1.0f, limit - 1.0f);
            float dir_x = 0.0f, dir_y = 0.0f, speed = 1.0f, water = 1.0f, sediment = 0.0f;
            for (std::uint32_t s = 0; s < steps; ++s) {
                const int ix = static_cast<int>(x), iy = static_cast<int>(y);
                const float fx = x - static_cast<float>(ix), fy = y - static_cast<float>(iy);
                const HeightGrad hg = height_grad(h, n, inv_spacing, x, y);
                dir_x = dir_x * inertia - hg.gx * (1.0f - inertia);
                dir_y = dir_y * inertia - hg.gy * (1.0f - inertia);
                const float len = std::sqrt(dir_x * dir_x + dir_y * dir_y);
                if (len < 1.0e-6f) break;  // flat: the droplet stops
                dir_x /= len;
                dir_y /= len;
                const float nx = x + dir_x, ny = y + dir_y;
                if (!(nx >= 0.0f && ny >= 0.0f && nx < limit && ny < limit)) break;
                const float dh = height_grad(h, n, inv_spacing, nx, ny).h - hg.h;
                const float capacity = std::max(-dh, kMinSlope) * speed * water * e.capacity;
                const std::size_t base = static_cast<std::size_t>(iy) * n + static_cast<std::size_t>(ix);
                if (sediment > capacity || dh > 0.0f) {
                    // Deposit at the old position (bilinear over the cell's corners); uphill, at
                    // most what fills the step.
                    const float amount = dh > 0.0f ? std::min(dh, sediment) : (sediment - capacity) * deposit_rate;
                    sediment -= amount;
                    const float m = amount * scale;
                    h[base] += m * (1.0f - fx) * (1.0f - fy);
                    h[base + 1] += m * fx * (1.0f - fy);
                    h[base + n] += m * (1.0f - fx) * fy;
                    h[base + n + 1] += m * fx * fy;
                } else {
                    // Erode over the brush, never more than the drop to the next position, and
                    // no sample below the droplet's next height (no runaway wells).
                    const float amount = std::min((capacity - sediment) * erode_rate, -dh);
                    const float m = amount * scale;
                    const float floor_m = (hg.h + dh) * spacing;
                    float taken = 0.0f;
                    for (const BrushTap& t : brush) {
                        const int bx = ix + t.dx, by = iy + t.dy;
                        if (bx < 0 || by < 0 || bx >= static_cast<int>(n) || by >= static_cast<int>(n)) continue;
                        float& c = h[static_cast<std::size_t>(by) * n + static_cast<std::size_t>(bx)];
                        const float d = std::min(m * t.weight, std::max(0.0f, c - floor_m));
                        c -= d;
                        taken += d;
                    }
                    sediment += scale > 0.0f ? taken / scale : 0.0f;
                }
                speed = std::sqrt(std::max(0.0f, speed * speed - dh * kGravity));
                water *= keep_water;
                x = nx;
                y = ny;
            }
        }
        return count;
    };

    std::vector<std::uint64_t> per_tile(std::size_t{tiles} * tiles, 0);
    for (std::uint32_t phase = 0; phase < 4; ++phase) {
        const std::uint32_t px = phase & 1u, py = phase >> 1;
        const std::uint32_t across = (tiles + 1 - px) / 2, down = (tiles + 1 - py) / 2;
        auto body = [&](std::uint32_t i) {
            const std::uint32_t tx = px + 2 * (i % across), ty = py + 2 * (i / across);
            per_tile[std::size_t{ty} * tiles + tx] = run_tile(tx, ty);
        };
        run_chunks(jobs, across * down, body);
        for (std::uint64_t c : per_tile) phase_droplets[phase] += c;
        std::fill(per_tile.begin(), per_tile.end(), 0);
    }
    for (std::uint64_t c : phase_droplets) stats.droplets += c;
}

void thermal(std::vector<float>& heights, std::uint32_t n, float spacing, const TerrainErosion& e, JobSystem* jobs) {
    const float talus = std::tan(std::clamp(e.talus, 1.0f, 89.0f) * 3.14159265f / 180.0f) * spacing;
    const float rate = std::clamp(e.thermal_rate, 0.0f, 1.0f) * 0.5f;  // half the excess: stable
    std::vector<float> ratio(heights.size()), next(heights.size());
    const std::uint32_t rows_per_chunk = (n + kChunks * 4 - 1) / (kChunks * 4);
    const std::uint32_t chunks = (n + rows_per_chunk - 1) / rows_per_chunk;
    static constexpr int kDx[4] = {1, -1, 0, 0}, kDy[4] = {0, 0, 1, -1};
    for (std::uint32_t it = 0; it < std::min(e.thermal_iterations, 200u); ++it) {
        const float* h = heights.data();
        auto shed = [&](std::uint32_t c) {  // pass 1: amount per unit of excess, and the amount
            const std::uint32_t end = std::min((c + 1) * rows_per_chunk, n);
            for (std::uint32_t j = c * rows_per_chunk; j < end; ++j) {
                for (std::uint32_t i = 0; i < n; ++i) {
                    const std::size_t idx = std::size_t{j} * n + i;
                    float sum = 0.0f, max_excess = 0.0f;
                    for (int k = 0; k < 4; ++k) {
                        const int x = static_cast<int>(i) + kDx[k], y = static_cast<int>(j) + kDy[k];
                        if (x < 0 || y < 0 || x >= static_cast<int>(n) || y >= static_cast<int>(n)) continue;
                        const float ex = h[idx] - h[std::size_t(y) * n + std::size_t(x)] - talus;
                        if (ex > 0.0f) {
                            sum += ex;
                            max_excess = std::max(max_excess, ex);
                        }
                    }
                    const float amount = rate * max_excess;
                    ratio[idx] = sum > 0.0f ? amount / sum : 0.0f;
                    next[idx] = h[idx] - amount;
                }
            }
        };
        run_chunks(jobs, chunks, shed);
        auto gather = [&](std::uint32_t c) {  // pass 2: what the higher neighbours shed here
            const std::uint32_t end = std::min((c + 1) * rows_per_chunk, n);
            for (std::uint32_t j = c * rows_per_chunk; j < end; ++j) {
                for (std::uint32_t i = 0; i < n; ++i) {
                    const std::size_t idx = std::size_t{j} * n + i;
                    float in = 0.0f;
                    for (int k = 0; k < 4; ++k) {
                        const int x = static_cast<int>(i) + kDx[k], y = static_cast<int>(j) + kDy[k];
                        if (x < 0 || y < 0 || x >= static_cast<int>(n) || y >= static_cast<int>(n)) continue;
                        const std::size_t o = std::size_t(y) * n + std::size_t(x);
                        const float ex = h[o] - h[idx] - talus;
                        if (ex > 0.0f) in += ratio[o] * ex;
                    }
                    next[idx] += in;
                }
            }
        };
        run_chunks(jobs, chunks, gather);
        heights.swap(next);
    }
}

}  // namespace

ErosionStats erode(std::vector<float>& heights, std::uint32_t samples, float spacing, const TerrainErosion& e,
                   std::uint32_t terrain_seed, JobSystem* jobs) {
    ENGINE_PROFILE_FUNCTION();
    ErosionStats stats;
    if (!e.active() || samples < 4 || heights.size() != std::size_t{samples} * samples) return stats;
    const std::vector<float> before = heights;
    auto t0 = std::chrono::steady_clock::now();
    if (e.hydraulic()) hydraulic(heights, samples, spacing, e, terrain_seed, jobs, stats);
    auto t1 = std::chrono::steady_clock::now();
    if (e.thermal()) thermal(heights, samples, spacing, e, jobs);
    auto t2 = std::chrono::steady_clock::now();
    stats.hydraulic_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    stats.thermal_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    double sum = 0.0;
    for (std::size_t i = 0; i < heights.size(); ++i) {
        const float d = heights[i] - before[i];
        stats.max_lowered = std::max(stats.max_lowered, -d);
        stats.max_raised = std::max(stats.max_raised, d);
        sum += std::abs(d);
    }
    stats.mean_change = sum / static_cast<double>(heights.size());
    return stats;
}

ErosionStats erode_disc(std::vector<float>& heights, std::uint32_t samples, float spacing, const TerrainErosion& e,
                        std::uint32_t seed, float centre_x, float centre_y, float radius, JobSystem* jobs,
                        ErosionRect& changed) {
    ENGINE_PROFILE_FUNCTION();
    changed = {};
    ErosionStats stats;
    if (!e.active() || samples < 8 || heights.size() != std::size_t{samples} * samples || !(radius > 0.0f) ||
        !std::isfinite(centre_x) || !std::isfinite(centre_y)) {
        return stats;
    }
    // The square around the disc, at least 8 samples, inside the grid (moved in at the edges).
    const auto size = static_cast<std::uint32_t>(
        std::clamp(2.0f * std::ceil(radius) + 1.0f, 8.0f, static_cast<float>(samples)));
    const float max_origin = static_cast<float>(samples - size);
    const auto x0 = static_cast<std::uint32_t>(std::clamp(std::floor(centre_x - std::ceil(radius)), 0.0f, max_origin));
    const auto y0 = static_cast<std::uint32_t>(std::clamp(std::floor(centre_y - std::ceil(radius)), 0.0f, max_origin));
    std::vector<float> square(std::size_t{size} * size);
    for (std::uint32_t j = 0; j < size; ++j) {
        const float* src = heights.data() + std::size_t{y0 + j} * samples + x0;
        std::copy(src, src + size, square.data() + std::size_t{j} * size);
    }
    const std::vector<float> before = square;
    const ErosionStats inner = erode(square, size, spacing, e, seed, jobs);
    stats.droplets = inner.droplets;
    stats.hydraulic_ms = inner.hydraulic_ms;
    stats.thermal_ms = inner.thermal_ms;
    double sum = 0.0;
    const float inner_radius = 0.7f * radius;
    for (std::uint32_t j = 0; j < size; ++j) {
        for (std::uint32_t i = 0; i < size; ++i) {
            const float dx = static_cast<float>(x0 + i) - centre_x, dy = static_cast<float>(y0 + j) - centre_y;
            const float d = std::sqrt(dx * dx + dy * dy);
            float w = 1.0f;
            if (d >= radius) {
                w = 0.0f;
            } else if (d > inner_radius) {
                const float t = (radius - d) / (radius - inner_radius);
                w = t * t * (3.0f - 2.0f * t);
            }
            const std::size_t k = std::size_t{j} * size + i;
            const float delta = (square[k] - before[k]) * w;
            heights[std::size_t{y0 + j} * samples + x0 + i] = before[k] + delta;
            stats.max_lowered = std::max(stats.max_lowered, -delta);
            stats.max_raised = std::max(stats.max_raised, delta);
            sum += std::abs(delta);
        }
    }
    stats.mean_change = sum / static_cast<double>(square.size());
    changed = {x0, y0, size};
    return stats;
}

}  // namespace engine::terrain
