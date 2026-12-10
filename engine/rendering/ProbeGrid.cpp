#include "rendering/ProbeGrid.h"

#include <algorithm>
#include <cmath>

namespace engine::probes {
namespace {

constexpr float kPi = 3.14159265358979f;

// Rays per frame of the automatic budget (README "Light probes": about 1 ms of tracing and
// blending on the M3 Pro at 1440p in Sponza).
constexpr std::uint32_t kAutoRaysPerFrame = 32 * 1024;
constexpr std::uint32_t kAutoMinProbes = 64;

float sign_not_zero(float v) { return v >= 0.0f ? 1.0f : -1.0f; }

}  // namespace

GridLayout make_grid(const glm::vec3& min, const glm::vec3& max, const glm::vec3& spacing, std::uint32_t max_probes) {
    GridLayout g;
    const glm::vec3 extent = max - min;
    if (!(extent.x > 0.0f && extent.y > 0.0f && extent.z > 0.0f) || max_probes < 8) return g;
    glm::vec3 step = glm::max(spacing, glm::vec3(0.05f));
    max_probes = std::min(max_probes, kMaxProbes);
    auto counts_for = [&](const glm::vec3& s) {
        return glm::uvec3(glm::max(glm::vec3(2.0f), glm::ceil(extent / s - 1e-4f) + 1.0f));
    };
    glm::uvec3 c = counts_for(step);
    for (int i = 0; i < 64 && static_cast<std::uint64_t>(c.x) * c.y * c.z > max_probes; ++i) {
        step *= 1.1f;
        c = counts_for(step);
    }
    if (static_cast<std::uint64_t>(c.x) * c.y * c.z > max_probes) return g;
    g.origin = min;
    g.counts = c;
    g.spacing = extent / glm::vec3(c - 1u);
    return g;
}

std::uint32_t probe_index(const GridLayout& g, const glm::uvec3& c) {
    return c.x + g.counts.x * (c.y + g.counts.y * c.z);
}

glm::uvec3 probe_coord(const GridLayout& g, std::uint32_t index) {
    const std::uint32_t plane = g.counts.x * g.counts.y;
    return {index % g.counts.x, (index % plane) / g.counts.x, index / plane};
}

glm::vec3 probe_position(const GridLayout& g, const glm::uvec3& c) { return g.origin + glm::vec3(c) * g.spacing; }

Cell cell_of(const GridLayout& g, const glm::vec3& p) {
    Cell cell;
    if (g.count() == 0) return cell;
    const glm::vec3 local = (p - g.origin) / g.spacing;
    const glm::vec3 last = glm::vec3(g.counts - 2u);
    const glm::vec3 base = glm::clamp(glm::floor(local), glm::vec3(0.0f), last);
    cell.base = glm::uvec3(base);
    cell.alpha = glm::clamp(local - base, glm::vec3(0.0f), glm::vec3(1.0f));
    return cell;
}

float volume_weight(const GridLayout& g, const glm::vec3& p, float fade) {
    if (g.count() == 0) return 0.0f;
    const glm::vec3 lo = p - g.extent_min();
    const glm::vec3 hi = g.extent_max() - p;
    const float d = std::min({lo.x, lo.y, lo.z, hi.x, hi.y, hi.z});
    if (fade <= 0.0f) return d >= 0.0f ? 1.0f : 0.0f;
    return std::clamp(1.0f + d / fade, 0.0f, 1.0f);
}

AtlasLayout make_atlas(std::uint32_t probe_count) {
    AtlasLayout a;
    if (probe_count == 0) return a;
    // Roughly square in texels: columns * 16 against rows * (8 + 16).
    a.columns = std::max(1u, static_cast<std::uint32_t>(std::ceil(std::sqrt(probe_count * 1.5))));
    a.rows = (probe_count + a.columns - 1) / a.columns;
    a.width = a.columns * kDepthTile;
    a.depth_y = a.rows * kIrradianceTile;
    a.data_y = a.depth_y + a.rows * kDepthTile;
    const std::uint32_t data_rows = (probe_count + a.width - 1) / a.width;
    a.height = a.data_y + data_rows;
    return a;
}

glm::uvec2 irradiance_tile(const AtlasLayout& a, std::uint32_t probe) {
    return {(probe % a.columns) * kIrradianceTile, (probe / a.columns) * kIrradianceTile};
}

glm::uvec2 depth_tile(const AtlasLayout& a, std::uint32_t probe) {
    return {(probe % a.columns) * kDepthTile, a.depth_y + (probe / a.columns) * kDepthTile};
}

glm::uvec2 data_texel(const AtlasLayout& a, std::uint32_t probe) {
    return {probe % a.width, a.data_y + probe / a.width};
}

glm::vec2 oct_encode(const glm::vec3& n) {
    const float l1 = std::abs(n.x) + std::abs(n.y) + std::abs(n.z);
    glm::vec2 p = glm::vec2(n.x, n.y) / std::max(l1, 1e-20f);
    if (n.z < 0.0f) {
        p = glm::vec2((1.0f - std::abs(p.y)) * sign_not_zero(p.x), (1.0f - std::abs(p.x)) * sign_not_zero(p.y));
    }
    return p;
}

glm::vec3 oct_decode(const glm::vec2& e) {
    glm::vec3 n(e.x, e.y, 1.0f - std::abs(e.x) - std::abs(e.y));
    if (n.z < 0.0f) {
        const float x = (1.0f - std::abs(n.y)) * sign_not_zero(n.x);
        const float y = (1.0f - std::abs(n.x)) * sign_not_zero(n.y);
        n.x = x;
        n.y = y;
    }
    return glm::normalize(n);
}

glm::vec3 oct_texel_direction(std::uint32_t i, std::uint32_t j, std::uint32_t n) {
    const glm::vec2 uv = (glm::vec2(static_cast<float>(i), static_cast<float>(j)) + 0.5f) / static_cast<float>(n);
    return oct_decode(uv * 2.0f - 1.0f);
}

std::uint32_t border_copies(std::uint32_t i, std::uint32_t j, std::uint32_t n, std::array<glm::uvec2, 3>& out) {
    std::uint32_t k = 0;
    // Edges: the octahedral map folds each edge onto itself, mirrored.
    if (j == 0) out[k++] = {n - i, 0u};
    if (j == n - 1) out[k++] = {n - i, n + 1};
    if (i == 0) out[k++] = {0u, n - j};
    if (i == n - 1) out[k++] = {n + 1, n - j};
    // Corners of the tile repeat the opposite interior corner.
    if (k < 3 && i == n - 1 && j == n - 1) out[k++] = {0u, 0u};
    if (k < 3 && i == 0 && j == n - 1) out[k++] = {n + 1, 0u};
    if (k < 3 && i == n - 1 && j == 0) out[k++] = {0u, n + 1};
    if (k < 3 && i == 0 && j == 0) out[k++] = {n + 1, n + 1};
    return k;
}

glm::vec3 spherical_fibonacci(std::uint32_t i, std::uint32_t n) {
    const float golden = (std::sqrt(5.0f) - 1.0f) * 0.5f;  // 1 / phi
    const float fi = static_cast<float>(i);
    float frac = fi * golden;
    frac -= std::floor(frac);
    const float phi = 2.0f * kPi * frac;
    const float z = 1.0f - (2.0f * fi + 1.0f) / static_cast<float>(n);
    const float r = std::sqrt(std::max(0.0f, 1.0f - z * z));
    return {r * std::cos(phi), r * std::sin(phi), z};
}

glm::mat3 random_rotation(float u1, float u2, float u3) {
    const float a = std::sqrt(1.0f - u1), b = std::sqrt(u1);
    const float t1 = 2.0f * kPi * u2, t2 = 2.0f * kPi * u3;
    const float x = a * std::sin(t1), y = a * std::cos(t1), z = b * std::sin(t2), w = b * std::cos(t2);
    // Rows of the rotation matrix of the unit quaternion (x, y, z, w); glm is column-major.
    const glm::mat3 rows(1.0f - 2.0f * (y * y + z * z), 2.0f * (x * y - z * w), 2.0f * (x * z + y * w),
                         2.0f * (x * y + z * w), 1.0f - 2.0f * (x * x + z * z), 2.0f * (y * z - x * w),
                         2.0f * (x * z - y * w), 2.0f * (y * z + x * w), 1.0f - 2.0f * (x * x + y * y));
    return glm::transpose(rows);
}

UpdateRange UpdateSchedule::next(std::uint32_t budget) {
    UpdateRange r;
    if (total_ == 0 || budget == 0) return r;
    r.first = next_;
    r.count = std::min(budget, total_);
    next_ = (next_ + r.count) % total_;
    return r;
}

std::uint32_t UpdateSchedule::frames_per_sweep(std::uint32_t budget) const {
    if (total_ == 0 || budget == 0) return 0;
    return (total_ + budget - 1) / budget;
}

std::uint32_t automatic_budget(std::uint32_t probe_count, std::uint32_t rays_per_probe) {
    if (probe_count == 0) return 0;
    const std::uint32_t by_rays = kAutoRaysPerFrame / std::max(rays_per_probe, 1u);
    return std::min(probe_count, std::max(kAutoMinProbes, by_rays));
}

float box_influence(const glm::vec3& p, const glm::vec3& box_min, const glm::vec3& box_max, float fade) {
    const glm::vec3 lo = p - box_min, hi = box_max - p;
    const float d = std::min({lo.x, lo.y, lo.z, hi.x, hi.y, hi.z});
    if (d <= 0.0f) return 0.0f;
    if (fade <= 0.0f) return 1.0f;
    return std::clamp(d / fade, 0.0f, 1.0f);
}

glm::vec3 box_project(const glm::vec3& p, const glm::vec3& r, const glm::vec3& box_min, const glm::vec3& box_max,
                      const glm::vec3& capture) {
    if (glm::any(glm::lessThan(p, box_min)) || glm::any(glm::greaterThan(p, box_max))) return r;
    // Distance along r to the box's far faces (the ray starts inside).
    const glm::vec3 inv = 1.0f / glm::max(glm::abs(r), glm::vec3(1e-6f)) * glm::sign(r + glm::vec3(1e-12f));
    const glm::vec3 t_max = glm::max((box_max - p) * inv, (box_min - p) * inv);
    const float t = std::min({t_max.x, t_max.y, t_max.z});
    const glm::vec3 hit = p + r * t;
    const glm::vec3 d = hit - capture;
    const float len = glm::length(d);
    return len > 1e-6f ? d / len : r;
}

void blend_order(std::span<const BlendProbe> probes, std::span<std::uint32_t> order) {
    const std::size_t n = std::min(probes.size(), order.size());
    for (std::size_t i = 0; i < n; ++i) order[i] = static_cast<std::uint32_t>(i);
    auto volume = [&](std::uint32_t i) {
        const glm::vec3 e = glm::max(probes[i].box_max - probes[i].box_min, glm::vec3(0.0f));
        return e.x * e.y * e.z;
    };
    std::stable_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(n), [&](std::uint32_t a, std::uint32_t b) {
        if (probes[a].priority != probes[b].priority) return probes[a].priority > probes[b].priority;
        return volume(a) < volume(b);
    });
}

float blend_weights(std::span<const BlendProbe> probes, std::span<const std::uint32_t> order, const glm::vec3& p,
                    std::span<float> weights) {
    float remaining = 1.0f;
    for (std::size_t k = 0; k < order.size() && k < weights.size(); ++k) {
        const BlendProbe& b = probes[order[k]];
        const float w = box_influence(p, b.box_min, b.box_max, b.fade) * remaining;
        weights[k] = w;
        remaining -= w;
    }
    return remaining;
}

void volume_blend_order(std::span<const BlendVolume> volumes, std::span<std::uint32_t> order) {
    const std::size_t n = std::min(volumes.size(), order.size());
    for (std::size_t i = 0; i < n; ++i) order[i] = static_cast<std::uint32_t>(i);
    auto size = [&](std::uint32_t i) {
        const glm::vec3 e = volumes[i].grid.extent_max() - volumes[i].grid.extent_min();
        return e.x * e.y * e.z;
    };
    std::stable_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(n), [&](std::uint32_t a, std::uint32_t b) {
        if (volumes[a].priority != volumes[b].priority) return volumes[a].priority > volumes[b].priority;
        return size(a) < size(b);
    });
}

float volume_blend_weights(std::span<const BlendVolume> volumes, std::span<const std::uint32_t> order,
                           const glm::vec3& p, std::span<float> weights) {
    float remaining = 1.0f;
    for (std::size_t k = 0; k < order.size() && k < weights.size(); ++k) {
        const BlendVolume& v = volumes[order[k]];
        const float w = v.usable ? volume_weight(v.grid, p, v.fade) * remaining : 0.0f;
        weights[k] = w;
        remaining -= w;
    }
    return remaining;
}

// ---- Volumes that follow a point ------------------------------------------------------------------

glm::ivec3 follow_anchor(const glm::vec3& target, const glm::vec3& spacing, const glm::uvec3& counts,
                         const glm::ivec3& previous, bool have_previous, float hysteresis) {
    glm::ivec3 a = previous;
    for (int k = 0; k < 3; ++k) {
        const float s = std::max(spacing[k], 1e-4f);
        const float half = 0.5f * static_cast<float>(std::max(counts[k], 1u) - 1u);
        // The anchor (lattice coordinate of probe 0) that would put the grid's centre on the target.
        const float want = target[k] / s - half;
        const auto nearest = static_cast<std::int32_t>(std::floor(want + 0.5f));
        if (!have_previous || std::abs(want - static_cast<float>(previous[k])) > 0.5f + std::max(hysteresis, 0.0f)) {
            a[k] = nearest;
        }
    }
    return a;
}

glm::uvec3 scroll_of(const glm::ivec3& anchor, const glm::uvec3& counts) {
    glm::uvec3 s{0u};
    for (int k = 0; k < 3; ++k) {
        const auto c = static_cast<std::int64_t>(std::max(counts[k], 1u));
        s[k] = static_cast<std::uint32_t>(((anchor[k] % c) + c) % c);
    }
    return s;
}

glm::uvec3 storage_coord(const glm::uvec3& scroll, const glm::uvec3& counts, const glm::uvec3& logical) {
    return (logical + scroll) % glm::max(counts, glm::uvec3(1u));
}

glm::uvec3 logical_coord(const glm::uvec3& scroll, const glm::uvec3& counts, const glm::uvec3& storage) {
    const glm::uvec3 c = glm::max(counts, glm::uvec3(1u));
    return (storage + c - scroll % c) % c;
}

EnteringLayers entering_layers(const glm::ivec3& from, const glm::ivec3& to, const glm::uvec3& counts) {
    EnteringLayers e;
    for (std::uint32_t k = 0; k < 3; ++k) {
        const std::int64_t d = std::int64_t{to[k]} - from[k];
        if (d == 0) continue;
        const auto c = static_cast<std::int64_t>(counts[k]);
        if (std::abs(d) >= c) {
            e = {};
            e.everything = true;
            return e;
        }
        Slab& s = e.slabs[e.count++];
        s.axis = k;
        s.layers = static_cast<std::uint32_t>(std::abs(d));
        // Moving up: the last |d| layers of the new grid are new; moving down: its first |d|.
        s.first = static_cast<std::int32_t>(d > 0 ? to[k] + c - d : to[k]);
    }
    return e;
}

namespace {
// The two axes other than `axis`, lower first.
void other_axes(std::uint32_t axis, std::uint32_t& low, std::uint32_t& high) {
    low = axis == 0 ? 1u : 0u;
    high = axis == 2 ? 1u : 2u;
}
}  // namespace

std::uint32_t slab_probes(const Slab& s, const glm::ivec3& anchor, const glm::uvec3& counts) {
    const std::int64_t lo = std::max<std::int64_t>(s.first, anchor[s.axis]);
    const std::int64_t hi = std::min<std::int64_t>(std::int64_t{s.first} + s.layers,
                                                   std::int64_t{anchor[s.axis]} + counts[s.axis]);
    if (hi <= lo) return 0;
    std::uint32_t low = 0, high = 0;
    other_axes(s.axis, low, high);
    return static_cast<std::uint32_t>(hi - lo) * counts[low] * counts[high];
}

glm::uvec3 slab_probe(const Slab& s, const glm::ivec3& anchor, const glm::uvec3& counts, std::uint32_t i) {
    std::uint32_t low = 0, high = 0;
    other_axes(s.axis, low, high);
    const std::uint32_t plane = counts[low] * counts[high];
    const std::int64_t lo = std::max<std::int64_t>(s.first, anchor[s.axis]);
    glm::uvec3 c{0u};
    c[s.axis] = static_cast<std::uint32_t>(lo - anchor[s.axis]) + i / plane;
    const std::uint32_t r = i % plane;
    c[low] = r % counts[low];
    c[high] = r / counts[low];
    return c;
}

}  // namespace engine::probes
