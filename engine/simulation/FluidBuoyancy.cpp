#include "simulation/FluidBuoyancy.h"

#include <algorithm>
#include <cmath>

#include <glm/gtc/quaternion.hpp>

namespace engine::fluid {
namespace {

constexpr float kPi = 3.14159265358979f;

// Half extents of the shape's local box.
glm::vec3 local_half(const CollisionShape& s) {
    switch (s.type) {
        case ShapeType::Sphere:
            return glm::vec3(s.size.x);
        case ShapeType::Capsule:
            return glm::vec3(s.size.x, s.size.y + s.size.x, s.size.x);
        default:
            return s.size;
    }
}

}  // namespace

float shape_volume(const CollisionShape& s) {
    switch (s.type) {
        case ShapeType::Sphere:
            return 4.0f / 3.0f * kPi * s.size.x * s.size.x * s.size.x;
        case ShapeType::Capsule:
            return kPi * s.size.x * s.size.x * (2.0f * s.size.y + 4.0f / 3.0f * s.size.x);
        default:
            return 8.0f * s.size.x * s.size.y * s.size.z;
    }
}

BodyBounds shape_bounds(const CollisionShape& s) {
    const glm::mat3 r = glm::mat3_cast(s.rotation);
    glm::vec3 half(0.0f);
    switch (s.type) {
        case ShapeType::Sphere:
            half = glm::vec3(s.size.x);
            break;
        case ShapeType::Capsule:
            half = glm::vec3(s.size.x) + glm::abs(r[1]) * s.size.y;
            break;
        default:
            half = glm::abs(r[0]) * s.size.x + glm::abs(r[1]) * s.size.y + glm::abs(r[2]) * s.size.z;
            break;
    }
    return {s.position - half, s.position + half};
}

float column_water_share(const FluidFeedback& fb, std::uint32_t ix, std::uint32_t iz, float y0, float y1) {
    const glm::uvec3 d = fb.occupancy_dims;
    if (ix >= d.x || iz >= d.z || !(y1 > y0)) return 0.0f;
    const float c = fb.occupancy_cell;
    const float base = fb.occupancy_origin.y;
    const int j0 = std::max(static_cast<int>(std::floor((y0 - base) / c)), 0);
    const int j1 = std::min(static_cast<int>(std::floor((y1 - base) / c)), static_cast<int>(d.y) - 1);
    float wet = 0.0f;
    for (int j = j0; j <= j1; ++j) {
        const float f = fb.occupancy[(static_cast<std::size_t>(iz) * d.y + static_cast<std::size_t>(j)) * d.x + ix];
        if (f <= 0.0f) continue;
        const float bottom = base + static_cast<float>(j) * c;
        // A partly filled cell's water lies at its bottom; a cell with more than its volume of
        // particles holds compressed water (the solver's hydrostatic compression, a few percent at
        // the bottom of a pool), which weighs more: its share counts the extra mass.
        const float top = bottom + std::min(f, 1.0f) * c;
        wet += std::max(0.0f, std::min(top, y1) - std::max(bottom, y0)) * std::max(f, 1.0f);
    }
    return std::max(wet / (y1 - y0), 0.0f);
}

BuoyancyResult body_buoyancy(const FluidFeedback& fb, const BuoyancyInput& in, std::vector<PointForce>& out) {
    out.clear();
    BuoyancyResult res;
    const glm::uvec3 d = fb.occupancy_dims;
    if (!fb.valid || d.x == 0 || d.y == 0 || d.z == 0 || fb.occupancy.size() != std::size_t{d.x} * d.y * d.z ||
        !(fb.occupancy_cell > 0.0f)) {
        return res;
    }
    const float c = fb.occupancy_cell;
    const glm::vec3 o = fb.occupancy_origin;
    // The hole: the body's footprint widened by a particle spacing (particles stay a radius off
    // its surface), in occupancy columns.
    const BodyBounds b = shape_bounds(in.shape);
    auto column = [&](float v, float origin, std::uint32_t n) {
        return std::clamp(static_cast<int>(std::floor((v - origin) / c)), -1, static_cast<int>(n));
    };
    const int i0 = column(b.min.x - in.spacing, o.x, d.x), i1 = column(b.max.x + in.spacing, o.x, d.x);
    const int k0 = column(b.min.z - in.spacing, o.z, d.z), k1 = column(b.max.z + in.spacing, o.z, d.z);
    if (i1 < 0 || k1 < 0 || i0 >= static_cast<int>(d.x) || k0 >= static_cast<int>(d.z)) return res;  // outside the domain
    // The ring: columns one cell outside the hole, inside the grid.
    struct Ring {
        float x, z;
        std::uint32_t ix, iz;
    };
    Ring ring[64];
    std::uint32_t rn = 0;
    for (int k = k0 - 1; k <= k1 + 1; ++k) {
        for (int i = i0 - 1; i <= i1 + 1; ++i) {
            if (i >= i0 && i <= i1 && k >= k0 && k <= k1) continue;
            if (i < 0 || k < 0 || i >= static_cast<int>(d.x) || k >= static_cast<int>(d.z) || rn == 64) continue;
            ring[rn++] = {o.x + (static_cast<float>(i) + 0.5f) * c, o.z + (static_cast<float>(k) + 0.5f) * c,
                          static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(k)};
        }
    }
    res.ring_columns = rn;
    if (rn == 0) return res;

    // The water's velocity around the body: the water columns (finer) between the hole and the
    // ring's outer edge, weighted by their particles.
    if (fb.columns_x > 0 && fb.columns.size() == std::size_t{fb.columns_x} * fb.columns_z) {
        const glm::vec2 lo(o.x + static_cast<float>(i0) * c, o.z + static_cast<float>(k0) * c);
        const glm::vec2 hi(o.x + static_cast<float>(i1 + 1) * c, o.z + static_cast<float>(k1 + 1) * c);
        glm::vec3 sum(0.0f);
        float n = 0.0f;
        for (std::uint32_t z = 0; z < fb.columns_z; ++z) {
            const float cz = fb.column_origin.y + (static_cast<float>(z) + 0.5f) * fb.column_cell;
            if (cz < lo.y - c || cz > hi.y + c) continue;
            for (std::uint32_t x = 0; x < fb.columns_x; ++x) {
                const float cx = fb.column_origin.x + (static_cast<float>(x) + 0.5f) * fb.column_cell;
                if (cx < lo.x - c || cx > hi.x + c) continue;
                if (cx > lo.x && cx < hi.x && cz > lo.y && cz < hi.y) continue;  // the hole
                const WaterColumn& w = fb.columns[std::size_t{z} * fb.columns_x + x];
                sum += static_cast<float>(w.count) * w.velocity;
                n += static_cast<float>(w.count);
            }
        }
        if (n > 0.0f) res.water_velocity = sum / n;
    }

    // The shape's samples.
    const CollisionShape& s = in.shape;
    const glm::mat3 rot = glm::mat3_cast(s.rotation);
    const glm::vec3 half = local_half(s);
    constexpr std::uint32_t n = kBuoyancySamples;
    const glm::vec3 cell = 2.0f * half / static_cast<float>(n);
    const float hs = 0.5f * (std::abs(rot[0].y) * cell.x + std::abs(rot[1].y) * cell.y + std::abs(rot[2].y) * cell.z);
    if (!(hs > 0.0f)) return res;
    glm::vec3 points[n * n * n];
    std::uint32_t inside = 0;
    for (std::uint32_t k = 0; k < n; ++k) {
        for (std::uint32_t j = 0; j < n; ++j) {
            for (std::uint32_t i = 0; i < n; ++i) {
                const glm::vec3 local =
                    -half + (glm::vec3(static_cast<float>(i), static_cast<float>(j), static_cast<float>(k)) + 0.5f) * cell;
                const glm::vec3 p = s.position + rot * local;
                glm::vec3 normal;
                if (shape_distance(s, p, normal) < 0.0f) points[inside++] = p;
            }
        }
    }
    if (inside == 0) return res;
    const float sample_volume = shape_volume(s) / static_cast<float>(inside);
    float submerged = 0.0f;
    for (std::uint32_t q = 0; q < inside; ++q) {
        const glm::vec3& p = points[q];
        float wsum = 0.0f, share = 0.0f;
        for (std::uint32_t r = 0; r < rn; ++r) {
            const float dx = ring[r].x - p.x, dz = ring[r].z - p.z;
            const float w = 1.0f / (dx * dx + dz * dz + 0.25f * c * c);
            share += w * column_water_share(fb, ring[r].ix, ring[r].iz, p.y - hs, p.y + hs);
            wsum += w;
        }
        share /= wsum;
        if (share <= 0.0f) continue;
        submerged += share;
        const glm::vec3 at = p + glm::vec3(0.0f, (share - 1.0f) * hs, 0.0f);  // middle of the submerged part
        const float displaced = in.fluid_density * sample_volume * share;      // kg of water
        const glm::vec3 point_velocity = in.velocity + glm::cross(in.angular_velocity, at - in.center_of_mass);
        glm::vec3 force(0.0f, displaced * in.gravity, 0.0f);
        force -= displaced * in.drag * (point_velocity - res.water_velocity);
        out.push_back({at, force});
    }
    res.submerged = submerged / static_cast<float>(inside);
    return res;
}

}  // namespace engine::fluid
