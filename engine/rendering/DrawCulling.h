#pragma once

// Per-instance draw preparation: bounding boxes, view-frustum planes and culling, the
// per-instance GPU data and the draw sort key. Pure math on glm (no RHI), header-only so
// tests can use it directly.
//
// Conventions: reverse Z (near plane at depth 1, far plane at depth 0), clip-space depth in
// [0, w], right-handed view space looking down -Z (see Camera.h).

#include <array>
#include <cmath>
#include <cstdint>

#include <glm/glm.hpp>

#include "rendering/ShaderTypes.h"

namespace engine {

struct Aabb {
    glm::vec3 min{0.0f};
    glm::vec3 max{0.0f};
};

// Axis-aligned bounds of the box [mn, mx] after transforming it by `m` (Arvo's method:
// the centre is transformed, the half extent goes through |m|).
inline Aabb transform_aabb(const glm::mat4& m, const glm::vec3& mn, const glm::vec3& mx) {
    const glm::vec3 center = glm::vec3(m * glm::vec4((mn + mx) * 0.5f, 1.0f));
    const glm::vec3 half = (mx - mn) * 0.5f;
    const glm::mat3 abs_m(glm::abs(glm::vec3(m[0])), glm::abs(glm::vec3(m[1])), glm::abs(glm::vec3(m[2])));
    const glm::vec3 extent = abs_m * half;
    return {center - extent, center + extent};
}

// Planes (ax + by + cz + d >= 0 inside) of a reverse-Z view-projection matrix: left,
// right, bottom, top, near, far. With an infinite far plane the far plane is (0, 0, 0, 1),
// which accepts everything.
using FrustumPlanes = std::array<glm::vec4, 6>;

inline FrustumPlanes frustum_planes(const glm::mat4& m) {
    const glm::vec4 r0(m[0][0], m[1][0], m[2][0], m[3][0]);
    const glm::vec4 r1(m[0][1], m[1][1], m[2][1], m[3][1]);
    const glm::vec4 r2(m[0][2], m[1][2], m[2][2], m[3][2]);
    const glm::vec4 r3(m[0][3], m[1][3], m[2][3], m[3][3]);
    // Clip space: -w <= x, y <= w; reverse Z: 0 <= z <= w (z <= w is the near plane).
    FrustumPlanes p = {r3 + r0, r3 - r0, r3 + r1, r3 - r1, r3 - r2, r2};
    for (glm::vec4& plane : p) {
        const float len = glm::length(glm::vec3(plane));
        // Infinite far plane: z_clip is the constant `near`, so the far row has no normal.
        plane = len > 1e-12f ? plane / len : glm::vec4(0.0f, 0.0f, 0.0f, 1.0f);
    }
    return p;
}

// Conservative: false only when the box is entirely outside one plane.
inline bool box_visible(const FrustumPlanes& planes, const glm::vec3& bmin, const glm::vec3& bmax) {
    for (const glm::vec4& p : planes) {
        const glm::vec3 v(p.x >= 0.0f ? bmax.x : bmin.x, p.y >= 0.0f ? bmax.y : bmin.y, p.z >= 0.0f ? bmax.z : bmin.z);
        if (p.x * v.x + p.y * v.y + p.z * v.z + p.w < 0.0f) return false;
    }
    return true;
}

// GPU data of one drawn instance. A degenerate matrix (scale 0, used by scripts to shrink
// an object away) has no inverse: its normals then use the matrix itself, which keeps them
// finite (a NaN normal would put NaN pixels into the TAA history).
inline gpu::InstanceData pack_instance(const glm::mat4& world, const glm::mat4& previous_world) {
    gpu::InstanceData d;
    d.model = world;
    d.prev_model = previous_world;
    const glm::mat3 linear(world);
    const float det = glm::determinant(linear);
    const glm::mat3 normal =
        std::isfinite(det) && std::abs(det) > 1e-12f ? glm::transpose(glm::inverse(linear)) : linear;
    d.normal_model = glm::mat4(normal);
    return d;
}

// Sort key for opaque draws: pipeline (pass kind) first, then model (vertex and index
// buffers), then material (textures), then instance. Fields: kind 4 bits, model 12 bits,
// material 24 bits, instance 24 bits.
inline std::uint64_t draw_sort_key(std::uint32_t kind, std::uint32_t model, std::uint32_t material,
                                   std::uint32_t instance) {
    return (std::uint64_t{kind & 0xFu} << 60) | (std::uint64_t{model & 0xFFFu} << 48) |
           (std::uint64_t{material & 0xFFFFFFu} << 24) | std::uint64_t{instance & 0xFFFFFFu};
}

}  // namespace engine
