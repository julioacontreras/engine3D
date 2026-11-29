#include "rendering/ShadowCascades.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace engine {

std::array<float, kShadowCascades> cascade_splits(const CascadeSettings& s) {
    std::array<float, kShadowCascades> out{};
    const float n = std::max(s.first_split_near, 1e-3f);
    const float f = std::max(s.max_distance, n * 2.0f);
    for (std::uint32_t i = 0; i < kShadowCascades; ++i) {
        const float p = static_cast<float>(i + 1) / static_cast<float>(kShadowCascades);
        const float log_split = n * std::pow(f / n, p);
        const float uniform_split = n + (f - n) * p;
        out[i] = s.split_lambda * log_split + (1.0f - s.split_lambda) * uniform_split;
    }
    return out;
}

namespace {

glm::mat3 light_basis(const glm::vec3& dir) {
    // Rows: light-space x, y, z (z points back toward the light, so the light looks
    // down -z like a camera).
    const glm::vec3 z = -dir;
    const glm::vec3 up = std::abs(dir.y) > 0.99f ? glm::vec3(0.0f, 0.0f, 1.0f) : glm::vec3(0.0f, 1.0f, 0.0f);
    const glm::vec3 x = glm::normalize(glm::cross(up, z));
    const glm::vec3 y = glm::cross(z, x);
    return glm::transpose(glm::mat3(x, y, z));  // world -> light
}

}  // namespace

CascadeSetup compute_cascades(const CascadeView& view, const glm::vec3& light_direction, const glm::vec3& scene_min,
                              const glm::vec3& scene_max, const CascadeSettings& settings) {
    CascadeSetup out;
    out.split_far = cascade_splits(settings);
    out.light_basis = light_basis(glm::normalize(light_direction));
    const glm::mat3& L = out.light_basis;

    // Scene depth range in light space (z grows toward the light).
    float scene_zmin = std::numeric_limits<float>::max(), scene_zmax = std::numeric_limits<float>::lowest();
    for (int i = 0; i < 8; ++i) {
        const glm::vec3 corner((i & 1) ? scene_max.x : scene_min.x, (i & 2) ? scene_max.y : scene_min.y,
                               (i & 4) ? scene_max.z : scene_min.z);
        const float z = (L * corner).z;
        scene_zmin = std::min(scene_zmin, z);
        scene_zmax = std::max(scene_zmax, z);
    }

    const float tan_half = std::tan(view.fov_y * 0.5f);
    const float k2 = tan_half * tan_half * (1.0f + view.aspect * view.aspect);  // (corner radius / depth)^2
    const glm::vec3 forward = glm::normalize(view.forward);
    const float res = static_cast<float>(std::max(settings.resolution, 1u));

    float near_d = 0.0f;
    for (std::uint32_t c = 0; c < kShadowCascades; ++c) {
        const float n = near_d, f = out.split_far[c];
        near_d = f;
        // Smallest sphere around the frustum slice [n, f]: its center is on the view axis.
        float zc = 0.5f * (1.0f + k2) * (f + n);
        float radius;
        if (zc >= f) {
            zc = f;
            radius = f * std::sqrt(k2);
        } else {
            radius = std::sqrt((f - zc) * (f - zc) + f * f * k2);
        }
        radius *= settings.radius_scale[c];
        radius = std::ceil(radius * 16.0f) / 16.0f;  // no float jitter between frames
        const float texel = 2.0f * radius / res;

        glm::vec3 center_ls = L * (view.position + forward * zc);
        center_ls.x = std::floor(center_ls.x / texel) * texel;
        center_ls.y = std::floor(center_ls.y / texel) * texel;

        // Depth range: the sphere plus everything in the scene that can cast into it.
        const float zmax = std::max(center_ls.z + radius, scene_zmax) + texel;
        const float zmin = std::min(center_ls.z - radius, scene_zmin) - texel;

        // Orthographic, reverse Z: z = zmax -> depth 1, z = zmin -> depth 0.
        glm::mat4 proj(1.0f);
        proj[0][0] = 1.0f / radius;
        proj[1][1] = 1.0f / radius;
        proj[2][2] = 1.0f / (zmax - zmin);
        proj[3][0] = -center_ls.x / radius;
        proj[3][1] = -center_ls.y / radius;
        proj[3][2] = -zmin / (zmax - zmin);
        out.view_proj[c] = proj * glm::mat4(L);
        out.texel_world[c] = texel;
        out.center[c] = glm::transpose(L) * center_ls;
        out.radius[c] = radius;
    }
    return out;
}

bool cascade_overlaps(const CascadeSetup& setup, std::uint32_t index, const glm::vec3& box_min,
                      const glm::vec3& box_max) {
    const glm::mat3& L = setup.light_basis;
    const glm::vec3 c = L * (0.5f * (box_min + box_max));
    const glm::vec3 e = 0.5f * (box_max - box_min);
    // Light-space extents of the box (|L| * e).
    const float ex = std::abs(L[0][0]) * e.x + std::abs(L[1][0]) * e.y + std::abs(L[2][0]) * e.z;
    const float ey = std::abs(L[0][1]) * e.x + std::abs(L[1][1]) * e.y + std::abs(L[2][1]) * e.z;
    const glm::vec3 sc = L * setup.center[index];
    const float r = setup.radius[index];
    return std::abs(c.x - sc.x) <= ex + r && std::abs(c.y - sc.y) <= ey + r;
}

}  // namespace engine
