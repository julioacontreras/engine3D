#pragma once

// Cascaded shadow map setup for a directional light. Pure math (glm), no GPU code.
//
// Stability (no shimmering when the camera moves or turns):
// - Each cascade covers the bounding sphere of its view-frustum slice. The sphere's
//   radius depends only on the split distances, field of view and aspect ratio, so the
//   cascade's world-space size never changes as the camera rotates.
// - The light's view basis depends only on the light direction (rotation about the
//   world origin), and the sphere center is snapped to whole shadow-map texels in that
//   basis, so the shadow map grid stays fixed in world space as the camera translates.
// - The depth range covers the whole scene's bounds, so casters outside the view still
//   cast into it.
// Projections are orthographic with reverse Z (depth 1 nearest the light, 0 farthest).

#include <array>
#include <cstdint>

#include <glm/glm.hpp>

namespace engine {

inline constexpr std::uint32_t kShadowCascades = 4;

struct CascadeSettings {
    float max_distance = 50.0f;  // view distance covered by the last cascade
    float split_lambda = 0.75f;  // 0 = uniform splits, 1 = logarithmic
    float first_split_near = 0.1f;  // near plane used for the split scheme
    std::uint32_t resolution = 2048;
    // Scale on each cascade's bounding-sphere radius. A cascade that is not re-rendered every
    // frame (Renderer: far cascades on alternate frames) keeps its previous matrix while the
    // camera moves on; a few percent of margin keeps the moved view slice inside it.
    std::array<float, 4> radius_scale{1.0f, 1.0f, 1.0f, 1.0f};
};

struct CascadeView {
    glm::vec3 position{0.0f};  // camera position
    glm::vec3 forward{0.0f, 0.0f, -1.0f};
    float fov_y = 0.785f;  // radians
    float aspect = 1.0f;
};

struct CascadeSetup {
    std::array<glm::mat4, kShadowCascades> view_proj{};
    std::array<float, kShadowCascades> split_far{};    // view-space distance
    std::array<float, kShadowCascades> texel_world{};  // world size of one shadow texel
    std::array<glm::vec3, kShadowCascades> center{};
    std::array<float, kShadowCascades> radius{};
    glm::mat3 light_basis{1.0f};  // world -> light space rotation
};

// Split distances of the practical split scheme (Zhang et al. 2006).
std::array<float, kShadowCascades> cascade_splits(const CascadeSettings& settings);

// `light_direction` = the direction light travels (normalized).
CascadeSetup compute_cascades(const CascadeView& view, const glm::vec3& light_direction, const glm::vec3& scene_min,
                              const glm::vec3& scene_max, const CascadeSettings& settings);

// True when a world-space box can cast into cascade `index` (light-space xy overlap).
bool cascade_overlaps(const CascadeSetup& setup, std::uint32_t index, const glm::vec3& box_min,
                      const glm::vec3& box_max);

}  // namespace engine
