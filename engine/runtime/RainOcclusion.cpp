#include "runtime/RainOcclusion.h"

#include <algorithm>
#include <cmath>

#include <glm/gtc/packing.hpp>

#include "ecs/Components.h"
#include "physics/ScenePhysics.h"
#include "scene/Scene.h"

namespace engine {

namespace {

// Everything solid but characters, triggers and debris shelters from the rain.
constexpr std::uint8_t kShelterLayers = static_cast<std::uint8_t>(
    kPhysicsAllLayers & ~((1u << kLayerCharacter) | (1u << kLayerTrigger) | (1u << 4u /* debris */)));

}  // namespace

std::uint32_t RainOcclusion::pending() const {
    return static_cast<std::uint32_t>(std::count(known_.begin(), known_.end(), std::uint8_t{0}));
}

void RainOcclusion::reset(const glm::ivec2& origin) {
    origin_ = origin;
    std::fill(heights_.begin(), heights_.end(), kOpen);
    std::fill(known_.begin(), known_.end(), std::uint8_t{0});
    cursor_ = 0;
}

void RainOcclusion::scroll(const glm::ivec2& origin) {
    const glm::ivec2 d = origin - origin_;
    if (std::abs(d.x) >= static_cast<int>(kSize) || std::abs(d.y) >= static_cast<int>(kSize)) {
        reset(origin);
        return;
    }
    scratch_.assign(kSize * kSize, kOpen);
    scratch_known_.assign(kSize * kSize, 0);
    for (int z = 0; z < static_cast<int>(kSize); ++z) {
        const int sz = z + d.y;
        if (sz < 0 || sz >= static_cast<int>(kSize)) continue;
        for (int x = 0; x < static_cast<int>(kSize); ++x) {
            const int sx = x + d.x;
            if (sx < 0 || sx >= static_cast<int>(kSize)) continue;
            scratch_[z * kSize + x] = heights_[sz * kSize + sx];
            scratch_known_[z * kSize + x] = known_[sz * kSize + sx];
        }
    }
    heights_.swap(scratch_);
    known_.swap(scratch_known_);
    origin_ = origin;
    cursor_ = 0;
}

void RainOcclusion::update(const Scene& scene, const ScenePhysics* physics, const glm::vec3& camera, bool active,
                           std::uint32_t ray_budget) {
    if (!active || physics == nullptr) {
        if (active_) reset(origin_);
        active_ = false;
        return;
    }
    const glm::ivec2 centre(static_cast<int>(std::floor(camera.x / kCell)), static_cast<int>(std::floor(camera.z / kCell)));
    const glm::ivec2 origin = centre - glm::ivec2(static_cast<int>(kSize / 2));
    if (!active_) {
        reset(origin);
    } else if (origin != origin_) {
        scroll(origin);
    }
    active_ = true;
    // The rays start above the camera: a camera that climbed far above the map's casts sees
    // its old shelters still (they do not depend on the camera's height).
    base_ = camera.y;
    const auto& reg = scene.registry();
    const float top = camera.y + kAbove;
    const float tan_limit = 3.0f;  // slopes beyond ~72 degrees lower the height by 3 cells at most
    std::uint32_t cast = 0;
    for (std::uint32_t visited = 0; visited < kSize * kSize && cast < ray_budget; ++visited) {
        const std::uint32_t i = cursor_;
        cursor_ = (cursor_ + 1) % (kSize * kSize);
        if (known_[i] != 0) continue;
        const std::uint32_t x = i % kSize, z = i / kSize;
        const glm::vec3 from((static_cast<float>(origin_.x + static_cast<int>(x)) + 0.5f) * kCell, top,
                             (static_cast<float>(origin_.y + static_cast<int>(z)) + 0.5f) * kCell);
        SceneRayHit hit;
        float h = kOpen;
        if (physics->raycast(from, glm::vec3(0.0f, -1.0f, 0.0f), kDepth, kShelterLayers, entt::null, hit)) {
            const bool terrain = hit.entity != entt::null && reg.valid(hit.entity) && reg.all_of<Terrain>(hit.entity);
            if (!terrain) {
                const float ny = std::max(std::abs(hit.normal.y), 1e-3f);
                const float slope = std::min(std::sqrt(std::max(1.0f - ny * ny, 0.0f)) / ny, tan_limit);
                h = hit.point.y - slope * kCell;
            }
        }
        heights_[i] = h;
        known_[i] = 1;
        ++cast;
    }
    rays_ += cast;
}

void RainOcclusion::fill(RenderRainOcclusion& out) const {
    out.enabled = active_;
    if (!active_) return;
    out.corner = glm::vec2(origin_) * kCell;
    out.cell = kCell;
    out.base = base_;
    for (std::size_t i = 0; i < heights_.size(); ++i) {
        const float h = heights_[i];
        // Relative to the camera: half floats keep centimetres near it. Open sky: -inf.
        out.heights[i] = h <= kOpen * 0.5f ? std::uint16_t{0xFC00u}
                                           : glm::packHalf1x16(std::clamp(h - base_, -60000.0f, 60000.0f));
    }
}

}  // namespace engine
