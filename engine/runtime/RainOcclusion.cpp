#include "runtime/RainOcclusion.h"

#include <algorithm>
#include <cmath>

#include <glm/glm.hpp>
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

std::uint32_t RainOcclusion::stale() const {
    return static_cast<std::uint32_t>(std::count(stale_.begin(), stale_.end(), std::uint8_t{1}));
}

void RainOcclusion::reset(const glm::ivec2& origin) {
    origin_ = origin;
    std::fill(heights_.begin(), heights_.end(), kOpen);
    std::fill(known_.begin(), known_.end(), std::uint8_t{0});
    std::fill(stale_.begin(), stale_.end(), std::uint8_t{0});
    cursor_ = 0;
    stale_cursor_ = 0;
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
            // known 1, stale 2 (packed so one scratch array moves both)
            scratch_known_[z * kSize + x] =
                static_cast<std::uint8_t>(known_[sz * kSize + sx] | (stale_[sz * kSize + sx] << 1));
        }
    }
    heights_.swap(scratch_);
    for (std::size_t i = 0; i < known_.size(); ++i) {
        known_[i] = scratch_known_[i] & 1u;
        stale_[i] = static_cast<std::uint8_t>(scratch_known_[i] >> 1);
    }
    origin_ = origin;
    cursor_ = 0;
    stale_cursor_ = 0;
}

void RainOcclusion::mark_stale(const glm::vec4& f) {
    const int x0 = std::max(static_cast<int>(std::floor(f.x / kCell)) - origin_.x, 0);
    const int z0 = std::max(static_cast<int>(std::floor(f.y / kCell)) - origin_.y, 0);
    const int x1 = std::min(static_cast<int>(std::floor(f.z / kCell)) - origin_.x, static_cast<int>(kSize) - 1);
    const int z1 = std::min(static_cast<int>(std::floor(f.w / kCell)) - origin_.y, static_cast<int>(kSize) - 1);
    for (int z = z0; z <= z1; ++z)
        for (int x = x0; x <= x1; ++x) {
            const std::size_t i = static_cast<std::size_t>(z) * kSize + static_cast<std::size_t>(x);
            if (known_[i] != 0) stale_[i] = 1;  // unknown cells are cast anyway
        }
}

void RainOcclusion::track_bodies(const Scene& scene, const ScenePhysics& physics) {
    const auto& reg = scene.registry();
    const PhysicsWorld& world = physics.world();
    ++generation_;
    if (generation_ == 0) generation_ = 1;
    for (auto [e, pb] : reg.view<const PhysicsBody>().each()) {
        if (!pb.body.valid() || pb.fixed || !pb.enabled) continue;
        if (const Collider* c = reg.try_get<Collider>(e)) {
            if (c->is_trigger) continue;
            if (c->layer != kLayerUnset && (kShelterLayers & (1u << c->layer)) == 0) continue;
        }
        // The pose the physics world holds: dynamic bodies after the last step, static and
        // kinematic ones as last synced from the entity (no physics call for those).
        glm::vec3 position;
        glm::quat rotation;
        if (pb.type == RigidBodyType::Dynamic) {
            position = pb.current_position;
            rotation = pb.current_rotation;
        } else {
            position = glm::vec3(pb.synced_world[3]);
            rotation = glm::quat_cast(glm::mat3(pb.synced_world));
        }
        auto [it, inserted] = bodies_.try_emplace(e);
        Tracked& t = it->second;
        t.seen = generation_;
        // 1 cm and about 0.1 degree: a body at rest does not cast again.
        const bool moved = inserted || glm::any(glm::greaterThan(glm::abs(position - t.position), glm::vec3(0.01f))) ||
                           std::abs(glm::dot(rotation, t.rotation)) < 0.9999985f;
        if (!moved) continue;
        PhysicsWorld::ShapeInfo info;
        if (!world.shape_info(pb.body, info)) continue;
        glm::vec2 lo(1e30f), hi(-1e30f);
        for (int k = 0; k < 8; ++k) {
            const glm::vec3 corner((k & 1) ? info.bounds_max.x : info.bounds_min.x,
                                   (k & 2) ? info.bounds_max.y : info.bounds_min.y,
                                   (k & 4) ? info.bounds_max.z : info.bounds_min.z);
            const glm::vec3 w = info.center_of_mass + info.rotation * corner;
            lo = glm::min(lo, glm::vec2(w.x, w.z));
            hi = glm::max(hi, glm::vec2(w.x, w.z));
        }
        const glm::vec4 footprint(lo, hi);
        if (!inserted) mark_stale(t.footprint);
        mark_stale(footprint);
        t.position = position;
        t.rotation = rotation;
        t.footprint = footprint;
    }
    // Bodies that went away (destroyed, taken out of the world): their cells open up.
    for (auto it = bodies_.begin(); it != bodies_.end();) {
        if (it->second.seen != generation_) {
            mark_stale(it->second.footprint);
            it = bodies_.erase(it);
        } else {
            ++it;
        }
    }
}

void RainOcclusion::update(const Scene& scene, const ScenePhysics* physics, const glm::vec3& camera, bool active,
                           std::uint32_t ray_budget) {
    if (!active || physics == nullptr) {
        if (active_) reset(origin_);
        active_ = false;
        bodies_.clear();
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
    track_bodies(scene, *physics);
    const float tan_limit = 3.0f;  // slopes beyond ~72 degrees lower the height by 3 cells at most
    std::uint32_t cast = 0;
    // Stale cells first (a shelter moved: the change is near and visible), then unknown ones.
    std::uint32_t stale_visited = 0, visited = 0;
    while (cast < ray_budget) {
        std::uint32_t i;
        if (stale_visited < kSize * kSize) {
            i = stale_cursor_;
            stale_cursor_ = (stale_cursor_ + 1) % (kSize * kSize);
            ++stale_visited;
            if (stale_[i] == 0) continue;
            stale_[i] = 0;
            ++recasts_;
        } else if (visited < kSize * kSize) {
            i = cursor_;
            cursor_ = (cursor_ + 1) % (kSize * kSize);
            ++visited;
            if (known_[i] != 0) continue;
        } else {
            break;
        }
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
