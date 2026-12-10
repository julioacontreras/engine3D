#include "runtime/VegetationColliderPool.h"

#include <algorithm>
#include <cmath>
#include <string>

#include <glm/geometric.hpp>

#include "core/Log.h"
#include "physics/PhysicsWorld.h"

namespace engine {

namespace {

constexpr std::uint32_t kNone = ~0u;
// Capsule sizes are rounded to these steps so a handful of cooked shapes serve every trunk.
constexpr float kRadiusStep = 0.02f;  // m
constexpr float kHeightStep = 0.1f;   // m

}  // namespace

const CookedShapeRef& VegetationColliderPool::shape_for(const CapsulePlacement& c) {
    const auto r = static_cast<std::uint32_t>(std::max(std::lround(c.radius / kRadiusStep), 1l));
    const auto h = static_cast<std::uint32_t>(std::max(std::lround(c.height / kHeightStep), 1l));
    const std::uint64_t key = (std::uint64_t{r} << 32) | h;
    auto it = shapes_.find(key);
    if (it != shapes_.end()) return it->second;
    CapsulePlacement unit;
    unit.base = glm::vec3(0.0f);
    unit.radius = static_cast<float>(r) * kRadiusStep;
    unit.height = std::max(static_cast<float>(h) * kHeightStep, 2.0f * unit.radius + 0.01f);
    std::string error;
    CookedShapeRef shape = cook_capsule_compound(std::span<const CapsulePlacement>(&unit, 1), error);
    if (!shape) ENGINE_LOG_ERROR("Vegetation trunk pool: {}", error);
    return shapes_.emplace(key, std::move(shape)).first->second;
}

void VegetationColliderPool::start(PhysicsWorld& world, const SceneVegetation::Build& build, std::uint64_t owner,
                                   float friction) {
    stop(&world);
    if (!build.trunks.enabled || build.trunk_cells.trunks.empty()) return;
    build_ = &build;
    distance_ = build.trunks.distance;
    const std::uint32_t budget = build.trunks.budget;
    bodies_.reserve(budget);
    assigned_.assign(budget, kNone);
    keep_.assign(budget, 0);
    const CookedShapeRef& first = shape_for(build.trunk_cells.trunks.front());
    if (!first) return;
    for (std::uint32_t i = 0; i < budget; ++i) {
        BodyDesc d;
        d.type = RigidBodyType::Static;
        d.user_data = owner;
        d.material = {friction, 0.0f};
        d.layer = kLayerStatic;
        d.shape.type = ShapeType::Cooked;
        d.shape.cooked = first;
        d.add_to_world = false;
        std::string error;
        const BodyId id = world.create_body(d, error);
        if (!id.valid()) {
            ENGINE_LOG_ERROR("Vegetation trunk pool: {}", error);
            break;
        }
        bodies_.push_back(id);
    }
    assigned_.resize(bodies_.size());
    keep_.resize(bodies_.size());
    last_points_.clear();
}

void VegetationColliderPool::stop(PhysicsWorld* world) {
    if (world != nullptr) {
        for (BodyId id : bodies_) world->destroy_body(id);
    }
    bodies_.clear();
    assigned_.clear();
    last_points_.clear();
    build_ = nullptr;
}

std::uint32_t VegetationColliderPool::in_world() const {
    return static_cast<std::uint32_t>(std::count_if(assigned_.begin(), assigned_.end(), [](std::uint32_t a) { return a != kNone; }));
}

void VegetationColliderPool::update(PhysicsWorld& world, std::span<const glm::vec3> points) {
    if (bodies_.empty() || build_ == nullptr) return;
    // Recompute only when something moved enough.
    bool refresh = points.size() != last_points_.size();
    for (std::size_t i = 0; !refresh && i < points.size(); ++i) {
        refresh = glm::length(points[i] - last_points_[i]) > kRefreshDistance;
    }
    if (!refresh) return;
    last_points_.assign(points.begin(), points.end());

    // Candidates: every trunk within the distance of a point, by its nearest point's distance.
    const SceneVegetation::Build::TrunkCells& tc = build_->trunk_cells;
    candidates_.clear();
    const float r2 = distance_ * distance_;
    const int reach = static_cast<int>(std::ceil(distance_ / SceneVegetation::kPoolCell));
    for (const glm::vec3& p : points) {
        const glm::ivec2 c(static_cast<int>(std::floor(p.x / SceneVegetation::kPoolCell)),
                           static_cast<int>(std::floor(p.z / SceneVegetation::kPoolCell)));
        for (int z = c.y - reach; z <= c.y + reach; ++z) {
            if (z < tc.first.y || z >= tc.first.y + tc.count.y) continue;
            for (int x = c.x - reach; x <= c.x + reach; ++x) {
                if (x < tc.first.x || x >= tc.first.x + tc.count.x) continue;
                const std::size_t cell = static_cast<std::size_t>(z - tc.first.y) * static_cast<std::size_t>(tc.count.x) +
                                         static_cast<std::size_t>(x - tc.first.x);
                for (std::uint32_t t = tc.starts[cell]; t < tc.starts[cell + 1]; ++t) {
                    const CapsulePlacement& cap = tc.trunks[t];
                    // Horizontal distance, and vertical beyond the trunk's extent.
                    const float dy = std::max({cap.base.y - p.y, p.y - (cap.base.y + cap.height), 0.0f});
                    const float dx = cap.base.x - p.x, dz = cap.base.z - p.z;
                    const float d2 = dx * dx + dz * dz + dy * dy;
                    if (d2 <= r2) candidates_.push_back({d2, t});
                }
            }
        }
    }
    // The nearest `budget` (a trunk near two points counts once, at its smaller distance).
    std::sort(candidates_.begin(), candidates_.end());
    wanted_.clear();
    for (const auto& [d2, t] : candidates_) {
        (void)d2;
        if (wanted_.size() == bodies_.size()) break;
        if (std::find(wanted_.begin(), wanted_.end(), t) == wanted_.end()) wanted_.push_back(t);
    }
    // Keep the bodies already on a wanted trunk; free the others.
    std::fill(keep_.begin(), keep_.end(), std::uint8_t{0});
    for (std::size_t b = 0; b < bodies_.size(); ++b) {
        if (assigned_[b] == kNone) continue;
        const auto it = std::find(wanted_.begin(), wanted_.end(), assigned_[b]);
        if (it != wanted_.end()) {
            keep_[b] = 1;
            *it = kNone;  // served
        } else {
            world.set_body_in_world(bodies_[b], false);
            assigned_[b] = kNone;
        }
    }
    // Free bodies onto the trunks still unserved.
    std::size_t next = 0;
    for (std::uint32_t t : wanted_) {
        if (t == kNone) continue;
        while (next < bodies_.size() && assigned_[next] != kNone) ++next;
        if (next == bodies_.size()) break;
        const CapsulePlacement& cap = tc.trunks[t];
        const CookedShapeRef& shape = shape_for(cap);
        if (!shape) continue;
        const BodyId id = bodies_[next];
        world.set_body_shape(id, shape, 0.0f);
        world.set_transform(id, cap.base, glm::quat(1.0f, 0.0f, 0.0f, 0.0f));
        world.set_body_in_world(id, true);
        assigned_[next] = t;
        ++moves_;
    }
}

}  // namespace engine
