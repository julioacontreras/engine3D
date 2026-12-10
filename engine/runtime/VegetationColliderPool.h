#pragma once

// Pooled tree colliders (README "Vegetation", "Tree colliders"; vegetation.trunks.pool): a fixed
// number of static capsule bodies, created out of the world when the scene starts, that follow
// the cameras and characters. Each update finds the nearest trunks within the pool's distance of
// each of those points (a grid of SceneVegetation::kPoolCell cells), keeps the bodies already on
// one of them, takes the others out of the world, and moves free bodies onto the trunks that
// lack one (shape from a small cache of cooked capsules by size: no allocation once warm).
// Bodies belong to the terrain entity (raycasts and contacts report it), layer "static".
// Physics through engine/physics's public API only.

#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

#include <glm/vec3.hpp>

#include "physics/PhysicsTypes.h"
#include "runtime/SceneVegetation.h"

namespace engine {

class PhysicsWorld;

class VegetationColliderPool {
public:
    VegetationColliderPool() = default;
    ~VegetationColliderPool() = default;
    VegetationColliderPool(const VegetationColliderPool&) = delete;
    VegetationColliderPool& operator=(const VegetationColliderPool&) = delete;

    // Creates the pool's bodies (out of the world) for `build`'s trunk cells; `owner` is the
    // body user data (ScenePhysics: the entity). No-op without pooled trunks.
    void start(PhysicsWorld& world, const SceneVegetation::Build& build, std::uint64_t owner, float friction);
    // Destroys the bodies (scene end; the world may already be gone: pass nullptr then).
    void stop(PhysicsWorld* world);
    // Moves the pool toward the trunks nearest to `points` (cameras, characters). Recomputes
    // only when a point moved by more than kRefreshDistance since the last time (or the set of
    // points changed size).
    void update(PhysicsWorld& world, std::span<const glm::vec3> points);

    static constexpr float kRefreshDistance = 1.0f;  // m

    bool active() const { return !bodies_.empty(); }
    std::uint32_t budget() const { return static_cast<std::uint32_t>(bodies_.size()); }
    std::uint32_t in_world() const;   // bodies on a trunk now
    std::uint64_t moves() const { return moves_; }        // bodies moved onto a trunk so far
    std::size_t cached_shapes() const { return shapes_.size(); }
    // The trunk each body is on (index into build.trunk_cells.trunks; ~0 = none).
    std::span<const std::uint32_t> assignment() const { return assigned_; }

private:
    const CookedShapeRef& shape_for(const CapsulePlacement& c);

    const SceneVegetation::Build* build_ = nullptr;
    std::vector<BodyId> bodies_;
    std::vector<std::uint32_t> assigned_;  // per body: trunk index or ~0
    std::unordered_map<std::uint64_t, CookedShapeRef> shapes_;  // by quantized radius and height
    std::vector<glm::vec3> last_points_;
    std::vector<std::pair<float, std::uint32_t>> candidates_;
    std::vector<std::uint32_t> wanted_;
    std::vector<std::uint8_t> keep_;
    std::uint64_t moves_ = 0;
    float distance_ = 40.0f;
};

}  // namespace engine
