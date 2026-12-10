#pragma once
// The simple physics shapes particles collide with (collision "shapes", docs/effects.md): every
// frame the session exports the box, sphere and capsule colliders of rigid bodies and the
// characters' capsules nearest to the camera, at most fx::kMaxColliderShapes, into fixed
// arrays (no allocation in the frame loop). Velocities come from the physics world so
// particles bounce off moving bodies. RenderWorld::effect_colliders points at the result.

#include <array>
#include <cstddef>
#include <span>

#include <glm/glm.hpp>

#include "rendering/ParticleEffect.h"

namespace engine {

class Scene;
class ScenePhysics;

class EffectColliders {
public:
    static constexpr std::size_t kMaxCandidates = 1024;  // shapes considered per frame (more are ignored)
    static constexpr float kRadius = 60.0f;               // around the camera (m)

    // Collects the candidates and keeps the fx::kMaxColliderShapes nearest to `center`.
    std::span<const fx::ColliderShape> fill(const Scene& scene, const ScenePhysics* physics, const glm::vec3& center,
                                            float radius = kRadius);
    std::span<const fx::ColliderShape> shapes() const { return {selected_.data(), count_}; }
    std::size_t candidates() const { return candidate_count_; }  // last fill, before the budget

private:
    std::array<fx::ColliderShape, kMaxCandidates> candidates_{};
    std::array<fx::ColliderShape, fx::kMaxColliderShapes> selected_{};
    std::size_t count_ = 0;
    std::size_t candidate_count_ = 0;
};

}  // namespace engine
