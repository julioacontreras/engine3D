#include "runtime/EffectColliders.h"

#include <algorithm>

#include <glm/gtc/quaternion.hpp>

#include "ecs/Components.h"
#include "physics/ScenePhysics.h"
#include "scene/Scene.h"

namespace engine {

std::span<const fx::ColliderShape> EffectColliders::fill(const Scene& scene, const ScenePhysics* physics,
                                                         const glm::vec3& center, float radius) {
    std::size_t n = 0;
    const auto& reg = scene.registry();
    for (auto [e, c, pb, t] : reg.view<const Collider, const PhysicsBody, const Transform>().each()) {
        (void)e;
        if (n >= candidates_.size()) break;
        if (c.is_trigger || c.from_model || pb.character.valid()) continue;
        if (c.shape != ColliderShape::Box && c.shape != ColliderShape::Sphere && c.shape != ColliderShape::Capsule) continue;
        const glm::mat4 w = t.world();
        const glm::vec3 scale(glm::length(glm::vec3(w[0])), glm::length(glm::vec3(w[1])), glm::length(glm::vec3(w[2])));
        const glm::mat3 rot(glm::vec3(w[0]) / std::max(scale.x, 1e-6f), glm::vec3(w[1]) / std::max(scale.y, 1e-6f),
                            glm::vec3(w[2]) / std::max(scale.z, 1e-6f));
        fx::ColliderShape& s = candidates_[n];
        s = {};
        s.position = glm::vec3(w * glm::vec4(c.offset, 1.0f));
        const glm::quat q = glm::normalize(glm::quat_cast(rot) * glm::quat(glm::radians(c.rotation)));
        s.rotation = glm::vec4(q.x, q.y, q.z, q.w);
        switch (c.shape) {
            case ColliderShape::Sphere:
                s.type = fx::ColliderType::Sphere;
                s.size = glm::vec3(c.radius * std::max(scale.x, std::max(scale.y, scale.z)));
                s.bound = s.size.x;
                break;
            case ColliderShape::Capsule: {
                s.type = fx::ColliderType::Capsule;
                const float r = c.radius * std::max(scale.x, scale.z);
                s.size = glm::vec3(r, std::max(0.5f * c.height * scale.y - r, 0.0f), 0.0f);
                s.bound = r + s.size.y;
                break;
            }
            default:
                s.type = fx::ColliderType::Box;
                s.size = 0.5f * c.size * scale;
                s.bound = glm::length(s.size);
                break;
        }
        if (physics != nullptr && pb.type != RigidBodyType::Static && physics->world().valid(pb.body)) {
            s.velocity = physics->world().linear_velocity(pb.body);
        }
        ++n;
    }
    // Characters: their capsule (the entity's position is the feet).
    for (auto [e, cc, pb, t] : reg.view<const CharacterController, const PhysicsBody, const Transform>().each()) {
        (void)e;
        if (n >= candidates_.size()) break;
        fx::ColliderShape& s = candidates_[n];
        s = {};
        s.type = fx::ColliderType::Capsule;
        s.position = t.world_position() + glm::vec3(0.0f, 0.5f * cc.height, 0.0f);
        s.size = glm::vec3(cc.radius, std::max(0.5f * cc.height - cc.radius, 0.0f), 0.0f);
        s.bound = 0.5f * std::max(cc.height, 2.0f * cc.radius);
        if (physics != nullptr && pb.character.valid()) s.velocity = physics->world().character_velocity(pb.character);
        ++n;
    }
    candidate_count_ = n;
    count_ = fx::select_colliders(candidates_.data(), n, center, radius, selected_.size(), selected_.data());
    return shapes();
}

}  // namespace engine
