#include "ecs/TransformSystem.h"

#define GLM_ENABLE_EXPERIMENTAL
#include <glm/gtx/euler_angles.hpp>
#include <glm/gtx/quaternion.hpp>

#include <entt/entity/registry.hpp>

#include "ecs/Components.h"

namespace engine {

glm::mat4 Transform::local_matrix() const {
    glm::mat4 m = glm::mat4_cast(rotation_);
    m[0] *= scale_.x;
    m[1] *= scale_.y;
    m[2] *= scale_.z;
    m[3] = glm::vec4(position_, 1.0f);
    return m;
}

void update_world_transforms(entt::registry& registry) {
    auto view = registry.view<Transform, Hierarchy>();
    for (auto [entity, t, h] : view.each()) {
        (void)entity;
        (void)h;
        t.previous_world_ = t.world_;
        t.world_changed_ = false;
    }
    for (auto [root, root_t, root_h] : view.each()) {
        if (root_h.parent != entt::null) continue;
        // Pre-order walk of the subtree via first_child / next_sibling / parent links.
        entt::entity node = root;
        while (true) {
            Transform& t = registry.get<Transform>(node);
            const Hierarchy& h = registry.get<Hierarchy>(node);
            const Transform* parent = h.parent != entt::null ? &registry.get<Transform>(h.parent) : nullptr;
            if (t.dirty_ || (parent != nullptr && parent->world_changed_)) {
                const BoneAttachment* bone =
                    t.bone_attached_ && parent != nullptr ? registry.try_get<BoneAttachment>(node) : nullptr;
                if (bone != nullptr) {
                    t.world_ = parent->world_ * bone->offset * t.local_matrix();
                } else {
                    t.world_ = parent != nullptr ? parent->world_ * t.local_matrix() : t.local_matrix();
                }
                t.world_changed_ = true;
                t.dirty_ = false;
                if (!t.has_world_) t.previous_world_ = t.world_;  // new entity: no motion on its first frame
                t.has_world_ = true;
            }
            if (h.first_child != entt::null) {
                node = h.first_child;
                continue;
            }
            // Climb until a node with a next sibling, stopping at the subtree root.
            while (node != root) {
                const Hierarchy& nh = registry.get<Hierarchy>(node);
                if (nh.next_sibling != entt::null) {
                    node = nh.next_sibling;
                    break;
                }
                node = nh.parent;
            }
            if (node == root) break;
        }
    }
}

glm::quat quat_from_euler_degrees(const glm::vec3& degrees) {
    const glm::vec3 r = glm::radians(degrees);
    return glm::normalize(glm::quat_cast(glm::eulerAngleYXZ(r.y, r.x, r.z)));
}

glm::vec3 euler_degrees_from_quat(const glm::quat& q) {
    float yaw = 0.0f, pitch = 0.0f, roll = 0.0f;
    glm::extractEulerAngleYXZ(glm::mat4_cast(glm::normalize(q)), yaw, pitch, roll);
    return glm::degrees(glm::vec3(pitch, yaw, roll));
}

}  // namespace engine
