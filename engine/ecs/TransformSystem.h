#pragma once

#include <entt/entity/fwd.hpp>
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

namespace engine {

// Recomputes the cached world matrices: for every entity, previous_world = world; then
// each dirty entity and every descendant of one gets world = parent world * local (for a
// bone attachment: parent world * BoneAttachment::offset * local).
// Walks the hierarchy through the intrusive child lists without a stack: no allocation.
void update_world_transforms(entt::registry& registry);

// Rotation from Euler angles in degrees, as written in scene files: yaw about Y, then
// pitch about X, then roll about Z (R = Ry * Rx * Rz; the convention of most engines).
glm::quat quat_from_euler_degrees(const glm::vec3& degrees);
// The inverse of quat_from_euler_degrees (pitch in [-90, 90]).
glm::vec3 euler_degrees_from_quat(const glm::quat& q);

}  // namespace engine
