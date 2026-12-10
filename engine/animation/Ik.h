#pragma once

// Inverse kinematics (Phase 8): analytic two-bone IK (legs, arms), look-at and the helpers
// foot placement needs. Pure math on model-space positions and rotations; nothing allocates.
// AnimationInstance::apply_ik runs them on its pose after the clips are blended.
//
// Rotations are changed by multiplying a joint's local rotation on the right with a rotation
// expressed in the joint's own frame (local * delta): the joint's children follow, its parent
// does not move. A delta that should be a model-space rotation G becomes
// inverse(global) * G * global in the joint's frame.

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

namespace engine::anim {

// Two-bone IK: a chain a (upper joint: hip, shoulder) -> b (knee, elbow) -> c (foot, hand), in
// model space, reaches `target` with c. The bend stays in the plane the chain is bent in (a, b,
// c); a straight chain bends toward `pole` (a model-space direction, e.g. the character's
// forward for a knee; may be zero). Out-of-reach targets stretch the chain toward them (the
// distance is clamped just short of full extension). `a_global` / `b_global` are the joints'
// model-space rotations; `a_local` / `b_local` their local rotations, changed in place. `weight`
// in [0, 1] blends from the input pose (0) to the solution (1). Returns false (nothing changed)
// for a degenerate chain (zero-length bones).
bool solve_two_bone(const glm::vec3& a, const glm::vec3& b, const glm::vec3& c, const glm::vec3& target,
                    const glm::vec3& pole, const glm::quat& a_global, const glm::quat& b_global, glm::quat& a_local,
                    glm::quat& b_local, float weight);

// The rotation in the joint's frame that applies the model-space rotation `model_delta` to a
// joint whose model-space rotation is `global`.
glm::quat to_joint_frame(const glm::quat& global, const glm::quat& model_delta);

// The shortest rotation taking direction `from` to direction `to` (both non-zero), limited to
// `max_angle` radians.
glm::quat rotation_between(const glm::vec3& from, const glm::vec3& to, float max_angle);

// Look-at: the model-space rotation that turns `axis_model` (the joint's aiming axis in model
// space, e.g. global * (0, 0, 1)) from `position` toward `target`, limited to `max_angle`
// radians, scaled by `weight`.
glm::quat look_at_delta(const glm::vec3& position, const glm::vec3& axis_model, const glm::vec3& target,
                        float max_angle, float weight);

// Exponential smoothing toward `target` with a half-life in seconds (0: jump), frame-rate
// independent.
float smooth_toward(float current, float target, float half_life, float dt);

}  // namespace engine::anim
