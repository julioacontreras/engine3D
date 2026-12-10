#pragma once

// Root motion (Phase 8): the movement of a chosen root bone, taken out of the pose and handed to
// the entity (its transform or its character controller), so that a walk clip that moves its hips
// forward moves the character instead of sliding the mesh away from it. Pure functions, no
// allocation; AnimationInstance calls them every update.
//
// Spaces. Everything is in model space (the glTF scene's space, Y up). The root bone's model-space
// position is parent_model * local translation, where parent_model is the model matrix of the
// bone's parent in the rest pose (the ancestors of a root bone are not animated in practice).
//
// Heading. The bone's yaw is measured with one of its local axes (the one that is the most
// horizontal in the clip's first pose), projected on the XZ plane: robust whatever the bone's
// own orientation (Fox: the hips are rotated 90 degrees under a Z-up armature). Heading at time t
// = yaw(t) - yaw(0).
//
// A delta is expressed in the character's frame: the translation between two times rotated by
// minus the heading at the first one (so "forward in the clip" stays "forward for the
// character" whatever way the character faces), and the change of heading. Without rotation
// extraction the heading is taken as 0 and the pose keeps the bone's rotation.
//
// In the pose the bone stays where the clip starts: its horizontal position (and, with
// `vertical`, its height) is replaced by the clip's first one, and with `rotation` its heading
// is removed. What the clip does around that (bobbing up and down, swaying) stays.

#include <cstdint>
#include <string>

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include "animation/AnimationData.h"

namespace engine::anim {

struct RootMotionDelta {
    glm::vec3 translation{0.0f};  // model units, character frame
    float yaw = 0.0f;             // radians about +Y (counter-clockwise seen from above)
};

// What a clip's root motion needs about its root bone, computed once per (clip, bone) at bind time.
struct RootMotionSetup {
    std::uint32_t joint = 0;
    glm::mat4 parent_model{1.0f};      // rest model matrix of the bone's parent (identity for a root)
    glm::mat4 parent_inverse{1.0f};
    glm::quat parent_rotation{1.0f, 0.0f, 0.0f, 0.0f};
    glm::vec3 yaw_axis{0.0f, 0.0f, 1.0f};  // bone-local axis whose model-space image gives the yaw
    glm::vec3 ref_position{0.0f};      // model-space position at t = 0
    float ref_yaw = 0.0f;              // yaw at t = 0
    float duration = 0.0f;
};

struct RootMotionOptions {
    bool vertical = false;  // also extract the vertical movement (else it stays in the pose)
    bool rotation = true;   // extract the heading (turning clips turn the character)
};

// An animator's root motion settings (scene file "root_motion"; docs/animation.md).
struct RootMotionConfig {
    bool enabled = false;
    std::string bone;  // empty: the topmost bone that a clip translates
    RootMotionOptions options;
};

// Prepares the setup of `clip` for bone `joint` (rest: the skeleton's rest pose).
RootMotionSetup make_root_motion_setup(const Skeleton& skeleton, const AnimationClip& clip, std::uint32_t joint);

// Model-space position and yaw of the bone at `time` (clamped to the clip).
void sample_root(const AnimationClip& clip, const Skeleton& skeleton, const RootMotionSetup& setup, float time,
                 glm::vec3& position, float& yaw);

// The motion from clip time t0 to t1 with `wraps` loop wraps in between (0: t1 >= t0 in the same
// cycle; 1: t0 -> end, start -> t1; n: plus n - 1 whole cycles).
RootMotionDelta root_motion_between(const AnimationClip& clip, const Skeleton& skeleton, const RootMotionSetup& setup,
                                    float t0, float t1, std::uint32_t wraps, const RootMotionOptions& options);

// a, then b (b's translation is turned by a's yaw).
RootMotionDelta compose(const RootMotionDelta& a, const RootMotionDelta& b);
// Weighted mix (0 = a, 1 = b).
RootMotionDelta mix(const RootMotionDelta& a, const RootMotionDelta& b, float t);
// The translation rotated by `yaw` about +Y.
glm::vec3 rotate_yaw(const glm::vec3& v, float yaw);

// Puts the bone back where the clip starts (see the header comment): `local` is the bone's local
// pose as sampled at some time.
void remove_root_motion(JointPose& local, const RootMotionSetup& setup, const RootMotionOptions& options);

// Wraps an angle to [-pi, pi].
float wrap_angle(float radians);

}  // namespace engine::anim
