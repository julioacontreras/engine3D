#pragma once

// Pose math for skeletal animation (Phase 8): clip sampling, pose blending, local ->
// model-space matrices, skinning matrices. Pure functions over caller-owned spans: nothing
// here allocates, so the runtime calls them every frame on worker threads.

#include <cstdint>
#include <span>

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include "animation/AnimationData.h"

namespace engine::anim {

// Spherical interpolation along the shorter arc (b is negated when dot(a, b) < 0).
// Falls back to nlerp for nearly identical rotations. Result is normalized.
glm::quat slerp_shortest(const glm::quat& a, const glm::quat& b, float t);
// Normalized linear interpolation along the shorter arc: cheaper than slerp, the usual
// choice for blending poses (the error is small for nearby rotations and it is commutative
// when several rotations are averaged).
glm::quat nlerp_shortest(const glm::quat& a, const glm::quat& b, float t);

glm::mat4 to_matrix(const JointPose& p);

// Writes the clip's channels at `time` (seconds, clamped to [0, duration]) into `pose`
// (one entry per skeleton joint). Joints without a channel keep what `pose` held, so fill
// it with the rest pose first. Linear rotations use slerp, as glTF specifies; cubic-spline
// values follow the glTF Hermite formula with tangents scaled by the key interval.
void sample_clip(const AnimationClip& clip, float time, std::span<JointPose> pose);
// The same for one joint only (root motion samples its root bone on its own).
void sample_joint(const AnimationClip& clip, std::uint32_t joint, float time, JointPose& pose);

// Morph target weights (blend shapes): writes the clip's weight channels at `time` into
// `weights` (one entry per AnimationSet morph weight; groups without a channel keep what
// `weights` held, so fill it with default_morph_weights first). Step, linear (per-weight
// lerp, as glTF specifies) and cubic spline.
void sample_clip_weights(const AnimationClip& clip, std::span<const MorphGroup> groups, float time,
                         std::span<float> weights);
void default_morph_weights(std::span<const MorphGroup> groups, std::span<float> weights);

// out = a blended toward b by t (0 = a, 1 = b): translation and scale lerped, rotation
// nlerp along the shorter arc. `out` may alias `a` or `b`.
void blend_poses(std::span<const JointPose> a, std::span<const JointPose> b, float t, std::span<JointPose> out);

// Weighted blend of any number of poses, in three steps without temporary storage:
//   accumulate_pose(acc, pose_0, w_0, true); accumulate_pose(acc, pose_i, w_i, false)...;
//   finish_pose(acc, sum_of_weights, rest);
// Rotations are summed in the hemisphere of the first pose's rotation and normalized (a
// weighted nlerp). With a total weight of (almost) zero the result is `rest`.
void accumulate_pose(std::span<JointPose> acc, std::span<const JointPose> pose, float weight, bool first);
void finish_pose(std::span<JointPose> acc, float total_weight, std::span<const JointPose> rest);

// Model-space matrix of every joint (parents before children, see Skeleton).
void local_to_model(const Skeleton& skeleton, std::span<const JointPose> local, std::span<glm::mat4> model);

// palette[i] = model[palette_joints[i]] * inverse_bind[i]: takes a bind-space vertex to
// model space. `palette` has AnimationSet::palette_size() entries.
void skinning_matrices(const AnimationSet& set, std::span<const glm::mat4> model, std::span<glm::mat4> palette);

// Model-space box that holds the skinned mesh for this palette (see
// AnimationSet::palette_bounds_min). Returns false when no palette entry has vertices.
bool skinned_bounds(const AnimationSet& set, std::span<const glm::mat4> palette, glm::vec3& out_min,
                    glm::vec3& out_max);

}  // namespace engine::anim
