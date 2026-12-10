#include "animation/RootMotion.h"

#include <cmath>

#include "animation/Pose.h"

namespace engine::anim {
namespace {

constexpr float kPi = 3.14159265358979f;

float yaw_of(const glm::quat& model_rotation, const glm::vec3& axis) {
    const glm::vec3 v = model_rotation * axis;
    return std::atan2(v.x, v.z);
}

}  // namespace

float wrap_angle(float a) {
    if (!std::isfinite(a)) return 0.0f;
    a = std::fmod(a + kPi, 2.0f * kPi);
    if (a < 0.0f) a += 2.0f * kPi;
    return a - kPi;
}

glm::vec3 rotate_yaw(const glm::vec3& v, float yaw) {
    const float c = std::cos(yaw), s = std::sin(yaw);
    return glm::vec3(v.x * c + v.z * s, v.y, -v.x * s + v.z * c);
}

RootMotionSetup make_root_motion_setup(const Skeleton& skeleton, const AnimationClip& clip, std::uint32_t joint) {
    RootMotionSetup s;
    s.joint = joint;
    s.duration = clip.duration;
    if (joint >= skeleton.size()) return s;
    // Rest model matrix of the parent: the chain of local matrices from the root.
    glm::mat4 m(1.0f);
    for (std::int32_t p = skeleton.parents[joint]; p >= 0; p = skeleton.parents[static_cast<std::size_t>(p)]) {
        m = to_matrix(skeleton.rest[static_cast<std::size_t>(p)]) * m;
    }
    s.parent_model = m;
    s.parent_inverse = glm::inverse(m);
    glm::mat3 r(m);
    for (int c = 0; c < 3; ++c) {
        const float len = glm::length(r[c]);
        r[c] = len > 0.0f ? r[c] / len : glm::vec3(c == 0, c == 1, c == 2);
    }
    s.parent_rotation = glm::normalize(glm::quat_cast(r));

    JointPose p = skeleton.rest[joint];
    sample_joint(clip, joint, 0.0f, p);
    const glm::quat rotation = s.parent_rotation * p.rotation;
    // The bone axis that is the most horizontal in the first pose measures the yaw.
    float best = 2.0f;
    const glm::vec3 axes[3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (const glm::vec3& a : axes) {
        const glm::vec3 v = rotation * a;
        if (std::abs(v.y) < best) {
            best = std::abs(v.y);
            s.yaw_axis = a;
        }
    }
    s.ref_position = glm::vec3(s.parent_model * glm::vec4(p.translation, 1.0f));
    s.ref_yaw = yaw_of(rotation, s.yaw_axis);
    return s;
}

void sample_root(const AnimationClip& clip, const Skeleton& skeleton, const RootMotionSetup& setup, float time,
                 glm::vec3& position, float& yaw) {
    if (setup.joint >= skeleton.size()) {
        position = glm::vec3(0.0f);
        yaw = 0.0f;
        return;
    }
    JointPose p = skeleton.rest[setup.joint];
    sample_joint(clip, setup.joint, time, p);
    position = glm::vec3(setup.parent_model * glm::vec4(p.translation, 1.0f));
    yaw = yaw_of(setup.parent_rotation * p.rotation, setup.yaw_axis);
}

namespace {

RootMotionDelta segment(const AnimationClip& clip, const Skeleton& skeleton, const RootMotionSetup& setup, float ta,
                        float tb, const RootMotionOptions& options) {
    glm::vec3 pa, pb;
    float ya, yb;
    sample_root(clip, skeleton, setup, ta, pa, ya);
    sample_root(clip, skeleton, setup, tb, pb, yb);
    glm::vec3 d = pb - pa;
    if (!options.vertical) d.y = 0.0f;
    RootMotionDelta r;
    const float heading = options.rotation ? wrap_angle(ya - setup.ref_yaw) : 0.0f;
    r.translation = rotate_yaw(d, -heading);
    r.yaw = options.rotation ? wrap_angle(yb - ya) : 0.0f;
    return r;
}

}  // namespace

RootMotionDelta root_motion_between(const AnimationClip& clip, const Skeleton& skeleton, const RootMotionSetup& setup,
                                    float t0, float t1, std::uint32_t wraps, const RootMotionOptions& options) {
    const float d = clip.duration;
    if (wraps == 0) return segment(clip, skeleton, setup, t0, t1, options);
    RootMotionDelta r = segment(clip, skeleton, setup, t0, d, options);
    if (wraps > 1) {
        const RootMotionDelta cycle = segment(clip, skeleton, setup, 0.0f, d, options);
        // More than a few cycles in one update only happens with absurd speeds: cap the work.
        const std::uint32_t n = wraps - 1 < 64 ? wraps - 1 : 64;
        for (std::uint32_t i = 0; i < n; ++i) r = compose(r, cycle);
    }
    return compose(r, segment(clip, skeleton, setup, 0.0f, t1, options));
}

RootMotionDelta compose(const RootMotionDelta& a, const RootMotionDelta& b) {
    RootMotionDelta r;
    r.translation = a.translation + rotate_yaw(b.translation, a.yaw);
    r.yaw = a.yaw + b.yaw;
    return r;
}

RootMotionDelta mix(const RootMotionDelta& a, const RootMotionDelta& b, float t) {
    RootMotionDelta r;
    r.translation = a.translation + (b.translation - a.translation) * t;
    r.yaw = a.yaw + (b.yaw - a.yaw) * t;
    return r;
}

void remove_root_motion(JointPose& local, const RootMotionSetup& setup, const RootMotionOptions& options) {
    glm::vec3 p = glm::vec3(setup.parent_model * glm::vec4(local.translation, 1.0f));
    p.x = setup.ref_position.x;
    p.z = setup.ref_position.z;
    if (options.vertical) p.y = setup.ref_position.y;
    local.translation = glm::vec3(setup.parent_inverse * glm::vec4(p, 1.0f));
    if (options.rotation) {
        const glm::quat r = setup.parent_rotation * local.rotation;
        const float heading = wrap_angle(yaw_of(r, setup.yaw_axis) - setup.ref_yaw);
        const glm::quat removed = glm::angleAxis(-heading, glm::vec3(0.0f, 1.0f, 0.0f)) * r;
        local.rotation = glm::normalize(glm::inverse(setup.parent_rotation) * removed);
    }
}

}  // namespace engine::anim
