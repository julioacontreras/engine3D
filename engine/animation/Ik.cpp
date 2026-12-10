#include "animation/Ik.h"

#include <algorithm>
#include <cmath>

namespace engine::anim {
namespace {

float safe_acos(float x) { return std::acos(std::clamp(x, -1.0f, 1.0f)); }

bool normalize_into(const glm::vec3& v, glm::vec3& out) {
    const float len2 = glm::dot(v, v);
    if (!(len2 > 1e-12f) || !std::isfinite(len2)) return false;
    out = v / std::sqrt(len2);
    return true;
}

glm::quat scaled(const glm::quat& q, float weight) {
    if (weight >= 1.0f) return q;
    const glm::quat id(1.0f, 0.0f, 0.0f, 0.0f);
    if (!(weight > 0.0f)) return id;
    return glm::slerp(id, glm::dot(q, id) < 0.0f ? -q : q, weight);
}

}  // namespace

glm::quat to_joint_frame(const glm::quat& global, const glm::quat& model_delta) {
    return glm::normalize(glm::inverse(global) * model_delta * global);
}

glm::quat rotation_between(const glm::vec3& from, const glm::vec3& to, float max_angle) {
    glm::vec3 f, t;
    if (!normalize_into(from, f) || !normalize_into(to, t)) return glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
    const float angle = safe_acos(glm::dot(f, t));
    if (angle < 1e-6f) return glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
    glm::vec3 axis;
    if (!normalize_into(glm::cross(f, t), axis)) {
        // Opposite directions: any axis perpendicular to `from`.
        const glm::vec3 other = std::abs(f.x) < 0.9f ? glm::vec3(1, 0, 0) : glm::vec3(0, 1, 0);
        normalize_into(glm::cross(f, other), axis);
    }
    return glm::angleAxis(std::min(angle, std::max(max_angle, 0.0f)), axis);
}

bool solve_two_bone(const glm::vec3& a, const glm::vec3& b, const glm::vec3& c, const glm::vec3& target,
                    const glm::vec3& pole, const glm::quat& a_global, const glm::quat& b_global, glm::quat& a_local,
                    glm::quat& b_local, float weight) {
    const float lab = glm::length(b - a);
    const float lcb = glm::length(b - c);
    if (!(lab > 1e-6f) || !(lcb > 1e-6f) || !(weight > 0.0f)) return false;
    const float eps = 1e-3f * (lab + lcb);
    const float lat = std::clamp(glm::length(target - a), std::max(eps, std::abs(lab - lcb) + eps), lab + lcb - eps);

    glm::vec3 ac, ab, ba, bc, at;
    if (!normalize_into(c - a, ac) || !normalize_into(b - a, ab) || !normalize_into(a - b, ba) ||
        !normalize_into(c - b, bc)) {
        return false;
    }
    // Current and wanted interior angles (law of cosines).
    const float ac_ab_0 = safe_acos(glm::dot(ac, ab));
    const float ba_bc_0 = safe_acos(glm::dot(ba, bc));
    const float ac_ab_1 = safe_acos((lcb * lcb - lab * lab - lat * lat) / (-2.0f * lab * lat));
    const float ba_bc_1 = safe_acos((lat * lat - lab * lab - lcb * lcb) / (-2.0f * lab * lcb));

    // The bend plane: the chain's own, or toward the pole when the chain is straight.
    glm::vec3 axis0;
    if (!normalize_into(glm::cross(c - a, b - a), axis0)) {
        // As if b were displaced a little toward the pole: cross(ac, ab) ~ cross(ac, pole).
        if (!normalize_into(glm::cross(c - a, pole), axis0)) return false;
    }
    const glm::quat r0 = glm::angleAxis(ac_ab_1 - ac_ab_0, glm::normalize(glm::inverse(a_global) * axis0));
    const glm::quat r1 = glm::angleAxis(ba_bc_1 - ba_bc_0, glm::normalize(glm::inverse(b_global) * axis0));
    glm::quat r2(1.0f, 0.0f, 0.0f, 0.0f);
    glm::vec3 axis1;
    if (normalize_into(target - a, at) && normalize_into(glm::cross(c - a, target - a), axis1)) {
        r2 = glm::angleAxis(safe_acos(glm::dot(ac, at)), glm::normalize(glm::inverse(a_global) * axis1));
    }
    // In the joint's frame: bend first (r0, which keeps the direction a -> c), then swing a -> c
    // onto a -> target (r2).
    a_local = glm::normalize(a_local * scaled(r2 * r0, weight));
    b_local = glm::normalize(b_local * scaled(r1, weight));
    return true;
}

glm::quat look_at_delta(const glm::vec3& position, const glm::vec3& axis_model, const glm::vec3& target,
                        float max_angle, float weight) {
    return scaled(rotation_between(axis_model, target - position, max_angle), weight);
}

float smooth_toward(float current, float target, float half_life, float dt) {
    if (!(half_life > 0.0f) || !std::isfinite(current)) return target;
    const float k = 1.0f - std::exp2(-std::max(dt, 0.0f) / half_life);
    return current + (target - current) * k;
}

}  // namespace engine::anim
