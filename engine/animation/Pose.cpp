#include "animation/Pose.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace engine::anim {

std::int32_t Skeleton::find(std::string_view name) const {
    for (std::size_t i = 0; i < names.size(); ++i) {
        if (names[i] == name) return static_cast<std::int32_t>(i);
    }
    return -1;
}

std::int32_t AnimationSet::find_clip(std::string_view name) const {
    for (std::size_t i = 0; i < clips.size(); ++i) {
        if (clips[i].name == name) return static_cast<std::int32_t>(i);
    }
    return -1;
}

std::int32_t AnimationSet::find_morph_group(std::string_view name) const {
    for (std::size_t i = 0; i < morph_groups.size(); ++i) {
        if (morph_groups[i].name == name) return static_cast<std::int32_t>(i);
    }
    return -1;
}

namespace {

glm::quat to_quat(const glm::vec4& v) { return glm::quat(v.w, v.x, v.y, v.z); }

glm::quat normalized_or_identity(const glm::quat& q) {
    const float len2 = glm::dot(q, q);
    if (!(len2 > 1e-12f) || !std::isfinite(len2)) return glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
    return q * (1.0f / std::sqrt(len2));
}

}  // namespace

glm::quat nlerp_shortest(const glm::quat& a, const glm::quat& b, float t) {
    const glm::quat bb = glm::dot(a, b) < 0.0f ? -b : b;
    return normalized_or_identity(a * (1.0f - t) + bb * t);
}

glm::quat slerp_shortest(const glm::quat& a, const glm::quat& b, float t) {
    float cos_theta = glm::dot(a, b);
    glm::quat bb = b;
    if (cos_theta < 0.0f) {
        bb = -b;
        cos_theta = -cos_theta;
    }
    if (cos_theta > 0.9995f) return normalized_or_identity(a * (1.0f - t) + bb * t);
    const float theta = std::acos(std::min(cos_theta, 1.0f));
    const float sin_theta = std::sin(theta);
    const float wa = std::sin((1.0f - t) * theta) / sin_theta;
    const float wb = std::sin(t * theta) / sin_theta;
    return normalized_or_identity(a * wa + bb * wb);
}

glm::mat4 to_matrix(const JointPose& p) {
    glm::mat4 m = glm::mat4_cast(p.rotation);
    m[0] *= p.scale.x;
    m[1] *= p.scale.y;
    m[2] *= p.scale.z;
    m[3] = glm::vec4(p.translation, 1.0f);
    return m;
}

namespace {

// The value of channel `ch` at `time` (translation / scale in xyz; a rotation is returned in
// `rotation` with is_rotation set).
void apply_channel(const AnimationChannel& ch, const float* times, const glm::vec4* values, float time, JointPose& j) {
    const float* keys = times + ch.first_key;
    const glm::vec4* vals = values + ch.first_value;
    const bool cubic = ch.interpolation == Interpolation::CubicSpline;
    // Value of key k (the middle of the three cubic-spline entries).
    auto key_value = [&](std::uint32_t k) { return cubic ? vals[3 * k + 1] : vals[k]; };

    glm::vec4 v;
    bool is_quat_lerp = false;
    glm::quat qa, qb;
    float s = 0.0f;
    if (ch.key_count == 1 || time <= keys[0]) {
        v = key_value(0);
    } else if (time >= keys[ch.key_count - 1]) {
        v = key_value(ch.key_count - 1);
    } else {
        // The key interval [k, k + 1) that contains `time`.
        const float* next = std::upper_bound(keys, keys + ch.key_count, time);
        const auto k = static_cast<std::uint32_t>(next - keys) - 1;
        const float t0 = keys[k], t1 = keys[k + 1];
        const float td = t1 - t0;
        s = td > 0.0f ? (time - t0) / td : 0.0f;
        switch (ch.interpolation) {
            case Interpolation::Step: v = vals[k]; break;
            case Interpolation::Linear:
                if (ch.path == ChannelPath::Rotation) {
                    is_quat_lerp = true;
                    qa = to_quat(vals[k]);
                    qb = to_quat(vals[k + 1]);
                } else {
                    v = glm::mix(vals[k], vals[k + 1], s);
                }
                break;
            case Interpolation::CubicSpline: {
                const float s2 = s * s, s3 = s2 * s;
                const glm::vec4 p0 = vals[3 * k + 1];
                const glm::vec4 m0 = vals[3 * k + 2] * td;        // out-tangent of k
                const glm::vec4 p1 = vals[3 * (k + 1) + 1];
                const glm::vec4 m1 = vals[3 * (k + 1)] * td;      // in-tangent of k + 1
                v = (2.0f * s3 - 3.0f * s2 + 1.0f) * p0 + (s3 - 2.0f * s2 + s) * m0 +
                    (-2.0f * s3 + 3.0f * s2) * p1 + (s3 - s2) * m1;
                break;
            }
        }
    }
    switch (ch.path) {
        case ChannelPath::Translation: j.translation = glm::vec3(v); break;
        case ChannelPath::Scale: j.scale = glm::vec3(v); break;
        case ChannelPath::Rotation:
            j.rotation = is_quat_lerp ? slerp_shortest(qa, qb, s) : normalized_or_identity(to_quat(v));
            break;
        case ChannelPath::Weights: break;  // not a joint channel
    }
}

}  // namespace

void sample_clip(const AnimationClip& clip, float time, std::span<JointPose> pose) {
    for (const AnimationChannel& ch : clip.channels) {
        if (ch.key_count == 0 || ch.joint >= pose.size()) continue;
        apply_channel(ch, clip.times.data(), clip.values.data(), time, pose[ch.joint]);
    }
}

void sample_joint(const AnimationClip& clip, std::uint32_t joint, float time, JointPose& pose) {
    for (const AnimationChannel& ch : clip.channels) {
        if (ch.key_count == 0 || ch.joint != joint) continue;
        apply_channel(ch, clip.times.data(), clip.values.data(), time, pose);
    }
}

void sample_clip_weights(const AnimationClip& clip, std::span<const MorphGroup> groups, float time,
                         std::span<float> weights) {
    const float* times = clip.times.data();
    for (const AnimationChannel& ch : clip.weight_channels) {
        if (ch.key_count == 0 || ch.joint >= groups.size()) continue;
        const MorphGroup& g = groups[ch.joint];
        const std::uint32_t n = g.target_count;
        if (n == 0 || std::size_t{g.first_weight} + n > weights.size()) continue;
        const float* keys = times + ch.first_key;
        const float* vals = clip.weight_values.data() + ch.first_value;
        const bool cubic = ch.interpolation == Interpolation::CubicSpline;
        float* out = weights.data() + g.first_weight;
        // Values of key k: n floats (cubic: in-tangents, values, out-tangents, n each).
        auto key_values = [&](std::uint32_t k) { return cubic ? vals + (3 * k + 1) * n : vals + k * n; };
        if (ch.key_count == 1 || time <= keys[0]) {
            std::copy_n(key_values(0), n, out);
            continue;
        }
        if (time >= keys[ch.key_count - 1]) {
            std::copy_n(key_values(ch.key_count - 1), n, out);
            continue;
        }
        const float* next = std::upper_bound(keys, keys + ch.key_count, time);
        const auto k = static_cast<std::uint32_t>(next - keys) - 1;
        const float td = keys[k + 1] - keys[k];
        const float s = td > 0.0f ? (time - keys[k]) / td : 0.0f;
        switch (ch.interpolation) {
            case Interpolation::Step: std::copy_n(key_values(k), n, out); break;
            case Interpolation::Linear: {
                const float* a = key_values(k);
                const float* b = key_values(k + 1);
                for (std::uint32_t i = 0; i < n; ++i) out[i] = a[i] + (b[i] - a[i]) * s;
                break;
            }
            case Interpolation::CubicSpline: {
                const float s2 = s * s, s3 = s2 * s;
                const float* p0 = vals + (3 * k + 1) * n;
                const float* m0 = vals + (3 * k + 2) * n;
                const float* p1 = vals + (3 * (k + 1) + 1) * n;
                const float* m1 = vals + (3 * (k + 1)) * n;
                for (std::uint32_t i = 0; i < n; ++i) {
                    out[i] = (2.0f * s3 - 3.0f * s2 + 1.0f) * p0[i] + (s3 - 2.0f * s2 + s) * m0[i] * td +
                             (-2.0f * s3 + 3.0f * s2) * p1[i] + (s3 - s2) * m1[i] * td;
                }
                break;
            }
        }
    }
}

void default_morph_weights(std::span<const MorphGroup> groups, std::span<float> weights) {
    for (const MorphGroup& g : groups) {
        for (std::uint32_t i = 0; i < g.target_count && std::size_t{g.first_weight} + i < weights.size(); ++i) {
            weights[g.first_weight + i] = i < g.default_weights.size() ? g.default_weights[i] : 0.0f;
        }
    }
}

void blend_poses(std::span<const JointPose> a, std::span<const JointPose> b, float t, std::span<JointPose> out) {
    const std::size_t n = std::min({a.size(), b.size(), out.size()});
    for (std::size_t i = 0; i < n; ++i) {
        const JointPose& pa = a[i];
        const JointPose& pb = b[i];
        JointPose r;
        r.translation = glm::mix(pa.translation, pb.translation, t);
        r.scale = glm::mix(pa.scale, pb.scale, t);
        r.rotation = nlerp_shortest(pa.rotation, pb.rotation, t);
        out[i] = r;
    }
}

void accumulate_pose(std::span<JointPose> acc, std::span<const JointPose> pose, float weight, bool first) {
    const std::size_t n = std::min(acc.size(), pose.size());
    if (first) {
        for (std::size_t i = 0; i < n; ++i) {
            acc[i].translation = pose[i].translation * weight;
            acc[i].scale = pose[i].scale * weight;
            acc[i].rotation = pose[i].rotation * weight;
        }
        return;
    }
    for (std::size_t i = 0; i < n; ++i) {
        acc[i].translation += pose[i].translation * weight;
        acc[i].scale += pose[i].scale * weight;
        // Same hemisphere as the sum so far, so that q and -q (the same rotation) add up.
        const glm::quat q = glm::dot(acc[i].rotation, pose[i].rotation) < 0.0f ? -pose[i].rotation : pose[i].rotation;
        acc[i].rotation = acc[i].rotation + q * weight;
    }
}

void finish_pose(std::span<JointPose> acc, float total_weight, std::span<const JointPose> rest) {
    const std::size_t n = std::min(acc.size(), rest.size());
    if (!(total_weight > 1e-6f)) {
        for (std::size_t i = 0; i < n; ++i) acc[i] = rest[i];
        return;
    }
    const float inv = 1.0f / total_weight;
    for (std::size_t i = 0; i < n; ++i) {
        acc[i].translation *= inv;
        acc[i].scale *= inv;
        acc[i].rotation = normalized_or_identity(acc[i].rotation);
    }
}

void local_to_model(const Skeleton& skeleton, std::span<const JointPose> local, std::span<glm::mat4> model) {
    const std::size_t n = std::min({static_cast<std::size_t>(skeleton.size()), local.size(), model.size()});
    for (std::size_t i = 0; i < n; ++i) {
        const glm::mat4 m = to_matrix(local[i]);
        const std::int32_t p = skeleton.parents[i];
        model[i] = p >= 0 ? model[static_cast<std::size_t>(p)] * m : m;
    }
}

void skinning_matrices(const AnimationSet& set, std::span<const glm::mat4> model, std::span<glm::mat4> palette) {
    const std::size_t n = std::min(static_cast<std::size_t>(set.palette_size()), palette.size());
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint32_t j = set.palette_joints[i];
        palette[i] = j < model.size() ? model[j] * set.inverse_bind[i] : set.inverse_bind[i];
    }
}

bool skinned_bounds(const AnimationSet& set, std::span<const glm::mat4> palette, glm::vec3& out_min,
                    glm::vec3& out_max) {
    glm::vec3 lo(std::numeric_limits<float>::max()), hi(std::numeric_limits<float>::lowest());
    bool any = false;
    const std::size_t n = std::min({palette.size(), set.palette_bounds_min.size(), set.palette_bounds_max.size()});
    for (std::size_t i = 0; i < n; ++i) {
        const glm::vec3 bmin = set.palette_bounds_min[i], bmax = set.palette_bounds_max[i];
        if (bmin.x > bmax.x) continue;  // no vertex uses this entry
        // Box transformed by an affine matrix: centre moves, half extents through |M|.
        const glm::mat4& m = palette[i];
        const glm::vec3 c = 0.5f * (bmin + bmax), e = 0.5f * (bmax - bmin);
        const glm::vec3 wc = glm::vec3(m * glm::vec4(c, 1.0f));
        const glm::vec3 we = glm::abs(glm::vec3(m[0])) * e.x + glm::abs(glm::vec3(m[1])) * e.y +
                             glm::abs(glm::vec3(m[2])) * e.z;
        lo = glm::min(lo, wc - we);
        hi = glm::max(hi, wc + we);
        any = true;
    }
    if (any) {
        out_min = lo;
        out_max = hi;
    }
    return any;
}

}  // namespace engine::anim
