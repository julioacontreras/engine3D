#include "animation/IkRig.h"

#include <algorithm>
#include <cmath>
#include <format>

#include "animation/AnimationInstance.h"
#include "animation/Ik.h"

namespace engine::anim {
namespace {

glm::quat rotation_of(const glm::mat4& m) {
    glm::mat3 r(m);
    for (int c = 0; c < 3; ++c) {
        const float len = glm::length(r[c]);
        r[c] = len > 0.0f ? r[c] / len : glm::vec3(c == 0, c == 1, c == 2);
    }
    return glm::normalize(glm::quat_cast(r));
}

std::string bone_list(const Skeleton& sk) {
    std::string names;
    std::size_t shown = 0;
    for (const std::string& n : sk.names) {
        if (n.empty()) continue;
        if (shown++ == 24) {
            names += ", ...";
            break;
        }
        names += (names.empty() ? "\"" : ", \"") + n + "\"";
    }
    return names;
}

}  // namespace

void IkRig::bind(const AnimationSet& set, std::vector<std::string>& messages) {
    const Skeleton& sk = set.skeleton;
    chains_.assign(desc_.chains.size(), Chain{});
    for (std::size_t i = 0; i < desc_.chains.size(); ++i) {
        const IkChainDesc& d = desc_.chains[i];
        Chain& c = chains_[i];
        bool ok = true;
        for (std::size_t k = 0; k < 3; ++k) {
            c.joints[k] = sk.find(d.bones[k]);
            if (c.joints[k] < 0) {
                messages.push_back(std::format("ik.chains.{}: the skeleton has no bone \"{}\" (bones: {}); chain off", d.name,
                                               d.bones[k], bone_list(sk)));
                ok = false;
            }
        }
        // The three bones must be a parent chain (upper -> middle -> end, possibly with bones in between).
        const auto descends = [&](std::int32_t child, std::int32_t ancestor) {
            for (std::int32_t x = sk.parents[static_cast<std::size_t>(child)]; x >= 0; x = sk.parents[static_cast<std::size_t>(x)]) {
                if (x == ancestor) return true;
            }
            return false;
        };
        if (ok && (!descends(c.joints[1], c.joints[0]) || !descends(c.joints[2], c.joints[1]))) {
            messages.push_back(std::format("ik.chains.{}: \"{}\", \"{}\", \"{}\" are not a chain of parent and children "
                                           "bones; chain off",
                                           d.name, d.bones[0], d.bones[1], d.bones[2]));
            ok = false;
        }
        if (!ok) c.joints = {-1, -1, -1};
    }
    pelvis_joint_ = -1;
    if (!desc_.pelvis.empty()) {
        pelvis_joint_ = sk.find(desc_.pelvis);
        if (pelvis_joint_ < 0) {
            messages.push_back(std::format("ik.pelvis: the skeleton has no bone \"{}\" (bones: {}); the pelvis stays",
                                           desc_.pelvis, bone_list(sk)));
        }
    }
    look_joint_ = -1;
    if (!desc_.look_bone.empty()) {
        look_joint_ = sk.find(desc_.look_bone);
        if (look_joint_ < 0) {
            messages.push_back(std::format("ik.look_at.bone: the skeleton has no bone \"{}\" (bones: {}); look-at off",
                                           desc_.look_bone, bone_list(sk)));
        }
    }
    first_ = true;
    pelvis_offset_ = 0.0f;
    look_weight_ = 0.0f;
}

bool IkRig::active() const {
    if (look_joint_ >= 0) return true;
    for (const Chain& c : chains_) {
        if (c.joints[0] >= 0) return true;
    }
    return false;
}

std::int32_t IkRig::find_chain(std::string_view name) const {
    for (std::size_t i = 0; i < desc_.chains.size(); ++i) {
        if (desc_.chains[i].name == name) return static_cast<std::int32_t>(i);
    }
    return -1;
}

void IkRig::set_target(std::uint32_t chain, const glm::vec3& world, float weight) {
    if (chain >= chains_.size()) return;
    chains_[chain].has_target = true;
    chains_[chain].target = world;
    chains_[chain].weight = std::clamp(weight, 0.0f, 1.0f);
}

void IkRig::clear_target(std::uint32_t chain) {
    if (chain >= chains_.size()) return;
    chains_[chain].has_target = false;
    chains_[chain].weight = 0.0f;
}

void IkRig::set_look_target(const glm::vec3& world, float weight) {
    look_target_ = world;
    look_wanted_ = std::clamp(weight, 0.0f, 1.0f);
}

void IkRig::apply(AnimationInstance& inst, const glm::mat4& world, const GroundQuery* ground, float dt) {
    if (!inst.bound() || inst.model_matrices().empty()) return;
    const Skeleton& sk = inst.set()->skeleton;
    const std::span<JointPose> local = inst.edit_local_pose();
    const std::span<const glm::mat4> model = inst.model_matrices();
    const glm::mat4 inv = glm::inverse(world);
    // One metre of world up, in model units and directions (the entity's scale is in `world`).
    const glm::vec3 up_model = glm::vec3(inv * glm::vec4(0.0f, 1.0f, 0.0f, 0.0f));
    const glm::vec3 up_dir = glm::length(up_model) > 0.0f ? glm::normalize(up_model) : glm::vec3(0.0f, 1.0f, 0.0f);
    const auto pos = [&](std::int32_t j) { return glm::vec3(model[static_cast<std::size_t>(j)][3]); };
    const auto rot = [&](std::int32_t j) { return rotation_of(model[static_cast<std::size_t>(j)]); };
    const float smoothing = first_ ? 0.0f : desc_.smoothing;
    bool changed = false;

    // ---- Ground chains: offsets from the ground under each foot -------------------------
    const bool feet = desc_.feet && ground != nullptr && *ground;
    const glm::vec3 origin = glm::vec3(world[3]);
    float lowest = 0.0f;
    bool any_ground = false;
    std::array<glm::vec3, 8> animated_feet{};  // model space, before the pelvis moves
    for (std::size_t i = 0; i < chains_.size(); ++i) {
        Chain& c = chains_[i];
        if (!desc_.chains[i].ground || c.joints[0] < 0) continue;
        any_ground = true;
        const glm::vec3 f = pos(c.joints[2]);
        if (i < animated_feet.size()) animated_feet[i] = f;
        float wanted = 0.0f;
        glm::vec3 normal(0.0f, 1.0f, 0.0f);
        if (feet) {
            const glm::vec3 fw = glm::vec3(world * glm::vec4(f, 1.0f));
            const float lift = std::max(fw.y - origin.y, 0.0f);
            const glm::vec3 ray(fw.x, origin.y + desc_.max_step + lift, fw.z);
            glm::vec3 hit, n;
            if ((*ground)(ray, 2.0f * desc_.max_step + lift, hit, n)) {
                wanted = std::clamp(hit.y - origin.y, -desc_.max_step, desc_.max_step);
                if (n.y > 0.1f) normal = glm::normalize(n);
            }
        }
        c.offset = smooth_toward(c.offset, wanted, smoothing, dt);
        c.normal.x = smooth_toward(c.normal.x, normal.x, smoothing, dt);
        c.normal.y = smooth_toward(c.normal.y, normal.y, smoothing, dt);
        c.normal.z = smooth_toward(c.normal.z, normal.z, smoothing, dt);
        lowest = std::min(lowest, c.offset);
    }
    if (any_ground) {
        pelvis_offset_ = smooth_toward(pelvis_offset_, pelvis_joint_ >= 0 ? lowest : 0.0f, smoothing, dt);
        const bool pelvis_moves = pelvis_joint_ >= 0 && std::abs(pelvis_offset_) > 1e-5f;
        if (pelvis_moves) {
            const glm::vec3 v = up_model * pelvis_offset_;
            const std::int32_t parent = sk.parents[static_cast<std::size_t>(pelvis_joint_)];
            const glm::vec3 vp = parent >= 0 ? glm::vec3(glm::inverse(model[static_cast<std::size_t>(parent)]) * glm::vec4(v, 0.0f)) : v;
            local[static_cast<std::size_t>(pelvis_joint_)].translation += vp;
            inst.refresh_model();
            changed = true;
        }
        // Legs: each foot to its animated height above the ground under it.
        bool solved = false;
        for (std::size_t i = 0; i < chains_.size() && i < animated_feet.size(); ++i) {
            Chain& c = chains_[i];
            if (!desc_.chains[i].ground || c.joints[0] < 0) continue;
            if (!pelvis_moves && std::abs(c.offset) < 1e-5f) continue;
            const glm::vec3 target = animated_feet[i] + up_model * c.offset;
            const auto [a, b, e] = c.joints;
            solved = solve_two_bone(pos(a), pos(b), pos(e), target, desc_.chains[i].pole, rot(a), rot(b),
                                    local[static_cast<std::size_t>(a)].rotation, local[static_cast<std::size_t>(b)].rotation,
                                    1.0f) ||
                     solved;
        }
        if (solved) {
            inst.refresh_model();
            changed = true;
        }
        // Feet lie on the slope.
        bool tilted = false;
        for (std::size_t i = 0; i < chains_.size(); ++i) {
            Chain& c = chains_[i];
            if (!desc_.chains[i].ground || c.joints[0] < 0 || c.normal.y > 0.99999f) continue;
            const glm::vec3 n = glm::vec3(inv * glm::vec4(c.normal, 0.0f));
            const glm::quat delta = rotation_between(up_dir, n, desc_.foot_alignment);
            const std::int32_t e = c.joints[2];
            local[static_cast<std::size_t>(e)].rotation =
                glm::normalize(local[static_cast<std::size_t>(e)].rotation * to_joint_frame(rot(e), delta));
            tilted = true;
        }
        if (tilted) {
            inst.refresh_model();
            changed = true;
        }
    }

    // ---- Effector chains: reach for script targets ----------------------------------------
    bool reached = false;
    for (std::size_t i = 0; i < chains_.size(); ++i) {
        Chain& c = chains_[i];
        if (desc_.chains[i].ground || c.joints[0] < 0 || !c.has_target || !(c.weight > 0.0f)) continue;
        const glm::vec3 target = glm::vec3(inv * glm::vec4(c.target, 1.0f));
        const auto [a, b, e] = c.joints;
        reached = solve_two_bone(pos(a), pos(b), pos(e), target, desc_.chains[i].pole, rot(a), rot(b),
                                 local[static_cast<std::size_t>(a)].rotation, local[static_cast<std::size_t>(b)].rotation,
                                 c.weight) ||
                  reached;
    }
    if (reached) {
        inst.refresh_model();
        changed = true;
    }

    // ---- Look-at ---------------------------------------------------------------------------
    if (look_joint_ >= 0) {
        look_weight_ = smooth_toward(look_weight_, look_wanted_, smoothing, dt);
        if (look_weight_ > 1e-3f) {
            const glm::quat r = rot(look_joint_);
            const glm::vec3 target = glm::vec3(inv * glm::vec4(look_target_, 1.0f));
            const glm::quat delta = look_at_delta(pos(look_joint_), r * desc_.look_axis, target, desc_.look_max_angle,
                                                  look_weight_);
            JointPose& j = local[static_cast<std::size_t>(look_joint_)];
            j.rotation = glm::normalize(j.rotation * to_joint_frame(r, delta));
            inst.refresh_model();
            changed = true;
        }
    }

    first_ = false;
    if (changed) inst.refresh_skinning();
}

}  // namespace engine::anim
