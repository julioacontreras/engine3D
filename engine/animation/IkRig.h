#pragma once

// The IK setup of one animator (Phase 8; docs/animation.md "IK"): two-bone chains (legs that
// stand on the ground, arms that reach for targets), a pelvis that lowers so the lower foot can
// reach, and a look-at bone. Applied to an AnimationInstance's pose after its clips were
// blended (AnimationInstance::update), on the main thread, because ground chains ask the
// physics world where the ground is (GroundQuery).
//
// Ground chains (feet). Every frame, for each foot: a ray straight down through the foot's
// animated position finds the ground; the foot's offset is the ground's height relative to the
// entity's origin (the character's feet), within +-max_step, smoothed (half-life `smoothing`).
// The pelvis goes down by the lowest (negative) offset so the lower foot can reach without
// stretching; each leg is then solved so its foot keeps its animated height above the ground
// under it (a raised foot stays raised), and the foot turns to lie on the ground's slope (at
// most `foot_alignment`). On flat ground every offset is 0 and the pose is unchanged.
//
// Effector chains (hands). A script gives a world position and a weight (set_target); the chain
// reaches for it (two-bone IK), blended by the weight. Without a target the chain is untouched.
//
// Look-at. A bone (the head) turns so its `axis` points at a world position, at most
// `max_angle` away from where the animation points it, blended by the weight, which eases in
// and out (half-life `smoothing`).
//
// bind() resolves bone names (allocates; unknown names are reported in `messages`), apply()
// does not allocate.

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include <glm/glm.hpp>

#include "animation/AnimationData.h"

namespace engine::anim {

class AnimationInstance;

struct IkChainDesc {
    std::string name;                  // how scripts address it ("left_foot", "right_hand")
    std::array<std::string, 3> bones;  // upper, middle, end (thigh, shin, foot)
    bool ground = false;               // a foot: placed on the ground under it
    glm::vec3 pole{0.0f, 0.0f, 1.0f};  // model space: where the middle joint bends when the chain is straight
};

struct IkDesc {
    std::vector<IkChainDesc> chains;
    std::string pelvis;              // lowered for ground chains; empty = none
    float max_step = 0.5f;           // m (world): the most a foot is raised or lowered
    float smoothing = 0.06f;         // s: half-life of foot, pelvis and weight changes
    float foot_alignment = 0.5236f;  // radians (30 degrees): the most a foot tilts to the slope
    bool feet = true;                // ground chains are on (scripts: e:set_foot_ik)
    // Look-at
    std::string look_bone;           // empty = none
    glm::vec3 look_axis{0.0f, 0.0f, 1.0f};  // the bone's local aiming axis
    float look_max_angle = 1.2217f;  // radians (70 degrees)
    bool empty() const { return chains.empty() && look_bone.empty(); }
};

// Where the ground is: a ray from `origin` going down (world -Y) up to `max_distance` metres.
// Returns false when nothing is hit; else the hit point and the surface normal.
using GroundQuery = std::function<bool(const glm::vec3& origin, float max_distance, glm::vec3& hit, glm::vec3& normal)>;

class IkRig {
public:
    void set_desc(IkDesc desc) { desc_ = std::move(desc); }
    const IkDesc& desc() const { return desc_; }

    // Resolves the bones against `set`'s skeleton. Messages (one line each) for unknown bones;
    // such a chain or look-at is off.
    void bind(const AnimationSet& set, std::vector<std::string>& messages);
    bool active() const;

    // ---- Control (main thread; scripts) ----
    std::int32_t find_chain(std::string_view name) const;
    std::uint32_t chain_count() const { return static_cast<std::uint32_t>(chains_.size()); }
    const std::string& chain_name(std::uint32_t i) const { return desc_.chains[i].name; }
    bool chain_is_ground(std::uint32_t i) const { return desc_.chains[i].ground; }
    void set_target(std::uint32_t chain, const glm::vec3& world, float weight);
    void clear_target(std::uint32_t chain);
    void set_feet_enabled(bool on) { desc_.feet = on; }
    bool feet_enabled() const { return desc_.feet; }
    bool has_look_at() const { return look_joint_ >= 0; }
    void set_look_target(const glm::vec3& world, float weight);
    void clear_look_target() { look_wanted_ = 0.0f; }
    // The last foot offsets and pelvis offset applied (m, world): diagnostics and tests.
    float foot_offset(std::uint32_t chain) const { return chain < chains_.size() ? chains_[chain].offset : 0.0f; }
    float pelvis_offset() const { return pelvis_offset_; }

    // Applies the rig to the instance's last evaluated pose. `world`: the model's world matrix
    // this frame (the entity's). `ground` may be null (ground chains then do nothing).
    void apply(AnimationInstance& instance, const glm::mat4& world, const GroundQuery* ground, float dt);

private:
    struct Chain {
        std::array<std::int32_t, 3> joints{-1, -1, -1};
        bool has_target = false;
        glm::vec3 target{0.0f};  // world
        float weight = 0.0f;
        float offset = 0.0f;     // ground chains: smoothed ground offset (m, world)
        glm::vec3 normal{0.0f, 1.0f, 0.0f};  // smoothed ground normal (world)
    };
    IkDesc desc_;
    std::vector<Chain> chains_;
    std::int32_t pelvis_joint_ = -1;
    std::int32_t look_joint_ = -1;
    glm::vec3 look_target_{0.0f};
    float look_wanted_ = 0.0f;  // requested weight
    float look_weight_ = 0.0f;  // smoothed
    float pelvis_offset_ = 0.0f;
    bool first_ = true;
};

}  // namespace engine::anim
