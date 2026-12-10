#pragma once

// The animation system of a running scene (Phase 8): binds every Animator component to its
// entity's model (the AnimationSet the asset manager keeps for it) and state machine,
// evaluates them every frame, and moves bone attachments. Owned by the GameSession, one per
// active scene; main thread only (it uses the job system for the evaluation itself).
//
// Per frame (GameSession::update, after the scripts' on_update and before the world
// transforms):
//   1. animators whose model or state machine changed (hot reload) are bound again;
//   2. every bound animator is evaluated (AnimationInstance::update): on the job system
//      (High priority, the frame waits for it) when there are at least
//      kParallelThreshold of them, else inline. No allocation in steady state;
//   3. IK (animator "ik", animation/IkRig.h) edits the poses that have it, on the main thread
//      (feet ask the physics world where the ground is: set_ground_query); animators with root
//      motion on report what their root bone moved (root_motions(): the session moves the
//      entity or its character controller);
//   4. bone attachments get their bone's model matrix (BoneAttachment::offset), so the
//      transform update places them on the bone;
//   5. entities_with_events() lists the animators that recorded clip events (loop, end);
//      the session hands them to the scripts and clears them.
//
// A binding problem (no mesh_renderer, a model without a skin, an unknown clip, a state
// machine that failed to load) is logged once per entity; the entity is then drawn as the
// model is.

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include <entt/entity/entity.hpp>
#include <glm/glm.hpp>

#include "animation/RootMotion.h"
#include "animation/SkinningFrame.h"

namespace engine {

class AssetManager;
class JobSystem;
class Scene;
struct Animator;

namespace anim {
class AnimationInstance;
}

class SceneAnimation {
public:
    static constexpr std::uint32_t kParallelThreshold = 8;

    // Where the ground is under entity `e`'s feet: a ray from `origin` straight down (world -Y)
    // up to `max_distance`; hit point and normal. The session casts it into the physics world,
    // ignoring the entity's own character. Unset: foot IK does nothing.
    using GroundQuery = std::function<bool(entt::entity e, const glm::vec3& origin, float max_distance, glm::vec3& hit,
                                           glm::vec3& normal)>;
    void set_ground_query(GroundQuery query) { ground_ = std::move(query); }

    // What an animator's root bone moved in the last update (animation/RootMotion.h): the
    // translation in the model's frame (model units) and the turn.
    struct RootMotionOutput {
        entt::entity entity = entt::null;
        anim::RootMotionDelta delta;
    };
    std::span<const RootMotionOutput> root_motions() const { return root_motions_; }

    // Binds every animator of `scene` and starts its clip or state machine.
    void start(Scene& scene, const AssetManager& assets);
    // Binds the animator of an entity created during play (scene.spawn).
    void add_entity(Scene& scene, const AssetManager& assets, entt::entity e);
    void update(Scene& scene, const AssetManager& assets, float dt, JobSystem* jobs);

    // Entities whose animator recorded events in the last update().
    std::span<const entt::entity> entities_with_events() const { return with_events_; }
    // Animators evaluated by the last update().
    std::uint32_t evaluated_count() const { return static_cast<std::uint32_t>(active_.size()); }

    // Appends the palette and morph weights of `animator` (null or unbound: an unskinned entry)
    // to `out` (see animation/SkinningFrame.h).
    static void append_skin(const Animator* animator, anim::SkinningFrame& out);

private:
    void bind(Scene& scene, const AssetManager& assets, entt::entity e, Animator& a);
    void update_attachments(Scene& scene);
    static glm::mat4 current_world(const Scene& scene, entt::entity e);

    struct Active {
        entt::entity entity;
        Animator* animator;
    };
    std::vector<Active> active_;           // reused every frame
    std::vector<entt::entity> with_events_;  // reused every frame
    std::vector<RootMotionOutput> root_motions_;  // reused every frame
    GroundQuery ground_;
};

}  // namespace engine
