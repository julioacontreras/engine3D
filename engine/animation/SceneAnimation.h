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
//   3. bone attachments get their bone's model matrix (BoneAttachment::offset), so the
//      transform update places them on the bone;
//   4. entities_with_events() lists the animators that recorded clip events (loop, end);
//      the session hands them to the scripts and clears them.
//
// A binding problem (no mesh_renderer, a model without a skin, an unknown clip, a state
// machine that failed to load) is logged once per entity; the entity is then drawn as the
// model is.

#include <cstdint>
#include <span>
#include <vector>

#include <entt/entity/fwd.hpp>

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

    // Binds every animator of `scene` and starts its clip or state machine.
    void start(Scene& scene, const AssetManager& assets);
    // Binds the animator of an entity created during play (scene.spawn).
    void add_entity(Scene& scene, const AssetManager& assets, entt::entity e);
    void update(Scene& scene, const AssetManager& assets, float dt, JobSystem* jobs);

    // Entities whose animator recorded events in the last update().
    std::span<const entt::entity> entities_with_events() const { return with_events_; }
    // Animators evaluated by the last update().
    std::uint32_t evaluated_count() const { return static_cast<std::uint32_t>(active_.size()); }

    // Appends the palette of `animator` (null or unbound: an unskinned entry) to `out`
    // (see animation/SkinningFrame.h).
    static void append_skin(const Animator* animator, anim::SkinningFrame& out);

private:
    void bind(Scene& scene, const AssetManager& assets, entt::entity e, Animator& a);
    void update_attachments(Scene& scene);

    struct Active {
        entt::entity entity;
        anim::AnimationInstance* instance;
    };
    std::vector<Active> active_;           // reused every frame
    std::vector<entt::entity> with_events_;  // reused every frame
};

}  // namespace engine
