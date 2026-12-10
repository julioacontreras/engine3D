#pragma once

// The animation runtime of one animated entity (Phase 8): what plays, the state machine's
// parameters and state, and the pose buffers. Owned by the entity's Animator component;
// evaluated by SceneAnimation (animation/SceneAnimation.h), possibly on a worker thread
// (one instance is never touched by two threads at once).
//
// Playback. Up to kMaxPlaybacks motions play at once: the newest one (the "current" one,
// which scripts query and which reports events) and older ones that are fading out. A
// cross-fade over d seconds raises the new motion's weight linearly from 0 to 1 while the
// others fall to 0 in proportion; with d = 0 the new motion replaces the others at once.
// A motion is a single clip (play()) or a state of the state machine, which can be a 1D
// blend of two neighbouring clips picked by a float parameter (played in sync: the same
// normalized time for both, the duration interpolated between theirs).
//
// Each update() (no allocation, no locks):
//   1. advances every motion by dt * speed (looping wraps; a non-looping motion stops at
//      its end); the current motion records a Loop or End event;
//   2. advances the cross-fade;
//   3. runs the state machine: the first transition (file order) whose conditions hold
//      fires and cross-fades to its target; triggers it tested are reset;
//   4. samples the clips, blends them by weight into the local pose, computes the
//      model-space joint matrices and the skinning palette (the previous palette is kept
//      for motion vectors) and the model-space bounds of the skinned mesh; samples and
//      blends the morph target weights the same way (script overrides win).
//
// Root motion (animation/RootMotion.h): when on (set_root_motion, or a state's
// "root_motion"), the root bone's movement between the previous and this update is taken out
// of every clip that plays and summed over the playing motions by weight (blends and
// cross-fades blend the motion too; a motion without root motion counts as standing still):
// root_delta(). The owner moves the entity by it.
//
// IK (animation/IkRig.h) edits the evaluated pose afterwards through edit_local_pose(),
// refresh_model() and refresh_skinning().
//
// bind() is the only function that allocates (scene start, spawn, hot reload).

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <glm/glm.hpp>

#include "animation/AnimationData.h"
#include "animation/AnimationGraph.h"
#include "animation/RootMotion.h"

namespace engine::anim {

inline constexpr std::uint32_t kNoClip = ~0u;
inline constexpr std::uint32_t kMaxPlaybacks = 4;
inline constexpr std::uint32_t kMaxEventsPerUpdate = 8;

enum class AnimationEventType : std::uint8_t {
    Loop,  // the current motion wrapped around (once per update, however many times it wrapped)
    End,   // the current, non-looping motion reached its end (once)
};

struct AnimationEvent {
    AnimationEventType type = AnimationEventType::Loop;
    std::uint32_t clip = kNoClip;  // the current motion's main clip (for a blend, the heavier one)
};

class AnimationInstance {
public:
    // Binds to a model's animation data and an optional state machine. Allocates the pose
    // buffers, resolves the state machine's clip names (unknown names are reported in
    // `messages`, one line each; such a state plays the rest pose). A rebind (hot reload)
    // keeps parameter values by name and the current state or clip by name when they still
    // exist. Without `set` the instance is unbound.
    void bind(std::shared_ptr<const AnimationSet> set, std::shared_ptr<const AnimationGraph> graph,
              std::vector<std::string>& messages);
    void unbind();
    bool bound() const { return set_ != nullptr; }
    const AnimationSet* set() const { return set_.get(); }
    const std::shared_ptr<const AnimationSet>& set_ptr() const { return set_; }
    const AnimationGraph* graph() const { return graph_.get(); }
    const std::shared_ptr<const AnimationGraph>& graph_ptr() const { return graph_; }

    // ---- Control (main thread) --------------------------------------------------------
    // Plays a clip (leaving the state machine until set_state()). With `restart` false,
    // playing the clip that is already current only changes its speed and looping.
    void play(std::uint32_t clip, float fade_seconds, float speed, bool loop, bool restart);
    // Switches the state machine to `state` (cross-fading). With `restart` false, the state
    // that is already current keeps playing.
    void set_state(std::uint32_t state, float fade_seconds, bool restart = false);
    // Starts the state machine's start state (no fade). No graph: nothing happens.
    void start_state_machine();
    // Stops everything: the rest pose.
    void stop();

    // Parameters of the state machine, by index into graph()->parameters. Triggers are 1
    // while set; a transition that tests one resets it.
    std::uint32_t parameter_count() const { return static_cast<std::uint32_t>(parameters_.size()); }
    void set_parameter(std::uint32_t index, float value);
    float parameter(std::uint32_t index) const;

    // Root motion. `bone` empty: the topmost joint that a clip translates. Allocates (the
    // per-clip setups): call at bind time or from scripts, not every frame. Returns false
    // (root motion stays off) when the bone is unknown or no bone moves; `message` says why.
    bool set_root_motion(bool enabled, std::string_view bone, const RootMotionOptions& options, std::string& message);
    void set_root_motion_enabled(bool enabled) { root_enabled_ = enabled && root_slot_ >= 0; }
    bool root_motion_enabled() const { return root_enabled_; }
    // The root bone's name ("" when root motion has no bone).
    std::string_view root_bone() const;
    // The motion the last update() extracted (character frame, model units; see RootMotion.h).
    const RootMotionDelta& root_delta() const { return root_delta_; }

    // Morph target weights (all groups, AnimationSet::morph_groups): the last update's values.
    std::span<const float> morph_weights() const { return evaluated_ ? std::span<const float>(morph_weights_) : std::span<const float>(); }
    std::span<const float> previous_morph_weights() const {
        return evaluated_ ? std::span<const float>(previous_morph_weights_) : std::span<const float>();
    }
    // A script's value for weight `index` (overrides the clips until cleared). NaN clears it.
    void set_morph_weight(std::uint32_t index, float value);
    void clear_morph_weights();

    // Multiplies the time of everything that plays (0 freezes the pose, cross-fades too).
    void set_speed(float speed) { speed_ = speed; }
    float speed() const { return speed_; }

    // ---- Queries -----------------------------------------------------------------------
    // The current state, or -1 (no state machine, or a clip played directly).
    std::int32_t current_state() const;
    // The current motion's main clip (kNoClip when nothing plays).
    std::uint32_t current_clip() const;
    // Seconds into current_clip() (0..duration), and the motion's normalized time in the
    // current cycle (0..1).
    float current_time() const;
    float normalized_time() const;
    // Number of motions playing (the current one plus those fading out).
    std::uint32_t playback_count() const { return playback_count_; }
    // Weight of playback i (0 = oldest); the last one is the current motion.
    float playback_weight(std::uint32_t i) const { return i < playback_count_ ? playbacks_[i].weight : 0.0f; }

    // ---- Evaluation ----------------------------------------------------------------------
    void update(float dt);

    // Results of the last update(). Empty before the first update after bind().
    std::span<const glm::mat4> model_matrices() const { return model_; }  // per skeleton joint
    std::span<const glm::mat4> palette() const { return evaluated_ ? std::span<const glm::mat4>(palette_) : std::span<const glm::mat4>(); }
    std::span<const glm::mat4> previous_palette() const {
        return evaluated_ ? std::span<const glm::mat4>(previous_palette_) : std::span<const glm::mat4>();
    }
    std::span<const JointPose> local_pose() const { return local_; }
    // Pose editing after update() (IK): change the local pose, then refresh_model() (model
    // matrices from the local pose) and, when done, refresh_skinning() (this frame's palette
    // and bounds; last frame's palette stays).
    std::span<JointPose> edit_local_pose() { return local_; }
    void refresh_model();
    void refresh_skinning();
    // Model-space box of the skinned mesh in the current pose; false if there is none.
    bool bounds(glm::vec3& out_min, glm::vec3& out_max) const {
        out_min = bounds_min_;
        out_max = bounds_max_;
        return has_bounds_;
    }

    // Events recorded by update() calls since the last clear_events() (the owner dispatches
    // and clears them on the main thread). At most kMaxEventsPerUpdate are kept.
    std::span<const AnimationEvent> events() const { return {events_.data(), event_count_}; }
    void clear_events() { event_count_ = 0; }

private:
    struct Playback {
        std::int32_t state = -1;       // graph state, or -1 for a clip played directly
        std::uint32_t clip = kNoClip;  // the direct clip
        float speed = 1.0f;
        bool loop = true;
        float phase = 0.0f;            // normalized time in the current cycle, [0, 1]
        std::uint32_t loops = 0;       // completed cycles
        bool ended = false;
        float weight = 1.0f;
        float fade_from = 0.0f;        // weight when the current cross-fade started
        // Resolved each update: up to two clips and the weight of the second.
        std::uint32_t clip_a = kNoClip;
        std::uint32_t clip_b = kNoClip;
        float blend_b = 0.0f;
        // Root motion: the phase before this update's time step and the wraps it made; the
        // root slot (index into root_joints_) or -1.
        float previous_phase = 0.0f;
        std::uint32_t wraps = 0;
        bool advanced = false;  // the time step ran for this motion this update
        std::int32_t root_slot = -1;
    };

    void push_playback(const Playback& p, float fade_seconds);
    void resolve(Playback& p) const;
    float duration_of(const Playback& p) const;
    bool conditions_hold(const GraphTransition& t) const;
    void run_state_machine();
    void evaluate_pose();
    void record(AnimationEventType type, std::uint32_t clip);
    std::int32_t root_slot_of(const Playback& p) const;
    std::int32_t add_root_joint(std::uint32_t joint);
    void prepare_root_setups();
    void extract_root_motion();
    void sample_into(const Playback& p, std::uint32_t clip, std::span<JointPose> pose) const;
    void evaluate_morph_weights();
    void resolve_root_motion(std::vector<std::string>& messages);

    std::shared_ptr<const AnimationSet> set_;
    std::shared_ptr<const AnimationGraph> graph_;
    // Per graph state: first entry in motion_clips_ (motions in graph order), and the clip
    // index each motion resolved to (kNoClip if the model has no such clip).
    std::vector<std::uint32_t> state_first_motion_;
    std::vector<std::uint32_t> motion_clips_;
    std::vector<float> parameters_;

    std::array<Playback, kMaxPlaybacks> playbacks_{};
    std::uint32_t playback_count_ = 0;
    float fade_elapsed_ = 0.0f;
    float fade_duration_ = 0.0f;
    float speed_ = 1.0f;

    std::vector<JointPose> local_;
    std::vector<JointPose> scratch_;
    std::vector<glm::mat4> model_;
    std::vector<glm::mat4> palette_;
    std::vector<glm::mat4> previous_palette_;
    glm::vec3 bounds_min_{0.0f};
    glm::vec3 bounds_max_{0.0f};
    bool has_bounds_ = false;
    bool evaluated_ = false;

    std::array<AnimationEvent, kMaxEventsPerUpdate> events_{};
    std::uint32_t event_count_ = 0;

    // Root motion: the joints in use (the animator's bone, then states' own bones), a setup per
    // (joint, clip) (root_setups_[slot * clips + clip]), the animator's slot and per-state slots
    // (-1: as the animator, -2: off).
    std::vector<std::uint32_t> root_joints_;
    std::vector<RootMotionSetup> root_setups_;
    std::vector<std::int32_t> state_root_slots_;
    std::int32_t root_slot_ = -1;
    bool root_enabled_ = false;
    RootMotionOptions root_options_;
    std::string root_bone_request_;  // as configured (kept over rebinds)
    bool root_wanted_ = false;       // the animator's switch (scene file / scripts)
    RootMotionDelta root_delta_;

    // Morph weights (one per AnimationSet morph weight).
    std::vector<float> morph_weights_;
    std::vector<float> previous_morph_weights_;
    std::vector<float> morph_scratch_;
    std::vector<float> morph_accum_;
    std::vector<float> morph_overrides_;  // NaN = none
    bool has_morph_overrides_ = false;
};

}  // namespace engine::anim
