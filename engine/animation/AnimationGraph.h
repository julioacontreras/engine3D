#pragma once

// Animation state machine definitions (Phase 8): data-driven, from JSON (a file in the
// game's animations/ folder, or inline in a scene's animator component). The format is
// documented in docs/animation.md; the parser is animation/AnimationGraphJson.h.
//
// A definition names clips, not clip indices: the same file can drive every model that has
// clips with those names. AnimationInstance resolves the names when it binds to a model.
// Immutable once parsed and shared (std::shared_ptr<const AnimationGraph>).
//
//   parameters   named floats, bools and triggers that scripts set
//   states       a clip (or a 1D blend of clips driven by a float parameter), a speed and
//                whether it loops
//   transitions  from a state (or any state) to another, when every condition holds and
//                (optionally) the state has played past an exit time; cross-fades over
//                `duration` seconds

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace engine::anim {

enum class ParameterType : std::uint8_t { Float, Bool, Trigger };

struct GraphParameter {
    std::string name;
    ParameterType type = ParameterType::Float;
    float default_value = 0.0f;  // bools and triggers: 0 or 1
};

enum class CompareOp : std::uint8_t { Greater, Less, GreaterEqual, LessEqual, Equal, NotEqual, IsTrue, IsFalse };

// `parameter` compared with `value` (floats), or tested (bools: IsTrue / IsFalse; triggers:
// IsTrue, and the transition that fires resets the trigger).
struct GraphCondition {
    std::uint32_t parameter = 0;
    CompareOp op = CompareOp::IsTrue;
    float value = 0.0f;
};

// A clip of a state, placed on the blend parameter's axis at `at` (single-clip states: 0).
struct GraphMotion {
    std::string clip;
    float at = 0.0f;
};

inline constexpr std::uint32_t kMaxBlendMotions = 8;

struct GraphState {
    std::string name;
    // One clip, or a 1D blend: clips sorted by `at`; the parameter's value picks the two
    // neighbours and their weights (clamped at the ends). Blended clips play in sync (same
    // normalized time), so a walk and a run keep their feet together.
    std::vector<GraphMotion> motions;
    std::int32_t blend_parameter = -1;  // float parameter, for blends
    float speed = 1.0f;                 // >= 0
    bool loop = true;
    // Root motion (docs/animation.md "Root motion"): "root_motion": true / false / "bone name".
    // -1 = as the animator says, 0 = off in this state, 1 = on (with `root_bone` when not empty,
    // else the animator's bone).
    std::int8_t root_motion = -1;
    std::string root_bone;
};

struct GraphTransition {
    static constexpr std::int32_t kAnyState = -1;
    std::int32_t from = kAnyState;  // state index, or kAnyState (never to the state it is in)
    std::uint32_t to = 0;
    float duration = 0.2f;          // cross-fade seconds (0 = cut)
    // Normalized time of the source state (1 = the end of its clip, 2 = the end of its second
    // loop) from which the transition may fire; < 0 = no exit time. With no conditions, the
    // transition fires as soon as the exit time is reached.
    float exit_time = -1.0f;
    std::vector<GraphCondition> conditions;
};

struct AnimationGraph {
    std::vector<GraphParameter> parameters;
    std::vector<GraphState> states;
    std::vector<GraphTransition> transitions;  // checked in order: the first that holds fires
    std::uint32_t start_state = 0;

    std::int32_t find_parameter(std::string_view name) const;
    std::int32_t find_state(std::string_view name) const;
};

}  // namespace engine::anim
