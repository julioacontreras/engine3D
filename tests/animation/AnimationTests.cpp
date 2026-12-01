#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

#include "animation/AnimationGraphFile.h"
#include "animation/AnimationInstance.h"
#include "animation/Pose.h"

using namespace engine;
using namespace engine::anim;
using Catch::Approx;

namespace {

// A clip with one channel on joint 0.
AnimationClip make_clip(const std::string& name, ChannelPath path, Interpolation interp, std::vector<float> times,
                        std::vector<glm::vec4> values) {
    AnimationClip c;
    c.name = name;
    c.times = std::move(times);
    c.values = std::move(values);
    c.duration = c.times.back();
    AnimationChannel ch;
    ch.joint = 0;
    ch.path = path;
    ch.interpolation = interp;
    ch.key_count = static_cast<std::uint32_t>(c.times.size());
    c.channels.push_back(ch);
    return c;
}

// One joint; clips: "A" x 0 -> 1 over 1 s (linear), "B" x = 10 (2 s), "C" x 0 -> 4 over 0.5 s.
std::shared_ptr<AnimationSet> make_set() {
    auto set = std::make_shared<AnimationSet>();
    set->skeleton.names = {"root"};
    set->skeleton.parents = {-1};
    set->skeleton.rest = {JointPose{}};
    set->skeleton.gltf_nodes = {0};
    set->palette_joints = {0};
    set->inverse_bind = {glm::mat4(1.0f)};
    set->palette_bounds_min = {glm::vec3(-1.0f)};
    set->palette_bounds_max = {glm::vec3(1.0f)};
    set->skin_offsets = {0};
    set->clips.push_back(make_clip("A", ChannelPath::Translation, Interpolation::Linear, {0, 1}, {{0, 0, 0, 0}, {1, 0, 0, 0}}));
    set->clips.push_back(make_clip("B", ChannelPath::Translation, Interpolation::Linear, {0, 2}, {{10, 0, 0, 0}, {10, 0, 0, 0}}));
    set->clips.push_back(make_clip("C", ChannelPath::Translation, Interpolation::Linear, {0, 0.5f}, {{0, 0, 0, 0}, {4, 0, 0, 0}}));
    return set;
}

float x_of(const AnimationInstance& inst) { return inst.local_pose()[0].translation.x; }

std::shared_ptr<const AnimationGraph> parse(const std::string& text, std::vector<std::string>* errors = nullptr) {
    GraphParseResult r = parse_animation_graph_text(text, "animations/test.json");
    if (errors != nullptr) *errors = r.errors;
    return r.graph;
}

bool has(const std::vector<std::string>& messages, std::string_view needle) {
    return std::any_of(messages.begin(), messages.end(),
                       [&](const std::string& m) { return m.find(needle) != std::string::npos; });
}

}  // namespace

TEST_CASE("Clip sampling: step, linear and cubic spline", "[animation]") {
    std::vector<JointPose> pose(1);

    SECTION("step holds each key until the next one") {
        const AnimationClip c = make_clip("s", ChannelPath::Translation, Interpolation::Step, {0, 0.5f, 1},
                                          {{1, 0, 0, 0}, {2, 0, 0, 0}, {3, 0, 0, 0}});
        sample_clip(c, 0.0f, pose);
        REQUIRE(pose[0].translation.x == 1.0f);
        sample_clip(c, 0.49f, pose);
        REQUIRE(pose[0].translation.x == 1.0f);
        sample_clip(c, 0.5f, pose);
        REQUIRE(pose[0].translation.x == 2.0f);
        sample_clip(c, 0.99f, pose);
        REQUIRE(pose[0].translation.x == 2.0f);
        sample_clip(c, 5.0f, pose);  // past the end: the last key
        REQUIRE(pose[0].translation.x == 3.0f);
        sample_clip(c, -1.0f, pose);  // before the start: the first key
        REQUIRE(pose[0].translation.x == 1.0f);
    }
    SECTION("linear translation and scale") {
        const AnimationClip c = make_clip("l", ChannelPath::Scale, Interpolation::Linear, {0, 2}, {{1, 1, 1, 0}, {3, 5, 1, 0}});
        sample_clip(c, 0.5f, pose);
        REQUIRE(pose[0].scale.x == Approx(1.5f));
        REQUIRE(pose[0].scale.y == Approx(2.0f));
        REQUIRE(pose[0].translation == glm::vec3(0.0f));  // untouched
    }
    SECTION("linear rotation is a slerp") {
        const float s = std::sqrt(0.5f);
        // identity -> 90 degrees about Z (values are x, y, z, w)
        const AnimationClip c = make_clip("r", ChannelPath::Rotation, Interpolation::Linear, {0, 1}, {{0, 0, 0, 1}, {0, 0, s, s}});
        sample_clip(c, 0.5f, pose);
        const glm::quat expected = glm::angleAxis(glm::radians(45.0f), glm::vec3(0, 0, 1));
        REQUIRE(std::abs(glm::dot(pose[0].rotation, expected)) == Approx(1.0f).margin(1e-5));
        sample_clip(c, 1.0f / 3.0f, pose);
        const glm::quat third = glm::angleAxis(glm::radians(30.0f), glm::vec3(0, 0, 1));
        REQUIRE(std::abs(glm::dot(pose[0].rotation, third)) == Approx(1.0f).margin(1e-5));  // constant angular speed
    }
    SECTION("cubic spline follows the glTF Hermite formula") {
        // keys (in-tangent, value, out-tangent): t=0: (0, 1, 2), t=2: (-1, 3, 0) on x
        const AnimationClip c = make_clip("c", ChannelPath::Translation, Interpolation::CubicSpline, {0, 2},
                                          {{0, 0, 0, 0}, {1, 0, 0, 0}, {2, 0, 0, 0}, {-1, 0, 0, 0}, {3, 0, 0, 0}, {0, 0, 0, 0}});
        const float td = 2.0f;
        for (float t : {0.0f, 0.5f, 1.0f, 1.5f, 2.0f}) {
            const float u = t / td, u2 = u * u, u3 = u2 * u;
            const float expected = (2 * u3 - 3 * u2 + 1) * 1.0f + (u3 - 2 * u2 + u) * td * 2.0f + (-2 * u3 + 3 * u2) * 3.0f +
                                   (u3 - u2) * td * -1.0f;
            sample_clip(c, t, pose);
            REQUIRE(pose[0].translation.x == Approx(expected));
        }
        sample_clip(c, 0.0f, pose);
        REQUIRE(pose[0].translation.x == Approx(1.0f));  // the value, not a tangent
        sample_clip(c, 2.0f, pose);
        REQUIRE(pose[0].translation.x == Approx(3.0f));
    }
}

TEST_CASE("Quaternion interpolation and pose blending take the shorter arc", "[animation]") {
    const glm::quat a = glm::angleAxis(glm::radians(10.0f), glm::vec3(0, 1, 0));
    const glm::quat b = glm::angleAxis(glm::radians(50.0f), glm::vec3(0, 1, 0));
    const glm::quat mid = glm::angleAxis(glm::radians(30.0f), glm::vec3(0, 1, 0));
    // -b is the same rotation as b: blending toward it must not go the long way round.
    REQUIRE(std::abs(glm::dot(slerp_shortest(a, -b, 0.5f), mid)) == Approx(1.0f).margin(1e-5));
    REQUIRE(std::abs(glm::dot(nlerp_shortest(a, -b, 0.5f), mid)) == Approx(1.0f).margin(1e-5));
    REQUIRE(glm::length(nlerp_shortest(a, b, 0.3f)) == Approx(1.0f));
    REQUIRE(std::abs(glm::dot(slerp_shortest(a, b, 0.0f), a)) == Approx(1.0f));
    REQUIRE(std::abs(glm::dot(slerp_shortest(a, b, 1.0f), b)) == Approx(1.0f));

    // Two poses blended 50/50, then three poses with weights.
    std::vector<JointPose> pa(1), pb(1), pc(1), out(1);
    pa[0].translation = glm::vec3(0, 0, 0);
    pa[0].rotation = a;
    pb[0].translation = glm::vec3(2, 0, 0);
    pb[0].rotation = -b;
    pb[0].scale = glm::vec3(3.0f);
    blend_poses(pa, pb, 0.5f, out);
    REQUIRE(out[0].translation.x == Approx(1.0f));
    REQUIRE(out[0].scale.x == Approx(2.0f));
    REQUIRE(std::abs(glm::dot(out[0].rotation, mid)) == Approx(1.0f).margin(1e-5));

    pc[0].translation = glm::vec3(0, 4, 0);
    pc[0].rotation = mid;
    accumulate_pose(out, pa, 0.25f, true);
    accumulate_pose(out, pb, 0.25f, false);
    accumulate_pose(out, pc, 1.0f, false);  // weights need not sum to 1: finish divides by the total
    std::vector<JointPose> rest(1);
    finish_pose(out, 1.5f, rest);
    REQUIRE(out[0].translation.x == Approx(0.5f / 1.5f));
    REQUIRE(out[0].translation.y == Approx(4.0f / 1.5f));
    REQUIRE(glm::length(out[0].rotation) == Approx(1.0f));
    // Symmetric weights around `mid`: the average is `mid`.
    REQUIRE(std::abs(glm::dot(out[0].rotation, mid)) == Approx(1.0f).margin(1e-4));

    // Zero total weight: the rest pose.
    accumulate_pose(out, pb, 0.0f, true);
    finish_pose(out, 0.0f, rest);
    REQUIRE(out[0].translation == glm::vec3(0.0f));
}

TEST_CASE("Model-space matrices and skinning palette", "[animation]") {
    AnimationSet set;
    set.skeleton.parents = {-1, 0};
    set.skeleton.names = {"a", "b"};
    set.skeleton.rest.resize(2);
    set.skeleton.rest[0].translation = glm::vec3(0, 1, 0);
    set.skeleton.rest[1].translation = glm::vec3(0, 1, 0);
    set.palette_joints = {1};
    set.inverse_bind = {glm::translate(glm::mat4(1.0f), glm::vec3(0, -2, 0))};
    std::vector<glm::mat4> model(2), palette(1);
    std::vector<JointPose> pose = set.skeleton.rest;
    pose[0].rotation = glm::angleAxis(glm::radians(90.0f), glm::vec3(0, 0, 1));
    local_to_model(set.skeleton, pose, model);
    REQUIRE(glm::length(glm::vec3(model[1][3]) - glm::vec3(-1, 1, 0)) < 1e-5f);  // child swung about the root
    skinning_matrices(set, model, palette);
    // A vertex at the child's bind position (0, 2, 0) follows the child.
    const glm::vec3 v = glm::vec3(palette[0] * glm::vec4(0, 2, 0, 1));
    REQUIRE(glm::length(v - glm::vec3(-1, 1, 0)) < 1e-5f);
}

TEST_CASE("Cross-fade weights rise and fall linearly", "[animation]") {
    AnimationInstance inst;
    std::vector<std::string> messages;
    inst.bind(make_set(), nullptr, messages);
    REQUIRE(messages.empty());
    inst.play(0, 0.0f, 1.0f, false, true);  // A, not looping
    inst.update(0.25f);
    REQUIRE(x_of(inst) == Approx(0.25f));
    REQUIRE(inst.palette().size() == 1);

    inst.play(1, 1.0f, 1.0f, true, true);  // cross-fade to B over 1 s
    REQUIRE(inst.playback_count() == 2);
    REQUIRE(inst.current_clip() == 1);
    inst.update(0.25f);
    REQUIRE(inst.playback_weight(0) == Approx(0.75f));
    REQUIRE(inst.playback_weight(1) == Approx(0.25f));
    REQUIRE(x_of(inst) == Approx(0.75f * 0.5f + 0.25f * 10.0f));
    inst.update(0.5f);
    REQUIRE(inst.playback_weight(0) == Approx(0.25f));
    REQUIRE(inst.playback_weight(1) == Approx(0.75f));
    REQUIRE(x_of(inst) == Approx(0.25f * 1.0f + 0.75f * 10.0f));  // A ended at x = 1 and holds
    inst.update(0.25f);
    REQUIRE(inst.playback_count() == 1);
    REQUIRE(x_of(inst) == Approx(10.0f));

    // Playing the current clip again without restart changes nothing; with a fade from a
    // fade in progress, the weights still sum to 1.
    inst.play(1, 0.5f, 1.0f, true, false);
    REQUIRE(inst.playback_count() == 1);
    inst.play(0, 1.0f, 1.0f, true, true);
    inst.update(0.5f);
    inst.play(2, 1.0f, 1.0f, true, true);  // three motions now
    REQUIRE(inst.playback_count() == 3);
    inst.update(0.5f);
    float sum = 0.0f;
    for (std::uint32_t i = 0; i < inst.playback_count(); ++i) sum += inst.playback_weight(i);
    REQUIRE(sum == Approx(1.0f));
    REQUIRE(inst.playback_weight(2) == Approx(0.5f));
}

TEST_CASE("Clip time, looping and events", "[animation]") {
    AnimationInstance inst;
    std::vector<std::string> messages;
    inst.bind(make_set(), nullptr, messages);
    inst.play(0, 0.0f, 2.0f, true, true);  // A at double speed: one loop every 0.5 s
    inst.update(0.2f);
    REQUIRE(inst.current_time() == Approx(0.4f));
    REQUIRE(inst.events().empty());
    inst.update(0.4f);  // 1.2 s of clip time: wrapped once
    REQUIRE(inst.normalized_time() == Approx(0.2f));
    REQUIRE(inst.events().size() == 1);
    REQUIRE(inst.events()[0].type == AnimationEventType::Loop);
    REQUIRE(inst.events()[0].clip == 0);
    inst.clear_events();

    inst.play(2, 0.0f, 1.0f, false, true);  // C, 0.5 s, once
    inst.update(0.3f);
    inst.update(0.3f);
    REQUIRE(inst.events().size() == 1);
    REQUIRE(inst.events()[0].type == AnimationEventType::End);
    REQUIRE(x_of(inst) == Approx(4.0f));
    inst.clear_events();
    inst.update(0.3f);  // ended once only
    REQUIRE(inst.events().empty());

    inst.set_speed(0.0f);  // frozen
    inst.play(0, 0.0f, 1.0f, true, true);
    inst.update(1.0f);
    REQUIRE(inst.current_time() == 0.0f);
}

TEST_CASE("State machine: conditions, triggers, exit time, any-state and blends", "[animation]") {
    const auto graph = parse(R"({
      "parameters": { "speed": "float", "jump": "trigger", "grounded": { "type": "bool", "default": true } },
      "start": "idle",
      "states": {
        "idle": { "clip": "A" },
        "move": { "blend": { "parameter": "speed", "clips": [ { "clip": "C", "at": 4 }, { "clip": "A", "at": 1 } ] } },
        "jump": { "clip": "C", "loop": false },
        "fall": { "clip": "B" }
      },
      "transitions": [
        { "from": "idle", "to": "move", "when": [["speed", ">", 0.5]], "duration": 0 },
        { "from": "move", "to": "idle", "when": [["speed", "<=", 0.5]], "duration": 0.2 },
        { "from": "any", "to": "jump", "when": [["jump"], ["grounded"]], "duration": 0 },
        { "from": "jump", "to": "idle", "exit_time": 1, "duration": 0 },
        { "from": "any", "to": "fall", "when": [["grounded", "==", false]], "duration": 0 }
      ]
    })");
    REQUIRE(graph != nullptr);
    REQUIRE(graph->states.size() == 4);
    REQUIRE(graph->states[1].motions[0].clip == "A");  // sorted by "at"
    const auto p_speed = static_cast<std::uint32_t>(graph->find_parameter("speed"));
    const auto p_jump = static_cast<std::uint32_t>(graph->find_parameter("jump"));
    const auto p_grounded = static_cast<std::uint32_t>(graph->find_parameter("grounded"));
    const auto s_idle = graph->find_state("idle"), s_move = graph->find_state("move"), s_jump = graph->find_state("jump"),
               s_fall = graph->find_state("fall");

    AnimationInstance inst;
    std::vector<std::string> messages;
    inst.bind(make_set(), graph, messages);
    REQUIRE(messages.empty());
    REQUIRE(inst.parameter(p_grounded) == 1.0f);  // default
    inst.start_state_machine();
    inst.update(0.1f);
    REQUIRE(inst.current_state() == s_idle);

    // Float condition.
    inst.set_parameter(p_speed, 2.5f);  // halfway between A (at 1) and C (at 4)
    inst.update(0.0f);
    REQUIRE(inst.current_state() == s_move);
    inst.update(0.1f);
    // Both clips at the same normalized time; duration 1 * 0.5 + 0.5 * 0.5 = 0.75 s.
    const float phase = 0.1f / 0.75f;
    REQUIRE(inst.normalized_time() == Approx(phase));
    REQUIRE(x_of(inst) == Approx(0.5f * phase * 1.0f + 0.5f * phase * 4.0f));

    // Trigger + bool: fires from any state, and the trigger is consumed.
    inst.set_parameter(p_jump, 1.0f);
    inst.update(0.1f);
    REQUIRE(inst.current_state() == s_jump);
    REQUIRE(inst.parameter(p_jump) == 0.0f);
    REQUIRE(inst.current_clip() == 2);
    // Exit time: back to idle once the non-looping clip has played to its end.
    inst.update(0.3f);
    REQUIRE(inst.current_state() == s_jump);
    inst.update(0.3f);
    REQUIRE(inst.current_state() == s_idle);
    REQUIRE(inst.current_clip() == 0);

    // A trigger set while its other condition is false waits (it is not lost).
    inst.set_parameter(p_speed, 0.0f);
    inst.set_parameter(p_grounded, 0.0f);
    inst.set_parameter(p_jump, 1.0f);
    inst.update(0.1f);
    REQUIRE(inst.current_state() == s_fall);
    REQUIRE(inst.parameter(p_jump) == 1.0f);
    inst.set_parameter(p_grounded, 1.0f);
    inst.update(0.1f);
    REQUIRE(inst.current_state() == s_jump);

    // A direct clip suspends the state machine; set_state resumes it.
    inst.play(1, 0.0f, 1.0f, true, true);
    inst.update(0.1f);
    REQUIRE(inst.current_state() == -1);
    inst.set_state(static_cast<std::uint32_t>(s_idle), 0.0f);
    inst.update(0.1f);
    REQUIRE(inst.current_state() == s_idle);

    // A rebind (hot reload) keeps parameters and the state by name.
    inst.set_parameter(p_speed, 0.25f);
    inst.bind(make_set(), graph, messages);
    REQUIRE(inst.current_state() == s_idle);
    REQUIRE(inst.parameter(p_speed) == 0.25f);
    REQUIRE(s_move >= 0);
}

TEST_CASE("State machine: an unknown clip is reported at bind time", "[animation]") {
    const auto graph = parse(R"({ "states": { "run": { "clip": "Runn" } } })");
    REQUIRE(graph != nullptr);
    AnimationInstance inst;
    std::vector<std::string> messages;
    inst.bind(make_set(), graph, messages);
    REQUIRE(has(messages, "no clip \"Runn\""));
    inst.start_state_machine();
    inst.update(0.1f);  // plays the rest pose
    REQUIRE(x_of(inst) == 0.0f);
}

TEST_CASE("State machine files: errors say what is wrong", "[animation]") {
    std::vector<std::string> errors;
    REQUIRE(parse("[1, 2]", &errors) == nullptr);
    REQUIRE(has(errors, "animations/test.json"));
    REQUIRE(parse(R"({ "states": {} })", &errors) == nullptr);
    REQUIRE(parse("{ bad json", &errors) == nullptr);
    REQUIRE(has(errors, "not valid JSON"));

    const auto g = parse(R"({
      "parameters": { "speed": "float", "jump": "trigger", "x": "vector" },
      "states": {
        "idle": { "clip": "A" },
        "both": { "clip": "A", "blend": {} },
        "blend": { "blend": { "parameter": "jump", "clips": [ { "clip": "A", "at": 0 } ] } }
      },
      "transitions": [
        { "from": "idle", "to": "nowhere", "when": [["speed", ">", 1]] },
        { "from": "idle", "to": "idle", "when": [["speed"]] },
        { "from": "idle", "to": "idle", "when": [["jump", ">", 1]] },
        { "from": "idle", "to": "idle", "when": [["missing"]] },
        { "from": "idle", "to": "idle" },
        { "from": "any", "to": "idle", "when": [["speed", "~", 1]] },
        { "from": "idle", "to": "idle", "when": [["speed", ">=", 1]], "duration": 0.5 }
      ]
    })", &errors);
    REQUIRE(g != nullptr);
    REQUIRE(g->states.size() == 1);
    REQUIRE(g->transitions.size() == 1);
    REQUIRE(g->transitions[0].conditions[0].op == CompareOp::GreaterEqual);
    REQUIRE(g->transitions[0].duration == 0.5f);
    REQUIRE(has(errors, "parameters.x: expected the type"));
    REQUIRE(has(errors, "states.both: a state needs either"));
    REQUIRE(has(errors, "\"jump\" is not a float parameter"));
    REQUIRE(has(errors, "no state \"nowhere\""));
    REQUIRE(has(errors, "\"speed\" is a float: compare it"));
    REQUIRE(has(errors, "\"jump\" is a trigger: test it as"));
    REQUIRE(has(errors, "unknown parameter \"missing\""));
    REQUIRE(has(errors, "needs conditions (\"when\") or an \"exit_time\""));
    REQUIRE(has(errors, "unknown comparison"));
}
