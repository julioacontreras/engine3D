// Phase 8 leftovers: root motion, morph target weights, animation of non-skinned nodes, LODs of
// skinned meshes, two-bone IK, look-at and foot placement.

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

#include "animation/AnimationGraphFile.h"
#include "animation/AnimationInstance.h"
#include "animation/Ik.h"
#include "animation/IkRig.h"
#include "animation/Pose.h"
#include "animation/RootMotion.h"
#include "animation/TestRig.h"
#include "assets/GltfLoader.h"
#include "assets/MeshLod.h"

using namespace engine;
using namespace engine::anim;
using Catch::Approx;

namespace {

constexpr float kPi = 3.14159265358979f;

bool near(const glm::vec3& a, const glm::vec3& b, float eps = 1e-4f) { return glm::length(a - b) < eps; }

AnimationChannel channel(std::uint32_t joint, ChannelPath path, std::uint32_t first_key, std::uint32_t keys,
                         std::uint32_t first_value, Interpolation interp = Interpolation::Linear) {
    AnimationChannel c;
    c.joint = joint;
    c.path = path;
    c.interpolation = interp;
    c.first_key = first_key;
    c.key_count = keys;
    c.first_value = first_value;
    return c;
}

// Two joints: "armature" (rest rotation `armature_rotation`) and its child "hips" at (0, 1, 0) in
// model space. Clips (1 s each):
//   "Walk"  the hips go forward 2 model units along +Z (linear), with a bob in Y
//   "Stand" the hips stay at their rest position
//   "Turn"  the hips turn 90 degrees about model +Y while going 1 unit forward
// The armature's local frame maps model positions through its rotation, so the clips' keys are
// written in its local frame (inverse rotation), as an exporter with a Z-up armature does.
std::shared_ptr<AnimationSet> make_walker(const glm::quat& armature_rotation = glm::quat(1, 0, 0, 0)) {
    auto set = std::make_shared<AnimationSet>();
    Skeleton& sk = set->skeleton;
    sk.names = {"armature", "hips"};
    sk.parents = {-1, 0};
    const glm::quat inv = glm::inverse(armature_rotation);
    JointPose arm;
    arm.rotation = armature_rotation;
    JointPose hips;
    hips.translation = inv * glm::vec3(0, 1, 0);
    sk.rest = {arm, hips};
    sk.gltf_nodes = {0, 1};
    set->palette_joints = {1};
    set->inverse_bind = {glm::mat4(1.0f)};
    set->palette_bounds_min = {glm::vec3(-1)};
    set->palette_bounds_max = {glm::vec3(1)};
    set->skin_offsets = {0};
    set->rigid_offset = 1;
    const auto local = [&](glm::vec3 model) { return glm::vec4(inv * model, 0.0f); };
    {
        AnimationClip c;
        c.name = "Walk";
        c.times = {0.0f, 0.5f, 1.0f};
        c.values = {local({0, 1, 0}), local({0, 1.1f, 1}), local({0, 1, 2})};
        c.channels.push_back(channel(1, ChannelPath::Translation, 0, 3, 0));
        c.duration = 1.0f;
        set->clips.push_back(c);
    }
    {
        AnimationClip c;
        c.name = "Stand";
        c.times = {0.0f, 1.0f};
        c.values = {local({0, 1, 0}), local({0, 1, 0})};
        c.channels.push_back(channel(1, ChannelPath::Translation, 0, 2, 0));
        c.duration = 1.0f;
        set->clips.push_back(c);
    }
    {
        AnimationClip c;
        c.name = "Turn";
        c.times = {0.0f, 1.0f};
        c.values = {local({0, 1, 0}), local({0, 1, 1})};
        c.channels.push_back(channel(1, ChannelPath::Translation, 0, 2, 0));
        // Rotation keys (x, y, z, w) of the hips' local rotation: model yaw 0 -> 90 degrees.
        const glm::quat q0 = inv * glm::quat(1, 0, 0, 0) * armature_rotation;
        const glm::quat q1 = inv * glm::angleAxis(kPi / 2, glm::vec3(0, 1, 0)) * armature_rotation;
        c.times.insert(c.times.end(), {0.0f, 1.0f});
        c.values.push_back(glm::vec4(q0.x, q0.y, q0.z, q0.w));
        c.values.push_back(glm::vec4(q1.x, q1.y, q1.z, q1.w));
        c.channels.push_back(channel(1, ChannelPath::Rotation, 2, 2, 2));
        c.duration = 1.0f;
        set->clips.push_back(c);
    }
    return set;
}

// The hips' model-space position in the instance's current pose.
glm::vec3 hips_model(const AnimationInstance& inst) { return glm::vec3(inst.model_matrices()[1][3]); }

std::shared_ptr<const AnimationGraph> parse(const std::string& text) {
    return parse_animation_graph_text(text, "animations/test.json").graph;
}

}  // namespace

// ---- Root motion ---------------------------------------------------------------------------

TEST_CASE("Root motion: extraction between two times, across loop wraps", "[animation][root_motion]") {
    for (const glm::quat armature : {glm::quat(1, 0, 0, 0), glm::angleAxis(-kPi / 2, glm::vec3(1, 0, 0))}) {
        const auto set = make_walker(armature);
        const AnimationClip& walk = set->clips[0];
        const RootMotionSetup setup = make_root_motion_setup(set->skeleton, walk, 1);
        REQUIRE(near(setup.ref_position, glm::vec3(0, 1, 0)));
        const RootMotionOptions opts;

        RootMotionDelta d = root_motion_between(walk, set->skeleton, setup, 0.0f, 0.5f, 0, opts);
        CHECK(near(d.translation, glm::vec3(0, 0, 1)));  // the bob stays in the pose
        CHECK(d.yaw == Approx(0.0f).margin(1e-5));
        // 0.75 -> end (0.5), start -> 0.25 (0.5): one unit.
        d = root_motion_between(walk, set->skeleton, setup, 0.75f, 0.25f, 1, opts);
        CHECK(near(d.translation, glm::vec3(0, 0, 1)));
        // Two wraps: the rest of this cycle, a whole cycle, the start of the next.
        d = root_motion_between(walk, set->skeleton, setup, 0.5f, 0.5f, 2, opts);
        CHECK(near(d.translation, glm::vec3(0, 0, 4)));
        RootMotionOptions vertical;
        vertical.vertical = true;
        d = root_motion_between(walk, set->skeleton, setup, 0.0f, 0.5f, 0, vertical);
        CHECK(near(d.translation, glm::vec3(0, 0.1f, 1)));

        // In the pose the hips stay where the clip starts (horizontally).
        JointPose p = set->skeleton.rest[1];
        sample_joint(walk, 1, 0.5f, p);
        remove_root_motion(p, setup, opts);
        const glm::vec3 model = armature * p.translation;
        CHECK(near(model, glm::vec3(0, 1.1f, 0)));
    }
}

TEST_CASE("Root motion: accumulation over updates; the pose stays in place", "[animation][root_motion]") {
    const auto set = make_walker(glm::angleAxis(-kPi / 2, glm::vec3(1, 0, 0)));
    AnimationInstance inst;
    std::vector<std::string> messages;
    std::string message;
    REQUIRE(inst.set_root_motion(true, "", RootMotionOptions{}, message));
    inst.bind(set, nullptr, messages);
    REQUIRE(messages.empty());
    REQUIRE(inst.root_motion_enabled());
    CHECK(inst.root_bone() == "hips");  // the topmost translated bone
    inst.play(0, 0.0f, 1.0f, true, true);
    RootMotionDelta total;
    float max_z = 0.0f;
    for (int i = 0; i < 90; ++i) {  // 1.5 s at 60 Hz
        inst.update(1.0f / 60.0f);
        total = compose(total, inst.root_delta());
        max_z = std::max(max_z, std::abs(hips_model(inst).z));
    }
    CHECK(total.translation.z == Approx(3.0f).margin(1e-3));
    CHECK(total.translation.x == Approx(0.0f).margin(1e-4));
    CHECK(max_z < 1e-4f);  // the mesh does not walk away from the entity

    // Off: the clip moves the hips again and nothing is extracted.
    inst.set_root_motion_enabled(false);
    inst.update(1.0f / 60.0f);
    CHECK(inst.root_delta().translation == glm::vec3(0.0f));
    CHECK(std::abs(hips_model(inst).z) > 0.5f);
}

TEST_CASE("Root motion: turning clips turn the character; the forward motion follows the turn",
          "[animation][root_motion]") {
    const auto set = make_walker();
    AnimationInstance inst;
    std::vector<std::string> messages;
    std::string message;
    inst.set_root_motion(true, "hips", RootMotionOptions{}, message);
    inst.bind(set, nullptr, messages);
    inst.play(2, 0.0f, 1.0f, false, true);  // Turn, once
    RootMotionDelta total;
    float max_yaw = 0.0f;
    for (int i = 0; i < 60; ++i) {
        inst.update(1.0f / 60.0f);
        total = compose(total, inst.root_delta());
        const glm::vec3 fwd = glm::mat3(inst.model_matrices()[1]) * glm::vec3(0, 0, 1);
        max_yaw = std::max(max_yaw, std::abs(std::atan2(fwd.x, fwd.z)));
    }
    CHECK(total.yaw == Approx(kPi / 2).margin(1e-3));
    CHECK(max_yaw < 1e-3f);  // the heading is out of the pose
    // The clip goes 1 unit straight along model +Z while it turns: composed in the character's
    // frame (each step turned by the heading so far), the entity follows the same straight path.
    CHECK(near(total.translation, glm::vec3(0, 0, 1), 0.01f));
}

TEST_CASE("Root motion: blended across a cross-fade; states switch it", "[animation][root_motion]") {
    const auto set = make_walker();
    const auto graph = parse(R"({
      "parameters": { "stop": "bool" },
      "states": { "walk": { "clip": "Walk" }, "stand": { "clip": "Stand" }, "slide": { "clip": "Walk", "root_motion": false } },
      "transitions": [ { "from": "walk", "to": "stand", "when": [["stop"]], "duration": 1 } ] })");
    REQUIRE(graph);
    REQUIRE(graph->states[2].root_motion == 0);
    AnimationInstance inst;
    std::vector<std::string> messages;
    std::string message;
    inst.set_root_motion(true, "", RootMotionOptions{}, message);
    inst.bind(set, graph, messages);
    inst.start_state_machine();
    const float dt = 1.0f / 60.0f;
    inst.update(dt);
    inst.update(dt);
    const float walking = inst.root_delta().translation.z;
    CHECK(walking == Approx(2.0f * dt).margin(1e-4));
    inst.set_parameter(0, 1.0f);
    inst.update(dt);  // the fade starts: no motion from "stand" yet, full from "walk"
    for (int i = 0; i < 30; ++i) inst.update(dt);
    // About half way through the 1 s fade: half the speed.
    CHECK(inst.root_delta().translation.z == Approx(walking * 0.5f).margin(walking * 0.05f));
    for (int i = 0; i < 40; ++i) inst.update(dt);
    CHECK(inst.root_delta().translation.z == Approx(0.0f).margin(1e-6));

    inst.set_state(2, 0.0f, true);  // "root_motion": false in that state
    inst.update(dt);
    inst.update(dt);
    CHECK(inst.root_delta().translation == glm::vec3(0.0f));
}

TEST_CASE("Root motion: an unknown bone is reported and root motion stays off", "[animation][root_motion]") {
    AnimationInstance inst;
    std::vector<std::string> messages;
    std::string message;
    inst.set_root_motion(true, "pelvis", RootMotionOptions{}, message);
    inst.bind(make_walker(), nullptr, messages);
    REQUIRE(messages.size() == 1);
    CHECK(messages[0].find("no bone \"pelvis\"") != std::string::npos);
    CHECK(!inst.root_motion_enabled());
}

// ---- Morph target weights ------------------------------------------------------------------

namespace {

// One joint, one morph group of 2 targets (defaults 0.5, 0) and a clip "Morph" whose weights go
// (0, 1) -> (1, 0) over 1 s with `interp`.
std::shared_ptr<AnimationSet> make_morph_set(Interpolation interp) {
    auto set = std::make_shared<AnimationSet>();
    set->skeleton.names = {"root"};
    set->skeleton.parents = {-1};
    set->skeleton.rest = {JointPose{}};
    set->skeleton.gltf_nodes = {0};
    set->palette_joints = {0};
    set->inverse_bind = {glm::mat4(1.0f)};
    set->palette_bounds_min = {glm::vec3(-1)};
    set->palette_bounds_max = {glm::vec3(1)};
    MorphGroup g;
    g.name = "face";
    g.target_count = 2;
    g.default_weights = {0.5f, 0.0f};
    set->morph_groups.push_back(g);
    set->morph_weight_count = 2;
    AnimationClip c;
    c.name = "Morph";
    c.times = {0.0f, 1.0f};
    if (interp == Interpolation::CubicSpline) {
        // in-tangents, values, out-tangents per key (zero tangents: smoothstep)
        c.weight_values = {0, 0, 0, 1, 0, 0, /* key 1 */ 0, 0, 1, 0, 0, 0};
    } else {
        c.weight_values = {0, 1, 1, 0};
    }
    c.weight_channels.push_back(channel(0, ChannelPath::Weights, 0, 2, 0, interp));
    c.duration = 1.0f;
    set->clips.push_back(c);
    AnimationClip still;
    still.name = "Still";
    still.duration = 1.0f;
    still.times = {0.0f, 1.0f};
    still.values = {glm::vec4(0), glm::vec4(0)};
    still.channels.push_back(channel(0, ChannelPath::Translation, 0, 2, 0));
    set->clips.push_back(still);
    return set;
}

}  // namespace

TEST_CASE("Morph weights: sampling (step, linear, cubic), defaults, blending, overrides", "[animation][morph]") {
    {
        const auto set = make_morph_set(Interpolation::Linear);
        std::vector<float> w(2);
        default_morph_weights(set->morph_groups, w);
        CHECK(w == std::vector<float>{0.5f, 0.0f});
        sample_clip_weights(set->clips[0], set->morph_groups, 0.25f, w);
        CHECK(w[0] == Approx(0.25f));
        CHECK(w[1] == Approx(0.75f));
        sample_clip_weights(set->clips[0], set->morph_groups, 5.0f, w);  // clamped to the last key
        CHECK(w[0] == Approx(1.0f));
    }
    {
        auto set = make_morph_set(Interpolation::Step);
        std::vector<float> w(2);
        sample_clip_weights(set->clips[0], set->morph_groups, 0.9f, w);
        CHECK(w == std::vector<float>{0.0f, 1.0f});
    }
    {
        const auto set = make_morph_set(Interpolation::CubicSpline);
        std::vector<float> w(2);
        sample_clip_weights(set->clips[0], set->morph_groups, 0.25f, w);
        CHECK(w[0] == Approx(3 * 0.0625f - 2 * 0.015625f));  // smoothstep(0.25)
        CHECK(w[0] + w[1] == Approx(1.0f));
    }
    // The instance: a clip without weight channels plays the defaults; a cross-fade blends.
    const auto set = make_morph_set(Interpolation::Linear);
    AnimationInstance inst;
    std::vector<std::string> messages;
    inst.bind(set, nullptr, messages);
    inst.play(1, 0.0f, 1.0f, true, true);  // Still
    inst.update(0.0f);
    CHECK(inst.morph_weights()[0] == Approx(0.5f));
    inst.play(0, 1.0f, 0.0f, true, true);  // Morph frozen at t = 0 (speed 0), faded in over 1 s
    inst.update(0.5f);
    // Half way: (0.5, 0) and (0, 1) mixed.
    CHECK(inst.morph_weights()[0] == Approx(0.25f));
    CHECK(inst.morph_weights()[1] == Approx(0.5f));
    CHECK(inst.previous_morph_weights()[0] == Approx(0.5f));  // last frame's, for motion vectors
    inst.set_morph_weight(1, 0.9f);
    inst.update(0.0f);
    CHECK(inst.morph_weights()[1] == Approx(0.9f));
    inst.clear_morph_weights();
    inst.update(0.0f);
    CHECK(inst.morph_weights()[1] == Approx(0.5f));
}

// ---- glTF: animated nodes and morph targets --------------------------------------------------

namespace {

// node 0 "frame" (static, mesh 0), node 1 "door" at (1, 0, 0) with child node 2 "panel" (mesh 0),
// node 3 "blob" (mesh 1: one triangle with 2 morph targets, weights [0.25, 0]).
// Animations: "Open" rotates the door 90 degrees about +Y (linear, 1 s); "Pulse" animates the blob's
// weights (0, 0) -> (1, 0.5) (linear, 2 s).
void write_door(const test::TempGameFolder& game) {
    test::GltfBuffer b;
    using test::kFloat;
    using test::kUnsignedShort;
    const std::uint32_t pos = b.add(std::vector<float>{0, 0, 0, 1, 0, 0, 0, 1, 0}, 3, kFloat, "VEC3",
                                    R"(, "min": [0, 0, 0], "max": [1, 1, 0])");
    const std::uint32_t idx = b.add(std::vector<std::uint16_t>{0, 1, 2, 0}, 3, kUnsignedShort, "SCALAR");
    const std::uint32_t d0 = b.add(std::vector<float>{0, 0, 1, 0, 0, 1, 0, 0, 1}, 3, kFloat, "VEC3",
                                   R"(, "min": [0, 0, 1], "max": [0, 0, 1])");
    const std::uint32_t d1 = b.add(std::vector<float>{2, 0, 0, 0, 0, 0, 0, 0, 0}, 3, kFloat, "VEC3",
                                   R"(, "min": [0, 0, 0], "max": [2, 0, 0])");
    const std::uint32_t t01 = b.add(std::vector<float>{0, 1}, 2, kFloat, "SCALAR", R"(, "min": [0], "max": [1])");
    const float s = std::sqrt(0.5f);
    const std::uint32_t rot = b.add(std::vector<float>{0, 0, 0, 1, 0, s, 0, s}, 2, kFloat, "VEC4");
    const std::uint32_t t02 = b.add(std::vector<float>{0, 2}, 2, kFloat, "SCALAR", R"(, "min": [0], "max": [2])");
    const std::uint32_t wv = b.add(std::vector<float>{0, 0, 1, 0.5f}, 4, kFloat, "SCALAR");
    const std::string text = std::format(R"({{
  "asset": {{ "version": "2.0" }}, "scene": 0,
  "scenes": [{{ "nodes": [0, 1, 3] }}],
  "nodes": [
    {{ "name": "frame", "mesh": 0 }},
    {{ "name": "door", "translation": [1, 0, 0], "children": [2] }},
    {{ "name": "panel", "mesh": 0, "translation": [0.5, 0, 0] }},
    {{ "name": "blob", "mesh": 1, "translation": [0, 0, 5] }}
  ],
  "meshes": [
    {{ "name": "tri", "primitives": [{{ "attributes": {{ "POSITION": {} }}, "indices": {} }}] }},
    {{ "name": "blob", "weights": [0.25, 0], "primitives": [{{ "attributes": {{ "POSITION": {} }}, "indices": {},
       "targets": [{{ "POSITION": {} }}, {{ "POSITION": {} }}] }}] }}
  ],
  "animations": [
    {{ "name": "Open", "channels": [{{ "sampler": 0, "target": {{ "node": 1, "path": "rotation" }} }}],
      "samplers": [{{ "input": {}, "output": {}, "interpolation": "LINEAR" }}] }},
    {{ "name": "Pulse", "channels": [{{ "sampler": 0, "target": {{ "node": 3, "path": "weights" }} }}],
      "samplers": [{{ "input": {}, "output": {}, "interpolation": "LINEAR" }}] }}
  ],
  {}
}})",
                                         pos, idx, pos, idx, d0, d1, t01, rot, t02, wv, b.json_tail("door.bin"));
    game.write("door.gltf", text);
    game.write("door.bin", std::string(reinterpret_cast<const char*>(b.bin().data()), b.bin().size()));
}

// What the GPU does for one vertex (SkinningFrame.h): morph deltas, then the blended palette matrix.
glm::vec3 deform(const ModelData& m, std::span<const glm::mat4> palette, std::span<const float> weights, std::uint32_t v) {
    glm::vec3 p = m.vertices[v].position;
    if (!m.morph_vertices.empty()) {
        const MorphVertex& mv = m.morph_vertices[v];
        for (std::uint32_t t = 0; t < mv.count(); ++t) p += weights[mv.weight_base() + t] * m.morph_deltas[mv.first + t].position;
    }
    const SkinVertex& s = m.skin_vertices[v];
    glm::vec3 out(0.0f);
    for (int k = 0; k < 4; ++k) {
        if (s.weights[k] > 0.0f) out += s.weights[k] * glm::vec3(palette[s.joints[static_cast<std::size_t>(k)]] * glm::vec4(p, 1.0f));
    }
    return out;
}

}  // namespace

TEST_CASE("glTF import: animated nodes become rigid skinned parts; node TRS animation samples",
          "[assets][animation][node_animation]") {
    test::TempGameFolder game;
    write_door(game);
    GltfLoadOptions options;
    options.load_textures = false;
    options.generate_lods = false;
    ModelData model;
    std::string error;
    REQUIRE(load_gltf_model(game.path() / "door.gltf", options, model, error));
    REQUIRE(model.animation);
    const AnimationSet& set = *model.animation;
    REQUIRE(model.primitives.size() == 3);
    CHECK(!model.primitives[0].skinned());  // the frame does not move
    CHECK(model.primitives[1].skinned());   // the panel, under the animated door
    CHECK(model.primitives[2].skinned());   // the morphed blob (rigid, so the skinning path morphs it)
    CHECK(set.rigid_offset == 0);
    CHECK(set.palette_size() == 2);
    REQUIRE(set.find_clip("Open") >= 0);
    REQUIRE(set.skeleton.find("door") >= 0);
    REQUIRE(set.skeleton.find("panel") >= 0);

    AnimationInstance inst;
    std::vector<std::string> messages;
    inst.bind(model.animation, nullptr, messages);
    inst.play(static_cast<std::uint32_t>(set.find_clip("Open")), 0.0f, 1.0f, false, true);
    inst.update(0.0f);
    // Rest pose: the palette is the identity on the baked vertices.
    const std::uint32_t panel_first = model.indices[model.primitives[1].first_index];
    const glm::vec3 rest = model.vertices[panel_first].position;
    CHECK(near(deform(model, inst.palette(), inst.morph_weights(), panel_first), rest));
    inst.update(1.0f);  // fully open: the panel turned 90 degrees about +Y around the door's hinge at x = 1
    for (std::uint32_t i = 0; i < 3; ++i) {
        const std::uint32_t v = model.indices[model.primitives[1].first_index + i];
        const glm::vec3 r = model.vertices[v].position - glm::vec3(1, 0, 0);
        const glm::vec3 expected = glm::vec3(1, 0, 0) + glm::vec3(r.z, r.y, -r.x);
        CHECK(near(deform(model, inst.palette(), inst.morph_weights(), v), expected));
    }
    // The frame's vertices are not skinned (zero weights).
    CHECK(model.skin_vertices[model.indices[model.primitives[0].first_index]].weights == glm::vec4(0.0f));
}

TEST_CASE("glTF import: morph targets, default weights and weight animation", "[assets][animation][morph]") {
    test::TempGameFolder game;
    write_door(game);
    GltfLoadOptions options;
    options.load_textures = false;
    ModelData model;
    std::string error;
    REQUIRE(load_gltf_model(game.path() / "door.gltf", options, model, error));
    const AnimationSet& set = *model.animation;
    REQUIRE(set.morph_groups.size() == 1);
    const MorphGroup& g = set.morph_groups[0];
    CHECK(g.name == "blob");
    CHECK(g.target_count == 2);
    CHECK(g.default_weights == std::vector<float>{0.25f, 0.0f});
    CHECK(model.primitives[2].morph == 0);
    REQUIRE(model.morph_vertices.size() == model.vertices.size());
    const std::int32_t pulse = set.find_clip("Pulse");
    REQUIRE(pulse >= 0);
    CHECK(set.clips[static_cast<std::size_t>(pulse)].duration == Approx(2.0f));
    CHECK(set.clips[static_cast<std::size_t>(pulse)].weight_channels.size() == 1);

    AnimationInstance inst;
    std::vector<std::string> messages;
    inst.bind(model.animation, nullptr, messages);
    inst.play(static_cast<std::uint32_t>(set.find_clip("Open")), 0.0f, 1.0f, false, true);  // no weight channel: the defaults
    inst.update(0.0f);
    CHECK(inst.morph_weights()[0] == Approx(0.25f));
    inst.play(static_cast<std::uint32_t>(pulse), 0.0f, 1.0f, false, true);
    inst.update(1.0f);
    CHECK(inst.morph_weights()[0] == Approx(0.5f));
    CHECK(inst.morph_weights()[1] == Approx(0.25f));
    // The blob's first vertex (0, 0, 5 baked) moves by 0.5 * (0, 0, 1) + 0.25 * (2, 0, 0).
    const std::uint32_t first = model.indices[model.primitives[2].first_index];
    bool found = false;
    for (std::uint32_t i = 0; i < 3; ++i) {
        const std::uint32_t v = model.indices[model.primitives[2].first_index + i];
        if (near(model.vertices[v].position, glm::vec3(0, 0, 5))) {
            CHECK(near(deform(model, inst.palette(), inst.morph_weights(), v), glm::vec3(0.5f, 0, 5.5f)));
            found = true;
        }
    }
    CHECK(found);
    (void)first;
    // The posed bounds hold the morphed vertices.
    glm::vec3 lo, hi;
    REQUIRE(inst.bounds(lo, hi));
    CHECK(hi.x >= 2.0f - 1e-4f);
    CHECK(hi.z >= 6.0f - 1e-4f);
}

// ---- LODs of skinned meshes ----------------------------------------------------------------

TEST_CASE("Skinned LODs: simplified levels keep every vertex's skin weights", "[assets][lod][animation]") {
    // A 48 x 48 grid bent over two joints: the weight of joint 1 rises from 0 to 1 across x.
    ModelData model;
    const std::uint32_t n = 48;
    const auto weight_of = [](const glm::vec3& p) { return glm::clamp(p.x * 0.5f + 0.5f, 0.0f, 1.0f); };
    for (std::uint32_t y = 0; y <= n; ++y) {
        for (std::uint32_t x = 0; x <= n; ++x) {
            const glm::vec3 p(static_cast<float>(x) / n * 2.0f - 1.0f, static_cast<float>(y) / n * 2.0f - 1.0f,
                              0.05f * std::sin(static_cast<float>(x) * 0.7f));
            model.vertices.push_back(MeshVertex{p, glm::vec3(0, 0, 1), glm::vec4(1, 0, 0, 1),
                                                glm::vec2(static_cast<float>(x) / n, static_cast<float>(y) / n)});
            const float w = weight_of(p);
            model.skin_vertices.push_back(SkinVertex{{0, 1, 0, 0}, glm::vec4(1.0f - w, w, 0, 0)});
        }
    }
    ModelPrimitive p;
    for (std::uint32_t y = 0; y < n; ++y) {
        for (std::uint32_t x = 0; x < n; ++x) {
            const std::uint32_t a = y * (n + 1) + x, c = a + n + 1;
            model.indices.insert(model.indices.end(), {a, c, a + 1, a + 1, c, c + 1});
        }
    }
    p.index_count = static_cast<std::uint32_t>(model.indices.size());
    p.skin = 0;
    p.lods[0] = ModelLod{0, p.index_count, 0.0f};
    model.primitives.push_back(p);

    LodOptions opts;
    opts.max_relative_error = 0.2f;
    const LodStats stats = generate_model_lods(model, opts, nullptr);
    const ModelPrimitive& r = model.primitives[0];
    CHECK(stats.primitives_with_lods == 1);
    REQUIRE(r.lod_count > 1);
    CHECK(r.lods[1].index_count < r.lods[0].index_count);
    // Vertices were reordered with their skin weights: each still has the weights of its position.
    REQUIRE(model.skin_vertices.size() == model.vertices.size());
    for (std::size_t v = 0; v < model.vertices.size(); ++v) {
        const float w = weight_of(model.vertices[v].position);
        CHECK(model.skin_vertices[v].weights[1] == Approx(w).margin(1e-6));
        CHECK(model.skin_vertices[v].joints[1] == 1);
    }
    // Every level indexes the same vertices (no new ones), within the primitive's range.
    for (std::uint32_t l = 0; l < r.lod_count; ++l) {
        for (std::uint32_t i = r.lods[l].first_index; i < r.lods[l].first_index + r.lods[l].index_count; ++i) {
            REQUIRE(model.indices[i] < model.vertices.size());
        }
    }
}

// ---- IK --------------------------------------------------------------------------------------

namespace {

// A leg: hip (root at the origin) -> knee (0, -1, 0.1) -> foot (0, -1, -0.1) below it, slightly bent.
struct Leg {
    Skeleton sk;
    std::vector<JointPose> local;
    std::vector<glm::mat4> model;
    Leg() {
        sk.names = {"hip", "knee", "foot"};
        sk.parents = {-1, 0, 1};
        JointPose hip, knee, foot;
        knee.translation = glm::vec3(0, -1, 0.1f);
        foot.translation = glm::vec3(0, -1, -0.1f);
        sk.rest = {hip, knee, foot};
        local = sk.rest;
        model.resize(3);
        fk();
    }
    void fk() { local_to_model(sk, local, model); }
    glm::vec3 pos(int j) const { return glm::vec3(model[static_cast<std::size_t>(j)][3]); }
    glm::quat rot(int j) const { return glm::quat_cast(glm::mat3(model[static_cast<std::size_t>(j)])); }
    bool solve(const glm::vec3& target, float weight = 1.0f, glm::vec3 pole = glm::vec3(0, 0, 1)) {
        const bool ok = solve_two_bone(pos(0), pos(1), pos(2), target, pole, rot(0), rot(1), local[0].rotation,
                                       local[1].rotation, weight);
        fk();
        return ok;
    }
};

}  // namespace

TEST_CASE("Two-bone IK: reachable, unreachable and straight chains; weights", "[animation][ik]") {
    const float upper = std::sqrt(1.0f + 0.01f), lower = upper;
    {
        Leg leg;
        const glm::vec3 target(0.3f, -1.5f, 0.4f);
        REQUIRE(leg.solve(target));
        CHECK(near(leg.pos(2), target, 1e-3f));
        CHECK(glm::length(leg.pos(1) - leg.pos(0)) == Approx(upper).margin(1e-4));  // bones keep their length
        CHECK(glm::length(leg.pos(2) - leg.pos(1)) == Approx(lower).margin(1e-4));
        CHECK(leg.pos(1).z > 0.0f);  // the knee still bends forward (the chain's own plane)
    }
    {
        Leg leg;
        const glm::vec3 target(0.0f, -5.0f, 0.0f);  // out of reach: stretched toward it
        REQUIRE(leg.solve(target));
        const glm::vec3 dir = glm::normalize(leg.pos(2) - leg.pos(0));
        CHECK(near(dir, glm::vec3(0, -1, 0), 1e-2f));
        CHECK(glm::length(leg.pos(2) - leg.pos(0)) > (upper + lower) * 0.99f);
    }
    {
        Leg leg;
        const glm::vec3 start = leg.pos(2);
        const glm::vec3 target(0.0f, -1.2f, 0.5f);
        REQUIRE(leg.solve(target, 0.5f));  // half way between the pose and the solution
        CHECK(glm::length(leg.pos(2) - start) > 0.05f);
        CHECK(glm::length(leg.pos(2) - target) > 0.05f);
    }
    {
        // A straight leg bends toward the pole.
        Leg leg;
        leg.local[1].translation = glm::vec3(0, -1, 0);
        leg.local[2].translation = glm::vec3(0, -1, 0);
        leg.fk();
        REQUIRE(leg.solve(glm::vec3(0, -1.5f, 0), 1.0f, glm::vec3(0, 0, 1)));
        CHECK(near(leg.pos(2), glm::vec3(0, -1.5f, 0), 1e-3f));
        CHECK(leg.pos(1).z > 0.5f);
    }
}

TEST_CASE("Look-at: turns the axis toward the target within the limit", "[animation][ik]") {
    const glm::quat d = look_at_delta(glm::vec3(0), glm::vec3(0, 0, 1), glm::vec3(1, 0, 1), kPi, 1.0f);
    CHECK(near(d * glm::vec3(0, 0, 1), glm::normalize(glm::vec3(1, 0, 1))));
    const glm::quat limited = look_at_delta(glm::vec3(0), glm::vec3(0, 0, 1), glm::vec3(1, 0, 0), kPi / 6, 1.0f);
    const glm::vec3 a = limited * glm::vec3(0, 0, 1);
    CHECK(std::acos(glm::dot(a, glm::vec3(0, 0, 1))) == Approx(kPi / 6).margin(1e-4));
    CHECK(a.x > 0.0f);
}

TEST_CASE("Foot IK: feet follow the ground, the pelvis lowers, flat ground changes nothing", "[animation][ik]") {
    // pelvis (0, 1, 0) -> two legs (thigh, shin, foot), each 0.5 + 0.5 down with a forward knee.
    auto set = std::make_shared<AnimationSet>();
    Skeleton& sk = set->skeleton;
    sk.names = {"pelvis", "l_thigh", "l_shin", "l_foot", "r_thigh", "r_shin", "r_foot"};
    sk.parents = {-1, 0, 1, 2, 0, 4, 5};
    const auto at = [](glm::vec3 t) {
        JointPose p;
        p.translation = t;
        return p;
    };
    sk.rest = {at({0, 1, 0}),     at({-0.2f, 0, 0}), at({0, -0.5f, 0.05f}), at({0, -0.5f, -0.05f}),
               at({0.2f, 0, 0}), at({0, -0.5f, 0.05f}), at({0, -0.5f, -0.05f})};
    sk.gltf_nodes = {0, 1, 2, 3, 4, 5, 6};
    set->palette_joints = {0, 1, 2, 3, 4, 5, 6};
    set->inverse_bind.assign(7, glm::mat4(1.0f));
    set->palette_bounds_min.assign(7, glm::vec3(-1));
    set->palette_bounds_max.assign(7, glm::vec3(1));
    AnimationInstance inst;
    std::vector<std::string> messages;
    inst.bind(set, nullptr, messages);
    inst.update(0.0f);
    const glm::vec3 left_rest = glm::vec3(inst.model_matrices()[3][3]);
    const glm::vec3 right_rest = glm::vec3(inst.model_matrices()[6][3]);

    IkDesc desc;
    desc.chains.push_back({"left_foot", {"l_thigh", "l_shin", "l_foot"}, true, glm::vec3(0, 0, 1)});
    desc.chains.push_back({"right_foot", {"r_thigh", "r_shin", "r_foot"}, true, glm::vec3(0, 0, 1)});
    desc.pelvis = "pelvis";
    desc.max_step = 0.3f;
    IkRig rig;
    rig.set_desc(desc);
    rig.bind(*set, messages);
    REQUIRE(messages.empty());
    REQUIRE(rig.active());

    // Flat ground at the entity's height: nothing changes.
    const GroundQuery flat = [](const glm::vec3& o, float, glm::vec3& hit, glm::vec3& normal) {
        hit = glm::vec3(o.x, 0.0f, o.z);
        normal = glm::vec3(0, 1, 0);
        return true;
    };
    const glm::mat4 world = glm::translate(glm::mat4(1.0f), glm::vec3(10, 0, 0));
    rig.apply(inst, world, &flat, 1.0f / 60.0f);
    CHECK(near(glm::vec3(inst.model_matrices()[3][3]), left_rest));
    CHECK(rig.pelvis_offset() == Approx(0.0f).margin(1e-6));

    // A step: the left foot's ground is 0.1 higher, the right one's 0.2 lower (beyond: clamped).
    const GroundQuery step = [](const glm::vec3& o, float, glm::vec3& hit, glm::vec3& normal) {
        hit = glm::vec3(o.x, o.x < 10.0f ? 0.1f : -0.2f, o.z);
        normal = glm::vec3(0, 1, 0);
        return true;
    };
    inst.update(0.0f);
    IkRig fresh;  // no smoothing on the first frame
    fresh.set_desc(desc);
    fresh.bind(*set, messages);
    fresh.apply(inst, world, &step, 1.0f / 60.0f);
    CHECK(fresh.foot_offset(0) == Approx(0.1f));
    CHECK(fresh.foot_offset(1) == Approx(-0.2f));
    CHECK(fresh.pelvis_offset() == Approx(-0.2f));
    CHECK(glm::vec3(inst.model_matrices()[0][3]).y == Approx(0.8f).margin(1e-4));
    CHECK(near(glm::vec3(inst.model_matrices()[3][3]), left_rest + glm::vec3(0, 0.1f, 0), 2e-3f));
    CHECK(near(glm::vec3(inst.model_matrices()[6][3]), right_rest + glm::vec3(0, -0.2f, 0), 2e-3f));
    // The palette follows the edited pose.
    CHECK(near(glm::vec3(inst.palette()[3][3]), left_rest + glm::vec3(0, 0.1f, 0), 2e-3f));
}

TEST_CASE("IK and root motion settings from JSON", "[animation][ik][root_motion]") {
    // Parsed through the scene loader in the session tests; here the state machine key.
    const auto g = parse(R"({ "states": { "a": { "clip": "Walk", "root_motion": "hips" }, "b": { "clip": "Walk" } } })");
    REQUIRE(g);
    CHECK(g->states[0].root_motion == 1);
    CHECK(g->states[0].root_bone == "hips");
    CHECK(g->states[1].root_motion == -1);
    GraphParseResult bad = parse_animation_graph_text(R"({ "states": { "a": { "clip": "Walk", "root_motion": 3 } } })",
                                                      "animations/x.json");
    REQUIRE(bad.ok());
    REQUIRE(bad.errors.size() == 1);
    CHECK(bad.errors[0].find("states.a.root_motion") != std::string::npos);
}
