#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>

#include "animation/AnimationData.h"
#include "animation/AnimationInstance.h"
#include "animation/Pose.h"
#include "animation/TestRig.h"
#include "assets/GltfLoader.h"

using namespace engine;
using Catch::Approx;

namespace {

bool near(const glm::vec3& a, const glm::vec3& b, float eps = 1e-5f) { return glm::length(a - b) < eps; }

bool is_identity(const glm::mat4& m) {
    for (int c = 0; c < 4; ++c) {
        for (int r = 0; r < 4; ++r) {
            if (std::abs(m[c][r] - (c == r ? 1.0f : 0.0f)) > 1e-5f) return false;
        }
    }
    return true;
}

}  // namespace

TEST_CASE("glTF import: skin, skeleton, joints and weights", "[assets][animation]") {
    test::TempGameFolder game;
    test::write_test_rig(game);
    GltfLoadOptions options;
    options.load_textures = false;
    ModelData model;
    std::string error;
    REQUIRE(load_gltf_model(game.path() / "assets/rig.gltf", options, model, error));
    REQUIRE(model.animation != nullptr);
    const anim::AnimationSet& set = *model.animation;

    // Skeleton: the joints plus their non-joint ancestor, parents first.
    REQUIRE(set.skeleton.size() == 3);
    REQUIRE(set.skeleton.names == std::vector<std::string>{"armature", "hip", "head"});
    REQUIRE(set.skeleton.parents == std::vector<std::int32_t>{-1, 0, 1});
    REQUIRE(near(set.skeleton.rest[1].translation, glm::vec3(0, 1, 0)));

    // Palette: the skin's joints, with their inverse bind matrices.
    REQUIRE(set.palette_size() == 2);
    REQUIRE(set.palette_joints == std::vector<std::uint32_t>{1, 2});
    REQUIRE(near(glm::vec3(set.inverse_bind[0][3]), glm::vec3(0, -1, 0)));
    REQUIRE(near(glm::vec3(set.inverse_bind[1][3]), glm::vec3(0, -2, 0)));
    REQUIRE(set.skin_offsets == std::vector<std::uint32_t>{0});

    // Mesh: skinned, in bind space (the node's translation (5, 0, 0) is ignored), with flat
    // normals (the file has none) and the skin attributes in step with the vertices.
    REQUIRE(model.primitives.size() == 1);
    REQUIRE(model.primitives[0].skinned());
    REQUIRE(model.primitives[0].lod_count == 1);
    REQUIRE(model.skin_vertices.size() == model.vertices.size());
    REQUIRE(model.vertices.size() == 3);
    REQUIRE(model.bounds_max.x == Approx(1.0f));
    bool found_mid = false, found_top = false;
    for (std::size_t i = 0; i < model.vertices.size(); ++i) {
        const MeshVertex& v = model.vertices[i];
        const SkinVertex& s = model.skin_vertices[i];
        REQUIRE(near(v.normal, glm::vec3(0, 0, 1)));
        REQUIRE(s.weights.x + s.weights.y + s.weights.z + s.weights.w == Approx(1.0f));
        if (near(v.position, glm::vec3(1, 1, 0))) {
            found_mid = true;
            REQUIRE(s.joints[0] == 0);
            REQUIRE(s.joints[1] == 1);
            REQUIRE(s.weights.x == Approx(0.5f));
            REQUIRE(s.weights.y == Approx(0.5f));
        }
        if (near(v.position, glm::vec3(0, 2, 0))) {
            found_top = true;
            REQUIRE(s.joints[0] == 1);  // unsigned-byte joints, converted
            REQUIRE(s.weights.x == Approx(1.0f));
        }
    }
    REQUIRE(found_mid);
    REQUIRE(found_top);
    REQUIRE(model.meshes[0].node_world == glm::mat4(1.0f));

    // Bind-space bounds of the vertices each palette entry moves.
    REQUIRE(near(set.palette_bounds_min[0], glm::vec3(0, 1, 0)));
    REQUIRE(near(set.palette_bounds_max[0], glm::vec3(1, 1, 0)));
    REQUIRE(near(set.palette_bounds_min[1], glm::vec3(0, 1, 0)));
    REQUIRE(near(set.palette_bounds_max[1], glm::vec3(1, 2, 0)));
}

TEST_CASE("glTF import: animation clips and their interpolation", "[assets][animation]") {
    test::TempGameFolder game;
    test::write_test_rig(game);
    GltfLoadOptions options;
    options.load_textures = false;
    ModelData model;
    std::string error;
    REQUIRE(load_gltf_model(game.path() / "assets/rig.gltf", options, model, error));
    const anim::AnimationSet& set = *model.animation;
    REQUIRE(set.clips.size() == 3);
    const anim::AnimationClip& bend = set.clips[static_cast<std::size_t>(set.find_clip("Bend"))];
    const anim::AnimationClip& step = set.clips[static_cast<std::size_t>(set.find_clip("Step"))];
    const anim::AnimationClip& cubic = set.clips[static_cast<std::size_t>(set.find_clip("Cubic"))];
    REQUIRE(bend.duration == 1.0f);
    REQUIRE(bend.channels.size() == 1);
    REQUIRE(bend.channels[0].joint == 1);
    REQUIRE(bend.channels[0].path == anim::ChannelPath::Rotation);
    REQUIRE(bend.channels[0].interpolation == anim::Interpolation::Linear);
    REQUIRE(step.channels[0].joint == 2);
    REQUIRE(step.channels[0].interpolation == anim::Interpolation::Step);
    REQUIRE(cubic.channels[0].interpolation == anim::Interpolation::CubicSpline);
    REQUIRE(cubic.values.size() == 6);

    std::vector<anim::JointPose> pose = set.skeleton.rest;
    anim::sample_clip(step, 0.75f, pose);
    REQUIRE(near(pose[2].translation, glm::vec3(0, 2, 0)));
    anim::sample_clip(cubic, 0.25f, pose);  // zero tangents: smoothstep from 1 to 3
    REQUIRE(pose[1].translation.y == Approx(1.3125f));
    anim::sample_clip(cubic, 0.5f, pose);
    REQUIRE(pose[1].translation.y == Approx(2.0f));

    // Rest pose: the palette is the identity (bind pose). Bend at its end: the head swings
    // 90 degrees about the hip, and a vertex bound to the head follows it.
    anim::AnimationInstance inst;
    std::vector<std::string> messages;
    inst.bind(model.animation, nullptr, messages);
    inst.update(0.0f);
    REQUIRE(is_identity(inst.palette()[0]));
    REQUIRE(is_identity(inst.palette()[1]));
    glm::vec3 bmin, bmax;
    REQUIRE(inst.bounds(bmin, bmax));
    REQUIRE(near(bmin, glm::vec3(0, 1, 0)));
    REQUIRE(near(bmax, glm::vec3(1, 2, 0)));

    inst.play(static_cast<std::uint32_t>(set.find_clip("Bend")), 0.0f, 1.0f, false, true);
    inst.update(1.0f);
    const glm::vec3 top = glm::vec3(inst.palette()[1] * glm::vec4(0, 2, 0, 1));
    REQUIRE(near(top, glm::vec3(-1, 1, 0)));
    REQUIRE(is_identity(inst.previous_palette()[1]));  // last frame's palette, for motion vectors
    REQUIRE(inst.bounds(bmin, bmax));
    REQUIRE(bmin.x == Approx(-1.0f).margin(1e-5));
}

TEST_CASE("glTF import: without animations a skinned mesh loads in its bind pose", "[assets][animation]") {
    test::TempGameFolder game;
    test::write_test_rig(game);
    GltfLoadOptions options;
    options.load_textures = false;
    options.load_animations = false;
    ModelData model;
    std::string error;
    REQUIRE(load_gltf_model(game.path() / "assets/rig.gltf", options, model, error));
    REQUIRE(model.animation == nullptr);
    REQUIRE(model.skin_vertices.empty());
    REQUIRE(!model.primitives[0].skinned());
    REQUIRE(model.bounds_max.x == Approx(1.0f));  // still not moved by the node transform
}
