// Skinning checks on the Khronos sample characters (Fox, CesiumMan). They are test assets
// downloaded by tools/fetch_test_assets.py, not part of the repository: without them these
// tests are skipped.

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <filesystem>
#include <limits>

#include "animation/AnimationData.h"
#include "animation/AnimationInstance.h"
#include "assets/GltfLoader.h"

using namespace engine;

namespace {

struct Box {
    glm::vec3 lo{std::numeric_limits<float>::max()};
    glm::vec3 hi{std::numeric_limits<float>::lowest()};
    void add(const glm::vec3& p) {
        lo = glm::min(lo, p);
        hi = glm::max(hi, p);
    }
    glm::vec3 size() const { return hi - lo; }
};

// Linear blend skinning on the CPU, as the renderer will do it on the GPU.
Box skinned_box(const ModelData& model, std::span<const glm::mat4> palette) {
    Box b;
    for (const ModelPrimitive& p : model.primitives) {
        if (!p.skinned()) continue;
        for (std::uint32_t i = p.first_index; i < p.first_index + p.index_count; ++i) {
            const std::uint32_t v = model.indices[i];
            const SkinVertex& s = model.skin_vertices[v];
            glm::mat4 m(0.0f);
            for (int k = 0; k < 4; ++k) m += s.weights[k] * palette[s.joints[static_cast<std::size_t>(k)]];
            b.add(glm::vec3(m * glm::vec4(model.vertices[v].position, 1.0f)));
        }
    }
    return b;
}

bool load(const char* relative, ModelData& model) {
    const std::filesystem::path path = std::filesystem::path(ENGINE_SOURCE_DIR) / "examples/sponza/assets" / relative;
    if (!std::filesystem::is_regular_file(path)) return false;
    GltfLoadOptions options;
    options.load_textures = false;
    std::string error;
    REQUIRE(load_gltf_model(path, options, model, error));
    REQUIRE(model.animation != nullptr);
    return true;
}

// Every skinned vertex lies inside the per-frame bounds the runtime reports, for samples
// across every clip.
void check_bounds_hold(const ModelData& model) {
    anim::AnimationInstance inst;
    std::vector<std::string> messages;
    inst.bind(model.animation, nullptr, messages);
    for (std::uint32_t c = 0; c < model.animation->clips.size(); ++c) {
        inst.play(c, 0.0f, 1.0f, true, true);
        for (int step = 0; step < 12; ++step) {
            inst.update(model.animation->clips[c].duration / 12.0f);
            const Box skinned = skinned_box(model, inst.palette());
            glm::vec3 lo, hi;
            REQUIRE(inst.bounds(lo, hi));
            const float eps = 1e-3f * glm::length(hi - lo);
            REQUIRE(glm::all(glm::greaterThanEqual(skinned.lo, lo - eps)));
            REQUIRE(glm::all(glm::lessThanEqual(skinned.hi, hi + eps)));
        }
    }
}

}  // namespace

TEST_CASE("Sample characters: Fox skins to its bind pose and animates", "[animation][sample]") {
    ModelData model;
    if (!load("Fox/Fox.gltf", model)) SKIP("Fox not downloaded (tools/fetch_test_assets.py)");
    const anim::AnimationSet& set = *model.animation;
    REQUIRE(set.palette_size() == 24);
    REQUIRE(set.find_clip("Survey") >= 0);
    REQUIRE(set.find_clip("Walk") >= 0);
    REQUIRE(set.find_clip("Run") >= 0);

    // Rest pose: the skinned mesh is the mesh as stored (the joints are at their bind pose).
    anim::AnimationInstance inst;
    std::vector<std::string> messages;
    inst.bind(model.animation, nullptr, messages);
    inst.update(0.0f);
    const Box rest = skinned_box(model, inst.palette());
    Box raw;
    for (const MeshVertex& v : model.vertices) raw.add(v.position);
    REQUIRE(glm::length(rest.lo - raw.lo) < 1e-2f * glm::length(raw.size()));
    REQUIRE(glm::length(rest.hi - raw.hi) < 1e-2f * glm::length(raw.size()));

    // Walking moves the legs: the pose differs from the rest pose.
    inst.play(static_cast<std::uint32_t>(set.find_clip("Walk")), 0.0f, 1.0f, true, true);
    inst.update(0.2f);
    const Box walk = skinned_box(model, inst.palette());
    REQUIRE(glm::length(walk.lo - rest.lo) + glm::length(walk.hi - rest.hi) > 1e-3f * glm::length(raw.size()));
    check_bounds_hold(model);
}

TEST_CASE("Sample characters: CesiumMan stands up when skinned", "[animation][sample]") {
    ModelData model;
    if (!load("CesiumMan/CesiumMan.gltf", model)) SKIP("CesiumMan not downloaded (tools/fetch_test_assets.py)");
    // Its vertices are Z-up; the skeleton (under a Z-up to Y-up node) stands it up.
    Box raw;
    for (const MeshVertex& v : model.vertices) raw.add(v.position);
    REQUIRE(raw.size().z > raw.size().y);
    anim::AnimationInstance inst;
    std::vector<std::string> messages;
    inst.bind(model.animation, nullptr, messages);
    inst.play(0, 0.0f, 1.0f, true, true);
    inst.update(0.5f);
    const Box skinned = skinned_box(model, inst.palette());
    REQUIRE(skinned.size().y > 1.2f);  // about 1.5 m tall, along +Y
    REQUIRE(skinned.size().y > skinned.size().z);
    REQUIRE(std::abs(skinned.size().y - raw.size().z) < 0.15f * raw.size().z);  // the raw height, now along Y
    REQUIRE(skinned.lo.y > -0.1f);  // feet near the ground
    check_bounds_hold(model);
}
