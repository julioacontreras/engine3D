#pragma once

// Skeletal animation data (Phase 8): skeletons, skins and clips as the engine stores them.
// Plain data, no third-party types: the glTF loader (assets/GltfLoader.cpp) fills it from
// a file's skins and animations, the animation runtime (animation/Pose.h,
// animation/AnimationInstance.h) reads it. Immutable once loaded and shared between every
// entity that animates the same model (std::shared_ptr<const AnimationSet>).
//
// Spaces:
// - "local": a joint relative to its parent joint (a glTF node's translation, rotation,
//   scale).
// - "model": the glTF scene's space, which is what the renderer draws at the entity's world
//   transform. A joint's model matrix is the product of the local matrices from the root.
// - "bind": the space the skinned vertices are stored in. A skinning matrix
//   (model[joint] * inverse_bind) takes a bind-space vertex to model space.
//
// Skins and the palette. A file may have several skins; their joints are concatenated into
// one list, the palette. The loader rebases every vertex's JOINTS_0 into that list
// (ModelData::skin_vertices), so a renderer needs one array of matrices per drawn instance,
// whatever the number of skins.

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

namespace engine::anim {

// A joint's local transform. Matrix = T * R * S, as in glTF.
struct JointPose {
    glm::vec3 translation{0.0f};
    glm::quat rotation{1.0f, 0.0f, 0.0f, 0.0f};  // w, x, y, z
    glm::vec3 scale{1.0f};
};

// The joint hierarchy: every glTF node that is a joint of some skin, plus every ancestor of
// one (their transforms are part of the joints' model matrices). Parents come before their
// children (parents[i] < i), so model matrices are one pass in index order.
struct Skeleton {
    std::vector<std::string> names;      // glTF node names (may be empty or repeated)
    std::vector<std::int32_t> parents;   // index into this skeleton, -1 for a root
    std::vector<JointPose> rest;         // the nodes' own transforms (the pose without animation)
    std::vector<std::uint32_t> gltf_nodes;  // glTF node index of each joint (diagnostics)

    std::uint32_t size() const { return static_cast<std::uint32_t>(parents.size()); }
    // First joint with this name, or -1.
    std::int32_t find(std::string_view name) const;
};

enum class Interpolation : std::uint8_t { Step, Linear, CubicSpline };
enum class ChannelPath : std::uint8_t { Translation, Rotation, Scale };

// One animated property of one joint. Keys are AnimationClip::times[first_key ..
// first_key + key_count), ascending. Values are AnimationClip::values from first_value:
// one per key (Step, Linear) or three per key (CubicSpline: in-tangent, value,
// out-tangent, as glTF stores them). Translation and scale use xyz; rotation is a
// quaternion stored as (x, y, z, w).
struct AnimationChannel {
    std::uint32_t joint = 0;  // index into Skeleton
    ChannelPath path = ChannelPath::Translation;
    Interpolation interpolation = Interpolation::Linear;
    std::uint32_t first_key = 0;
    std::uint32_t key_count = 0;
    std::uint32_t first_value = 0;
};

struct AnimationClip {
    std::string name;      // the glTF animation's name, or "animation_<index>" when it has none
    float duration = 0.0f;  // seconds: the last key time of any channel (the clip starts at 0)
    std::vector<float> times;
    std::vector<glm::vec4> values;
    std::vector<AnimationChannel> channels;
};

// Everything a model needs to be animated: one per glTF file that has at least one skin.
struct AnimationSet {
    Skeleton skeleton;
    // The palette (all skins' joints, skin after skin): the skeleton joint of each entry, its
    // inverse bind matrix, and the bind-space bounds of the vertices it moves (min > max when
    // no vertex uses the entry). The bounds give a conservative per-frame box of the skinned
    // mesh: linear blend skinning puts every vertex inside the union of its joints' boxes.
    std::vector<std::uint32_t> palette_joints;
    std::vector<glm::mat4> inverse_bind;
    std::vector<glm::vec3> palette_bounds_min;
    std::vector<glm::vec3> palette_bounds_max;
    std::vector<std::uint32_t> skin_offsets;  // first palette entry of each glTF skin
    std::vector<AnimationClip> clips;

    std::uint32_t palette_size() const { return static_cast<std::uint32_t>(palette_joints.size()); }
    // Index of the clip with this name, or -1.
    std::int32_t find_clip(std::string_view name) const;
};

}  // namespace engine::anim
