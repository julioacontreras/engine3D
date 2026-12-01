#pragma once

// Per-frame skinning data for the renderer (Phase 8): the joint palettes of every skinned
// instance drawn this frame. Plain data (glm only), built by the scene runtime
// (GameSession::build_render_world, through SceneAnimation) into vectors that keep their
// capacity, so building it does not allocate in steady state. Valid until the next frame
// is built.
//
// Layout. `meshes` is parallel to RenderWorld::meshes: meshes[i] describes
// RenderWorld::meshes[i]. For a skinned instance it names a range of `matrices` (this
// frame) and the same range of `previous_matrices` (last frame, for motion vectors); for
// any other instance `count` is 0.
//
// What a matrix is. matrices[offset + j] is palette entry j of the instance's model: it
// takes a vertex of a skinned primitive (ModelPrimitive::skin >= 0) from bind space to the
// model's space, which RenderMeshInstance::world then takes to the world:
//
//   skinned = sum over k of  weights[k] * matrices[offset + joints[k]] * vec4(position, 1)
//   world   = RenderMeshInstance::world * skinned
//
// with joints/weights from ModelData::skin_vertices (already rebased into the palette:
// joints[k] < AnimationSet::palette_size(), weights summing to 1). Normals and tangents use
// the same blended matrix (its upper 3x3; the palettes of glTF characters have no
// non-uniform scale in practice). The previous position uses previous_matrices and
// RenderMeshInstance::previous_world the same way. Unskinned primitives of the same model
// (ModelPrimitive::skin < 0) ignore the palette.
//
// `count` is the palette size the animation data had when this frame was built. After a
// hot reload of the model the GPU copy of the mesh may briefly be an older version: a
// renderer must not read past `count` (clamp the joint index, or skip skinning for that
// instance until the sizes agree).
//
// Bounds: bounds_min/max is a conservative model-space box of the skinned primitives in
// this frame's pose (union of each palette entry's bind-space vertex box under its
// matrix), for culling and shadow cascades; the bind-pose bounds in ModelPrimitive do not
// hold once the character moves. has_bounds is false when the model has no skinned vertex.

#include <cstdint>
#include <vector>

#include <glm/glm.hpp>

namespace engine::anim {

struct SkinRange {
    std::uint32_t offset = 0;  // first entry in SkinningFrame::matrices / previous_matrices
    std::uint32_t count = 0;   // palette entries; 0 = the instance is not skinned
    bool has_bounds = false;
    glm::vec3 bounds_min{0.0f};  // model space
    glm::vec3 bounds_max{0.0f};
};

struct SkinningFrame {
    std::vector<glm::mat4> matrices;           // every skinned instance's palette, back to back
    std::vector<glm::mat4> previous_matrices;  // last frame's palettes, same layout
    std::vector<SkinRange> meshes;             // parallel to RenderWorld::meshes

    void clear() {  // keeps capacity
        matrices.clear();
        previous_matrices.clear();
        meshes.clear();
    }
};

}  // namespace engine::anim
