#pragma once

// Octahedral impostors (Phase 9c; README "Impostors"): the view mapping shared by the bake
// (shaders/impostor_bake.slang) and the draw (shaders/impostor.slang), mirrored line for line in
// shaders/include/impostor_common.slang. Pure math, unit tested.
//
// A model is rendered at load from frames x frames directions into one atlas cell each. The
// directions sit on the grid points of an octahedral map of the sphere (or, for ground objects,
// of the upper hemisphere: the hemi-octahedral map), so neighbouring frames are neighbouring
// directions and any view direction lies in a triangle of three frames. The draw blends those
// three frames with barycentric weights (no visible snapping as the camera moves around).
//
// Conventions: directions point from the model's centre toward the viewer, in model space
// (+Y up). Grid coordinates g = encode(direction) x (frames - 1); frame (i, j) looks from
// decode((i, j) / (frames - 1)). Each frame is an orthographic view of the bounding sphere
// (radius R around the centre): frame-local coordinates in [-1, 1] map to [-R, R].

#include <array>
#include <cstdint>

#include <glm/glm.hpp>

namespace engine::impostor {

// Direction (unit) -> [0, 1]^2. Hemisphere: directions below the horizon are clamped to it.
glm::vec2 encode(const glm::vec3& direction, bool hemisphere);
// [0, 1]^2 -> unit direction.
glm::vec3 decode(const glm::vec2& uv, bool hemisphere);

// View direction of frame (i, j) of a frames x frames grid.
glm::vec3 frame_direction(std::uint32_t i, std::uint32_t j, std::uint32_t frames, bool hemisphere);

// Right and up vectors of a frame's orthographic camera (looking along -direction).
void frame_basis(const glm::vec3& direction, glm::vec3& right, glm::vec3& up);

// The three frames around a view direction and their weights (sum 1).
struct FrameBlend {
    std::array<glm::uvec2, 3> frames{};
    glm::vec3 weights{1.0f, 0.0f, 0.0f};
};
FrameBlend blend_frames(const glm::vec3& direction, std::uint32_t frames, bool hemisphere);

// Where a model-space point appears in a frame: frame-local coordinates in [-1, 1] (x right,
// y up) for a sphere of `radius` around `center`.
glm::vec2 project_to_frame(const glm::vec3& point, const glm::vec3& center, float radius, const glm::vec3& direction);

// Atlas texture coordinates (u right, v down) of frame-local coordinates in frame (i, j).
glm::vec2 atlas_uv(const glm::uvec2& frame, const glm::vec2& local, std::uint32_t frames);

}  // namespace engine::impostor
