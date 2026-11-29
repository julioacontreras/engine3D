#pragma once

// Sub-pixel camera jitter for temporal anti-aliasing and temporal upscaling. Pure math on
// glm: no RHI types (unit tested in tests/rendering/TemporalJitterTests.cpp).
//
// Each frame the projection is shifted by a sub-pixel offset from a Halton (2, 3)
// sequence, so consecutive frames sample different positions inside each pixel; TAA or
// the upscaler accumulates them. Motion vectors are computed from the unjittered matrices.

#include <cstdint>

#include <glm/glm.hpp>

namespace engine {

// Radical inverse of `index` in `base` (Halton sequence), in [0, 1). index 0 gives 0.
float halton(std::uint32_t index, std::uint32_t base);

// Jitter of frame `frame` in pixels, each component in (-0.5, 0.5), x right, y down. The
// sequence repeats every `phase_count` frames and starts at Halton index 1 (index 0 would
// be the pixel corner).
glm::vec2 halton_jitter(std::uint64_t frame, std::uint32_t phase_count);

// Number of jitter phases for an upscaling ratio (output / input per axis): enough that
// every output pixel is covered by several samples over one cycle (8 * ratio^2, as
// MetalFX and FSR recommend), clamped to [8, 64]. Ratio 1 (native TAA) gives 8.
std::uint32_t jitter_phase_count(float upscale_ratio);

// Applies a jitter in pixels (x right, y down) to a projection matrix for a viewport of
// width x height pixels: the image moves by exactly that many pixels in clip space (NDC y
// is up, hence the sign flip on y). Works for perspective and orthographic projections.
glm::mat4 jitter_projection(const glm::mat4& projection, glm::vec2 jitter_pixels, std::uint32_t width,
                            std::uint32_t height);

}  // namespace engine
