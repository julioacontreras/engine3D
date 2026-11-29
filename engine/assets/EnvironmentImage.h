#pragma once

// CPU side of image-based lighting environments (Phase 5: moved out of rendering/ so the
// asset pipeline can prepare an environment on a worker thread): equirectangular
// conventions, rotation, and moving the sun's energy into an analytic light. Pure CPU;
// allocates. The GPU precomputation is rendering/Environment.h.
//
// The sun: a clear-sky HDRI holds most of its energy in a handful of sun pixels, which
// would light shadowed areas through the (unshadowed) IBL and cause fireflies in the
// prefiltered maps. extract_sun() moves that energy from the image into an analytic
// directional light (direction, RGB illuminance) that gets cascaded shadows, and clamps
// the sun pixels to the surrounding sky level. IBL and sun stay in the same units.

#include <cstdint>
#include <filesystem>
#include <string>

#include <glm/glm.hpp>

#include "assets/Image.h"

namespace engine {

// Direction for equirectangular coordinates (u, v in [0, 1], v = 0 is +Y): u = 0.5 looks
// toward -Z, u = 0.75 toward +X. Must match directionToEquirect() in common.slang.
glm::vec3 equirect_direction(float u, float v);

struct SunEstimate {
    bool found = false;
    glm::vec3 direction{0.0f, -1.0f, 0.0f};  // the direction sunlight travels (normalized)
    glm::vec3 illuminance{0.0f};             // RGB illuminance on a surface facing the sun
    float peak_luminance = 0.0f;
    float clamp_luminance = 0.0f;  // sun pixels were clamped to this luminance
    float sky_luminance = 0.0f;    // solid-angle-weighted mean luminance after extraction
};

// Rotates an equirectangular image about +Y by `degrees` (a direction's azimuth
// atan2(x, z) grows by `degrees`), to the nearest whole column.
void rotate_environment(ImageRgbF& image, float degrees);

// Finds a sun (a small region much brighter than the sky), removes its energy from
// `image` and returns it as a directional light. Leaves the image unchanged when the
// brightest region is not distinct enough to count as a sun (overcast skies, studios).
SunEstimate extract_sun(ImageRgbF& image);

// A neutral built-in sky (blue-gray gradient over a dark ground) for games without an
// environment map.
ImageRgbF make_default_sky(std::uint32_t width = 256, std::uint32_t height = 128);

// An environment ready for the GPU precomputation: decoded, rotated, sun extracted.
// Built by the asset pipeline on a worker thread (prepare_environment).
struct EnvironmentData {
    ImageRgbF image;    // equirectangular radiance after rotate_environment and extract_sun
    SunEstimate sun;
    std::string label;  // file name, or "built-in sky"
};

// Reads and decodes the .hdr at `hdri` (empty = the built-in sky), rotates it by
// `rotation_degrees` and extracts the sun. A file that cannot be read or decoded gives
// the built-in sky, and `warning` says why. Always succeeds.
void prepare_environment(const std::filesystem::path& hdri, float rotation_degrees, EnvironmentData& out,
                         std::string& warning);

}  // namespace engine
