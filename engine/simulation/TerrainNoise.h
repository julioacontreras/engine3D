#pragma once

// The terrain's height function on the CPU. It is mirrored line for line by the GPU
// generator (rendering/shaders/include/terrain_noise.slang), so the heights the renderer
// draws and the heights physics and Lua use are the same function (unit test:
// tests/simulation/TerrainTests.cpp compares them; the GPU's fast math differs by about a
// millimetre). Change both files together.
//
// Building blocks: 2D gradient noise on an integer lattice (lattice points hashed with an
// integer hash, so CPU and GPU pick bit-identical gradients), quintic interpolation with
// analytic derivatives.
//
// Shape (TerrainShape, in units of feature_size):
//   1. domain warp: the sample position is displaced by two 3-octave fBm fields (warp),
//      which bends ridges and valleys into natural curves;
//   2. base: an fBm whose octaves are damped where the accumulated slope is large
//      (erosion, as in I. Quilez's "terrain with derivatives"): smooth valley floors,
//      detail on the crests;
//   3. valleys: the normalized base height raised to valley_shape (flatter lowlands);
//   4. mountains: ridged multifractal noise (each octave weighted by the previous one),
//      added where a low-frequency mask allows, scaled by `ridges`.
// The result is in about [0, 1] and is multiplied by TerrainShape::height.

#include <cstdint>

#include "simulation/TerrainDesc.h"

namespace engine::terrain {

// The parameters as the GPU generator reads them (TerrainGenParams in terrain_noise.slang):
// computed once on the CPU so both sides use the same float values.
struct NoiseParams {
    float inv_feature = 1.0f / 1500.0f;  // 1 / feature_size
    float lacunarity = 2.0f;
    float gain = 0.5f;
    float ridges = 0.45f;
    float warp = 0.35f;
    float erosion = 0.55f;
    float valley_shape = 1.35f;
    float height = 300.0f;
    float spacing = 1.0f;  // metres between samples
    float size = 2048.0f;  // metres per side
    float border = 0.0f;   // rim width, fraction of the size
    float island = 0.0f;   // island falloff width, fraction of the half size
    std::uint32_t octaves = 9;
    std::uint32_t ridge_octaves = 6;
    std::uint32_t seed = 1;
};

NoiseParams make_noise_params(const TerrainShape& shape);

// Integer lattice hash (lowbias32 finalizer).
std::uint32_t lattice_hash(std::int32_t x, std::int32_t y, std::uint32_t seed);

// Gradient noise at (x, y), about [-1, 1]. With derivatives: d/dx and d/dy in *_out.
float gradient_noise(float x, float y, std::uint32_t seed);
float gradient_noise_d(float x, float y, std::uint32_t seed, float& dx_out, float& dy_out);

// Height in metres at local position (x, z) (TerrainDesc.h). Sample (i, j) of the grid is
// height(params, i * spacing, j * spacing) with both products in float.
float height(const NoiseParams& p, float x, float z);

// Height of grid sample (i, j): exactly what the GPU generator computes for that texel.
inline float sample_height(const NoiseParams& p, std::uint32_t i, std::uint32_t j) {
    return height(p, static_cast<float>(i) * p.spacing, static_cast<float>(j) * p.spacing);
}

}  // namespace engine::terrain
