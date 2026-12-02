#pragma once

// Scattering of vegetation model layers over a terrain (Phase 9c), on the CPU when a scene
// loads (runtime/SceneVegetation.h runs it on a worker). Deterministic: the same terrain,
// description and seed give the same instances on every machine.
//
// Each layer is a jittered grid of candidate cells `spacing` metres apart over the terrain's
// square. A candidate is kept with probability density x spacing^2 (modulated by a low-frequency
// noise when `cluster` > 0: groves and clearings), then the rules are checked at its jittered
// position: ground slope, local height, the terrain material layer that shows there, and the
// clearance above the sea level and the beach line. The material layer comes from the same
// slope / height / beach rules as the terrain shader (shaders/terrain.slang) without its
// small-scale noise, so trees stay off rock faces, snow and sand.

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <glm/glm.hpp>

#include "simulation/TerrainDesc.h"
#include "simulation/VegetationDesc.h"

namespace engine::terrain {
struct TerrainHeightfield;
}

namespace engine::vegetation {

// Weights of the terrain's four material layers at a point (sum 1), from the terrain shader's
// rules without its noise. `height` is the local height, `normal` the smooth normal,
// `min_height` / `max_height` the heightfield's range and `vertical_scale` the shape's height.
struct SurfaceWeights {
    float grass = 1.0f, dirt = 0.0f, rock = 0.0f, snow = 0.0f;
    // Sum of the weights of the layers in `mask` (Surface bits).
    float of(std::uint32_t mask) const;
};
SurfaceWeights surface_weights(const terrain::TerrainMaterial& m, float height, const glm::vec3& normal,
                               float min_height, float max_height, float vertical_scale);

// What a placement rule sees at a candidate point.
struct Site {
    float height = 0.0f;           // local height (m above the terrain's base)
    float world_height = 0.0f;     // world y
    glm::vec3 normal{0.0f, 1.0f, 0.0f};
    SurfaceWeights surfaces;
};

// Clearance rules of the whole scene: the sea (if any) and the terrain's beach line.
struct WaterLine {
    bool has_sea = false;
    float sea_level = 0.0f;     // world y
    float beach_height = 0.0f;  // local height of the terrain's beach line (0 = no beach)
};

// True when `layer`'s rules allow an instance at `site`.
bool layer_allows(const ModelLayer& layer, const Site& site, const WaterLine& water);

// Candidate cell size of a layer (metres): `spacing`, or 1 / sqrt(density), at least 0.25 m.
// Without a spacing, clustering makes the cells 1 / sqrt(1 + cluster) of that (scatter_layer).
float cell_size(const ModelLayer& layer);

struct ScatterInput {
    const terrain::TerrainHeightfield* heights = nullptr;
    terrain::TerrainMaterial material;
    glm::vec3 origin{0.0f};  // world position of the terrain's local (0, 0, 0)
    WaterLine water;
    std::uint32_t seed = 1;  // VegetationDesc::seed
};

struct LayerResult {
    std::vector<Instance> instances;
    std::uint64_t candidates = 0;  // cells visited
    bool truncated = false;        // more than kMaxInstancesPerLayer passed the rules
};

// Scatters one layer (layer_index mixes into the seed). Allocates the result only.
LayerResult scatter_layer(const ScatterInput& in, const ModelLayer& layer, std::uint32_t layer_index);

}  // namespace engine::vegetation
