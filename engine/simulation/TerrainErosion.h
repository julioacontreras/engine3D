#pragma once

// Erosion of a terrain's heights at build time (TerrainDesc.h TerrainErosion; README "Terrain
// erosion"). Plain CPU code on the job system, used by build_heightfield().
//
// Hydraulic: particle ("droplet") erosion after H. T. Beyer, "Implementation of a method for
// hydraulic erosion" (2015). A droplet starts at a hashed position, follows the gradient with
// inertia, picks up sediment while it accelerates downhill (up to a capacity that grows with
// speed, water and slope), drops it where it slows or climbs, and evaporates. Heights are
// handled in cell units (metres / spacing) so the knobs do not depend on the grid spacing.
//
// Determinism and parallelism: the grid is cut into square tiles of 2 (steps + radius + 2)
// cells, processed in four checkerboard phases. A droplet moves one cell per step, so droplets
// of two tiles of the same phase never touch the same sample: each tile runs its droplets in
// sequence, in place (the real sequential algorithm, every droplet sees the previous ones),
// and the tiles of a phase run on any worker. Droplet counts and start positions are hashed
// from (seed, tile, index). So the result is identical with 0 or N workers, run after run.
//
// Thermal: Jacobi relaxation on the 4-neighbourhood: each sample sheds a share of its excess
// height above the talus slope to its lower neighbours, gathered per sample from the previous
// pass's heights (rows in parallel, double-buffered: deterministic).

#include <cstdint>
#include <vector>

#include "simulation/TerrainDesc.h"

namespace engine {

class JobSystem;

namespace terrain {

struct ErosionStats {
    std::uint64_t droplets = 0;
    double hydraulic_ms = 0.0, thermal_ms = 0.0;
    float max_lowered = 0.0f, max_raised = 0.0f;  // metres, largest change at any sample
    double mean_change = 0.0;                     // metres, mean absolute change
};

// Erodes `heights` (samples x samples, row-major, metres, `spacing` metres apart) in place.
// `terrain_seed` is mixed with e.seed. `jobs` may be null (single thread, same result).
ErosionStats erode(std::vector<float>& heights, std::uint32_t samples, float spacing, const TerrainErosion& e,
                   std::uint32_t terrain_seed, JobSystem* jobs);

// Run-time erosion of a disc (README "Run-time erosion"; Lua terrain.erode): erodes the square of
// samples around the disc with erode() (the same tiles, so the result is identical on any number
// of workers), then blends the change in with a weight that is 1 inside 70% of the radius and
// falls smoothly to 0 at the radius, so the eroded ground meets the untouched ground without a
// step. `centre` and `radius` are in samples; `e.droplets_per_km2` counts for the square. The
// changed square is returned in `x0`, `y0`, `size` (samples; size 0 = nothing changed).
struct ErosionRect {
    std::uint32_t x0 = 0, y0 = 0, size = 0;
};
ErosionStats erode_disc(std::vector<float>& heights, std::uint32_t samples, float spacing, const TerrainErosion& e,
                        std::uint32_t seed, float centre_x, float centre_y, float radius, JobSystem* jobs,
                        ErosionRect& changed);

}  // namespace terrain
}  // namespace engine
