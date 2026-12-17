#pragma once

// Shallow water on a terrain (lakes, reservoirs, rivers): a "virtual pipes" height-field
// simulation (Mei, Decaudin and Hu 2007; Stava et al. 2008) on a regular grid of square cells.
// Each cell holds the bed height (the terrain), a water depth and four outflow fluxes to its
// neighbours, in m^3/s. Every substep:
//   1. sources, rain and evaporation change the depths;
//   2. each flux grows with the difference of the water surfaces (gravity), is damped by
//      friction, and is scaled down when the outflows would take more water than the cell holds;
//   3. depths change by inflow minus outflow (mass is conserved exactly, apart from sources,
//      rain, drains and open borders, which are counted);
//   4. drains take water out; velocities are derived from the fluxes.
// A lake at rest stays at rest (no flux without a surface difference), dry cells stay dry, and
// water runs downhill and pools by itself.
//
// Drains also make a whirlpool: an analytic Rankine vortex (tangential velocity and a funnel
// depression of the surface) whose strength follows the water the drain is taking. The grid is
// too coarse for a real vortex; the queries and the renderer add it on top of the simulation.
//
// Units: metres, seconds, m^3/s. World x / z map to the grid by `origin` and `cell_size`; cell
// (i, j) covers [origin.x + i * cell_size, +cell_size) x [origin.y + j * cell_size, +cell_size).
//
// Determinism: each row writes only its own cells and the sums are reduced in row order, so a
// run gives the same bits with or without a JobSystem, and with any number of workers.
// Thread safety: step() and the setters on one thread; const queries from any thread while no
// step() runs.

#include <algorithm>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include <glm/glm.hpp>

#include "simulation/WaterDesc.h"

namespace engine {

class JobSystem;

namespace water {

struct ShallowWaterDesc {
    glm::vec2 origin{0.0f};       // world x, z of the grid's corner (cell (0, 0)'s minimum)
    float cell_size = 2.0f;       // m
    std::uint32_t cells_x = 512, cells_z = 512;
    float gravity = 9.81f;
    float damping = 0.05f;        // 1/s: flux loss everywhere (viscosity, turbulence)
    float bed_drag = 0.02f;       // m/s: extra loss in shallow water (divided by the depth)
    float max_speed = 25.0f;      // m/s: velocity clamp (the queries; not the fluxes)
    float min_depth = 0.002f;     // m: below this a cell is dry
    float wet_decay = 180.0f;     // s: how long the ground stays wet after the water leaves
    float cfl = 0.4f;             // substep size factor (fraction of the gravity-wave limit)
    std::uint32_t max_substeps = 32;
    // Borders: -x, +x, -z, +z.
    Border border[4] = {Border::Closed, Border::Closed, Border::Closed, Border::Closed};
    // Initial water: cells whose bed is below `initial_level` start filled up to it. With
    // `fill_seed` set, only the cells connected to the seed (world x, z) through such cells, so a
    // lake fills its basin and not every hollow of the grid.
    bool initial_fill = false;
    float initial_level = 0.0f;
    bool has_fill_seed = false;
    glm::vec2 fill_seed{0.0f};
    std::vector<WaterSource> sources;
    std::vector<WaterDrain> drains;
    float rain = 0.0f;            // m/s over every cell (1 mm/h = 2.78e-7 m/s)
    float evaporation = 0.0f;     // m/s from wet cells
};

// Bed height at world (x, z), e.g. terrain.height.
using BedFunction = std::function<float(float x, float z)>;

struct WaterSample {
    bool wet = false;
    float depth = 0.0f;        // m, including the funnel
    float height = 0.0f;       // world y of the surface (the bed where dry)
    float bed = 0.0f;          // world y of the bed
    glm::vec2 velocity{0.0f};  // m/s, x / z, including the whirlpools
    float wetness = 0.0f;      // 0..1: 1 under water, fading after it leaves
};

struct ShallowWaterStats {
    std::uint32_t substeps = 0;      // in the last step()
    float max_depth = 0.0f;          // m
    float max_speed = 0.0f;          // m/s
    std::uint32_t wet_cells = 0;
    double step_ms = 0.0;
};

class ShallowWater {
public:
    // Builds the grid and samples the bed. False (and error()) on a bad description.
    bool init(const ShallowWaterDesc& desc, const BedFunction& bed, JobSystem* jobs = nullptr);
    bool valid() const { return nx_ > 0; }
    const std::string& error() const { return error_; }

    // Advances `dt` seconds in equal substeps (as many as the fastest wave needs, up to
    // max_substeps; past that the water is slowed rather than made unstable).
    void step(float dt);

    // The water at world (x, z), bilinear between cell centres; outside the grid: dry, bed 0.
    WaterSample sample(float x, float z) const;
    bool contains(float x, float z) const;

    // Water in the grid (m^3) and what left it since init (m^3).
    double volume() const;
    double drained_total() const { return drained_total_; }
    double outflow_total() const { return outflow_total_; }
    double added_total() const { return added_total_; }

    // Sources and drains, by index or id (-1 when not found).
    int find_source(const std::string& id) const;
    int find_drain(const std::string& id) const;
    std::size_t source_count() const { return sources_.size(); }
    std::size_t drain_count() const { return drains_.size(); }
    const WaterSource& source(std::size_t i) const { return sources_[i].desc; }
    const WaterDrain& drain(std::size_t i) const { return drains_[i].desc; }
    void set_source_rate(std::size_t i, float rate);
    void set_source_enabled(std::size_t i, bool enabled);
    void set_drain_rate(std::size_t i, float rate);
    void set_drain_enabled(std::size_t i, bool enabled);
    // m^3/s the drain took in the last step (0 when closed or dry).
    float drain_outflow(std::size_t i) const { return drains_[i].outflow; }

    // Raises the water to `level` (world y) at `rate` m^3/s over the basin connected to world
    // (x, z) below that level: the volume missing now is poured where the surface is lowest, so
    // the water settles at the level. Stops by itself when it is poured. Rate 0 stops.
    void fill_to(float level, float rate, float x, float z);
    bool filling() const { return fill_rate_ > 0.0f; }

    void set_rain(float metres_per_second) { rain_ = std::max(0.0f, metres_per_second); }
    float rain() const { return rain_; }
    void set_evaporation(float metres_per_second) { evaporation_ = std::max(0.0f, metres_per_second); }

    // Adds (positive) or removes (negative) `volume` m^3 spread over a disc (removal only takes
    // the water that is there). Returns the volume really moved.
    double add_water(float x, float z, float radius, double volume);
    // A splash: raises the surface in the middle and lowers it in a ring around (same volume),
    // so a ripple runs out. `amplitude` in metres.
    void disturb(float x, float z, float radius, float amplitude);

    // The bed changed under [x0, x1] x [z0, z1] (world): samples it again there.
    void refresh_bed(float x0, float z0, float x1, float z1);

    // The whirlpools' surface offset (<= 0) and velocity at world (x, z) (already in sample()).
    float vortex_height(float x, float z) const;
    glm::vec2 vortex_velocity(float x, float z) const;

    // Grid access for the renderer and tests (cell-centred, row-major, index i + j * cells_x).
    std::uint32_t cells_x() const { return nx_; }
    std::uint32_t cells_z() const { return nz_; }
    float cell_size() const { return dx_; }
    glm::vec2 origin() const { return origin_; }
    const std::vector<float>& depths() const { return depth_; }
    const std::vector<float>& beds() const { return bed_; }
    const std::vector<glm::vec2>& velocities() const { return velocity_; }
    const std::vector<float>& wetness() const { return wetness_; }
    // Incremented by every step() and edit; the renderer uploads when it changes.
    std::uint64_t revision() const { return revision_; }
    const ShallowWaterStats& stats() const { return stats_; }
    const ShallowWaterDesc& desc() const { return desc_; }

private:
    struct Source {
        WaterSource desc;
        std::vector<std::uint32_t> cells;
    };
    struct Drain {
        WaterDrain desc;
        std::vector<std::uint32_t> cells;
        std::vector<float> weights;  // per cell, sum 1
        float outflow = 0.0f;
    };
    struct Flux {
        float l = 0.0f, r = 0.0f, b = 0.0f, t = 0.0f;  // to -x, +x, -z, +z
    };

    void substep(float dt);
    void update_fluxes(float dt);
    void update_depths(float dt);
    void apply_drains(float dt);
    template <typename Body>
    void for_rows(Body&& body);
    std::vector<std::uint32_t> disc_cells(glm::vec2 center, float radius) const;
    void build_drain(Drain& d) const;
    void apply_fill(float dt);
    void fill_initial();
    float cell_x(std::uint32_t i) const { return origin_.x + (static_cast<float>(i) + 0.5f) * dx_; }
    float cell_z(std::uint32_t j) const { return origin_.y + (static_cast<float>(j) + 0.5f) * dx_; }
    std::size_t index(std::uint32_t i, std::uint32_t j) const { return std::size_t{j} * nx_ + i; }

    ShallowWaterDesc desc_;
    BedFunction bed_fn_;
    JobSystem* jobs_ = nullptr;
    std::string error_;

    std::uint32_t nx_ = 0, nz_ = 0;
    float dx_ = 1.0f;
    glm::vec2 origin_{0.0f};
    std::vector<float> bed_, depth_, depth_prev_, wetness_;
    std::vector<Flux> flux_;
    std::vector<glm::vec2> velocity_;
    std::vector<Source> sources_;
    std::vector<Drain> drains_;
    float rain_ = 0.0f, evaporation_ = 0.0f;
    std::vector<std::uint32_t> fill_cells_;
    float fill_level_ = 0.0f, fill_rate_ = 0.0f;
    double fill_need_ = 0.0;  // m^3 still to pour

    // Per-row reductions (deterministic order).
    std::vector<double> row_outflow_;
    std::vector<float> row_max_depth_, row_max_speed_;
    std::vector<std::uint32_t> row_wet_;

    float max_depth_ = 0.0f, max_speed_ = 0.0f;
    double drained_total_ = 0.0, outflow_total_ = 0.0, added_total_ = 0.0;
    std::uint64_t revision_ = 0;
    ShallowWaterStats stats_;
};

}  // namespace water
}  // namespace engine
