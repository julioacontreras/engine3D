#pragma once

// Buoyancy from the particle fluid's displaced volume (README "Fluid", "Floating bodies";
// FluidDesc::buoyancy = Volume). Plain CPU math, deterministic: the session (SceneFluid) runs it
// once per fixed step for every dynamic body in the water and applies the forces through the
// physics world's public API.
//
// The water: the GPU counts the particles in the cells of a coarse grid over the domain every
// frame (FluidFeedback::occupancy, a few frames old), as the share of each cell's volume they
// stand for. A body carves a hole in the particles (they collide with it), so the cells it covers
// read empty; the water that holds it up is the water around it. For each body:
//   - the ring: the columns of cells just outside the body's footprint (its bounds, widened by a
//     particle spacing), each a stack of cells whose water lies at the bottom of the cell;
//   - samples: a 5 x 5 x 5 lattice over the shape's box, kept where it is inside the shape (box,
//     sphere, capsule), each standing for an equal share of the shape's volume;
//   - each sample's submerged share: the overlap of its vertical extent with the water of the
//     ring's columns at its height, averaged with inverse squared distance weights (a tilted
//     surface tilts the body);
//   - forces at each submerged sample: lift rho g V share (Archimedes) and a drag
//     -rho V share drag (v_point - v_water), v_water the ring's mean velocity (the water columns).
// A fully submerged body gets its whole volume's lift at any depth; a heavy one sinks slower; a
// body in spray (cells partly filled) gets partial lift.

#include <cstdint>
#include <span>
#include <vector>

#include <glm/glm.hpp>

#include "simulation/FluidController.h"
#include "simulation/FluidSolver.h"

namespace engine::fluid {

inline constexpr std::uint32_t kBuoyancySamples = 5;  // per axis of the shape's box
inline constexpr float kVolumeDrag = 5.0f;            // 1/s per submerged share (fresh water, small bodies)
inline constexpr float kVolumeAngularDrag = 1.0f;     // 1/s: spin damping while submerged

// The volume of a collision shape (m^3).
float shape_volume(const CollisionShape& s);
// The world extent of a collision shape.
BodyBounds shape_bounds(const CollisionShape& s);

// A force to apply at a point (world), the output of body_buoyancy.
struct PointForce {
    glm::vec3 point{0.0f};
    glm::vec3 force{0.0f};
};

struct BuoyancyInput {
    CollisionShape shape;             // at the body's current pose (world)
    glm::vec3 center_of_mass{0.0f};   // world
    glm::vec3 velocity{0.0f};         // m/s
    glm::vec3 angular_velocity{0.0f}; // rad/s
    float fluid_density = 1000.0f;    // kg/m^3
    float gravity = 9.81f;            // m/s^2 (lift is straight up)
    float spacing = 0.05f;            // the particles' spacing (the hole around a body)
    float drag = kVolumeDrag;
};

struct BuoyancyResult {
    float submerged = 0.0f;            // share of the body's volume under water (0..1)
    glm::vec3 water_velocity{0.0f};    // the ring's mean velocity
    std::uint32_t ring_columns = 0;    // columns the water was read from (0: no water around)
};

// The forces on one body from the occupancy in `fb` (empty or without occupancy: none). `out` is
// cleared and filled (reserve kBuoyancySamples^3 to avoid allocation).
BuoyancyResult body_buoyancy(const FluidFeedback& fb, const BuoyancyInput& in, std::vector<PointForce>& out);

// Water share of the vertical interval [y0, y1] in occupancy column (ix, iz): the cells' water at
// their bottom, compressed cells (occupancy above 1) counting their extra mass (so it can exceed
// 1 slightly).
float column_water_share(const FluidFeedback& fb, std::uint32_t ix, std::uint32_t iz, float y0, float y1);

}  // namespace engine::fluid
