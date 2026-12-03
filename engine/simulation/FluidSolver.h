#pragma once

// Position-based fluid solver (Phase 9d), the CPU reference of the GPU simulation in
// rendering/shaders/fluid_simulate.slang (README "Fluid"). The GPU runs the same steps with the
// same constants on up to 262144 particles; this one is for tests and small particle counts.
//
// One substep (Macklin and Mueller 2013, "Position Based Fluids"):
//   1. predict:   v += g dt; x* = x + v dt; collide x* (domain, bodies, terrain); drains
//   2. grid:      counting sort of the particles by cell (cells >= kernel radius h)
//   3. iterations: lambda_i = -C_i / (sum_k |grad_k C_i|^2 + eps), C_i = rho_i / rho_0 - 1 with
//                 rho the poly6 sum normalized by its value on the rest lattice;
//                 dx_i = sum_j (lambda_i + lambda_j + s_corr) grad W(x_i - x_j) / W_0
//                 (s_corr: tensile instability term, no clumping); collide again
//   4. velocity:  v = (x* - x) / dt; vorticity confinement (curl of v, pushed along the
//                 gradient of its magnitude); XSPH viscosity; foam; x = x*
// The density constraint is one-sided at the surface (C clamped at 0 from below) plus an
// optional cohesion term, so free surfaces neither clump nor fly apart.

#include <cstdint>
#include <span>
#include <vector>

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include "simulation/FluidDesc.h"

namespace engine::fluid {

// ---- Solver constants (mirrored in shaders/include/fluid_common.slang) ------------------------
inline constexpr float kRelaxation = 0.02f;   // eps as a share of the rest lattice's sum |grad C|^2
inline constexpr float kScorrK = 0.02f;       // s_corr strength (in units of lambda at C = 1)
inline constexpr float kScorrDq = 0.25f;      // s_corr reference distance, share of h
inline constexpr float kVorticityScale = 5.0f; // confinement strength per unit of vorticity, x h (m/s)
inline constexpr float kMaxSpeed = 30.0f;     // m/s: a particle is never faster (blow-up guard)
inline constexpr float kFoamDecay = 0.6f;     // per second
inline constexpr float kSprayDensity = 0.25f;
// Neighbours kept per particle and substep (within the kernel radius after the sort; about 33 at
// rest density, more when compressed): the density solve and the velocity passes read the list.
inline constexpr std::uint32_t kMaxNeighbours = 48; // rho / rho_0 under which a particle is spray

// The small offset a spawned particle gets off its lattice point (breaks the lattice's symmetry),
// the GPU's fluidSpawn formula: `slot` its pool index, `j` its index in the batch, `first` the
// batch's first particle within its step.
glm::vec3 spawn_jitter(std::uint32_t slot, std::uint32_t j, std::uint32_t first, float radius);

// Poly6 and spiky-gradient kernels (Mueller et al. 2003).
float poly6(float r2, float h);
glm::vec3 spiky_gradient(const glm::vec3& r, float len, float h);

// Normalization of the density sum, and the constraint gradient scale, on the rest lattice
// (a cubic lattice of the particle spacing): rho_0 = sum_j W(|x_j|), S_0 = sum_k |grad_k C|^2.
struct RestLattice {
    float density_sum = 1.0f;  // W_0
    float gradient_sum = 1.0f; // S_0 (with C normalized by W_0)
};
RestLattice rest_lattice(float spacing, float h);

// A collision shape (a physics body this frame), world space.
enum class ShapeType : std::uint32_t { Box = 0, Sphere = 1, Capsule = 2 };
struct CollisionShape {
    glm::vec3 position{0.0f};
    ShapeType type = ShapeType::Box;
    glm::quat rotation{1.0f, 0.0f, 0.0f, 0.0f};
    // Box: half extents. Sphere: x radius. Capsule: x radius, y half the length of its segment
    // (along local Y).
    glm::vec3 size{0.5f};
    std::uint32_t dynamic = 0;  // 1 = a dynamic body: the water pushes it (FluidFeedback)
    glm::vec3 velocity{0.0f};          // m/s
    std::uint32_t id = 0;              // owner (entity id) for the feedback
    glm::vec3 angular_velocity{0.0f};  // rad/s
    float friction = 0.0f;             // unused by the shapes themselves (FluidDesc::friction)
};
static_assert(sizeof(CollisionShape) == 80);

// Signed distance from `p` to the shape's surface (negative inside) and the outward normal.
float shape_distance(const CollisionShape& s, const glm::vec3& p, glm::vec3& normal);

// Heights of the ground under the domain (the terrain, sampled when the fluid starts):
// `samples` x `samples` heights over the domain's x/z square, row-major (+x, then +z).
struct GroundGrid {
    glm::vec2 origin{0.0f};   // world x, z of sample (0, 0)
    float spacing = 1.0f;     // m between samples
    std::uint32_t samples = 0;
    std::vector<float> heights;  // world heights
    bool valid() const { return samples >= 2 && heights.size() == std::size_t{samples} * samples; }
    float height_at(float x, float z) const;
};

// The reference solver. Particles live in world space; the domain is the description's
// bounds placed at `origin`.
class Solver {
public:
    struct Particle {
        glm::vec3 x{0.0f};
        glm::vec3 v{0.0f};
        float foam = 0.0f;
        float density = 1.0f;  // rho / rho_0 after the last iteration
    };

    void init(const FluidDesc& desc, const glm::vec3& origin);
    // Adds the block's lattice (as when the fluid starts); returns the particles added.
    std::uint32_t add_block(const Block& block);
    void add_particle(const glm::vec3& x, const glm::vec3& v);
    // One fixed step of `dt` seconds (substeps inside).
    void step(float dt, std::span<const CollisionShape> shapes = {}, const GroundGrid* ground = nullptr);

    std::span<const Particle> particles() const { return particles_; }
    std::uint32_t count() const { return static_cast<std::uint32_t>(particles_.size()); }
    const GridLayout& grid() const { return grid_; }
    const RestLattice& rest() const { return rest_; }
    glm::vec3 domain_min() const { return origin_ + desc_.bounds_min; }
    glm::vec3 domain_max() const { return origin_ + desc_.bounds_max; }
    // Counting sort of the last substep: particles per cell and the first sorted index of each
    // (cell_start has cells + 1 entries). Same layout as the GPU's.
    std::span<const std::uint32_t> cell_start() const { return cell_start_; }

private:
    void substep(float dt, std::span<const CollisionShape> shapes, const GroundGrid* ground);
    void build_grid();
    bool collide(glm::vec3& x, const glm::vec3& previous, float dt, std::span<const CollisionShape> shapes,
                 const GroundGrid* ground) const;
    template <typename Fn>
    void for_neighbours(const glm::vec3& x, Fn&& fn) const;

    FluidDesc desc_;
    glm::vec3 origin_{0.0f};
    GridLayout grid_;
    RestLattice rest_;
    float h_ = 0.1f;
    std::vector<Particle> particles_;
    std::vector<glm::vec3> predicted_, delta_;
    std::vector<float> lambda_;
    std::vector<glm::vec3> omega_;
    std::vector<std::uint32_t> cell_of_, cell_start_, sorted_;
    std::vector<std::uint32_t> neighbours_, neighbour_count_;  // kMaxNeighbours per particle
};

}  // namespace engine::fluid
