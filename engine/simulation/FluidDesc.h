#pragma once

// Parameters of a particle fluid (Phase 9d): plain data shared by the scene format (the `fluid`
// component), the session's controller (emitters, Lua commands: simulation/FluidController.h),
// the CPU reference solver (simulation/FluidSolver.h) and the renderer, which simulates and draws
// the particles on the GPU (rendering/FluidRenderer.h). No GPU, Jolt, Lua or JSON types. See
// docs/scene-format.md ("fluid") and engine/rendering/README.md ("Fluid").
//
// Small-scale water as particles: position-based fluids (Macklin and Mueller 2013) in a box
// domain. Particles are spheres of `particle_radius` laid out `2 x particle_radius` apart at
// rest; each fixed step (1/60 s) is split into `substeps`, each solving the density constraint
// `iterations` times. Positions in this description are relative to the fluid entity's
// position (its rotation and scale are ignored), in metres.

#include <cstdint>
#include <string>
#include <vector>

#include <glm/glm.hpp>

namespace engine::fluid {

inline constexpr std::uint32_t kMinParticles = 1024;
inline constexpr std::uint32_t kMaxParticles = 262144;
// Grid cells (each at least the kernel radius on a side) the domain may span. The GPU's prefix
// sum handles up to 1024 blocks of 1024 counts (cells + 1 of them).
inline constexpr std::uint32_t kMaxCells = 1000000;
inline constexpr std::uint32_t kMaxEmitters = 8;
inline constexpr std::uint32_t kMaxBlocks = 16;
inline constexpr std::uint32_t kMaxDrains = 8;
// Collision shapes (boxes, spheres, capsules of physics bodies) the GPU tests per particle.
inline constexpr std::uint32_t kMaxShapes = 64;
inline constexpr std::uint32_t kMaxImpulses = 16;  // Lua fluid.impulse calls per frame
inline constexpr std::uint32_t kMaxSpawnBatches = 64;  // per frame

// What happens at the domain's sides.
enum class Container : std::uint8_t {
    Box,   // solid walls and floor (and a lid at the top): a tank, a pool
    Open,  // no walls: particles that leave the domain are removed (fountains on the ground)
};

// A stream of water from a disc (a tap, a fountain nozzle): layers of particles on a sunflower
// pattern across the disc, moving along `direction` at `speed`.
struct Emitter {
    std::string name;             // for Lua (fluid.set_emitter); may be empty
    glm::vec3 position{0.0f};     // disc centre, relative to the fluid entity
    glm::vec3 direction{0.0f, -1.0f, 0.0f};  // unit vector: where the water goes
    float radius = 0.06f;         // m
    float speed = 2.0f;           // m/s
    // Particles per second; negative = the full stream (a layer every spacing / speed seconds).
    float rate = -1.0f;
    bool enabled = true;
    friend bool operator==(const Emitter&, const Emitter&) = default;
};

// A box filled with water at rest (or moving) when the fluid starts: a dam break, a full pool.
struct Block {
    glm::vec3 min{0.0f}, max{0.0f};  // relative to the fluid entity
    glm::vec3 velocity{0.0f};
    friend bool operator==(const Block&, const Block&) = default;
};

// Particles that enter a drain are removed (a plughole, the edge of a waterfall).
struct Drain {
    glm::vec3 min{0.0f}, max{0.0f};  // relative to the fluid entity
    bool enabled = true;
    friend bool operator==(const Drain&, const Drain&) = default;
};

// How the water looks. Colors are linear RGB.
struct FluidLook {
    // What white light looks like after `clarity` metres of this water: absorption per metre is
    // -ln(color) / clarity (Beer-Lambert), so thin water is clear and deep water takes the tint.
    glm::vec3 color{0.45f, 0.78f, 0.85f};
    float clarity = 0.6f;            // metres (0.05..20)
    glm::vec3 scatter{0.02f, 0.06f, 0.08f};  // light the water body scatters back (murkiness)
    float foam = 0.6f;               // white water where it churns (0 = none, 1 = a lot)
    float refraction = 1.0f;         // distortion of what is seen through the water (0..2)
    float smoothing = 1.0f;          // surface smoothing in particle radii (0.25..3)
    // Particles drawn as ellipsoids shaped by their neighbourhood (flat discs at the surface,
    // needles in thin streams; simulation/FluidAnisotropy.h) instead of spheres.
    bool anisotropic = true;
    // The surface's depth splats and smoothing at half the internal resolution, upsampled by
    // depth (cheaper on large screens; the renderer's overlay can override it).
    bool half_resolution = false;
    friend bool operator==(const FluidLook&, const FluidLook&) = default;
};

// How dynamic bodies float in the water (README "Fluid", "Floating bodies").
enum class Buoyancy : std::uint8_t {
    // Archimedes from the particles: each body's volume sampled against the water the GPU counted
    // around it (fluid fraction per layer of the cells next to the body), lift and drag at every
    // submerged sample, applied by the session through the physics world (SceneFluid). Every
    // dynamic body without a Buoyancy component: light ones float, heavy ones sink slower.
    Volume,
    // The earlier model: bodies float on the water's surface (columns' highest particle) as on the
    // ocean (ScenePhysics::set_water), light ones without a Buoyancy component included.
    Surface,
};

struct FluidDesc {
    glm::vec3 bounds_min{-1.0f, 0.0f, -1.0f};  // the domain, relative to the fluid entity
    glm::vec3 bounds_max{1.0f, 1.5f, 1.0f};
    Container container = Container::Box;
    float particle_radius = 0.025f;   // m (0.005..0.25)
    std::uint32_t max_particles = 65536;
    std::uint32_t substeps = 1;       // per 1/60 s step (1..4)
    std::uint32_t iterations = 4;     // density solves per substep (1..6)
    float viscosity = 0.02f;          // XSPH velocity smoothing (0..0.5)
    float vorticity = 0.2f;           // vorticity confinement: keeps the swirls lively (0..2)
    float cohesion = 0.0f;            // pull between particles near the surface (0..1)
    float friction = 0.1f;            // against walls and bodies (0..1)
    glm::vec3 gravity{0.0f, -9.81f, 0.0f};
    float density = 1000.0f;          // kg/m^3: the mass that pushes bodies (one-way coupling)
    float coupling = 1.0f;            // how hard the water pushes dynamic bodies (0 = not at all)
    Buoyancy buoyancy = Buoyancy::Volume;
    bool collide_terrain = true;      // the scene's terrain is a floor
    bool collide_bodies = true;       // static, kinematic and dynamic boxes, spheres, capsules; characters
    FluidLook look;
    std::vector<Emitter> emitters;    // <= kMaxEmitters
    std::vector<Block> blocks;        // <= kMaxBlocks, filled when the fluid starts
    std::vector<Drain> drains;        // <= kMaxDrains
    friend bool operator==(const FluidDesc&, const FluidDesc&) = default;
};

// ---- Derived quantities (identical on the CPU and the GPU) -----------------------------------

// Spacing of particles at rest: twice the radius.
inline float spacing(const FluidDesc& d) { return 2.0f * d.particle_radius; }
// SPH kernel radius: two spacings (about 33 neighbours at rest).
inline float kernel_radius(const FluidDesc& d) { return 4.0f * d.particle_radius; }
// Mass of one particle (kg).
inline float particle_mass(const FluidDesc& d) {
    const float s = spacing(d);
    return d.density * s * s * s;
}

// The uniform grid over the domain: cells at least the kernel radius on a side, at most
// kMaxCells of them (a domain too large for the particle size gets larger cells: more
// neighbour candidates, the same result).
struct GridLayout {
    glm::vec3 origin{0.0f};      // the domain's min corner (relative to the entity)
    float cell = 1.0f;           // cell size (m)
    glm::uvec3 dims{1u};         // cells per axis
    std::uint32_t cells = 1;     // dims.x * dims.y * dims.z
};
GridLayout grid_layout(const FluidDesc& d);

// Checks the values the parser cannot check one by one (bounds order, the emitters, blocks and
// drains inside sensible limits). False + a message naming the problem.
bool validate(const FluidDesc& d, std::string& error);

// Number of points on an emitter's disc (one layer of the stream) and the full stream's rate.
std::uint32_t disc_points(float radius, float spacing);
float full_rate(const Emitter& e, float spacing);
// Point i of n on a unit disc (sunflower pattern: even density, deterministic).
glm::vec2 disc_point(std::uint32_t i, std::uint32_t n);
// Particles a block holds at rest (lattice of `spacing` inside it).
glm::uvec3 block_lattice(const Block& b, float spacing);

}  // namespace engine::fluid
