#pragma once

// The CPU side of a running fluid (Phase 9d): what the GPU simulation must do each frame. The
// session owns one per scene with a `fluid` component; scripts drive it through Lua `fluid.*`
// (scripting/bindings/Fluid.cpp); the renderer reads the frame it hands over (RenderWorld::fluid)
// and writes back what the GPU counted (FluidFeedback, a few frames old).
//
//   start()        the component's description at the entity's position: its blocks are queued
//                  as the first spawns
//   fixed_step()   once per 1/60 s step: the emitters' layers that step emits (deterministic:
//                  CPU clocks), tagged with the step's index within the frame
//   take_frame()   once per frame: the queued spawns, impulses and the number of steps to run;
//                  the queues are emptied (their storage keeps its capacity: no allocation)
//
// Spawns are recorded as batches (a block lattice or one emitter layer) that the GPU expands:
// a batch of N particles writes N consecutive pool slots past the live ones (refused, and counted
// as dropped, when the pool is full).

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <glm/glm.hpp>

#include "simulation/FluidDesc.h"
#include "simulation/FluidSolver.h"

namespace engine::fluid {

// One spawn batch, laid out as the GPU reads it (FluidSpawn in shaders/include/fluid_common.slang).
struct SpawnBatch {
    enum Kind : std::uint32_t { BlockLattice = 0, DiscLayer = 1 };
    // Block: xyz the first lattice point (world), w spacing. Disc: xyz centre (world), w radius.
    glm::vec4 a{0.0f};
    // xyz the particles' start velocity (a disc's direction is this normalized), w kind.
    glm::vec4 b{0.0f};
    // Block: xyz lattice points per axis. Disc: x points. w first particle of the batch within
    // this frame's spawns (prefix sum).
    glm::uvec4 c{0u};
    // x particles, y the fixed step (within the frame) at which they appear, zw unused.
    glm::uvec4 d{0u};
};
static_assert(sizeof(SpawnBatch) == 64);

// A push on the water (Lua fluid.impulse): particles within `radius` of `center` gain
// `velocity` (m/s), fading to nothing at the edge.
struct Impulse {
    glm::vec4 center_radius{0.0f};
    glm::vec4 velocity{0.0f};
};
static_assert(sizeof(Impulse) == 32);

// One column of the water (the grid's x / z cells): what the GPU measured under it.
struct WaterColumn {
    float top = 0.0f;           // world height of the highest settled particle (not spray)
    std::uint32_t count = 0;    // settled particles (0 = no water here)
    glm::vec3 velocity{0.0f};   // their mean velocity (m/s)
};

// What the GPU counted, read back by the renderer a few frames late (2-3 frames at 60 Hz).
struct FluidFeedback {
    bool valid = false;
    std::uint64_t generation = 0;  // the fluid it belongs to (RenderFluid::generation)
    std::uint64_t frame = 0;       // increases with every readback (new values)
    std::uint32_t count = 0;       // live particles
    std::uint32_t dropped = 0;     // spawns refused because the pool was full (since the start)
    std::uint32_t spray = 0;       // particles flying free (drawn as spray)
    float top = 0.0f;              // world height of the highest particle
    // One-way coupling: momentum (N s) the water gave each dynamic body during that frame.
    std::uint32_t body_count = 0;
    std::array<std::uint32_t, kMaxShapes> body_ids{};  // CollisionShape::id
    std::array<glm::vec3, kMaxShapes> body_impulses{};
    // The water columns (WaterSurface turns them into the surface bodies float on): columns_x x
    // columns_z cells of `column_cell` from `column_origin` (world x, z), row-major (+x then +z).
    // Sized once per scene, rewritten in place by every readback.
    std::uint32_t columns_x = 0, columns_z = 0;
    float column_cell = 0.1f;
    glm::vec2 column_origin{0.0f};
    float column_floor = 0.0f;  // world height of the domain's floor
    std::vector<WaterColumn> columns;
    // The water per cell of a coarse grid over the domain (Buoyancy::Volume; FluidBuoyancy.h):
    // occupancy_dims cells of occupancy_cell (cubes) from occupancy_origin (world min corner),
    // +x fastest, then +y, then +z; each the share of its volume the particles in it stand for
    // (count x spacing^3 / cell^3; above 1 where the water is compressed). Sized once per scene.
    glm::uvec3 occupancy_dims{0u};
    float occupancy_cell = 0.0f;
    glm::vec3 occupancy_origin{0.0f};
    std::vector<float> occupancy;
};

// The frame's work, handed to the renderer (RenderWorld::fluid). Spans point into the
// controller and stay valid until the next take_frame().
struct FluidFrame {
    std::uint32_t steps = 0;         // fixed steps to simulate this frame (0..kMaxStepsPerFrame)
    float step_seconds = 1.0f / 60.0f;
    bool clear = false;              // remove every particle first (fluid.clear)
    std::span<const SpawnBatch> spawns;
    std::uint32_t spawn_particles = 0;  // sum of the batches' counts
    std::span<const Impulse> impulses;
};

inline constexpr std::uint32_t kMaxStepsPerFrame = 4;

// The extent of a body in the water (world): its columns do not show the water's surface (the
// body carves a hole in the particles, so the highest particle under a floating ball is on its
// hull).
struct BodyBounds {
    glm::vec3 min{0.0f}, max{0.0f};
};

// The surface of the water for floating bodies (ScenePhysics::set_water): a height and a mean
// velocity per x / z column, from the GPU's columns a few frames old. Columns under a body that
// reaches the water are filled in from the open water around it; a [1 2 1] filter smooths the
// rest and queries interpolate between the column centres. Everything is preallocated at the
// first update of a scene.
class WaterSurface {
public:
    struct Sample {
        bool wet = false;
        float height = 0.0f;
        glm::vec3 velocity{0.0f};
    };

    // Rebuilds the surface from `fb` (a new readback). `spacing`: the particles' spacing (the
    // surface is half of it above the highest particle's centre).
    void update(const FluidFeedback& fb, float spacing, std::span<const BodyBounds> bodies);
    bool valid() const { return nx_ > 0; }
    // The water at world (x, z); not wet without enough water around.
    Sample sample(float x, float z) const;
    // The mean height of the wet columns (tests, Lua).
    float mean_height() const;

private:
    struct Cell {
        float height = 0.0f;
        glm::vec3 velocity{0.0f};
        bool wet = false;
    };
    std::uint32_t nx_ = 0, nz_ = 0;
    float cell_ = 0.1f;
    glm::vec2 origin_{0.0f};
    std::vector<Cell> raw_, filled_, smooth_;
    std::vector<std::uint8_t> masked_;
};

class FluidController {
public:
    void start(const FluidDesc& desc, const glm::vec3& origin, std::uint64_t generation);
    void stop();
    bool active() const { return active_; }
    const FluidDesc& desc() const { return desc_; }
    const glm::vec3& origin() const { return origin_; }
    std::uint64_t generation() const { return generation_; }

    // One fixed step of `dt` seconds: the emitters' layers of that step.
    void fixed_step(float dt);
    // Hands over this frame's work and empties the queues.
    FluidFrame take_frame();

    // ---- Scripts ----------------------------------------------------------------------------
    // A box of water (world coordinates); false + error when it is invalid or the frame's
    // batches are used up. Returns the particles queued in `queued`.
    bool spawn_block(const glm::vec3& min, const glm::vec3& max, const glm::vec3& velocity, std::uint32_t& queued,
                     std::string& error);
    bool impulse(const glm::vec3& center, float radius, const glm::vec3& velocity, std::string& error);
    void clear();
    // Emitters by index (0-based) or name; -1 when there is no such emitter.
    int find_emitter(std::string_view name) const;
    std::size_t emitter_count() const { return desc_.emitters.size(); }
    // Particles per second (negative = the full stream); 0 closes it.
    void set_emitter_rate(std::size_t index, float rate);
    void set_emitter_enabled(std::size_t index, bool on);
    const Emitter& emitter(std::size_t index) const { return desc_.emitters[index]; }
    // The rate the emitter runs at now (particles per second).
    float emitter_rate(std::size_t index) const;
    void set_drain_enabled(std::size_t index, bool on);

    // ---- Feedback ---------------------------------------------------------------------------
    // Written by the renderer (through RenderFluid::feedback).
    FluidFeedback& feedback() { return feedback_; }
    const FluidFeedback& feedback() const { return feedback_; }
    // Live particles: the GPU's count (a few frames old) or, before the first readback, what
    // was queued (capped at the pool).
    std::uint32_t count() const;
    float volume() const;      // m^3 of water (count x spacing^3)
    // World height the water would fill the domain to if it were spread flat over its floor.
    float fill_level() const;
    glm::vec3 domain_min() const { return origin_ + desc_.bounds_min; }
    glm::vec3 domain_max() const { return origin_ + desc_.bounds_max; }

private:
    bool push_batch(const SpawnBatch& b);
    void emit_layer(const Emitter& e, float t_in_step);
    // Empties the queues once the frame that saw them was taken.
    void reset_if_taken();

    FluidDesc desc_;
    glm::vec3 origin_{0.0f};
    std::uint64_t generation_ = 0;
    bool active_ = false;
    std::vector<SpawnBatch> spawns_;    // capacity kMaxSpawnBatches
    std::vector<Impulse> impulses_;     // capacity kMaxImpulses
    std::vector<float> phase_;          // per emitter: seconds until its next layer
    std::uint32_t spawn_particles_ = 0;
    std::uint32_t steps_ = 0;           // fixed steps since the last take_frame
    std::uint64_t queued_total_ = 0;    // particles ever queued (count() before feedback)
    float step_seconds_ = 1.0f / 60.0f;
    bool clear_ = false;
    bool pending_reset_ = false;
    FluidFeedback feedback_;
};

}  // namespace engine::fluid
