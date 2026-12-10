#pragma once

// The physics abstraction (Phase 7): one simulated world of rigid bodies and characters,
// backed by Jolt Physics. No Jolt type appears in this header (pimpl); the rest of the
// engine uses the value types of PhysicsTypes.h.
//
// What it does:
// - Bodies: static, dynamic and kinematic, with box, sphere, capsule, convex hull and
//   cooked (triangle mesh or hull from a model) shapes, materials (friction,
//   restitution), damping, gravity scale, axis locks, continuous collision, triggers.
// - Collision filtering: 8 layers; a body has a layer and a mask of layers it collides
//   with (both bodies must accept each other). Static bodies never collide with each other.
// - Characters (Jolt CharacterVirtual): walk with a desired horizontal velocity, climb
//   steps, slide down steep slopes, stick to the floor going down, fall and jump. Each
//   has an inner kinematic body, so raycasts hit it and triggers detect it; it does not
//   push bodies itself (the character pushes dynamic bodies through its own solver).
// - Queries: closest raycast and sphere/box/capsule casts with layer filters.
// - Events per step: collision begin/end and trigger enter/exit, per pair of bodies
//   (Jolt reports contacts per sub-shape; they are merged here). Collected from Jolt's
//   worker callbacks into a preallocated buffer and read on the calling thread.
//
// Stepping: step(dt) with a fixed dt (the engine's FixedTimestep, 60 Hz). Characters
// move first, then Jolt's step runs: on the engine's JobSystem (High priority) when one
// is given, else single-threaded. Jolt's results do not depend on the thread count, so a
// world built in the same order and stepped with the same inputs gives the same result
// (determinism on one platform and build; Jolt's cross-platform mode is off).
//
// Memory: the world allocates when created (body storage, a 16 MB temp allocator for the
// step, event buffers). Steps, queries and event delivery do not allocate in steady state.
//
// Threading: one thread at a time uses a world (the main thread). Cooking shapes
// (cook_triangle_mesh, cook_convex_hull) may run on any thread at the same time.

#include <memory>
#include <span>
#include <string>

#include "physics/DebugLines.h"
#include "physics/PhysicsTypes.h"

namespace engine {

class JobSystem;

class PhysicsWorld {
public:
    PhysicsWorld();
    ~PhysicsWorld();
    PhysicsWorld(const PhysicsWorld&) = delete;
    PhysicsWorld& operator=(const PhysicsWorld&) = delete;

    // `jobs` (optional, must outlive the world) runs Jolt's parallel work.
    bool init(const PhysicsWorldDesc& desc = {}, JobSystem* jobs = nullptr);
    void shutdown();
    bool initialized() const { return impl_ != nullptr; }

    // ---- Bodies ---------------------------------------------------------------------
    // Creates and adds a body (active if dynamic or kinematic). Invalid id + `error` if
    // the shape is invalid or the world is full.
    BodyId create_body(const BodyDesc& desc, std::string& error);
    void destroy_body(BodyId id);  // removes its pairs silently (no end/exit events)
    // Takes a body out of the world or puts it back (BodyDesc::add_to_world): out of the world it
    // keeps its shape, mass and pose but collides with nothing, is not simulated and queries do
    // not see it; its pairs are forgotten silently. Back in, a dynamic or kinematic body is
    // active. Does not allocate (debris pools, Phase 11).
    void set_body_in_world(BodyId id, bool in_world);
    bool body_in_world(BodyId id) const;
    // Replaces a body's shape (destruction pieces: a new scale, or the hulls of a run-time
    // fracture; scale_cooked_shape bakes the scale in). Dynamic bodies get `mass` (kg; > 0) with
    // the inertia of the new shape, as at creation. Does not allocate while the body is out of
    // the world (in the world Jolt also records the body to refresh its contacts, which may grow
    // an internal list once). False for an invalid body, a missing shape, or a triangle mesh on
    // a dynamic body.
    bool set_body_shape(BodyId id, const CookedShapeRef& shape, float mass);
    bool valid(BodyId id) const;

    RigidBodyType body_type(BodyId id) const;
    bool is_trigger(BodyId id) const;
    std::uint64_t user_data(BodyId id) const;
    bool is_active(BodyId id) const;  // false = sleeping (or static)

    void transform(BodyId id, glm::vec3& position, glm::quat& rotation) const;
    // The body's shape: bounds in its local space around the centre of mass (scale applied),
    // volume (m^3; 0 for triangle meshes and height fields), centre of mass and rotation
    // (world), mass (kg; 0 unless dynamic). False for an invalid body.
    struct ShapeInfo {
        glm::vec3 bounds_min{0.0f}, bounds_max{0.0f};
        float volume = 0.0f;
        glm::vec3 center_of_mass{0.0f};
        glm::quat rotation{1.0f, 0.0f, 0.0f, 0.0f};
        float mass = 0.0f;
    };
    bool shape_info(BodyId id, ShapeInfo& out) const;
    // Run-time terrain edits (README "Run-time erosion"): rewrites the samples [x0, x0 + w) x
    // [y0, y0 + h) of a height field made by cook_heightfield from `heights` (the whole grid,
    // samples^2, row-major; `holes` optional, samples^2 bytes) and wakes the bodies above that
    // region (`origin` = the body's position, `spacing` = metres between samples). The region is
    // widened to Jolt's 4-sample blocks. Main thread, between steps (no queries may run). False
    // for a shape that is not a height field.
    bool set_heightfield_heights(const CookedShapeRef& shape, const glm::vec3& origin, float spacing,
                                 std::uint32_t samples, std::uint32_t x0, std::uint32_t y0, std::uint32_t w,
                                 std::uint32_t h, std::span<const float> heights, std::span<const std::uint8_t> holes);
    // Teleports the body (wakes it unless static).
    void set_transform(BodyId id, const glm::vec3& position, const glm::quat& rotation);
    // Kinematic bodies: moves to the target over the next step of `dt` seconds (the body
    // gets the velocity that reaches it, so it pushes dynamic bodies on the way).
    void move_kinematic(BodyId id, const glm::vec3& position, const glm::quat& rotation, float dt);

    glm::vec3 linear_velocity(BodyId id) const;
    void set_linear_velocity(BodyId id, const glm::vec3& v);
    glm::vec3 angular_velocity(BodyId id) const;  // radians/s
    void set_angular_velocity(BodyId id, const glm::vec3& w);
    // Dynamic bodies. A force lasts for the next step only (call it every step); an
    // impulse changes the velocity at once. With `at_point` (world space) they also spin
    // the body.
    void add_force(BodyId id, const glm::vec3& force);
    void add_force(BodyId id, const glm::vec3& force, const glm::vec3& at_point);
    void add_impulse(BodyId id, const glm::vec3& impulse);
    void add_impulse(BodyId id, const glm::vec3& impulse, const glm::vec3& at_point);
    void add_torque(BodyId id, const glm::vec3& torque);

    // ---- Characters -----------------------------------------------------------------
    CharacterId create_character(const CharacterDesc& desc, std::string& error);
    void destroy_character(CharacterId id);
    bool valid(CharacterId id) const;

    glm::vec3 character_position(CharacterId id) const;  // feet
    void set_character_position(CharacterId id, const glm::vec3& feet);  // teleport
    glm::vec3 character_velocity(CharacterId id) const;
    void set_character_velocity(CharacterId id, const glm::vec3& v);
    // The horizontal velocity the character tries to walk at from the next step on (the
    // vertical component is ignored); it stays until changed.
    void set_character_walk_velocity(CharacterId id, const glm::vec3& v);
    glm::vec3 character_walk_velocity(CharacterId id) const;
    // Jumps at the next step with this upward speed if the character stands on the
    // ground then. Returns whether it stands on the ground now.
    bool character_jump(CharacterId id, float speed);
    bool character_grounded(CharacterId id) const;  // on walkable ground after the last step
    glm::vec3 character_ground_normal(CharacterId id) const;
    std::uint64_t character_user_data(CharacterId id) const;
    BodyId character_inner_body(CharacterId id) const;

    // ---- World ----------------------------------------------------------------------
    // After adding many bodies at once (a scene load): rebuilds the broad phase tree.
    void optimize_broad_phase();
    void set_gravity(const glm::vec3& g);
    glm::vec3 gravity() const;

    // Advances the world by `dt` seconds: characters, then bodies. Events of this step
    // replace those of the previous one.
    void step(float dt);
    std::span<const PhysicsEvent> events() const;

    // Closest hit along origin + t * direction (direction need not be normalized),
    // t in [0, max_distance]. False if nothing is hit.
    bool raycast(const glm::vec3& origin, const glm::vec3& direction, float max_distance, RayHit& hit,
                 const QueryFilter& filter = {}) const;
    // Sweeps `shape` (box, sphere or capsule) from `position` along `direction` up to
    // `max_distance`; the closest hit. `hit.point` is the contact point on the other body.
    bool shape_cast(const ShapeDesc& shape, const glm::vec3& position, const glm::quat& rotation,
                    const glm::vec3& direction, float max_distance, RayHit& hit, const QueryFilter& filter = {}) const;

    // Appends the physics view to `out` (see DebugLines.h): triggers, characters, dynamic
    // and kinematic bodies, recent contacts and character ground normals always and whole;
    // then static bodies near `params.eye` with what is left of out.max_lines (minus
    // params.reserve_lines), static triangle meshes nearest first within the budget. The
    // priority lines come last in the list. Keeps its buffers between calls (the first call
    // allocates about 13 MB and gathers the level's triangles around the eye at once; later
    // gathers, when the eye has moved, and the selection are spread over frames: see
    // README.md, "Physics view"). Fills out.stats.
    void collect_debug_lines(DebugLineList& out, const DebugViewParams& params) const;

    PhysicsStats stats() const;

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine
