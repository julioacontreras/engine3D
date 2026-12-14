#pragma once

// Destruction (Phase 11): plain data shared by the scene format (the `destructible` component),
// the session's destruction system (runtime/SceneDestruction.h), the fracture geometry
// (simulation/Fracture.h), the renderer (chunk meshes) and the Lua bindings (destructible.*).
// No GPU, Jolt, Lua or JSON types. See docs/scene-format.md ("destructible") and
// docs/making-a-simulation.md ("Destruction").
//
// A destructible entity draws its intact model until it fractures. The fracture swaps the model
// for `chunks` Voronoi pieces (precomputed at load on the job system, with interior faces) that
// become dynamic physics bodies; the swap is hidden by a dust and debris effect. Pieces sleep,
// shrink away after `debris_lifetime` seconds and come from a pool, so breaking does not allocate
// in the frame loop.

#include <cstdint>
#include <string>

#include <entt/entity/entity.hpp>
#include <glm/glm.hpp>

namespace engine::fracture {

inline constexpr std::uint32_t kMinChunks = 2;
inline constexpr std::uint32_t kMaxChunks = 256;

// The `destructible` component's data (ecs/Components.h `Destructible`).
struct DestructibleDesc {
    std::uint32_t chunks = 16;        // Voronoi pieces the model breaks into
    std::uint32_t seed = 1;           // the Voronoi sites' seed (deterministic per scene file)
    // Impulse, in N*s, a contact must deliver to break the entity on its own; 0 = only
    // scripts break it (e:fracture).
    float strength = 50.0f;
    float debris_lifetime = 10.0f;    // seconds a piece lives after it comes to rest; 0 = forever
    float debris_mass = 0.0f;         // total mass of the pieces, kg; 0 = the rigid body's mass or 1 per piece
    // Material of the interior faces: a glTF material name of the model, or empty for a plain
    // grey derived from the model's first material.
    std::string interior_material;
    std::string effect = "builtin:fracture";  // effect spawned at the fracture ("" = none)
    bool fracture_children = false;   // children that are destructible break with the parent
    // Run-time fracture around the impact point: the break is cut again on a worker with the
    // Voronoi sites clustered at the point (smaller pieces where it was hit), still `chunks`
    // pieces. The effect plays at once and hides the wait; the new pieces replace the intact
    // model when they are ready and on the GPU (a few frames), or the load-time pieces do after
    // a short deadline (runtime/SceneDestruction.h). False = the load-time pieces, at once.
    bool impact_fracture = false;
    float impact_radius = 0.0f;  // metres around the point where sites cluster; 0 = 25% of the model's diagonal
    float impact_share = 0.6f;   // share of the sites inside impact_radius (0..1)
};

// Run-time control owned by the session (SceneDestruction); the Lua bindings call it.
class DestructionControl {
public:
    virtual ~DestructionControl() = default;
    // Breaks `e` now. `point` (world) is where the force applies and `impulse` (world, N*s) the
    // push the pieces receive, spread by distance from the point. False if `e` is not
    // destructible, is already fractured or has an impact fracture pending. With impact_fracture
    // true means accepted: the pieces come a few frames later (is_pending()).
    virtual bool fracture(entt::entity e, const glm::vec3& point, const glm::vec3& impulse) = 0;
    virtual bool is_fractured(entt::entity e) const = 0;
    // Pieces alive from `e`'s fracture (0 before it, or once they all expired).
    virtual std::uint32_t chunk_count(entt::entity e) const = 0;
    // Removes every piece of `e` now and restores its intact model (a level reset); also cancels
    // a pending impact fracture.
    virtual bool restore(entt::entity e) = 0;
    // An impact fracture (DestructibleDesc::impact_fracture) of `e` was accepted and waits for its
    // run-time pieces (a few frames): `e` is still whole, is_fractured() is false and fracture()
    // returns false until it breaks.
    virtual bool is_pending(entt::entity) const { return false; }
};

}  // namespace engine::fracture
