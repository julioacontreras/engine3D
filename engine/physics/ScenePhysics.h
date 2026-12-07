#pragma once

// The physics of one scene: the bridge between the ECS (RigidBody, Collider and
// CharacterController components, Transform) and a PhysicsWorld. GameSession owns one
// per active scene.
//
//   init(scene)        creates a body for every entity with a collider and a character
//                      for every entity with a character, in scene-file order (so the
//                      world is built the same way every time: deterministic steps)
//   add_entity(e)      the same for an entity spawned during play
//   remove_entity(e)   before an entity is destroyed
//   fixed_step(dt)     once per fixed step, after on_fixed_update:
//                        1. transforms that scripts changed go to the physics world:
//                           static bodies are teleported, kinematic bodies move to their
//                           entity's transform over the step, dynamic bodies and
//                           characters whose transform a script set are teleported
//                        2. the world steps
//                        3. the poses of dynamic bodies and characters are recorded
//                        4. events (collision begin/end, trigger enter/exit) are
//                           translated to entities: events()
//                      (1b. before the world steps: buoyancy and swimming, when a water
//                      surface is set: set_water)
//   interpolate(alpha) once per frame, before on_update: dynamic bodies and characters
//                      are drawn between their last two steps, at `alpha` (the fixed
//                      timestep's remainder, 0..1), so motion is smooth at any frame rate
//                      (the rendered state is up to one step, 16.7 ms, behind the
//                      simulation). Only the position is written for characters: their
//                      rotation belongs to the scripts.
//
// The runtime state of an entity is the PhysicsBody component (added here).

#include <array>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include <entt/entity/fwd.hpp>

#include "physics/PhysicsWorld.h"

namespace engine {

class AssetManager;
class CollisionMeshCache;
class JobSystem;
class Scene;

// Added by ScenePhysics to every entity that has a body or a character.
struct PhysicsBody {
    BodyId body;
    CharacterId character;
    RigidBodyType type = RigidBodyType::Static;
    // World poses after the last two steps (dynamic bodies and characters).
    glm::vec3 previous_position{0.0f}, current_position{0.0f};
    glm::quat previous_rotation{1.0f, 0.0f, 0.0f, 0.0f}, current_rotation{1.0f, 0.0f, 0.0f, 0.0f};
    // The local transform interpolate() last wrote: a different value means a script moved it.
    glm::vec3 written_position{0.0f};
    glm::quat written_rotation{1.0f, 0.0f, 0.0f, 0.0f};
    // Static and kinematic: the entity's world matrix last given to the physics world.
    glm::mat4 synced_world{1.0f};
    bool kinematic_moving = false;
    bool fixed = false;  // never follows its entity's transform (terrain)
    // False: the body is out of the world (set_body_enabled): the entity's transform and the
    // body are left alone by the steps and interpolation.
    bool enabled = true;
};

struct SceneContactEvent {
    PhysicsEventType type = PhysicsEventType::CollisionBegin;
    entt::entity a{};  // for triggers: the trigger
    entt::entity b{};
    glm::vec3 point{0.0f};
    glm::vec3 normal{0.0f};  // from a to b
    float speed = 0.0f;
    float impulse = 0.0f;    // N*s (PhysicsEvent::impulse)
};

// The water surface at a point (Phase 9b): world height and the water's velocity there.
struct WaterSample {
    float height = 0.0f;
    glm::vec3 velocity{0.0f};
};
using WaterQuery = std::function<WaterSample(float x, float z)>;
// Density (kg/m^3) under which a body floats without a Buoyancy component (ScenePhysics::set_implicit_buoyancy).
inline constexpr float kImplicitBuoyancyDensity = 900.0f;

struct SceneRayHit {
    entt::entity entity{};  // entt::null if the body belongs to no entity
    glm::vec3 point{0.0f};
    glm::vec3 normal{0.0f};
    float distance = 0.0f;
};

class ScenePhysics {
public:
    ScenePhysics() = default;
    ~ScenePhysics();
    ScenePhysics(const ScenePhysics&) = delete;
    ScenePhysics& operator=(const ScenePhysics&) = delete;

    // `meshes` and `assets` (optional) provide model colliders; `jobs` (optional) runs
    // Jolt's parallel work. All must outlive this object. Errors in components are logged
    // with the entity id; such entities get no body.
    bool init(Scene& scene, const CollisionMeshCache* meshes, const AssetManager* assets, JobSystem* jobs,
              const PhysicsWorldDesc& desc = {});
    void shutdown();

    void add_entity(entt::entity e);
    // A static terrain body for entity `e` (its `terrain` component): `shape` from
    // cook_heightfield, local (0, 0, 0) at `origin`. Layer "static"; raycasts report `e`.
    bool add_terrain(entt::entity e, const CookedShapeRef& shape, const glm::vec3& origin, float friction);
    // Extra static geometry owned by entity `e` (vegetation trunks, Phase 9c): a static body
    // per call, `shape` placed at `origin`, with no PhysicsBody component (the entity keeps
    // its own collider, if any). Layer "static"; raycasts and contacts report `e`. The bodies
    // live until the world shuts down. Call optimize() after adding many.
    bool add_static_shape(entt::entity e, const CookedShapeRef& shape, const glm::vec3& origin, float friction);
    void optimize() { world_.optimize_broad_phase(); }
    // Destruction (Phase 11): a dynamic body for entity `e` (which must have no body yet) with a
    // cooked convex `shape` scaled by `scale`, created out of the world (disabled) at the entity's
    // transform. The entity gets a PhysicsBody. Call at load, not in the frame loop.
    bool add_pooled_body(entt::entity e, const CookedShapeRef& shape, const glm::vec3& scale, float mass,
                         const PhysicsMaterial& material, std::uint8_t layer);
    // Puts the body of `e` into the world (teleported to the entity's transform, at rest; dynamic
    // bodies wake) or takes it out (no collisions, queries or events; the PhysicsBody stays).
    // Does not allocate. False if `e` has no body.
    bool set_body_enabled(entt::entity e, bool enabled);
    // Replaces the shape of `e`'s body (PhysicsWorld::set_body_shape: `shape` already scaled, see
    // scale_cooked_shape; dynamic bodies get `mass`). Destruction swaps a pooled piece's hull this
    // way while the body is out of the world: no allocation. False if `e` has no body.
    bool set_body_shape(entt::entity e, const CookedShapeRef& shape, float mass);
    void remove_entity(entt::entity e);

    void fixed_step(float dt);
    // The water surface (the scene's ocean; empty = none). Each fixed step, before the world
    // steps: dynamic bodies with a Buoyancy component float (their shape's volume sampled on a
    // grid, each submerged cell pushed up and dragged against the water's motion), and
    // characters deeper than 65% of their height below the surface are pushed up to that depth
    // (they swim instead of walking on the sea floor; they never stand on the water).
    void set_water(WaterQuery query) { water_ = std::move(query); }
    bool has_water() const { return static_cast<bool>(water_); }
    // Dynamic bodies without a Buoyancy component whose density (mass / the shape's volume) is
    // under kImplicitBuoyancyDensity float too, with the component's defaults in fresh water
    // (the session turns it on with a fluid, whose water is not the ocean's).
    void set_implicit_buoyancy(bool on) { implicit_buoyancy_ = on; }
    // The body floats (has a Buoyancy component, or is light and implicit buoyancy is on).
    bool floats(entt::entity e) const;
    void interpolate(float alpha);
    std::span<const SceneContactEvent> events() const { return events_; }

    PhysicsWorld& world() { return world_; }
    const PhysicsWorld& world() const { return world_; }
    const PhysicsBody* find(entt::entity e) const;

    // Closest hit; `ignore` (optional) skips that entity's body or character.
    bool raycast(const glm::vec3& origin, const glm::vec3& direction, float max_distance, std::uint8_t layers,
                 entt::entity ignore, SceneRayHit& hit) const;
    bool sphere_cast(const glm::vec3& origin, float radius, const glm::vec3& direction, float max_distance,
                     std::uint8_t layers, entt::entity ignore, SceneRayHit& hit) const;

    // The physics view (U), once per frame while it is on: the world's lines (see
    // PhysicsWorld::collect_debug_lines and DebugLines.h), then the raycasts and sphere
    // casts of the last params.query_frames calls (made from Lua: physics.raycast and
    // physics.sphere_cast). Sets out.stats.build_ms.
    void collect_debug_lines(DebugLineList& out, const DebugViewParams& params);

    std::size_t error_count() const { return errors_; }

private:
    void create(entt::entity e);
    void apply_water(float dt);
    // World matrix from the local transform and the parent's world matrix (valid even
    // before the end-of-frame transform update).
    glm::mat4 world_matrix(entt::entity e) const;
    void write_pose(entt::entity e, PhysicsBody& pb, const glm::vec3& position, const glm::quat* rotation);
    entt::entity entity_of(std::uint64_t user) const;
    QueryFilter filter_for(std::uint8_t layers, entt::entity ignore) const;

    Scene* scene_ = nullptr;
    const CollisionMeshCache* meshes_ = nullptr;
    const AssetManager* assets_ = nullptr;
    PhysicsWorld world_;
    std::vector<SceneContactEvent> events_;

    // Recent queries for the physics view (a ring; recorded whether the view is on or not).
    struct QueryRecord {
        glm::vec3 origin{0.0f};
        glm::vec3 end{0.0f};     // the hit (sphere casts: the sphere's centre there), else the far end
        glm::vec3 normal{0.0f};  // at the hit
        glm::vec3 point{0.0f};   // the hit point
        float radius = 0.0f;     // 0 = ray
        bool hit = false;
        std::uint64_t frame = 0;
    };
    static constexpr std::size_t kQueryRecords = 128;
    void record_query(const glm::vec3& origin, const glm::vec3& direction, float max_distance, float radius,
                      const SceneRayHit* hit) const;
    mutable std::array<QueryRecord, kQueryRecords> queries_{};
    mutable std::size_t next_query_ = 0;
    std::uint64_t debug_frame_ = 1;  // counts physics view frames; queries are stamped with it
    std::size_t errors_ = 0;
    WaterQuery water_;
    bool implicit_buoyancy_ = false;
};

// Decomposes an affine matrix into position, rotation and scale (no shear).
void decompose_transform(const glm::mat4& m, glm::vec3& position, glm::quat& rotation, glm::vec3& scale);

}  // namespace engine
