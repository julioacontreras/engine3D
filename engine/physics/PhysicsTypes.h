#pragma once

// Value types of the physics abstraction (engine/physics/PhysicsWorld.h). No Jolt types:
// any module may include this header. Units: metres, kilograms, seconds, radians (the
// ECS components and the scripting API use degrees and convert).

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include "ecs/Components.h"  // RigidBodyType, layer constants

namespace engine {

// A body of a PhysicsWorld. Opaque; stays unique while the world lives (a destroyed
// body's id is not handed out again for a long time: Jolt sequence numbers).
struct BodyId {
    static constexpr std::uint32_t kInvalid = 0xFFFFFFFFu;
    std::uint32_t value = kInvalid;
    bool valid() const { return value != kInvalid; }
    friend bool operator==(BodyId, BodyId) = default;
};

// A character of a PhysicsWorld (index into the world's character table).
struct CharacterId {
    static constexpr std::uint32_t kInvalid = 0xFFFFFFFFu;
    std::uint32_t value = kInvalid;
    bool valid() const { return value != kInvalid; }
    friend bool operator==(CharacterId, CharacterId) = default;
};

// A collision shape prepared ahead of time (a triangle mesh or a convex hull cooked from
// a model). Immutable and shareable between bodies and worlds; cook on a worker thread
// (cook_triangle_mesh / cook_convex_hull are thread-safe). Defined in the physics module.
struct CookedShape;
using CookedShapeRef = std::shared_ptr<const CookedShape>;

enum class ShapeType : std::uint8_t { Box, Sphere, Capsule, ConvexHull, Cooked };

struct ShapeDesc {
    ShapeType type = ShapeType::Box;
    glm::vec3 half_extents{0.5f};   // box
    float radius = 0.5f;            // sphere, capsule
    float half_height = 0.5f;       // capsule: half the length of the cylinder part (along local Y)
    std::vector<glm::vec3> points;  // convex hull (at least 4 points, not all in one plane)
    CookedShapeRef cooked;          // ShapeType::Cooked
    glm::vec3 offset{0.0f};         // shape placement relative to the body origin
    glm::quat rotation{1.0f, 0.0f, 0.0f, 0.0f};
    glm::vec3 scale{1.0f};          // applied to the shape (and offset); spheres and capsules need it uniform
};

struct PhysicsMaterial {
    float friction = 0.5f;
    float restitution = 0.0f;  // 0 = no bounce, 1 = elastic
};

struct BodyDesc {
    RigidBodyType type = RigidBodyType::Static;
    ShapeDesc shape;
    glm::vec3 position{0.0f};
    glm::quat rotation{1.0f, 0.0f, 0.0f, 0.0f};
    glm::vec3 linear_velocity{0.0f};
    glm::vec3 angular_velocity{0.0f};  // radians/s
    float mass = 1.0f;                 // kg; dynamic bodies only
    float linear_damping = 0.05f;
    float angular_damping = 0.05f;
    float gravity_scale = 1.0f;
    glm::bvec3 lock_position{false};
    glm::bvec3 lock_rotation{false};
    bool continuous = false;
    bool is_trigger = false;
    PhysicsMaterial material;
    std::uint8_t layer = kLayerDefault;               // 0..7
    std::uint8_t collides_with = kPhysicsAllLayers;   // bit mask of layers
    std::uint64_t user_data = 0;                      // the owner's id (ScenePhysics: the entity); 63 bits
    // False: the body is created out of the world (no collisions, queries, events or debug
    // lines) until PhysicsWorld::set_body_in_world (pools of debris, Phase 11).
    bool add_to_world = true;
};

struct CharacterDesc {
    glm::vec3 position{0.0f};  // the feet (bottom of the capsule)
    float radius = 0.3f;
    float height = 1.8f;  // total, caps included
    float step_height = 0.35f;
    float max_slope_radians = 0.872665f;  // 50 degrees
    float mass = 70.0f;
    std::uint8_t layer = kLayerCharacter;
    std::uint8_t collides_with = kPhysicsAllLayers;
    std::uint64_t user_data = 0;  // 63 bits
};

struct RayHit {
    BodyId body;
    std::uint64_t user_data = 0;
    glm::vec3 point{0.0f};
    glm::vec3 normal{0.0f};  // surface normal at the hit, facing the ray origin side
    float distance = 0.0f;   // from the origin, metres
    float fraction = 0.0f;   // distance / max distance
};

// Optional filters of a query. Triggers are never hit.
struct QueryFilter {
    std::uint8_t layers = kPhysicsAllLayers;  // bit mask of layers to hit
    BodyId ignore;                            // a body to skip (for example the caster's own)
    CharacterId ignore_character;             // a character to skip (its inner body)
};

enum class PhysicsEventType : std::uint8_t {
    CollisionBegin,  // two solid bodies (or a character and a body) started touching
    CollisionEnd,    // they stopped touching (or one was removed)
    TriggerEnter,    // a body or character entered a trigger
    TriggerExit,     // it left the trigger (or one of them was removed)
};

// One event of the last step. For collisions, `normal` points from a to b and `point` is
// on a's surface; `speed` is how fast they approached along the normal (m/s, >= 0).
// For triggers, `a` is the trigger. `impulse` (CollisionBegin between bodies, N*s) is the impulse
// that stops that approach: speed times the pair's reduced mass (a static or kinematic body
// counts as infinitely heavy); 0 for characters, which push with a limited force instead.
struct PhysicsEvent {
    PhysicsEventType type = PhysicsEventType::CollisionBegin;
    std::uint64_t user_a = 0;
    std::uint64_t user_b = 0;
    glm::vec3 point{0.0f};
    glm::vec3 normal{0.0f};
    float speed = 0.0f;
    float impulse = 0.0f;
};

struct PhysicsWorldDesc {
    std::uint32_t max_bodies = 65536;
    std::uint32_t max_body_pairs = 65536;
    std::uint32_t max_contact_constraints = 16384;
    std::uint32_t max_events = 4096;  // per step; more are dropped (counted in stats)
    glm::vec3 gravity{0.0f, -9.81f, 0.0f};
};

struct PhysicsStats {
    std::uint32_t bodies = 0;
    std::uint32_t active_bodies = 0;
    std::uint32_t characters = 0;
    std::uint64_t steps = 0;
    std::uint64_t events_dropped = 0;
};

// Prepares shapes for bodies. Thread-safe (call from workers): Jolt builds the shape's
// acceleration structure here, which takes long for big level meshes. `indices` are
// triangles (3 per triangle) into `vertices`. Returns null and sets `error` on failure.
CookedShapeRef cook_triangle_mesh(std::span<const glm::vec3> vertices, std::span<const std::uint32_t> indices,
                                  std::string& error);
CookedShapeRef cook_convex_hull(std::span<const glm::vec3> points, std::string& error);
// `shape` scaled by `scale` (a new cooked shape that wraps it; the same reference when the scale is
// 1 within 1e-6). Thread-safe like the cook functions; allocates (one small Jolt shape), so call it
// when a scale changes, not every frame (destruction pieces: runtime/SceneDestruction.h). Null +
// `error` for a missing shape or a zero scale component.
CookedShapeRef scale_cooked_shape(const CookedShapeRef& shape, const glm::vec3& scale, std::string& error);
// A height field (terrain, Phase 9a): `samples` x `samples` heights, row-major (index
// j * samples + i), sample (i, j) at local (i * spacing, height, j * spacing). Each cell is two
// triangles split along the diagonal (i, j) -> (i + 1, j + 1). Heights are compressed to
// within `max_error` metres. Static bodies only. `holes` (optional, samples^2 bytes): a nonzero
// sample removes every triangle that touches it (terrain holes).
CookedShapeRef cook_heightfield(std::span<const float> heights, std::uint32_t samples, float spacing, float max_error,
                                std::string& error, std::span<const std::uint8_t> holes = {});
// Upright capsules in one static compound (trunks of scattered vegetation, Phase 9c):
// `base` is each capsule's bottom point relative to the shape's origin, `radius` and
// `height` (total, caps included) its size. Static bodies only. Null + `error` if empty.
struct CapsulePlacement {
    glm::vec3 base{0.0f};
    float radius = 0.3f;
    float height = 2.0f;
};
CookedShapeRef cook_capsule_compound(std::span<const CapsulePlacement> capsules, std::string& error);
// Triangles of the cooked shape (0 for a convex hull).
std::uint32_t cooked_triangle_count(const CookedShape& shape);
// Whether a body (of any world) still uses the shape.
bool cooked_shape_in_use(const CookedShape& shape);

}  // namespace engine
