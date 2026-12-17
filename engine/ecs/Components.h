#pragma once

// The engine's core components. Plain data, stored in the Scene's EnTT registry.
// Every entity created through Scene has EntityId, Transform and Hierarchy; the others
// are optional. The scene file format (docs/scene-format.md) maps one JSON key to each.
//
// Conventions: right-handed, +Y up, metres; an entity looks along its local -Z axis
// (cameras, directional and spot lights). Angles in components are degrees, as in the
// scene files, unless the name says radians.

#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include "animation/AnimationInstance.h"
#include "animation/IkRig.h"
#include "assets/AssetHandle.h"
#include "audio/AudioTypes.h"  // plain data (audio sources)
#include "ecs/PropertyValue.h"
#include "rendering/ExposureDesc.h"  // plain data (automatic exposure)
#include "rendering/LightmapDesc.h"  // plain data (baked lightmaps)
#include "rendering/ProbeDesc.h"  // plain data (light probes)
#include "simulation/FluidDesc.h"
#include "simulation/FractureDesc.h"
#include "simulation/OceanDesc.h"
#include "simulation/WaterDesc.h"
#include "simulation/TerrainDesc.h"
#include "simulation/VegetationDesc.h"
#include "simulation/CloudsDesc.h"
#include "simulation/Weather.h"
#include "simulation/Wind.h"

#include <entt/entity/entity.hpp>
#include <entt/entity/fwd.hpp>

namespace engine {

// Stable identifier from the scene file ("id"), unique within a scene. Scripts and
// other entities ("parent") refer to entities by it. `order` is the creation order,
// used to save entities in a stable order.
struct EntityId {
    std::string value;
    std::uint64_t order = 0;
};

// Display name ("name"); optional and not necessarily unique.
struct Name {
    std::string value;
};

// Free-form labels ("tags") that scripts use to group entities, for example "collectible".
// No duplicates, no empty strings. Optional.
struct Tags {
    std::vector<std::string> values;
};

// Local position, rotation and scale relative to the parent (or the world for roots),
// plus the cached world matrix. The setters mark the transform dirty; Scene's transform
// update recomputes the world matrices of dirty entities and their descendants once
// per frame. previous_world() is the world matrix of the previous update, for motion
// vectors and interpolation.
class Transform {
public:
    const glm::vec3& position() const { return position_; }
    const glm::quat& rotation() const { return rotation_; }
    const glm::vec3& scale() const { return scale_; }

    void set_position(const glm::vec3& p) {
        position_ = p;
        dirty_ = true;
    }
    void set_rotation(const glm::quat& r) {
        rotation_ = glm::normalize(r);
        dirty_ = true;
    }
    void set_scale(const glm::vec3& s) {
        scale_ = s;
        dirty_ = true;
    }
    void set_local(const glm::vec3& p, const glm::quat& r, const glm::vec3& s) {
        position_ = p;
        rotation_ = glm::normalize(r);
        scale_ = s;
        dirty_ = true;
    }

    glm::mat4 local_matrix() const;

    const glm::mat4& world() const { return world_; }
    const glm::mat4& previous_world() const { return previous_world_; }
    glm::vec3 world_position() const { return glm::vec3(world_[3]); }

    bool dirty() const { return dirty_; }
    void mark_dirty() { dirty_ = true; }

    // Bone attachment (Phase 8): the entity has a BoneAttachment, and its world matrix is
    // parent world * BoneAttachment::offset * local. Set by the animation system.
    bool bone_attached() const { return bone_attached_; }
    void set_bone_attached(bool on) {
        bone_attached_ = on;
        dirty_ = true;
    }

private:
    friend void update_world_transforms(entt::registry&);
    friend class Scene;

    glm::vec3 position_{0.0f};
    glm::quat rotation_{1.0f, 0.0f, 0.0f, 0.0f};  // w, x, y, z
    glm::vec3 scale_{1.0f};
    glm::mat4 world_{1.0f};
    glm::mat4 previous_world_{1.0f};
    bool dirty_ = true;
    bool world_changed_ = false;  // during an update: the world matrix changed this update
    bool has_world_ = false;      // false until the first update (previous = current then)
    bool bone_attached_ = false;
};

// Parent-child links, as an intrusive list of children (no allocation on reparenting).
// Change them through Scene::set_parent only.
struct Hierarchy {
    entt::entity parent = entt::null;
    entt::entity first_child = entt::null;
    entt::entity next_sibling = entt::null;
    entt::entity prev_sibling = entt::null;
};

// Draws a glTF model (or one mesh of it) at the entity's transform. `model` is the path
// relative to the game folder, as written in the scene file; `handle` is filled when the
// scene's assets are resolved and shared by every entity that uses the same file.
struct MeshRenderer {
    static constexpr std::int32_t kWholeModel = -1;
    std::string model;
    std::int32_t mesh_index = kWholeModel;  // glTF mesh index; kWholeModel = every node of the file
    std::string mesh_name;                  // alternative to mesh_index; empty = unused
    bool casts_shadows = true;
    bool visible = true;
    // README "Virtual geometry": its dense static parts may be drawn as GPU-selected clusters
    // ("virtual_geometry": "auto" or true, the default); false = always from their LOD levels.
    bool virtual_geometry = true;
    // "impostor": drawn as an instance of a static vegetation layer with an octahedral impostor
    // beyond its distance instead of as a regular mesh (README "Impostors", "mesh_renderer
    // entities"); the entity's pose at load is used. Off by default.
    vegetation::ImpostorDesc impostor{false};
    ModelHandle handle;
};

// Perspective camera. The active camera with the lowest creation order is the view.
struct Camera {
    float fov_y_degrees = 45.0f;  // vertical field of view
    float near_plane = 0.05f;     // metres
    float far_plane = 0.0f;       // metres; 0 = infinite (the renderer uses reverse Z)
    bool active = true;
};

enum class LightType : std::uint8_t { Directional, Point, Spot };

// Punctual light, as in glTF KHR_lights_punctual: intensity in lux for directional
// lights, candela for point and spot lights. Shines along the entity's -Z axis.
struct Light {
    LightType type = LightType::Point;
    glm::vec3 color{1.0f};
    float intensity = 1.0f;
    float range = 0.0f;                // metres; 0 = infinite (point and spot)
    float inner_cone_degrees = 0.0f;   // spot: full intensity inside this half-angle
    float outer_cone_degrees = 45.0f;  // spot: no light outside this half-angle
    bool casts_shadows = true;
    bool enabled = true;               // false = the light is not used (scripts can switch lights)
};

// Image-based lighting and background for the whole scene. One per scene: if several
// entities have one, the first (in file order) is used and the loader warns.
struct EnvironmentSettings {
    std::string hdri;               // equirectangular .hdr, relative to the game folder; empty = built-in sky
    float rotation_degrees = 0.0f;  // about +Y, to place the sun of the HDRI
    float exposure_ev = 0.0f;       // exposure offset in EV stops (compensation with automatic exposure)
    exposure::AutoExposureDesc auto_exposure;  // "auto_exposure": eye adaptation (ExposureDesc.h)
    bool atmosphere = false;        // "sky": "atmosphere" (physically based sky lit by the sun)
    float hdri_blend = 0.0f;        // atmosphere sky: weight of the hdri image blended in
    // Volumetric height fog ("fog" object); density 0 = none.
    float fog_density = 0.0f;
    float fog_anisotropy = 0.6f;
    float fog_height = 0.0f;
    float fog_height_falloff = 0.0f;
    glm::vec3 fog_albedo{1.0f};
    float fog_ambient = 1.0f;
    float fog_range = 0.0f;
    // World-space wind velocity (m/s) that particles follow by their emitters' `wind` factor.
    // The starting value of the scene's wind; scripts change it with scene.set_wind.
    glm::vec3 wind{0.0f};
};

// A Lua script attached to the entity. `properties` come from the scene file and are
// copied into the script's `self` table. `instance` is owned by the ScriptHost.
struct Script {
    static constexpr std::uint32_t kNoInstance = std::numeric_limits<std::uint32_t>::max();
    std::string path;  // relative to the game folder, for example "scripts/rotate.lua"
    PropertyValue properties = PropertyValue(PropertyValue::Object{});
    std::uint32_t instance = kNoInstance;
};

// A particle effect (Phase 6c; docs/effects.md): an effect file ("effects/campfire.json") or a
// built-in ("builtin:fire"), played at the entity's transform. Plain data from the scene file
// ("particles") plus the runtime state of the instance (`playing`, `play_generation`, ...).
struct Particles {
    // How the "loop" key overrides the effect's own looping.
    enum class LoopOverride : std::uint8_t { Effect, On, Off };

    std::string effect;             // reference, as written in the scene file
    bool play_on_start = true;
    LoopOverride loop = LoopOverride::Effect;
    float rate_scale = 1.0f;        // multiplies every emitter's rate
    glm::vec4 tint{1.0f};           // rgb multiplies the color, a the opacity
    float intensity = 1.0f;         // multiplies emissive intensity and the effect's light
    float scale = 1.0f;             // uniform scale of the effect (shapes, speeds, sizes), on top of the transform
    glm::vec3 offset{0.0f};         // local offset from the entity's origin
    // Destroy the entity when a one-shot effect has no particles left (never for a looping
    // one). Scripts' effects.spawn turns it on by default; scene entities leave it off.
    bool auto_destroy = false;
    // Id of the entity whose mesh the effect's "mesh" emitters sample ("emit_from"); empty =
    // this entity, else its nearest ancestor with a mesh_renderer.
    std::string emit_from;

    // Runtime state (not in the scene file).
    EffectHandle handle;            // resolved when the scene's assets are
    bool playing = true;
    std::uint32_t play_generation = 1;  // changes when the effect restarts
    std::uint32_t emit_pending = 0;     // extra particles requested for the next frame (e:emit)
    float age = 0.0f;               // seconds since the effect (re)started playing
    float idle_time = 0.0f;         // seconds since it was stopped (auto_destroy waits for the particles to die)
};

// ---- Physics (Phase 7) ------------------------------------------------------------------
// Plain data from the scene file ("rigid_body", "collider", "character"). The physics
// module (engine/physics/ScenePhysics.h) creates the bodies from them when the scene
// starts or an entity is spawned; changing these fields later has no effect (use the
// scripting API). Sizes are in the entity's local units: the entity's world scale at
// creation applies. Angles are degrees.

// Collision layers: 8 per world. A body is on one layer and collides with the layers
// in its mask; two bodies collide only if each one's mask has the other's layer.
inline constexpr std::uint8_t kPhysicsLayerCount = 8;
inline constexpr std::uint8_t kPhysicsAllLayers = 0xFF;
inline constexpr const char* kPhysicsLayerNames[kPhysicsLayerCount] = {
    "default", "static", "character", "trigger", "debris", "projectile", "custom1", "custom2"};
inline constexpr std::uint8_t kLayerDefault = 0, kLayerStatic = 1, kLayerCharacter = 2, kLayerTrigger = 3;
inline constexpr std::uint8_t kLayerUnset = 0xFF;  // "use the default for the body type"

enum class RigidBodyType : std::uint8_t { Static, Dynamic, Kinematic };

// How the entity moves. Without a rigid_body, an entity with a collider is static.
// Dynamic: simulated (gravity, forces, collisions); the engine writes its transform.
// Kinematic: moved by its transform (scripts); pushes dynamic bodies, is not pushed.
// Static: does not move (a script that moves it teleports it).
struct RigidBody {
    RigidBodyType type = RigidBodyType::Dynamic;
    float mass = 1.0f;                       // kg (dynamic)
    glm::vec3 velocity{0.0f};                // initial linear velocity, m/s
    glm::vec3 angular_velocity{0.0f};        // initial angular velocity, degrees/s
    float linear_damping = 0.05f;
    float angular_damping = 0.05f;
    float gravity_scale = 1.0f;
    glm::bvec3 lock_position{false};         // per world axis: no translation along it
    glm::bvec3 lock_rotation{false};         // per world axis: no rotation about it
    bool continuous = false;                 // swept collision for fast bodies (no tunnelling)
};

enum class ColliderShape : std::uint8_t { Box, Sphere, Capsule, ConvexHull, Mesh };

// The collision shape. `from_model` ("mesh": true) takes the geometry of the entity's
// mesh_renderer model: a triangle mesh (static and kinematic bodies; level geometry) or,
// with shape ConvexHull, the convex hull of the model's vertices.
struct Collider {
    ColliderShape shape = ColliderShape::Box;
    glm::vec3 size{1.0f};      // box: full size along x, y, z
    float radius = 0.5f;       // sphere, capsule
    float height = 2.0f;       // capsule: total height along local Y, caps included
    std::vector<glm::vec3> points;  // convex_hull without from_model
    bool from_model = false;
    glm::vec3 offset{0.0f};    // shape position relative to the entity
    glm::vec3 rotation{0.0f};  // shape rotation relative to the entity, Euler degrees
    bool is_trigger = false;   // a sensor: reports enter/exit, does not collide
    float friction = 0.5f;
    float restitution = 0.0f;
    std::uint8_t layer = kLayerUnset;  // kLayerUnset: "static" for static bodies, "trigger" for triggers, else "default"
    std::uint8_t collides_with = kPhysicsAllLayers;  // bit mask of layers
};

// A walking character (player, NPC): a capsule moved by collision checks, not by the
// solver (Jolt CharacterVirtual). It walks along floors, climbs steps up to step_height,
// slides on slopes steeper than max_slope, falls with gravity and jumps. The entity's
// position is the bottom of the capsule (the feet). Not with rigid_body or collider.
struct CharacterController {
    float radius = 0.3f;        // m
    float height = 1.8f;        // m, total, caps included
    float step_height = 0.35f;  // m
    float max_slope = 50.0f;    // degrees
    float mass = 70.0f;         // kg, for pushing dynamic bodies
    std::uint8_t layer = kLayerCharacter;
    std::uint8_t collides_with = kPhysicsAllLayers;
};

// ---- Animation (Phase 8; docs/animation.md) ----------------------------------------------

// Skeletal animation of the entity's mesh_renderer model (its glTF skins and animations).
// Plays one clip, or runs a state machine: a file ("animations/fox.json") or a definition
// written inline in the scene file. The scene-file fields are read when the scene starts
// (or the entity is spawned); scripts control the animation through `instance`.
struct Animator {
    // Scene-file data.
    std::string clip;            // clip to play without a state machine; empty = the model's first clip
    float speed = 1.0f;          // multiplies the time of everything the animator plays
    bool loop = true;            // for `clip`
    bool play_on_start = true;   // false: the rest pose until a script plays something
    std::string state_machine;   // a state machine file, relative to the game folder; empty = none (or inline)
    std::shared_ptr<const anim::AnimationGraph> inline_graph;  // "state_machine": { ... }
    std::string inline_graph_json;  // that definition as written (saved back unchanged)
    struct StartParameter {
        std::string name;
        float value = 0.0f;    // bools as 0 / 1
        bool boolean = false;  // written as true / false
    };
    std::vector<StartParameter> parameters;  // starting values of state machine parameters
    // Root motion ("root_motion") and IK ("ik"); docs/animation.md. The JSON as written is kept
    // and saved back unchanged.
    anim::RootMotionConfig root_motion;
    std::string root_motion_json;
    anim::IkDesc ik;
    std::string ik_json;

    // Runtime state (not in the scene file).
    AnimationGraphHandle graph_handle;     // the state machine file, resolved with the scene's assets
    std::uint32_t bound_model = ~0u;       // asset slot and versions bound into `instance`
    std::uint64_t bound_model_version = 0;
    std::uint64_t bound_graph_version = 0;
    bool started = false;                  // the start clip or state was applied
    bool reported = false;                 // a binding problem was logged (once)
    anim::AnimationInstance instance;
    anim::IkRig ik_rig;                    // `ik`, bound to the model's skeleton
    // Root motion moved the entity (or its character) this much last frame (world, metres and
    // radians about +Y); set by the session.
    glm::vec3 root_motion_moved{0.0f};
    float root_motion_turned = 0.0f;
};

// The entity follows a bone (a joint of the skeleton) of its parent's animator: "parent_bone"
// in the scene file. Its transform is relative to the bone.
struct BoneAttachment {
    std::string bone;            // joint (glTF node) name
    glm::mat4 offset{1.0f};      // the bone's model-space matrix this frame (identity until resolved)
    std::int32_t joint = -1;     // resolved joint index; -1 = not resolved
    std::uint32_t bound_model = ~0u;
    std::uint64_t bound_model_version = 0;
    bool reported = false;       // a problem was logged (once)
};

// ---- Terrain (Phase 9a; docs/scene-format.md "terrain") -----------------------------------

// A large heightfield terrain centred on the entity (x, z) at the entity's height: procedural
// (layered noise from a seed) or from a 16-bit heightmap file. One per scene. Read when the
// scene loads: the heights are built on worker threads (CPU, for physics and Lua) and on the
// GPU (rendering); a scene hot reload with other shape values rebuilds them, other values
// (material, LOD) apply at once. The entity's rotation and scale are ignored, and moving the
// entity later does not move the terrain.
struct Terrain {
    terrain::TerrainDesc desc;
    bool collider = true;    // a static height-field body (characters walk on it)
    float friction = 0.8f;
};

// ---- Ocean (Phase 9b; docs/scene-format.md "ocean" and "buoyancy") ------------------------

// An endless sea at the entity's height (its x, z, rotation and scale are ignored): wind-driven
// waves simulated on the GPU, the same long waves on the CPU for buoyancy and Lua
// (ocean.height). One per scene. The wind can be changed at run time (ocean.set_wind); the
// rest applies when the scene loads (a hot reload applies it at once).
struct Ocean {
    ocean::OceanDesc desc;
    // The file gave no wind_speed / wind_direction: the waves follow the scene's `wind`
    // component (when there is one) instead of the ocean's defaults.
    bool wind_from_scene = false;
};

// Makes a dynamic rigid body float on the scene's water: the terrain water (`water`, where it
// is wet), else the particle fluid, else the ocean. The body's volume (its collider's, or
// `volume`) is split into a grid of `samples` x `samples` x `samples` cells; each cell that is
// under the surface pushes up with the weight of the water it displaces and drags against the
// water's motion, so a current (a river, a whirlpool) carries it. A body lighter than the water
// it can displace floats, at the draft where they balance (a box of half the water's density
// floats half under). Without any water in the scene it does nothing. Many small floaters
// (a thousand paper boats): samples 1 costs one water query per body.
struct Buoyancy {
    float water_density = 1025.0f;  // kg/m^3 (sea water)
    float volume = 0.0f;            // m^3; 0 = the collider's volume
    float drag = 1.0f;              // 1/s: linear drag against the water, per submerged share
    float angular_drag = 1.0f;      // 1/s: damping of spin while submerged
    std::uint32_t samples = 2;      // sample cells per axis (1..4)
};

// ---- Terrain water (docs/scene-format.md "water") -----------------------------------------

// Lakes, reservoirs and rivers on the terrain (simulation/ShallowWater.h): water on a rectangle
// centred on the entity's x / z that finds its own level, flows downhill, pours out of open
// borders and drains, and is fed by sources and rain. One per scene. Floating bodies
// (Buoyancy) ride it and are carried by its current. Scripts open drains, change sources and
// rain, and read the water (Lua `water.*`).
struct Water {
    water::WaterDesc desc;
};

// ---- Wind and vegetation (Phase 9c; docs/scene-format.md "wind" and "vegetation") ---------

// The scene's wind (one per scene; the entity's transform is ignored): the mean wind with
// gusts and turbulence that particles, vegetation and (when its file gives no wind) the
// ocean follow. Scripts change it at run time (wind.*). Without a `wind` component the
// environment's "wind" vector (Phase 6c) is the mean wind.
struct Wind {
    wind::WindDesc desc;
};

// Grass and scattered models (trees, bushes, rocks) on the scene's terrain (one per scene;
// the transform is ignored). Scattered on worker threads when the scene loads; needs a
// terrain. `models` holds the asset handle of each layer's model (filled when the scene's
// assets are resolved; parallel to desc.layers).
struct Vegetation {
    vegetation::VegetationDesc desc;
    std::vector<ModelHandle> models;
};

// ---- Clouds and weather (Phase 9c; docs/scene-format.md "clouds" and "weather") ----------

// The scene's volumetric cloud layer (one per scene; the transform is ignored). Needs the
// procedural sky (environment "sky": "atmosphere"). With a `weather` component, the weather
// drives its coverage, density and darkness.
struct Clouds {
    clouds::CloudsDesc desc;
};

// The scene's weather (one per scene; the transform is ignored): a state (clear, cloudy, rain,
// fog, storm, snow) whose parameters drive clouds, light, fog, wind, rain and snow, wet surfaces
// and lightning together; scripts change it with weather.*. A scene with weather has clouds
// (the default layer when it has no `clouds` component) and preloads the built-in rain and
// snow effects.
struct Weather {
    weather::WeatherDesc desc;
    // Thunder after each lightning flash (README "Weather"): a clip path relative to the game
    // folder (empty = silent), heard after the sound's travel time, quieter with distance.
    std::string thunder;
    float thunder_volume = 1.0f;  // [0, 4]
};

// ---- Fluid (Phase 9d; docs/scene-format.md "fluid") --------------------------------------

// Small-scale water as GPU particles (position-based fluids) in a box domain placed at the
// entity's position (its rotation and scale are ignored): emitters (taps, fountains), blocks of
// water that exist from the start, drains, collisions with the domain's walls, the terrain and
// physics bodies (which light dynamic bodies feel back). One per scene. Read when the scene
// starts; scripts drive it at run time (fluid.*).
struct Fluid {
    fluid::FluidDesc desc;
};

// ---- Light probes (Phase 10a; docs/scene-format.md "light_probes" and "reflection_probe") ----

// An irradiance probe volume (one per scene; the first in file order is used): a grid of probes
// in a box centred on the entity (world axes; its rotation and scale are ignored), or around
// the scene's static geometry when the size is zero. The probes learn the light bouncing
// around them by ray tracing on the GPU and light every surface inside the box. Scripts tune
// it at run time (light_probes.*).
struct LightProbes {
    probes::LightProbeVolumeDesc desc;
};

// Baked lightmaps (Phase 10b; docs/scene-format.md "lightmaps"): the scene's static geometry is lit
// by a bake (`engine <game> --bake-lighting`) stored in the game folder; probes light what moves.
// One per scene (the first in file order).
struct Lightmaps {
    lightmap::LightmapSettings settings;
};

// A local reflection probe: a cubemap captured at the entity's position, used by the surfaces
// inside its box (centred on the entity, world axes) for their reflections, projected onto the
// box. Captured when the scene starts and when a script asks (reflection_probe.update).
struct ReflectionProbe {
    probes::ReflectionProbeDesc desc;
};

// Destructible (Phase 11; docs/scene-format.md "destructible"): the entity's mesh_renderer model
// breaks into Voronoi pieces on a hard enough contact or a script call (e:fracture). `fractured`
// is written by the session.
struct Destructible {
    fracture::DestructibleDesc desc;
    bool fractured = false;
};

// ---- Audio (plan 3.9; docs/scene-format.md "audio_source") -------------------------------
// A sound played at the entity (audio/SceneAudio.h): its clip loads with the scene. Scene-file
// data plus the runtime state the session keeps.
struct AudioSource {
    audio::AudioSourceDesc desc;
    // Runtime state (not in the scene file).
    audio::ClipHandle clip;         // resolved when the scene's assets are
    audio::VoiceHandle voice;       // the playing sound; invalid when stopped
    std::uint32_t clip_version = 0; // of the clip the voice plays (hot reload restarts loops)
    glm::vec3 last_position{0.0f};  // world position at the last update (velocity for doppler)
    bool has_last_position = false;
    bool start_pending = false;     // autoplay: starts at the next audio update (world transforms ready)
};

// Spatial sounds are heard from this entity (its position, -Z forward, +Y up). Without one (or
// with every listener inactive) the active camera listens. The first active one in file order.
struct AudioListener {
    bool active = true;
};

// Tag: destroyed at the end of the frame (Scene::destroy is deferred).
struct PendingDestroy {};

}  // namespace engine
