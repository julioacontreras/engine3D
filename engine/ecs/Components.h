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
#include <string>
#include <vector>

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include "assets/AssetHandle.h"
#include "ecs/PropertyValue.h"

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
    float exposure_ev = 0.0f;       // exposure offset in EV stops
};

// A Lua script attached to the entity. `properties` come from the scene file and are
// copied into the script's `self` table. `instance` is owned by the ScriptHost.
struct Script {
    static constexpr std::uint32_t kNoInstance = std::numeric_limits<std::uint32_t>::max();
    std::string path;  // relative to the game folder, for example "scripts/rotate.lua"
    PropertyValue properties = PropertyValue(PropertyValue::Object{});
    std::uint32_t instance = kNoInstance;
};

// Tag: destroyed at the end of the frame (Scene::destroy is deferred).
struct PendingDestroy {};

}  // namespace engine
