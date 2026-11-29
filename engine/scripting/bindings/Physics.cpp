// Physics (Phase 7). Units: metres, seconds, kilograms; angles in degrees.
//
// physics.*:
//   physics.raycast(origin, dir, max_distance, [layers], [ignore]) -> hit or nil
//       The closest body along the ray (triggers are never hit). `dir` need not be unit
//       length. `layers`: a list of layer names ({"default", "static"}) to hit; nil = all.
//       `ignore`: an entity whose body or character is skipped (for example the caster).
//       hit = { entity = entity or nil, point = vec3, normal = vec3, distance = number }
//   physics.sphere_cast(origin, radius, dir, max_distance, [layers], [ignore]) -> hit or nil
//       Sweeps a sphere; `point` is where it touches, `distance` how far it travelled.
//   physics.gravity() -> vec3        physics.set_gravity(vec3)   (default (0, -9.81, 0))
//   physics.layers() -> list of the 8 layer names, index 1 = layer 0
// entity methods (error on an entity without the needed component):
//   e:has_rigid_body()  e:has_collider()  e:has_character() -> bool
//   e:velocity() -> vec3                 linear velocity (rigid bodies and characters)
//   e:set_velocity(v)                    dynamic bodies and characters
//   e:angular_velocity() -> vec3         degrees/s (rigid bodies)
//   e:set_angular_velocity(v)            dynamic bodies
//   e:add_force(f, [point])              dynamic bodies, for the next fixed step only (call it in
//                                        on_fixed_update); with `point` (world) it also spins the body
//   e:add_impulse(i, [point])            dynamic bodies, changes the velocity at once (kg m/s)
//   e:add_torque(t)                      dynamic bodies, next fixed step only (N m)
//   character:
//   e:set_walk_velocity(v)  (alias e:move(v))   horizontal velocity to walk at (y ignored), kept until changed
//   e:walk_velocity() -> vec3
//   e:is_grounded() -> bool              standing on walkable ground after the last step
//   e:ground_normal() -> vec3            normal of the ground it stands on, or (0, 0, 0)
//   e:jump(speed) -> bool                jumps at the next step with this upward speed (m/s) if it
//                                        stands on the ground; returns whether it does
// callbacks (in the entity's script, after the fixed step that produced them):
//   on_collision(self, other, info)      started touching a solid body or character;
//                                        info = { point = vec3, normal = vec3 (from self to other), speed = number }
//   on_collision_end(self, other)        stopped touching
//   on_trigger_enter(self, other)        a trigger and a body or character started to overlap;
//   on_trigger_exit(self, other)         both the trigger's and the other's script get it

#include <cmath>
#include <format>

#include <glm/glm.hpp>

#include "physics/ScenePhysics.h"
#include "scripting/bindings/Bindings.h"

namespace engine::bindings {
namespace {

ScenePhysics& physics_of(ScriptHost::Impl& host, const char* fn) {
    if (host.context.physics == nullptr) throw sol::error(std::format("{}: physics is not available here", fn));
    return *host.context.physics;
}

const PhysicsBody& body_of(ScriptHost::Impl& host, const LuaEntity& e, const char* method) {
    e.require_alive(method);
    const PhysicsBody* pb = physics_of(host, std::format("entity:{}()", method).c_str()).find(e.e);
    if (pb == nullptr) {
        throw sol::error(std::format("entity:{}(): entity \"{}\" has no physics body (a collider, with an optional "
                                     "rigid_body, or a character)",
                                     method, e.scene->id_of(e.e)));
    }
    return *pb;
}

BodyId dynamic_body(ScriptHost::Impl& host, const LuaEntity& e, const char* method) {
    const PhysicsBody& pb = body_of(host, e, method);
    if (!pb.body.valid() || pb.type != RigidBodyType::Dynamic) {
        throw sol::error(std::format("entity:{}(): entity \"{}\" is not a dynamic rigid body (\"rigid_body\": "
                                     "{{ \"type\": \"dynamic\" }})",
                                     method, e.scene->id_of(e.e)));
    }
    return pb.body;
}

CharacterId character_of(ScriptHost::Impl& host, const LuaEntity& e, const char* method) {
    const PhysicsBody* pb = nullptr;
    e.require_alive(method);
    if (host.context.physics != nullptr) pb = host.context.physics->find(e.e);
    if (pb == nullptr || !pb->character.valid()) {
        throw sol::error(std::format("entity:{}(): entity \"{}\" has no character component", method,
                                     e.scene->id_of(e.e)));
    }
    return pb->character;
}

glm::vec3 finite(const glm::vec3& v, const char* fn, const char* what) {
    if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) {
        throw sol::error(std::format("{}: {} must have finite components", fn, what));
    }
    return v;
}

std::uint8_t layer_mask(const sol::object& layers, const char* fn) {
    if (!layers.valid() || layers.get_type() == sol::type::lua_nil) return kPhysicsAllLayers;
    if (layers.get_type() != sol::type::table) {
        throw sol::error(std::format("{}: layers must be a list of layer names such as {{\"default\", \"static\"}}",
                                     fn));
    }
    std::uint8_t mask = 0;
    for (const auto& [k, v] : layers.as<sol::table>()) {
        (void)k;
        bool found = false;
        if (v.get_type() == sol::type::string) {
            const std::string name = v.as<std::string>();
            for (std::uint8_t i = 0; i < kPhysicsLayerCount; ++i) {
                if (name == kPhysicsLayerNames[i]) {
                    mask = static_cast<std::uint8_t>(mask | (1u << i));
                    found = true;
                }
            }
        }
        if (!found) {
            std::string names;
            for (std::uint8_t i = 0; i < kPhysicsLayerCount; ++i) {
                names += std::format("{}\"{}\"", i == 0 ? "" : ", ", kPhysicsLayerNames[i]);
            }
            throw sol::error(std::format("{}: unknown layer {}; the layers are {}", fn,
                                         v.get_type() == sol::type::string ? "\"" + v.as<std::string>() + "\""
                                                                           : std::string("(not a string)"),
                                         names));
        }
    }
    return mask;
}

entt::entity ignore_entity(const sol::object& ignore, const char* fn) {
    if (!ignore.valid() || ignore.get_type() == sol::type::lua_nil) return entt::null;
    if (!ignore.is<LuaEntity>()) throw sol::error(std::format("{}: ignore must be an entity or nil", fn));
    return ignore.as<LuaEntity>().e;
}

sol::object hit_table(ScriptHost::Impl& host, const SceneRayHit& hit) {
    sol::table t = host.lua.create_table_with("point", hit.point, "normal", hit.normal, "distance", hit.distance);
    if (hit.entity != entt::null && host.scene->alive(hit.entity)) t["entity"] = LuaEntity{host.scene, hit.entity};
    return t;
}

}  // namespace

void bind_physics(ScriptHost::Impl& host) {
    ScriptHost::Impl* h = &host;
    sol::table physics = host.lua.create_named_table("physics");

    physics["raycast"] = [h](const glm::vec3& origin, const glm::vec3& dir, double max_distance,
                             sol::object layers, sol::object ignore) -> sol::object {
        constexpr const char* fn = "physics.raycast(origin, dir, max_distance, [layers], [ignore])";
        ScenePhysics& p = physics_of(*h, fn);
        finite(origin, fn, "origin");
        if (glm::length(finite(dir, fn, "dir")) < 1e-9f) throw sol::error(std::format("{}: dir must not be zero", fn));
        if (!(max_distance > 0.0) || !std::isfinite(max_distance)) {
            throw sol::error(std::format("{}: max_distance must be a positive number", fn));
        }
        SceneRayHit hit;
        if (!p.raycast(origin, dir, static_cast<float>(max_distance), layer_mask(layers, fn),
                       ignore_entity(ignore, fn), hit)) {
            return sol::lua_nil;
        }
        return hit_table(*h, hit);
    };
    physics["sphere_cast"] = [h](const glm::vec3& origin, double radius, const glm::vec3& dir, double max_distance,
                                 sol::object layers, sol::object ignore) -> sol::object {
        constexpr const char* fn = "physics.sphere_cast(origin, radius, dir, max_distance, [layers], [ignore])";
        ScenePhysics& p = physics_of(*h, fn);
        finite(origin, fn, "origin");
        if (glm::length(finite(dir, fn, "dir")) < 1e-9f) throw sol::error(std::format("{}: dir must not be zero", fn));
        if (!(radius > 0.0) || !std::isfinite(radius)) throw sol::error(std::format("{}: radius must be positive", fn));
        if (!(max_distance > 0.0) || !std::isfinite(max_distance)) {
            throw sol::error(std::format("{}: max_distance must be a positive number", fn));
        }
        SceneRayHit hit;
        if (!p.sphere_cast(origin, static_cast<float>(radius), dir, static_cast<float>(max_distance),
                           layer_mask(layers, fn), ignore_entity(ignore, fn),
                           hit)) {
            return sol::lua_nil;
        }
        return hit_table(*h, hit);
    };
    physics["gravity"] = [h]() { return physics_of(*h, "physics.gravity()").world().gravity(); };
    physics["set_gravity"] = [h](const glm::vec3& g) {
        constexpr const char* fn = "physics.set_gravity(v)";
        physics_of(*h, fn).world().set_gravity(finite(g, fn, "gravity"));
    };
    physics["layers"] = [h]() {
        sol::table t = h->lua.create_table();
        for (std::uint8_t i = 0; i < kPhysicsLayerCount; ++i) t[i + 1] = kPhysicsLayerNames[i];
        return t;
    };

    sol::table entity = host.lua["entity"];
    entity["has_rigid_body"] = [](const LuaEntity& e) {
        e.require_alive("has_rigid_body");
        return e.scene->registry().all_of<RigidBody>(e.e);
    };
    entity["has_collider"] = [](const LuaEntity& e) {
        e.require_alive("has_collider");
        return e.scene->registry().all_of<Collider>(e.e);
    };
    entity["has_character"] = [](const LuaEntity& e) {
        e.require_alive("has_character");
        return e.scene->registry().all_of<CharacterController>(e.e);
    };

    entity["velocity"] = [h](const LuaEntity& e) {
        const PhysicsBody& pb = body_of(*h, e, "velocity");
        const PhysicsWorld& w = h->context.physics->world();
        return pb.character.valid() ? w.character_velocity(pb.character) : w.linear_velocity(pb.body);
    };
    entity["set_velocity"] = [h](const LuaEntity& e, const glm::vec3& v) {
        const PhysicsBody& pb = body_of(*h, e, "set_velocity");
        finite(v, "entity:set_velocity(v)", "v");
        PhysicsWorld& w = h->context.physics->world();
        if (pb.character.valid()) {
            w.set_character_velocity(pb.character, v);
        } else {
            w.set_linear_velocity(dynamic_body(*h, e, "set_velocity"), v);
        }
    };
    entity["angular_velocity"] = [h](const LuaEntity& e) {
        const PhysicsBody& pb = body_of(*h, e, "angular_velocity");
        return pb.body.valid() ? glm::degrees(h->context.physics->world().angular_velocity(pb.body)) : glm::vec3(0.0f);
    };
    entity["set_angular_velocity"] = [h](const LuaEntity& e, const glm::vec3& v) {
        const BodyId b = dynamic_body(*h, e, "set_angular_velocity");
        h->context.physics->world().set_angular_velocity(b, glm::radians(finite(v, "entity:set_angular_velocity(v)", "v")));
    };
    entity["add_force"] = [h](const LuaEntity& e, const glm::vec3& f, sol::optional<glm::vec3> at) {
        const BodyId b = dynamic_body(*h, e, "add_force");
        finite(f, "entity:add_force(f, [point])", "f");
        if (at) {
            h->context.physics->world().add_force(b, f, finite(*at, "entity:add_force(f, [point])", "point"));
        } else {
            h->context.physics->world().add_force(b, f);
        }
    };
    entity["add_impulse"] = [h](const LuaEntity& e, const glm::vec3& i, sol::optional<glm::vec3> at) {
        const BodyId b = dynamic_body(*h, e, "add_impulse");
        finite(i, "entity:add_impulse(i, [point])", "i");
        if (at) {
            h->context.physics->world().add_impulse(b, i, finite(*at, "entity:add_impulse(i, [point])", "point"));
        } else {
            h->context.physics->world().add_impulse(b, i);
        }
    };
    entity["add_torque"] = [h](const LuaEntity& e, const glm::vec3& t) {
        const BodyId b = dynamic_body(*h, e, "add_torque");
        h->context.physics->world().add_torque(b, finite(t, "entity:add_torque(t)", "t"));
    };

    auto set_walk = [h](const LuaEntity& e, const glm::vec3& v) {
        const CharacterId c = character_of(*h, e, "set_walk_velocity");
        h->context.physics->world().set_character_walk_velocity(c, finite(v, "entity:set_walk_velocity(v)", "v"));
    };
    entity["set_walk_velocity"] = set_walk;
    entity["move"] = set_walk;
    entity["walk_velocity"] = [h](const LuaEntity& e) {
        return h->context.physics->world().character_walk_velocity(character_of(*h, e, "walk_velocity"));
    };
    entity["is_grounded"] = [h](const LuaEntity& e) {
        return h->context.physics->world().character_grounded(character_of(*h, e, "is_grounded"));
    };
    entity["ground_normal"] = [h](const LuaEntity& e) {
        return h->context.physics->world().character_ground_normal(character_of(*h, e, "ground_normal"));
    };
    entity["jump"] = [h](const LuaEntity& e, double speed) {
        const CharacterId c = character_of(*h, e, "jump");
        if (!(speed >= 0.0) || !std::isfinite(speed)) {
            throw sol::error("entity:jump(speed): speed must be a number of metres per second, 0 or more");
        }
        return h->context.physics->world().character_jump(c, static_cast<float>(speed));
    };
}

}  // namespace engine::bindings
