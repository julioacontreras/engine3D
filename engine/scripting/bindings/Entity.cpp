// The `entity` type (self.entity, scene.find(...), scene.spawn(...)). Methods:
//   e:id() -> string             e:name() -> string or nil      e:valid() -> bool
//   e:position() -> vec3         e:set_position(v)              (local, relative to the parent)
//   e:rotation() -> vec3         e:set_rotation(v)              (local, Euler degrees as in scene files)
//   e:scale() -> vec3            e:set_scale(v | s)
//   e:translate(v)               moves by v in the parent's space
//   e:rotate(axis, degrees)      rotates about a local axis (vec3), e.g. e:rotate(vec3(0, 1, 0), 90 * dt)
//   e:world_position() -> vec3   e:forward() -> vec3 (world -Z)  e:right() e:up()
//       (world values are as of the last transform update: the start of this frame)
//   e:parent() -> entity or nil  e:set_parent(other or nil)     (keeps the local transform)
//   e:destroy()                  destroyed at the end of the frame, with its children
//   e1 == e2, tostring(e)
// Calling a method other than valid()/id() on a destroyed entity is a Lua error.

#include <format>

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include "ecs/TransformSystem.h"
#include "scripting/bindings/Bindings.h"

namespace engine::bindings {

void LuaEntity::require_alive(const char* method) const {
    if (alive()) return;
    throw sol::error(std::format("entity:{}() called on an entity that was destroyed", method));
}

namespace {

Transform& transform(const LuaEntity& e, const char* method) {
    e.require_alive(method);
    return e.scene->registry().get<Transform>(e.e);
}

}  // namespace

void bind_entity(ScriptHost::Impl& host) {
    host.lua.new_usertype<LuaEntity>(
        "entity", sol::no_constructor,
        "id", [](const LuaEntity& e) { return e.scene && e.scene->valid(e.e) ? e.scene->id_of(e.e) : std::string(); },
        "name",
        [](const LuaEntity& e, sol::this_state ts) -> sol::object {
            e.require_alive("name");
            if (const Name* n = e.scene->registry().try_get<Name>(e.e)) return sol::make_object(ts, n->value);
            return sol::lua_nil;
        },
        "valid", [](const LuaEntity& e) { return e.alive(); },
        "position", [](const LuaEntity& e) { return transform(e, "position").position(); },
        "set_position", [](const LuaEntity& e, const glm::vec3& p) { transform(e, "set_position").set_position(p); },
        "rotation", [](const LuaEntity& e) { return euler_degrees_from_quat(transform(e, "rotation").rotation()); },
        "set_rotation",
        [](const LuaEntity& e, const glm::vec3& degrees) {
            transform(e, "set_rotation").set_rotation(quat_from_euler_degrees(degrees));
        },
        "scale", [](const LuaEntity& e) { return transform(e, "scale").scale(); },
        "set_scale",
        sol::overload([](const LuaEntity& e, const glm::vec3& s) { transform(e, "set_scale").set_scale(s); },
                      [](const LuaEntity& e, float s) { transform(e, "set_scale").set_scale(glm::vec3(s)); }),
        "translate",
        [](const LuaEntity& e, const glm::vec3& d) {
            Transform& t = transform(e, "translate");
            t.set_position(t.position() + d);
        },
        "rotate",
        [](const LuaEntity& e, const glm::vec3& axis, float degrees) {
            Transform& t = transform(e, "rotate");
            if (glm::length(axis) <= 0.0f) throw sol::error("entity:rotate(axis, degrees): axis must not be zero");
            t.set_rotation(t.rotation() * glm::angleAxis(glm::radians(degrees), glm::normalize(axis)));
        },
        "world_position", [](const LuaEntity& e) { return transform(e, "world_position").world_position(); },
        "forward",
        [](const LuaEntity& e) { return glm::normalize(-glm::vec3(transform(e, "forward").world()[2])); },
        "right", [](const LuaEntity& e) { return glm::normalize(glm::vec3(transform(e, "right").world()[0])); },
        "up", [](const LuaEntity& e) { return glm::normalize(glm::vec3(transform(e, "up").world()[1])); },
        "parent",
        [](const LuaEntity& e, sol::this_state ts) -> sol::object {
            e.require_alive("parent");
            const entt::entity p = e.scene->parent(e.e);
            if (p == entt::null) return sol::lua_nil;
            return sol::make_object(ts, LuaEntity{e.scene, p});
        },
        "set_parent",
        [](const LuaEntity& e, sol::optional<LuaEntity> parent) {
            e.require_alive("set_parent");
            entt::entity p = entt::null;
            if (parent) {
                parent->require_alive("set_parent");
                p = parent->e;
            }
            std::string error;
            if (!e.scene->set_parent(e.e, p, &error)) throw sol::error("entity:set_parent: " + error);
        },
        "destroy",
        [](const LuaEntity& e) {
            if (e.alive()) e.scene->destroy(e.e);
        },
        sol::meta_function::equal_to, [](const LuaEntity& a, const LuaEntity& b) { return a.scene == b.scene && a.e == b.e; },
        sol::meta_function::to_string,
        [](const LuaEntity& e) {
            if (!e.alive()) return std::string("entity(destroyed)");
            return std::format("entity(\"{}\")", e.scene->id_of(e.e));
        });
}

}  // namespace engine::bindings
