// Destruction (Phase 11; docs/scene-format.md "destructible", docs/making-a-simulation.md "Destruction"):
// entities with a `destructible` component break into Voronoi pieces on a hard enough contact or
// when a script asks. Everything goes through the session's destruction system
// (simulation/FractureDesc.h `DestructionControl`); without one (a scene with no destructible
// entity, a session that has no destruction) these functions raise "the scene has no destruction
// system". World coordinates in metres, impulses in N*s.
//
// destructible.*:
//   destructible.available() -> bool
//       True when the session has a destruction system; probe with it instead of pcall.
//   destructible.fracture(e, point[, impulse]) -> bool
//       Breaks `e` now. `point` (vec3, world) is where the force applies; `impulse` (vec3, world,
//       N*s; default vec3(0, 0, 0)) is the push the pieces receive, spread by distance from the
//       point. Returns false when `e` is not destructible, is already fractured or has an impact
//       fracture pending. With `impact_fracture` (scene file) true means accepted: `e` breaks
//       around the point a few frames later (see is_pending).
//   destructible.is_fractured(e) -> bool
//   destructible.is_pending(e) -> bool         an impact fracture of `e` waits for its pieces (e is
//                                              still whole; restore cancels it)
//   destructible.chunk_count(e) -> integer     pieces alive from e's fracture (0 before it, or once
//                                              they all expired)
//   destructible.restore(e) -> bool            removes every piece of `e` and restores its intact
//                                              model (a level reset), or cancels a pending impact
//                                              fracture; false if e is not destructible or is whole
// Entity method:
//   e:fracture([point[, impulse]]) -> bool     like destructible.fracture; point defaults to the
//                                              entity's world position, impulse to vec3(0, 0, 0)
//
// A destroyed entity is a Lua error (as with every entity method); a non-finite vector is an error.

#include <cmath>
#include <format>

#include "scripting/bindings/Bindings.h"
#include "simulation/FractureDesc.h"

namespace engine::bindings {
namespace {

fracture::DestructionControl& control(ScriptHost::Impl* h, const char* fn) {
    if (h->context.destruction == nullptr) {
        throw sol::error(std::format("{}: the scene has no destruction system; give an entity a \"destructible\" "
                                     "component",
                                     fn));
    }
    return *h->context.destruction;
}

glm::vec3 finite_vec(const glm::vec3& v, const char* fn, const char* name) {
    if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) {
        throw sol::error(std::format("{}: {} must be a vec3 of finite numbers", fn, name));
    }
    return v;
}

}  // namespace

void bind_destruction(ScriptHost::Impl& host) {
    ScriptHost::Impl* h = &host;
    sol::table t = host.lua.create_named_table("destructible");
    t["available"] = [h]() { return h->context.destruction != nullptr; };
    t["fracture"] = [h](const LuaEntity& e, const glm::vec3& point, sol::optional<glm::vec3> impulse) {
        constexpr const char* fn = "destructible.fracture(e, point[, impulse])";
        e.require_alive("fracture");
        fracture::DestructionControl& c = control(h, fn);
        return c.fracture(e.e, finite_vec(point, fn, "point"),
                          impulse ? finite_vec(*impulse, fn, "impulse") : glm::vec3(0.0f));
    };
    t["is_fractured"] = [h](const LuaEntity& e) {
        e.require_alive("is_fractured");
        return control(h, "destructible.is_fractured(e)").is_fractured(e.e);
    };
    t["is_pending"] = [h](const LuaEntity& e) {
        e.require_alive("is_pending");
        return control(h, "destructible.is_pending(e)").is_pending(e.e);
    };
    t["chunk_count"] = [h](const LuaEntity& e) -> std::uint32_t {
        e.require_alive("chunk_count");
        return control(h, "destructible.chunk_count(e)").chunk_count(e.e);
    };
    t["restore"] = [h](const LuaEntity& e) {
        e.require_alive("restore");
        return control(h, "destructible.restore(e)").restore(e.e);
    };

    sol::table entity = host.lua["entity"];
    entity["fracture"] = [h](const LuaEntity& e, sol::optional<glm::vec3> point, sol::optional<glm::vec3> impulse) {
        constexpr const char* fn = "entity:fracture([point[, impulse]])";
        e.require_alive("fracture");
        fracture::DestructionControl& c = control(h, fn);
        const glm::vec3 where =
            point ? finite_vec(*point, fn, "point") : e.scene->registry().get<Transform>(e.e).world_position();
        return c.fracture(e.e, where, impulse ? finite_vec(*impulse, fn, "impulse") : glm::vec3(0.0f));
    };
}

}  // namespace engine::bindings
