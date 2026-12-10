// Particle effects (Phase 6c; docs/effects.md). Effects are files in the game's effects/ folder
// ("effects/campfire.json") or built-ins ("builtin:fire"). Every effect a script spawns must be
// loaded with the scene: it is used by a `particles` component of the scene file, or listed in
// the scene file's top-level "preload_effects". Spawning one that is not loaded is a Lua error.
//
//   effects.spawn(effect, where, [opts]) -> entity
//       effect  string: "builtin:magic_impact" or "effects/hit.json".
//       where   vec3: a world position (the effect lives at the top level of the scene), or an
//               entity: the effect is attached to it (a child, it moves with it and is destroyed with it).
//       opts    table, all keys optional:
//         rotation = vec3          Euler degrees as for entities (local to the entity when attached).
//         scale = number           uniform scale of the effect (shapes, speeds, sizes). Default 1.
//         offset = vec3            local offset from `where` (from the entity's origin when attached).
//         tint = vec3 | {r, g, b, [a]}  multiplies the effect's colors (a = opacity). Default white.
//         intensity = number       multiplies emissive intensity and the effect's light. Default 1.
//         rate_scale = number      multiplies every emitter's rate (weather intensity). Default 1.
//         loop = boolean           forces looping on or off; default: what the effect file says.
//         play = boolean           false: spawn stopped (start it with e:play()). Default true.
//         auto_destroy = boolean   destroy the entity when the effect is done (a one-shot has no
//                                  particles left). Looping effects are never done: stop them with
//                                  e:stop() (destroyed when the particles died) or e:destroy(). Default true.
//         emit_from = entity | id  the entity whose mesh the effect's "mesh" emitters sample.
//                                  Default: the entity the effect is attached to (or its nearest
//                                  ancestor with a mesh_renderer).
//       The returned entity has a `particles` component and a generated id ("entity_<n>").
//   e:play()                     (re)starts the effect from its beginning (bursts fire again)
//   e:stop()                     no new particles; the ones alive finish. A stopped effect
//                                with auto_destroy is destroyed once they have died.
//   e:emit(n)                    n extra particles now on every emitter (not trails); n a whole number 0..100000
//   e:set_effect_rate(x)         x >= 0, multiplier on every emitter's rate
//   e:set_effect_tint(color, [opacity])  color: vec3 of linear r, g, b >= 0; opacity 0 or more
//   e:set_effect_intensity(x)    x >= 0
//   e:set_emit_from(entity | id | nil)  the mesh "mesh" emitters sample; nil: back to the default
//   e:effect_playing() -> bool
//   e:has_particles() -> bool    (also e:has_component("particles"))
//   scene.set_wind(v)            world-space wind velocity (m/s) for the particles; scene.wind() -> vec3
// The entity methods are errors on an entity without a `particles` component.

#include <algorithm>
#include <cmath>
#include <format>

#include <glm/glm.hpp>

#include "ecs/TransformSystem.h"
#include "scripting/bindings/Bindings.h"

namespace engine::bindings {
namespace {

// An entity or an entity id -> the id; nil -> "".
std::string emit_source(const Scene& scene, const sol::object& v, const char* what) {
    if (v.get_type() == sol::type::lua_nil) return {};
    if (v.is<LuaEntity>()) {
        const LuaEntity& target = v.as<const LuaEntity&>();
        target.require_alive(what);
        return std::string(scene.id_of(target.e));
    }
    if (v.get_type() == sol::type::string) {
        std::string id = v.as<std::string>();
        if (scene.find(id) == entt::null) throw sol::error(std::format("{}: no entity with id \"{}\"", what, id));
        return id;
    }
    throw sol::error(std::format("{}: expected an entity, an entity id or nil", what));
}

Particles& particles(const LuaEntity& e, const char* method) {
    e.require_alive(method);
    Particles* p = e.scene->registry().try_get<Particles>(e.e);
    if (p == nullptr) {
        throw sol::error(std::format("entity:{}(): entity \"{}\" has no particles component (create one with "
                                     "effects.spawn or a \"particles\" entry in the scene file)",
                                     method, e.scene->id_of(e.e)));
    }
    return *p;
}

float finite(double v, const char* what, double min, double max) {
    if (!std::isfinite(v) || v < min || v > max) {
        throw sol::error(std::format("{} must be a number from {} to {}, got {}", what, min, max, v));
    }
    return static_cast<float>(v);
}

// vec3, or {r, g, b} / {r, g, b, a} -> rgba (a stays `alpha` for a vec3 or a 3-list).
glm::vec4 read_tint(const sol::object& v, const char* what, float alpha) {
    glm::vec4 out(1.0f, 1.0f, 1.0f, alpha);
    if (v.is<glm::vec3>()) {
        out = glm::vec4(v.as<glm::vec3>(), alpha);
    } else if (v.get_type() == sol::type::table) {
        const sol::table t = v.as<sol::table>();
        const std::size_t n = t.size();
        if (n != 3 && n != 4) throw sol::error(std::format("{} must be a vec3 or a list {{r, g, b, [a]}}", what));
        for (std::size_t i = 0; i < n; ++i) {
            const sol::object c = t[i + 1];
            if (c.get_type() != sol::type::number) throw sol::error(std::format("{} must hold numbers", what));
            out[static_cast<int>(i)] = static_cast<float>(c.as<double>());
        }
    } else {
        throw sol::error(std::format("{} must be a vec3 or a list {{r, g, b, [a]}}", what));
    }
    if (!(out.x >= 0.0f && out.y >= 0.0f && out.z >= 0.0f && out.w >= 0.0f) || !std::isfinite(out.x + out.y + out.z + out.w)) {
        throw sol::error(std::format("{} components must be finite numbers of 0 or more", what));
    }
    return out;
}

}  // namespace

void bind_effects(ScriptHost::Impl& host) {
    sol::table effects = host.lua.create_named_table("effects");
    Scene* s = host.scene;

    effects["spawn"] = [&host, s](sol::this_state ts, const std::string& effect, const sol::object& where,
                                  sol::optional<sol::table> opts) -> LuaEntity {
        (void)ts;
        if (effect.empty()) throw sol::error("effects.spawn(effect, where, opts): effect must be a path such as \"effects/hit.json\" or \"builtin:sparks\"");
        Particles pc;
        pc.effect = effect;
        pc.auto_destroy = true;
        glm::vec3 position(0.0f), rotation(0.0f);
        entt::entity parent = entt::null;
        if (where.is<glm::vec3>()) {
            position = where.as<glm::vec3>();
        } else if (where.is<LuaEntity>()) {
            const LuaEntity& target = where.as<const LuaEntity&>();
            target.require_alive("effects.spawn");
            parent = target.e;
        } else {
            throw sol::error("effects.spawn(effect, where, opts): where must be a vec3 (world position) or an entity "
                             "to attach the effect to");
        }
        if (opts) {
            for (const auto& [k, v] : *opts) {
                const std::string key = k.get_type() == sol::type::string ? k.as<std::string>() : std::string();
                const auto want_number = [&](double min, double max) {
                    if (v.get_type() != sol::type::number) throw sol::error(std::format("effects.spawn: opts.{} must be a number", key));
                    return finite(v.as<double>(), ("effects.spawn: opts." + key).c_str(), min, max);
                };
                const auto want_bool = [&] {
                    if (v.get_type() != sol::type::boolean) throw sol::error(std::format("effects.spawn: opts.{} must be true or false", key));
                    return v.as<bool>();
                };
                const auto want_vec3 = [&] {
                    if (!v.is<glm::vec3>()) throw sol::error(std::format("effects.spawn: opts.{} must be a vec3", key));
                    return v.as<glm::vec3>();
                };
                if (key == "rotation") rotation = want_vec3();
                else if (key == "offset") pc.offset = want_vec3();
                else if (key == "scale") pc.scale = want_number(0.001, 1000.0);
                else if (key == "intensity") pc.intensity = want_number(0.0, 1000.0);
                else if (key == "rate_scale") pc.rate_scale = want_number(0.0, 1000.0);
                else if (key == "tint") pc.tint = read_tint(v, "effects.spawn: opts.tint", 1.0f);
                else if (key == "loop") pc.loop = want_bool() ? Particles::LoopOverride::On : Particles::LoopOverride::Off;
                else if (key == "play") pc.play_on_start = want_bool();
                else if (key == "auto_destroy") pc.auto_destroy = want_bool();
                else if (key == "emit_from") pc.emit_from = emit_source(*s, v, "effects.spawn: opts.emit_from");
                else {
                    throw sol::error(std::format("effects.spawn: unknown option '{}'; expected rotation, scale, offset, "
                                                 "tint, intensity, rate_scale, loop, play, auto_destroy or emit_from",
                                                 key));
                }
            }
        }
        if (host.context.effect_available) {
            std::string error;
            if (!host.context.effect_available(effect, error)) throw sol::error("effects.spawn: " + error);
        }
        pc.playing = pc.play_on_start;
        const entt::entity e = s->create_entity();
        Transform& t = s->registry().get<Transform>(e);
        t.set_local(position, quat_from_euler_degrees(rotation), glm::vec3(1.0f));
        if (parent != entt::null) {
            std::string error;
            if (!s->set_parent(e, parent, &error)) {
                s->destroy(e);
                throw sol::error("effects.spawn: " + error);
            }
        }
        s->registry().emplace<Particles>(e, std::move(pc));
        if (host.context.on_spawned) host.context.on_spawned(e);
        return LuaEntity{s, e};
    };

    sol::table entity = host.lua["entity"];
    entity["has_particles"] = [](const LuaEntity& e) {
        e.require_alive("has_particles");
        return e.scene->registry().all_of<Particles>(e.e);
    };
    entity["play"] = [](const LuaEntity& e) {
        Particles& p = particles(e, "play");
        p.playing = true;
        ++p.play_generation;
        p.age = 0.0f;
        p.idle_time = 0.0f;
    };
    entity["stop"] = [](const LuaEntity& e) {
        Particles& p = particles(e, "stop");
        if (p.playing) p.idle_time = 0.0f;
        p.playing = false;
    };
    entity["emit"] = [](const LuaEntity& e, double n) {
        Particles& p = particles(e, "emit");
        if (!std::isfinite(n) || n < 0.0 || n > 100000.0 || n != std::floor(n)) {
            throw sol::error(std::format("entity:emit(n): n must be a whole number from 0 to 100000, got {}", n));
        }
        p.emit_pending = std::min<std::uint32_t>(p.emit_pending + static_cast<std::uint32_t>(n), 1u << 20);
    };
    entity["set_effect_rate"] = [](const LuaEntity& e, double x) {
        Particles& p = particles(e, "set_effect_rate");
        p.rate_scale = finite(x, "entity:set_effect_rate(x): x", 0.0, 1000.0);
    };
    entity["set_effect_tint"] = [](const LuaEntity& e, const sol::object& color, sol::optional<double> opacity) {
        Particles& p = particles(e, "set_effect_tint");
        const float a = opacity ? finite(*opacity, "entity:set_effect_tint(color, opacity): opacity", 0.0, 1000.0) : p.tint.w;
        p.tint = read_tint(color, "entity:set_effect_tint(color): color", a);
    };
    entity["set_effect_intensity"] = [](const LuaEntity& e, double x) {
        Particles& p = particles(e, "set_effect_intensity");
        p.intensity = finite(x, "entity:set_effect_intensity(x): x", 0.0, 1000.0);
    };
    entity["set_emit_from"] = [](const LuaEntity& e, const sol::object& source) {
        Particles& p = particles(e, "set_emit_from");
        p.emit_from = emit_source(*e.scene, source, "entity:set_emit_from(source)");
    };
    entity["effect_playing"] = [](const LuaEntity& e) { return particles(e, "effect_playing").playing; };

    sol::table scene = host.lua["scene"];
    // The mean wind as a velocity (Phase 6c); the wind.* module (Phase 9c) has the rest.
    scene["set_wind"] = [&host](const glm::vec3& wind) {
        if (host.context.wind == nullptr) throw sol::error("scene.set_wind is not available here");
        if (!std::isfinite(wind.x + wind.y + wind.z)) throw sol::error("scene.set_wind(v): v must be finite");
        wind::set_from_velocity(*host.context.wind, wind);
    };
    scene["wind"] = [&host] {
        return host.context.wind != nullptr ? wind::mean_velocity(*host.context.wind) : glm::vec3(0.0f);
    };
}

}  // namespace engine::bindings
