// The `scene` table (the scene that owns this Lua state):
//   scene.name() -> string
//   scene.find(id) -> entity or nil          by the scene file's "id"
//   scene.find_by_name(name) -> entity or nil  first entity with that "name"
//   scene.spawn(description) -> entity, or nil and an error message
//       `description` has the form of an entity in a scene file, as a Lua table:
//       scene.spawn{ id = "coin_7", parent = "level", transform = { position = vec3(1, 0, 2) },
//                    mesh_renderer = { model = "assets/Coin/Coin.glb" },
//                    script = { path = "scripts/coin.lua", properties = { value = 10 } } }
//       "id" is optional (one is generated). vec3 values and entities (for "parent") are
//       accepted where the file has [x, y, z] arrays and ids. A mesh_renderer model must
//       already be used by the scene: models are loaded at scene load only (Phase 4).
//       The new entity's world transform is computed at the end of the frame.
//   scene.entities([filter]) -> list of entities, in creation order (destroyed ones are left out)
//       filter: { id_prefix = "bottle_", name_prefix = "Bottle", tag = "collectible" }; every key is
//       optional and the keys combine (all must match). No filter = every entity.
//   scene.destroy(entity)                    same as entity:destroy()
//   scene.load(path)                         switches to another scene file after this frame

#include <algorithm>
#include <cmath>
#include <format>

#include "core/JsonUtil.h"
#include "core/Log.h"
#include "scene/SceneJson.h"
#include "scripting/bindings/Bindings.h"

namespace engine::bindings {

sol::object to_lua(sol::state_view lua, const PropertyValue& value) {
    if (const bool* b = value.as_bool()) return sol::make_object(lua, *b);
    if (const double* d = value.as_number()) {
        // Whole numbers become Lua integers, so that "total": 10 prints as 10 (not 10.0) in text.
        if (*d == std::floor(*d) && std::fabs(*d) < 9007199254740992.0) {
            return sol::make_object(lua, static_cast<lua_Integer>(*d));
        }
        return sol::make_object(lua, *d);
    }
    if (const std::string* s = value.as_string()) return sol::make_object(lua, *s);
    if (const auto* a = value.as_array()) {
        sol::table t = lua.create_table(static_cast<int>(a->size()), 0);
        for (std::size_t i = 0; i < a->size(); ++i) t[i + 1] = to_lua(lua, (*a)[i]);
        return t;
    }
    if (const auto* o = value.as_object()) {
        sol::table t = lua.create_table(0, static_cast<int>(o->size()));
        for (const auto& [k, v] : *o) t[k] = to_lua(lua, v);
        return t;
    }
    return sol::lua_nil;
}

PropertyValue from_lua(const sol::object& value, int depth) {
    if (depth > 32) return PropertyValue();
    switch (value.get_type()) {
        case sol::type::boolean: return PropertyValue(value.as<bool>());
        case sol::type::number: return PropertyValue(value.as<double>());
        case sol::type::string: return PropertyValue(value.as<std::string>());
        case sol::type::userdata:
            if (value.is<glm::vec3>()) {
                const glm::vec3 v = value.as<glm::vec3>();
                return PropertyValue(PropertyValue::Array{PropertyValue(static_cast<double>(v.x)),
                                                          PropertyValue(static_cast<double>(v.y)),
                                                          PropertyValue(static_cast<double>(v.z))});
            }
            if (value.is<LuaEntity>()) {
                const LuaEntity& e = value.as<const LuaEntity&>();
                if (e.scene != nullptr && e.scene->valid(e.e)) return PropertyValue(e.scene->id_of(e.e));
            }
            return PropertyValue();
        case sol::type::table: {
            const sol::table t = value.as<sol::table>();
            const std::size_t n = t.size();
            std::size_t count = 0;
            for (auto it = t.begin(); it != t.end(); ++it) ++count;
            if (n > 0 && n == count) {
                PropertyValue::Array a;
                a.reserve(n);
                for (std::size_t i = 1; i <= n; ++i) a.push_back(from_lua(t[i], depth + 1));
                return PropertyValue(std::move(a));
            }
            PropertyValue::Object o;
            for (const auto& [k, v] : t) {
                if (k.get_type() != sol::type::string) continue;  // non-string keys have no file form
                o.emplace_back(k.as<std::string>(), from_lua(v, depth + 1));
            }
            return PropertyValue(std::move(o));
        }
        default: return PropertyValue();
    }
}

void bind_scene(ScriptHost::Impl& host) {
    sol::table scene = host.lua.create_named_table("scene");
    Scene* s = host.scene;

    scene["name"] = [s] { return s->name; };
    scene["find"] = [s](sol::this_state ts, std::string_view id) -> sol::object {
        const entt::entity e = s->find(id);
        if (!s->alive(e)) return sol::lua_nil;
        return sol::make_object(ts, LuaEntity{s, e});
    };
    scene["find_by_name"] = [s](sol::this_state ts, std::string_view name) -> sol::object {
        const entt::entity e = s->find_by_name(name);
        if (e == entt::null) return sol::lua_nil;
        return sol::make_object(ts, LuaEntity{s, e});
    };
    scene["entities"] = [s](sol::this_state ts, sol::optional<sol::table> filter) {
        std::string id_prefix, name_prefix, tag;
        if (filter) {
            for (const auto& [k, v] : *filter) {
                const std::string key = k.get_type() == sol::type::string ? k.as<std::string>() : std::string();
                if (key != "id_prefix" && key != "name_prefix" && key != "tag") {
                    throw sol::error(std::format("scene.entities(filter): unknown filter key '{}'; expected "
                                                 "id_prefix, name_prefix or tag",
                                                 key));
                }
                if (v.get_type() != sol::type::string) {
                    throw sol::error(std::format("scene.entities(filter): '{}' must be a string", key));
                }
                (key == "id_prefix" ? id_prefix : key == "name_prefix" ? name_prefix : tag) = v.as<std::string>();
            }
        }
        const auto& reg = s->registry();
        std::vector<std::pair<std::uint64_t, entt::entity>> found;
        for (auto [e, id] : reg.view<const EntityId>().each()) {
            if (reg.all_of<PendingDestroy>(e)) continue;
            if (!id_prefix.empty() && !id.value.starts_with(id_prefix)) continue;
            if (!name_prefix.empty()) {
                const Name* n = reg.try_get<Name>(e);
                if (n == nullptr || !n->value.starts_with(name_prefix)) continue;
            }
            if (!tag.empty()) {
                const Tags* t = reg.try_get<Tags>(e);
                if (t == nullptr || std::find(t->values.begin(), t->values.end(), tag) == t->values.end()) continue;
            }
            found.emplace_back(id.order, e);
        }
        std::sort(found.begin(), found.end());
        sol::table out = sol::state_view(ts).create_table(static_cast<int>(found.size()), 0);
        for (std::size_t i = 0; i < found.size(); ++i) out[i + 1] = LuaEntity{s, found[i].second};
        return out;
    };
    scene["destroy"] = [](const LuaEntity& e) {
        if (e.alive()) e.scene->destroy(e.e);
    };
    scene["load"] = [&host](const std::string& path) {
        if (!host.context.request_scene_load) throw sol::error("scene.load is not available here");
        host.context.request_scene_load(path);
    };
    scene["spawn"] = [&host, s](sol::this_state ts, sol::table description) -> std::tuple<sol::object, sol::object> {
        const json::Value desc = scene_json::to_json(from_lua(description));
        json::Diagnostics diag;
        std::vector<scene_json::PendingParent> parents;
        const entt::entity e = scene_json::read_entity(*s, desc, "scene.spawn", diag, parents, /*require_id=*/false);
        if (e != entt::null) scene_json::resolve_parents(*s, parents, diag);
        for (const auto& w : diag.warnings) ENGINE_LOG_WARN("[{}] {}", host.current_label(), w);
        for (const auto& err : diag.errors) ENGINE_LOG_ERROR("[{}] {}", host.current_label(), err);
        if (e == entt::null) {
            return {sol::lua_nil, sol::make_object(ts, diag.errors.empty() ? std::string("spawn failed")
                                                                          : diag.errors.front())};
        }
        if (host.context.on_spawned) host.context.on_spawned(e);
        if (s->registry().all_of<Script>(e)) host.pending_start.push_back(e);
        return {sol::make_object(ts, LuaEntity{s, e}), sol::lua_nil};
    };
}

}  // namespace engine::bindings
