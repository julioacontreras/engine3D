#include "scene/SceneJson.h"

#include <algorithm>
#include <cmath>
#include <format>

#include "ecs/TransformSystem.h"

namespace engine::scene_json {
namespace {

using json::Diagnostics;
using json::Value;

std::string got(const Value& v) {
    if (v.is_number() || v.is_boolean()) return v.dump();
    if (v.is_string()) {
        std::string s = v.dump();
        if (s.size() > 40) s = s.substr(0, 37) + "...\"";
        return std::format("the string {}", s);
    }
    return std::string(json::describe(v));
}

bool read_number(const Value& v, std::string_view path, Diagnostics& diag, float& out, float min, float max,
                 std::string_view unit = {}) {
    if (!v.is_number() || !std::isfinite(v.get<double>())) {
        diag.error(path, std::format("expected a number{}, got {}; using the default {}", unit, got(v),
                                     json::tidy(out)));
        return false;
    }
    const double d = v.get<double>();
    if (d < min || d > max) {
        diag.error(path, std::format("expected a number in [{}, {}]{}, got {}; using the default {}", min, max, unit,
                                     d, json::tidy(out)));
        return false;
    }
    out = static_cast<float>(d);
    return true;
}

bool read_bool(const Value& v, std::string_view path, Diagnostics& diag, bool& out) {
    if (!v.is_boolean()) {
        diag.error(path, std::format("expected true or false, got {}; using the default {}", got(v), out));
        return false;
    }
    out = v.get<bool>();
    return true;
}

bool read_string(const Value& v, std::string_view path, Diagnostics& diag, std::string& out,
                 std::string_view example) {
    if (!v.is_string() || v.get_ref<const std::string&>().empty()) {
        diag.error(path, std::format("expected a non-empty string such as \"{}\", got {}", example, got(v)));
        return false;
    }
    out = v.get<std::string>();
    return true;
}

bool read_vec3(const Value& v, std::string_view path, Diagnostics& diag, glm::vec3& out) {
    bool ok = v.is_array() && v.size() == 3;
    if (ok) {
        for (const Value& e : v) ok = ok && e.is_number() && std::isfinite(e.get<double>());
    }
    if (!ok) {
        diag.error(path, std::format("expected an array of 3 numbers such as [0, 1, 0], got {}",
                                     v.is_array() ? std::format("an array of {} values{}", v.size(),
                                                                v.size() == 3 ? " (not all numbers)" : "")
                                                  : got(v)));
        return false;
    }
    out = glm::vec3(v[0].get<float>(), v[1].get<float>(), v[2].get<float>());
    return true;
}

// Path relative to the game folder: syntax only here (existence is checked when the
// scene's assets are resolved).
bool read_game_path(const Value& v, std::string_view path, Diagnostics& diag, std::string& out,
                    std::string_view example) {
    std::string s;
    if (!read_string(v, path, diag, s, example)) return false;
    if (s.front() == '/' || s.front() == '\\' || (s.size() > 1 && s[1] == ':')) {
        diag.error(path, std::format("\"{}\" is an absolute path; use a path relative to the game folder such as "
                                     "\"{}\"",
                                     s, example));
        return false;
    }
    if (s.find('\\') != std::string::npos) {
        diag.error(path, std::format("\"{}\" uses '\\'; use '/' as the separator", s));
        return false;
    }
    out = std::move(s);
    return true;
}

template <typename Fn>
void each_field(const Value& obj, std::string_view path, std::initializer_list<std::string_view> known,
                Diagnostics& diag, Fn&& fn) {
    json::warn_unknown_keys(obj, path, known, diag);
    for (auto it = obj.begin(); it != obj.end(); ++it) {
        for (std::string_view k : known) {
            if (k == it.key()) {
                fn(it.key(), it.value(), json::join(path, it.key()));
                break;
            }
        }
    }
}

bool expect_object(const Value& v, std::string_view path, Diagnostics& diag) {
    if (v.is_object()) return true;
    diag.error(path, std::format("expected an object {{ ... }}, got {}; component skipped", got(v)));
    return false;
}

void read_transform(const Value& v, std::string_view path, Diagnostics& diag, Transform& t) {
    if (!expect_object(v, path, diag)) return;
    glm::vec3 position = t.position(), scale = t.scale();
    glm::quat rotation = t.rotation();
    each_field(v, path, {"position", "rotation", "scale"}, diag, [&](const std::string& key, const Value& f,
                                                                    const std::string& p) {
        if (key == "position") {
            read_vec3(f, p, diag, position);
        } else if (key == "rotation") {
            glm::vec3 euler(0.0f);
            if (read_vec3(f, p, diag, euler)) rotation = quat_from_euler_degrees(euler);
        } else if (key == "scale") {
            if (f.is_number()) {
                float s = 1.0f;
                if (read_number(f, p, diag, s, -1e6f, 1e6f)) scale = glm::vec3(s);
            } else {
                read_vec3(f, p, diag, scale);
            }
        }
    });
    t.set_local(position, rotation, scale);
}

void read_mesh_renderer(const Value& v, std::string_view path, Diagnostics& diag, Scene& scene, entt::entity e) {
    if (!expect_object(v, path, diag)) return;
    MeshRenderer m;
    bool have_model = false;
    each_field(v, path, {"model", "mesh", "casts_shadows", "visible"}, diag,
               [&](const std::string& key, const Value& f, const std::string& p) {
                   if (key == "model") {
                       have_model = read_game_path(f, p, diag, m.model, "assets/Model/Model.gltf");
                   } else if (key == "mesh") {
                       if (f.is_number_integer() && f.get<std::int64_t>() >= 0) {
                           m.mesh_index = static_cast<std::int32_t>(f.get<std::int64_t>());
                       } else if (f.is_string() && !f.get_ref<const std::string&>().empty()) {
                           m.mesh_name = f.get<std::string>();
                       } else {
                           diag.error(p, std::format("expected a glTF mesh index (0, 1, ...) or mesh name, got {}; "
                                                     "using the whole model",
                                                     got(f)));
                       }
                   } else if (key == "casts_shadows") {
                       read_bool(f, p, diag, m.casts_shadows);
                   } else if (key == "visible") {
                       read_bool(f, p, diag, m.visible);
                   }
               });
    if (!have_model) {
        if (!v.contains("model")) {
            diag.error(json::join(path, "model"), "missing; expected the glTF file to draw, such as "
                                                  "\"assets/Model/Model.gltf\"; component skipped");
        } else {
            diag.error(path, "no valid model; component skipped");
        }
        return;
    }
    scene.registry().emplace<MeshRenderer>(e, std::move(m));
}

void read_camera(const Value& v, std::string_view path, Diagnostics& diag, Scene& scene, entt::entity e) {
    if (!expect_object(v, path, diag)) return;
    Camera c;
    each_field(v, path, {"fov", "near", "far", "active"}, diag,
               [&](const std::string& key, const Value& f, const std::string& p) {
                   if (key == "fov") read_number(f, p, diag, c.fov_y_degrees, 1.0f, 179.0f, " of degrees");
                   if (key == "near") read_number(f, p, diag, c.near_plane, 1e-4f, 1e4f, " of metres");
                   if (key == "far") read_number(f, p, diag, c.far_plane, 0.0f, 1e9f, " of metres (0 = infinite)");
                   if (key == "active") read_bool(f, p, diag, c.active);
               });
    if (c.far_plane != 0.0f && c.far_plane <= c.near_plane) {
        diag.error(json::join(path, "far"), std::format("must be greater than near ({}) or 0 (infinite); using 0",
                                                        json::tidy(c.near_plane)));
        c.far_plane = 0.0f;
    }
    scene.registry().emplace<Camera>(e, c);
}

void read_light(const Value& v, std::string_view path, Diagnostics& diag, Scene& scene, entt::entity e) {
    if (!expect_object(v, path, diag)) return;
    Light l;
    each_field(v, path, {"type", "color", "intensity", "range", "inner_cone", "outer_cone", "casts_shadows", "enabled"}, diag,
               [&](const std::string& key, const Value& f, const std::string& p) {
                   if (key == "type") {
                       const std::string t = f.is_string() ? f.get<std::string>() : std::string();
                       if (t == "directional") {
                           l.type = LightType::Directional;
                       } else if (t == "point") {
                           l.type = LightType::Point;
                       } else if (t == "spot") {
                           l.type = LightType::Spot;
                       } else {
                           diag.error(p, std::format("expected \"directional\", \"point\" or \"spot\", got {}; using "
                                                     "\"point\"",
                                                     got(f)));
                       }
                   }
                   if (key == "color") {
                       glm::vec3 c;
                       if (read_vec3(f, p, diag, c)) {
                           if (c.x < 0.0f || c.y < 0.0f || c.z < 0.0f) {
                               diag.error(p, "color components must not be negative; using [1, 1, 1]");
                           } else {
                               l.color = c;
                           }
                       }
                   }
                   if (key == "intensity") read_number(f, p, diag, l.intensity, 0.0f, 1e9f);
                   if (key == "range") read_number(f, p, diag, l.range, 0.0f, 1e9f, " of metres (0 = infinite)");
                   if (key == "inner_cone") read_number(f, p, diag, l.inner_cone_degrees, 0.0f, 90.0f, " of degrees");
                   if (key == "outer_cone") read_number(f, p, diag, l.outer_cone_degrees, 0.0f, 90.0f, " of degrees");
                   if (key == "casts_shadows") read_bool(f, p, diag, l.casts_shadows);
                   if (key == "enabled") read_bool(f, p, diag, l.enabled);
               });
    if (!v.contains("type")) {
        diag.warn(json::join(path, "type"), "missing; assuming \"point\" (\"directional\", \"point\" or \"spot\")");
    }
    if (l.inner_cone_degrees > l.outer_cone_degrees) {
        diag.error(json::join(path, "inner_cone"),
                   std::format("must not be larger than outer_cone ({}); using 0", json::tidy(l.outer_cone_degrees)));
        l.inner_cone_degrees = 0.0f;
    }
    scene.registry().emplace<Light>(e, l);
}

void read_environment(const Value& v, std::string_view path, Diagnostics& diag, Scene& scene, entt::entity e) {
    if (!expect_object(v, path, diag)) return;
    EnvironmentSettings env;
    each_field(v, path, {"hdri", "rotation", "exposure"}, diag,
               [&](const std::string& key, const Value& f, const std::string& p) {
                   if (key == "hdri") read_game_path(f, p, diag, env.hdri, "assets/sky.hdr");
                   if (key == "rotation") read_number(f, p, diag, env.rotation_degrees, -360.0f, 360.0f, " of degrees");
                   if (key == "exposure") read_number(f, p, diag, env.exposure_ev, -20.0f, 20.0f, " of EV stops");
               });
    for (auto [other, existing, id] : scene.registry().view<const EnvironmentSettings, const EntityId>().each()) {
        (void)existing;
        diag.warn(path, std::format("a scene has one environment and entity \"{}\" already has it; this one is "
                                    "ignored",
                                    id.value));
        return;
    }
    scene.registry().emplace<EnvironmentSettings>(e, std::move(env));
}

void read_tags(const Value& v, std::string_view path, Diagnostics& diag, Scene& scene, entt::entity e) {
    if (!v.is_array()) {
        diag.error(path, std::format("expected an array of strings such as [\"collectible\"], got {}; no tags",
                                     got(v)));
        return;
    }
    Tags tags;
    for (std::size_t i = 0; i < v.size(); ++i) {
        const std::string p = std::format("{}[{}]", path, i);
        if (!v[i].is_string() || v[i].get_ref<const std::string&>().empty()) {
            diag.error(p, std::format("expected a non-empty string, got {}; tag skipped", got(v[i])));
            continue;
        }
        const std::string& tag = v[i].get_ref<const std::string&>();
        if (std::find(tags.values.begin(), tags.values.end(), tag) == tags.values.end()) tags.values.push_back(tag);
    }
    if (!tags.values.empty()) scene.registry().emplace<Tags>(e, std::move(tags));
}

void read_script(const Value& v, std::string_view path, Diagnostics& diag, Scene& scene, entt::entity e) {
    if (!expect_object(v, path, diag)) return;
    Script s;
    bool have_path = false;
    each_field(v, path, {"path", "properties"}, diag, [&](const std::string& key, const Value& f,
                                                         const std::string& p) {
        if (key == "path") {
            have_path = read_game_path(f, p, diag, s.path, "scripts/player.lua");
            if (have_path && !s.path.ends_with(".lua")) {
                diag.error(p, std::format("\"{}\" is not a Lua file (.lua)", s.path));
                have_path = false;
            }
        }
        if (key == "properties") {
            if (f.is_object()) {
                s.properties = to_property(f);
            } else {
                diag.error(p, std::format("expected an object such as {{ \"speed\": 2 }}, got {}; no properties",
                                          got(f)));
            }
        }
    });
    if (!have_path) {
        if (!v.contains("path")) {
            diag.error(json::join(path, "path"), "missing; expected the script file, such as \"scripts/player.lua\"; "
                                                 "component skipped");
        }
        return;
    }
    scene.registry().emplace<Script>(e, std::move(s));
}

}  // namespace

PropertyValue to_property(const Value& v) {
    switch (v.type()) {
        case Value::value_t::boolean: return PropertyValue(v.get<bool>());
        case Value::value_t::number_integer:
        case Value::value_t::number_unsigned:
        case Value::value_t::number_float: return PropertyValue(v.get<double>());
        case Value::value_t::string: return PropertyValue(v.get<std::string>());
        case Value::value_t::array: {
            PropertyValue::Array a;
            a.reserve(v.size());
            for (const Value& e : v) a.push_back(to_property(e));
            return PropertyValue(std::move(a));
        }
        case Value::value_t::object: {
            PropertyValue::Object o;
            o.reserve(v.size());
            for (auto it = v.begin(); it != v.end(); ++it) o.emplace_back(it.key(), to_property(it.value()));
            return PropertyValue(std::move(o));
        }
        default: return PropertyValue();
    }
}

Value to_json(const PropertyValue& p) {
    if (const bool* b = p.as_bool()) return *b;
    if (const double* d = p.as_number()) {
        if (*d == std::floor(*d) && std::abs(*d) < 9e15) return static_cast<std::int64_t>(*d);
        return *d;
    }
    if (const std::string* s = p.as_string()) return *s;
    if (const auto* a = p.as_array()) {
        Value out = Value::array();
        for (const auto& e : *a) out.push_back(to_json(e));
        return out;
    }
    if (const auto* o = p.as_object()) {
        Value out = Value::object();
        for (const auto& [k, e] : *o) out[k] = to_json(e);
        return out;
    }
    return nullptr;
}

entt::entity read_entity(Scene& scene, const Value& v, std::string_view index_path, Diagnostics& diag,
                         std::vector<PendingParent>& parents, bool require_id) {
    if (!v.is_object()) {
        diag.error(index_path, std::format("expected an entity object {{ \"id\": ..., ... }}, got {}; skipped", got(v)));
        return entt::null;
    }
    std::string id;
    if (const auto it = v.find("id"); it != v.end()) {
        if (it->is_string() && !it->get_ref<const std::string&>().empty()) {
            id = it->get<std::string>();
        } else if (it->is_number_unsigned() || (it->is_number_integer() && it->get<std::int64_t>() >= 0)) {
            id = std::to_string(it->get<std::uint64_t>());
        } else {
            diag.error(json::join(index_path, "id"),
                       std::format("expected a unique string such as \"player\" (or a non-negative integer), got {}; "
                                   "entity skipped",
                                   got(*it)));
            return entt::null;
        }
    } else if (require_id) {
        diag.error(index_path, "missing \"id\": every entity needs a unique id such as \"player\"; entity skipped");
        return entt::null;
    }
    const entt::entity e = scene.create_entity(id);
    if (e == entt::null) {
        diag.error(json::join(index_path, "id"),
                   std::format("\"{}\" is already used by another entity; ids must be unique; entity skipped", id));
        return entt::null;
    }
    const std::string path = std::format("{} (id \"{}\")", index_path, scene.id_of(e));
    auto& reg = scene.registry();

    each_field(v, path,
               {"id", "name", "parent", "transform", "mesh_renderer", "camera", "light", "environment", "script", "tags"},
               diag, [&](const std::string& key, const Value& f, const std::string& p) {
                   if (key == "tags") {
                       read_tags(f, p, diag, scene, e);
                   } else if (key == "name") {
                       std::string name;
                       if (read_string(f, p, diag, name, "Player")) reg.emplace<Name>(e, std::move(name));
                   } else if (key == "parent") {
                       std::string parent;
                       if (f.is_number_unsigned() || (f.is_number_integer() && f.get<std::int64_t>() >= 0)) {
                           parents.push_back({e, std::to_string(f.get<std::uint64_t>()), p});
                       } else if (read_string(f, p, diag, parent, "table")) {
                           parents.push_back({e, std::move(parent), p});
                       }
                   } else if (key == "transform") {
                       read_transform(f, p, diag, reg.get<Transform>(e));
                   } else if (key == "mesh_renderer") {
                       read_mesh_renderer(f, p, diag, scene, e);
                   } else if (key == "camera") {
                       read_camera(f, p, diag, scene, e);
                   } else if (key == "light") {
                       read_light(f, p, diag, scene, e);
                   } else if (key == "environment") {
                       read_environment(f, p, diag, scene, e);
                   } else if (key == "script") {
                       read_script(f, p, diag, scene, e);
                   }
               });
    return e;
}

void resolve_parents(Scene& scene, const std::vector<PendingParent>& parents, Diagnostics& diag) {
    for (const PendingParent& p : parents) {
        const entt::entity parent = scene.find(p.parent_id);
        if (parent == entt::null) {
            diag.error(p.path, std::format("no entity has the id \"{}\"; the entity stays at the top level",
                                           p.parent_id));
            continue;
        }
        std::string error;
        if (!scene.set_parent(p.child, parent, &error)) {
            diag.error(p.path, std::format("{}; the entity stays at the top level", error));
        }
    }
}

namespace {

Value vec3_json(const glm::vec3& v) { return Value::array({json::tidy(v.x), json::tidy(v.y), json::tidy(v.z)}); }

}  // namespace

Value write_entity(const Scene& scene, entt::entity e) {
    const auto& reg = scene.registry();
    Value out = Value::object();
    out["id"] = reg.get<EntityId>(e).value;
    if (const Name* n = reg.try_get<Name>(e)) out["name"] = n->value;
    if (const entt::entity parent = scene.parent(e); parent != entt::null) out["parent"] = scene.id_of(parent);
    if (const Tags* tags = reg.try_get<Tags>(e); tags != nullptr && !tags->values.empty()) {
        Value tj = Value::array();
        for (const std::string& t : tags->values) tj.push_back(t);
        out["tags"] = std::move(tj);
    }

    const Transform& t = reg.get<Transform>(e);
    Value tj = Value::object();
    tj["position"] = vec3_json(t.position());
    const glm::quat q = t.rotation();
    if (std::abs(std::abs(q.w) - 1.0f) > 1e-7f) {
        glm::vec3 euler = euler_degrees_from_quat(q);
        // Round to 1e-4 degrees: files stay readable and rotations survive a round trip.
        euler = glm::round(euler * 1e4f) / 1e4f;
        tj["rotation"] = vec3_json(euler);
    }
    const glm::vec3 s = t.scale();
    if (s != glm::vec3(1.0f)) {
        if (s.x == s.y && s.y == s.z) {
            tj["scale"] = json::tidy(s.x);
        } else {
            tj["scale"] = vec3_json(s);
        }
    }
    out["transform"] = std::move(tj);

    if (const MeshRenderer* m = reg.try_get<MeshRenderer>(e)) {
        Value mj = Value::object();
        mj["model"] = m->model;
        if (m->mesh_index != MeshRenderer::kWholeModel) mj["mesh"] = m->mesh_index;
        if (!m->mesh_name.empty()) mj["mesh"] = m->mesh_name;
        if (!m->casts_shadows) mj["casts_shadows"] = false;
        if (!m->visible) mj["visible"] = false;
        out["mesh_renderer"] = std::move(mj);
    }
    if (const Camera* c = reg.try_get<Camera>(e)) {
        out["camera"] = Value::object({{"fov", json::tidy(c->fov_y_degrees)},
                                       {"near", json::tidy(c->near_plane)},
                                       {"far", json::tidy(c->far_plane)},
                                       {"active", c->active}});
    }
    if (const Light* l = reg.try_get<Light>(e)) {
        Value lj = Value::object();
        lj["type"] = l->type == LightType::Directional ? "directional" : l->type == LightType::Spot ? "spot" : "point";
        lj["color"] = vec3_json(l->color);
        lj["intensity"] = json::tidy(l->intensity);
        if (l->type != LightType::Directional) lj["range"] = json::tidy(l->range);
        if (l->type == LightType::Spot) {
            lj["inner_cone"] = json::tidy(l->inner_cone_degrees);
            lj["outer_cone"] = json::tidy(l->outer_cone_degrees);
        }
        lj["casts_shadows"] = l->casts_shadows;
        if (!l->enabled) lj["enabled"] = false;
        out["light"] = std::move(lj);
    }
    if (const EnvironmentSettings* env = reg.try_get<EnvironmentSettings>(e)) {
        Value ej = Value::object();
        if (!env->hdri.empty()) ej["hdri"] = env->hdri;
        ej["rotation"] = json::tidy(env->rotation_degrees);
        ej["exposure"] = json::tidy(env->exposure_ev);
        out["environment"] = std::move(ej);
    }
    if (const Script* sc = reg.try_get<Script>(e)) {
        Value sj = Value::object();
        sj["path"] = sc->path;
        const auto* props = sc->properties.as_object();
        if (props != nullptr && !props->empty()) sj["properties"] = to_json(sc->properties);
        out["script"] = std::move(sj);
    }
    return out;
}

}  // namespace engine::scene_json
