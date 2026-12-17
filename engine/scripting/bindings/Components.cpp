// Component access on `entity` values (self.entity, scene.find(...), ...). Setters validate their
// arguments and throw a Lua error that says what was expected. All of these error on a
// destroyed entity; a getter or setter for a component the entity does not have is an error that
// names the component (use has_* first when you are not sure).
//
// Which components an entity has:
//   e:has_mesh_renderer()  e:has_camera()  e:has_light()  e:has_script()  e:has_environment()
//   e:has_component(name)  name: "mesh_renderer", "camera", "light", "script", "environment",
//                          "rigid_body", "collider", "character" (physics: see Physics.cpp),
//                          "particles" (see Effects.cpp), "animator" (see Animation.cpp),
//                          "destructible" (see Destruction.cpp), "audio_source", "audio_listener"
//                          (see Audio.cpp)
// mesh_renderer:
//   e:visible() -> bool          e:set_visible(bool)            drawn or hidden (the model stays loaded)
//   e:casts_shadows() -> bool    e:set_casts_shadows(bool)
// light:
//   e:light_color() -> vec3      e:set_light_color(vec3)        linear r, g, b, each 0 or more
//   e:light_intensity() -> number  e:set_light_intensity(n)     n >= 0 (lux for directional, candela otherwise)
//   e:light_range() -> number    e:set_light_range(n)           metres, n >= 0 (0 = infinite)
//   e:light_enabled() -> bool    e:set_light_enabled(bool)      a disabled light is not used
//   e:light_casts_shadows() -> bool  e:set_light_casts_shadows(bool)  sun cascades; point/spot shadows within the budget
// camera:
//   e:fov() -> number            e:set_fov(degrees)             vertical field of view in [1, 179]
//   e:camera_active() -> bool    e:set_camera_active(bool)      the active camera that is first in the scene file is the view
// tags (the "tags" list of the scene file):
//   e:tags() -> list of strings  e:has_tag(tag) -> bool         e:add_tag(tag)   e:remove_tag(tag)

#include <algorithm>
#include <cmath>
#include <format>

#include "scripting/bindings/Bindings.h"

namespace engine::bindings {
namespace {

template <typename T>
T& component(const LuaEntity& e, const char* method, const char* component_name) {
    e.require_alive(method);
    T* c = e.scene->registry().try_get<T>(e.e);
    if (c == nullptr) {
        throw sol::error(std::format("entity:{}(): entity \"{}\" has no {} component", method, e.scene->id_of(e.e),
                                     component_name));
    }
    return *c;
}

template <typename T>
bool has(const LuaEntity& e, const char* method) {
    e.require_alive(method);
    return e.scene->registry().all_of<T>(e.e);
}

float finite_number(double v, const char* method, const char* what) {
    if (!std::isfinite(v)) throw sol::error(std::format("entity:{}(): {} must be a finite number", method, what));
    return static_cast<float>(v);
}

}  // namespace

void bind_components(ScriptHost::Impl& host) {
    sol::table entity = host.lua["entity"];

    entity["has_mesh_renderer"] = [](const LuaEntity& e) { return has<MeshRenderer>(e, "has_mesh_renderer"); };
    entity["has_camera"] = [](const LuaEntity& e) { return has<Camera>(e, "has_camera"); };
    entity["has_light"] = [](const LuaEntity& e) { return has<Light>(e, "has_light"); };
    entity["has_script"] = [](const LuaEntity& e) { return has<Script>(e, "has_script"); };
    entity["has_environment"] = [](const LuaEntity& e) { return has<EnvironmentSettings>(e, "has_environment"); };
    entity["has_component"] = [](const LuaEntity& e, const std::string& name) {
        if (name == "mesh_renderer") return has<MeshRenderer>(e, "has_component");
        if (name == "camera") return has<Camera>(e, "has_component");
        if (name == "light") return has<Light>(e, "has_component");
        if (name == "script") return has<Script>(e, "has_component");
        if (name == "environment") return has<EnvironmentSettings>(e, "has_component");
        if (name == "particles") return has<Particles>(e, "has_component");
        if (name == "animator") return has<Animator>(e, "has_component");
        if (name == "rigid_body") return has<RigidBody>(e, "has_component");
        if (name == "collider") return has<Collider>(e, "has_component");
        if (name == "character") return has<CharacterController>(e, "has_component");
        if (name == "terrain") return has<Terrain>(e, "has_component");
        if (name == "ocean") return has<Ocean>(e, "has_component");
        if (name == "water") return has<Water>(e, "has_component");
        if (name == "buoyancy") return has<Buoyancy>(e, "has_component");
        if (name == "fluid") return has<Fluid>(e, "has_component");
        if (name == "light_probes") return has<LightProbes>(e, "has_component");
        if (name == "reflection_probe") return has<ReflectionProbe>(e, "has_component");
        if (name == "lightmaps") return has<Lightmaps>(e, "has_component");
        if (name == "destructible") return has<Destructible>(e, "has_component");
        if (name == "audio_source") return has<AudioSource>(e, "has_component");
        if (name == "audio_listener") return has<AudioListener>(e, "has_component");
        throw sol::error(std::format("entity:has_component(name): unknown component \"{}\"; expected \"mesh_renderer\", "
                                     "\"camera\", \"light\", \"script\", \"environment\", \"particles\", \"animator\", "
                                     "\"rigid_body\", \"collider\", \"character\", \"terrain\", \"ocean\", \"water\", \"buoyancy\", "
                                     "\"fluid\", \"light_probes\", \"reflection_probe\", \"lightmaps\", \"destructible\", "
                                     "\"audio_source\" or \"audio_listener\"",
                                     name));
    };

    entity["visible"] = [](const LuaEntity& e) { return component<MeshRenderer>(e, "visible", "mesh_renderer").visible; };
    entity["set_visible"] = [](const LuaEntity& e, bool v) {
        component<MeshRenderer>(e, "set_visible", "mesh_renderer").visible = v;
    };
    entity["casts_shadows"] = [](const LuaEntity& e) {
        return component<MeshRenderer>(e, "casts_shadows", "mesh_renderer").casts_shadows;
    };
    entity["set_casts_shadows"] = [](const LuaEntity& e, bool v) {
        component<MeshRenderer>(e, "set_casts_shadows", "mesh_renderer").casts_shadows = v;
    };

    entity["light_color"] = [](const LuaEntity& e) { return component<Light>(e, "light_color", "light").color; };
    entity["set_light_color"] = [](const LuaEntity& e, const glm::vec3& c) {
        Light& l = component<Light>(e, "set_light_color", "light");
        if (!glm::all(glm::greaterThanEqual(c, glm::vec3(0.0f))) || !std::isfinite(c.x + c.y + c.z)) {
            throw sol::error("entity:set_light_color(color): expected a vec3 of finite values that are 0 or more, "
                             "such as vec3(1, 0.9, 0.7)");
        }
        l.color = c;
    };
    entity["light_intensity"] = [](const LuaEntity& e) {
        return component<Light>(e, "light_intensity", "light").intensity;
    };
    entity["set_light_intensity"] = [](const LuaEntity& e, double v) {
        Light& l = component<Light>(e, "set_light_intensity", "light");
        const float f = finite_number(v, "set_light_intensity", "intensity");
        if (f < 0.0f) throw sol::error("entity:set_light_intensity(n): n must be 0 or more");
        l.intensity = f;
    };
    entity["light_range"] = [](const LuaEntity& e) { return component<Light>(e, "light_range", "light").range; };
    entity["set_light_range"] = [](const LuaEntity& e, double v) {
        Light& l = component<Light>(e, "set_light_range", "light");
        const float f = finite_number(v, "set_light_range", "range");
        if (f < 0.0f) throw sol::error("entity:set_light_range(n): n must be 0 (infinite) or more metres");
        l.range = f;
    };
    entity["light_enabled"] = [](const LuaEntity& e) { return component<Light>(e, "light_enabled", "light").enabled; };
    entity["set_light_enabled"] = [](const LuaEntity& e, bool v) {
        component<Light>(e, "set_light_enabled", "light").enabled = v;
    };
    entity["light_casts_shadows"] = [](const LuaEntity& e) {
        return component<Light>(e, "light_casts_shadows", "light").casts_shadows;
    };
    entity["set_light_casts_shadows"] = [](const LuaEntity& e, bool v) {
        component<Light>(e, "set_light_casts_shadows", "light").casts_shadows = v;
    };

    entity["fov"] = [](const LuaEntity& e) { return component<Camera>(e, "fov", "camera").fov_y_degrees; };
    entity["set_fov"] = [](const LuaEntity& e, double degrees) {
        Camera& c = component<Camera>(e, "set_fov", "camera");
        const float f = finite_number(degrees, "set_fov", "fov");
        if (f < 1.0f || f > 179.0f) throw sol::error("entity:set_fov(degrees): expected a vertical field of view in [1, 179]");
        c.fov_y_degrees = f;
    };
    entity["camera_active"] = [](const LuaEntity& e) { return component<Camera>(e, "camera_active", "camera").active; };
    entity["set_camera_active"] = [](const LuaEntity& e, bool v) {
        component<Camera>(e, "set_camera_active", "camera").active = v;
    };

    entity["tags"] = [](const LuaEntity& e, sol::this_state ts) {
        e.require_alive("tags");
        sol::table out = sol::state_view(ts).create_table();
        if (const Tags* t = e.scene->registry().try_get<Tags>(e.e)) {
            for (std::size_t i = 0; i < t->values.size(); ++i) out[i + 1] = t->values[i];
        }
        return out;
    };
    entity["has_tag"] = [](const LuaEntity& e, const std::string& tag) {
        e.require_alive("has_tag");
        const Tags* t = e.scene->registry().try_get<Tags>(e.e);
        return t != nullptr && std::find(t->values.begin(), t->values.end(), tag) != t->values.end();
    };
    entity["add_tag"] = [](const LuaEntity& e, const std::string& tag) {
        e.require_alive("add_tag");
        if (tag.empty()) throw sol::error("entity:add_tag(tag): the tag must not be empty");
        Tags& t = e.scene->registry().get_or_emplace<Tags>(e.e);
        if (std::find(t.values.begin(), t.values.end(), tag) == t.values.end()) t.values.push_back(tag);
    };
    entity["remove_tag"] = [](const LuaEntity& e, const std::string& tag) {
        e.require_alive("remove_tag");
        if (Tags* t = e.scene->registry().try_get<Tags>(e.e)) std::erase(t->values, tag);
    };
}

}  // namespace engine::bindings
