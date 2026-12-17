#include "scene/SceneJson.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <format>

#include "animation/AnimationGraphJson.h"
#include "assets/EffectFile.h"
#include "audio/AudioJson.h"
#include "ecs/TransformSystem.h"
#include "rendering/ParticleLibrary.h"
#include "simulation/VegetationScatter.h"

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

void read_impostor(const Value& v, std::string_view path, Diagnostics& diag, vegetation::ImpostorDesc& im);

void read_mesh_renderer(const Value& v, std::string_view path, Diagnostics& diag, Scene& scene, entt::entity e) {
    if (!expect_object(v, path, diag)) return;
    MeshRenderer m;
    bool have_model = false;
    each_field(v, path, {"model", "mesh", "casts_shadows", "visible", "impostor", "virtual_geometry"}, diag,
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
                   } else if (key == "virtual_geometry") {
                       // README "Virtual geometry": "auto" (the default) or true draws its dense
                       // static parts as GPU-selected clusters, false from their LOD levels.
                       if (f.is_string() && f.get_ref<const std::string&>() == "auto") {
                           m.virtual_geometry = true;
                       } else {
                           read_bool(f, p, diag, m.virtual_geometry);
                       }
                   } else if (key == "impostor") {
                       // Drawn as a static vegetation instance with an octahedral impostor far away
                       // (README "Impostors", "mesh_renderer entities"). An object turns it on.
                       if (f.is_object()) m.impostor.enabled = true;
                       read_impostor(f, p, diag, m.impostor);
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

// environment.auto_exposure: true / false, or an object with the settings (ExposureDesc.h).
void read_auto_exposure(const Value& v, std::string_view path, Diagnostics& diag, exposure::AutoExposureDesc& ae) {
    if (v.is_boolean()) {
        ae.enabled = v.get<bool>();
        return;
    }
    if (!expect_object(v, path, diag)) return;
    each_field(v, path, {"enabled", "min_ev", "max_ev", "speed_up", "speed_down", "target"}, diag,
               [&](const std::string& key, const Value& f, const std::string& p) {
                   if (key == "enabled") read_bool(f, p, diag, ae.enabled);
                   if (key == "min_ev") {
                       read_number(f, p, diag, ae.min_ev, exposure::kMinEvLimit, exposure::kMaxEvLimit, " of EV stops");
                   }
                   if (key == "max_ev") {
                       read_number(f, p, diag, ae.max_ev, exposure::kMinEvLimit, exposure::kMaxEvLimit, " of EV stops");
                   }
                   if (key == "speed_up") read_number(f, p, diag, ae.speed_up, 0.01f, 100.0f, " per second");
                   if (key == "speed_down") read_number(f, p, diag, ae.speed_down, 0.01f, 100.0f, " per second");
                   if (key == "target") read_number(f, p, diag, ae.target, 0.001f, 10.0f, "");
               });
    if (ae.min_ev > ae.max_ev) {
        diag.error(json::join(path, "min_ev"),
                   std::format("must not be larger than max_ev ({}); using {}", json::tidy(ae.max_ev),
                               json::tidy(ae.max_ev)));
        ae.min_ev = ae.max_ev;
    }
}

void read_environment(const Value& v, std::string_view path, Diagnostics& diag, Scene& scene, entt::entity e) {
    if (!expect_object(v, path, diag)) return;
    EnvironmentSettings env;
    each_field(v, path, {"hdri", "rotation", "exposure", "auto_exposure", "sky", "hdri_blend", "fog", "wind"}, diag,
               [&](const std::string& key, const Value& f, const std::string& p) {
                   if (key == "hdri") read_game_path(f, p, diag, env.hdri, "assets/sky.hdr");
                   if (key == "rotation") read_number(f, p, diag, env.rotation_degrees, -360.0f, 360.0f, " of degrees");
                   if (key == "exposure") read_number(f, p, diag, env.exposure_ev, -20.0f, 20.0f, " of EV stops");
                   if (key == "hdri_blend") read_number(f, p, diag, env.hdri_blend, 0.0f, 1.0f, "");
                   if (key == "wind") read_vec3(f, p, diag, env.wind);
                   if (key == "auto_exposure") read_auto_exposure(f, p, diag, env.auto_exposure);
                   if (key == "sky") {
                       if (f.is_string() && (f.get<std::string>() == "atmosphere" || f.get<std::string>() == "hdri")) {
                           env.atmosphere = f.get<std::string>() == "atmosphere";
                       } else {
                           diag.error(p, "must be \"hdri\" or \"atmosphere\"; using \"hdri\"");
                       }
                   }
                   if (key == "fog") {
                       if (!expect_object(f, p, diag)) return;
                       each_field(f, p, {"density", "anisotropy", "height", "height_falloff", "albedo", "ambient", "range"},
                                  diag, [&](const std::string& k, const Value& g, const std::string& q) {
                                      if (k == "density") read_number(g, q, diag, env.fog_density, 0.0f, 1.0f, " per metre");
                                      if (k == "anisotropy") read_number(g, q, diag, env.fog_anisotropy, -0.95f, 0.95f, "");
                                      if (k == "height") read_number(g, q, diag, env.fog_height, -10000.0f, 10000.0f, " of metres");
                                      if (k == "height_falloff") read_number(g, q, diag, env.fog_height_falloff, 0.0f, 10.0f, " per metre");
                                      if (k == "albedo") read_vec3(g, q, diag, env.fog_albedo);
                                      if (k == "ambient") read_number(g, q, diag, env.fog_ambient, 0.0f, 10.0f, "");
                                      if (k == "range") read_number(g, q, diag, env.fog_range, 0.0f, 20000.0f, " of metres");
                                  });
                   }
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

void read_particles(const Value& v, std::string_view path, Diagnostics& diag, Scene& scene, entt::entity e) {
    if (!expect_object(v, path, diag)) return;
    Particles pc;
    bool has_effect = false;
    each_field(v, path, {"effect", "play_on_start", "loop", "rate_scale", "tint", "intensity", "scale", "offset", "auto_destroy",
                "emit_from"},
               diag, [&](const std::string& key, const Value& f, const std::string& p) {
                   if (key == "effect") has_effect = read_effect_reference(f, p, diag, pc.effect);
                   if (key == "play_on_start") read_bool(f, p, diag, pc.play_on_start);
                   if (key == "auto_destroy") read_bool(f, p, diag, pc.auto_destroy);
                   if (key == "emit_from") {
                       if (f.is_string() && !f.get<std::string>().empty()) {
                           pc.emit_from = f.get<std::string>();
                       } else {
                           diag.error(p, std::format("expected the id of an entity with a mesh_renderer, got {}; "
                                                     "using this entity",
                                                     got(f)));
                       }
                   }
                   if (key == "loop") {
                       bool loop = true;
                       if (read_bool(f, p, diag, loop)) {
                           pc.loop = loop ? Particles::LoopOverride::On : Particles::LoopOverride::Off;
                       }
                   }
                   if (key == "rate_scale") read_number(f, p, diag, pc.rate_scale, 0.0f, 1000.0f, "");
                   if (key == "intensity") read_number(f, p, diag, pc.intensity, 0.0f, 1000.0f, "");
                   if (key == "scale") read_number(f, p, diag, pc.scale, 0.001f, 1000.0f, "");
                   if (key == "offset") read_vec3(f, p, diag, pc.offset);
                   if (key == "tint") {
                       const bool ok = f.is_array() && (f.size() == 3 || f.size() == 4) &&
                                       std::all_of(f.begin(), f.end(), [](const Value& x) {
                                           return x.is_number() && std::isfinite(x.get<double>()) && x.get<double>() >= 0.0;
                                       });
                       if (!ok) {
                           diag.error(p, std::format("expected [r, g, b] or [r, g, b, opacity], numbers of 0 or more, "
                                                     "got {}; using white",
                                                     f.is_array() ? std::format("an array of {} values (or a bad value)", f.size())
                                                                  : got(f)));
                       } else {
                           pc.tint = glm::vec4(f[0].get<float>(), f[1].get<float>(), f[2].get<float>(),
                                               f.size() == 4 ? f[3].get<float>() : 1.0f);
                       }
                   }
               });
    if (!has_effect) {
        if (!v.contains("effect")) diag.error(path, "missing \"effect\": a path such as \"effects/campfire.json\" or \"builtin:fire\"; component skipped");
        else diag.error(json::join(path, "effect"), "component skipped");
        return;
    }
    pc.playing = pc.play_on_start;
    scene.registry().emplace<Particles>(e, std::move(pc));
}

bool read_uint(const Value& v, std::string_view path, Diagnostics& diag, std::uint32_t& out, std::uint32_t min,
               std::uint32_t max) {
    if (!v.is_number_integer() || v.get<std::int64_t>() < min || v.get<std::int64_t>() > max) {
        diag.error(path, std::format("expected a whole number in [{}, {}], got {}; using the default {}", min, max, got(v),
                                     out));
        return false;
    }
    out = static_cast<std::uint32_t>(v.get<std::int64_t>());
    return true;
}

// [x, z] pair of finite numbers.
bool read_vec2(const Value& v, std::string_view path, Diagnostics& diag, glm::vec2& out) {
    bool ok = v.is_array() && v.size() == 2;
    if (ok) {
        for (const Value& x : v) ok = ok && x.is_number() && std::isfinite(x.get<double>());
    }
    if (!ok) {
        diag.error(path, std::format("expected an array of 2 numbers such as [10, -4], got {}", got(v)));
        return false;
    }
    out = glm::vec2(v[0].get<float>(), v[1].get<float>());
    return true;
}

void read_terrain_erosion(const Value& v, std::string_view path, Diagnostics& diag, terrain::TerrainErosion& e,
                          bool thermal) {
    if (!expect_object(v, path, diag)) return;
    if (thermal) {
        each_field(v, path, {"iterations", "talus", "rate"}, diag,
                   [&](const std::string& k, const Value& f, const std::string& p) {
                       if (k == "iterations") read_uint(f, p, diag, e.thermal_iterations, 0u, 200u);
                       if (k == "talus") read_number(f, p, diag, e.talus, 1.0f, 89.0f, " of degrees");
                       if (k == "rate") read_number(f, p, diag, e.thermal_rate, 0.0f, 1.0f, "");
                   });
        return;
    }
    each_field(v, path,
               {"droplets", "steps", "inertia", "capacity", "erode", "deposit", "evaporate", "radius", "strength", "seed"},
               diag, [&](const std::string& k, const Value& f, const std::string& p) {
                   if (k == "droplets") read_number(f, p, diag, e.droplets_per_km2, 0.0f, 2.0e6f, " of droplets per km2");
                   if (k == "steps") read_uint(f, p, diag, e.steps, 8u, 256u);
                   if (k == "inertia") read_number(f, p, diag, e.inertia, 0.0f, 0.95f, "");
                   if (k == "capacity") read_number(f, p, diag, e.capacity, 0.0f, 64.0f, "");
                   if (k == "erode") read_number(f, p, diag, e.erode, 0.0f, 1.0f, "");
                   if (k == "deposit") read_number(f, p, diag, e.deposit, 0.0f, 1.0f, "");
                   if (k == "evaporate") read_number(f, p, diag, e.evaporate, 0.0f, 0.5f, "");
                   if (k == "radius") read_number(f, p, diag, e.radius, 1.0f, 8.0f, " of cells");
                   if (k == "strength") read_number(f, p, diag, e.strength, 0.0f, 4.0f, "");
                   if (k == "seed") read_uint(f, p, diag, e.seed, 0u, 0xFFFFFFFFu);
               });
}

void read_terrain_holes(const Value& v, std::string_view path, Diagnostics& diag, std::vector<terrain::TerrainHole>& out) {
    if (!v.is_array()) {
        diag.error(path, std::format("expected a list of holes such as [{{\"shape\": \"circle\", \"center\": [0, 0], "
                                     "\"radius\": 4}}], got {}",
                                     got(v)));
        return;
    }
    for (std::size_t i = 0; i < v.size(); ++i) {
        const std::string p = std::format("{}[{}]", path, i);
        if (!expect_object(v[i], p, diag)) continue;
        terrain::TerrainHole h;
        bool ok = true;
        each_field(v[i], p, {"shape", "center", "radius", "size", "rotation"}, diag,
                   [&](const std::string& k, const Value& f, const std::string& q) {
                       if (k == "shape") {
                           const std::string name = f.is_string() ? f.get<std::string>() : std::string();
                           if (name == "circle") {
                               h.shape = terrain::TerrainHole::Shape::Circle;
                           } else if (name == "box") {
                               h.shape = terrain::TerrainHole::Shape::Box;
                           } else {
                               diag.error(q, std::format("expected \"circle\" or \"box\", got {}; hole skipped", got(f)));
                               ok = false;
                           }
                       }
                       if (k == "center") ok = read_vec2(f, q, diag, h.center) && ok;
                       if (k == "radius") read_number(f, q, diag, h.radius, 0.01f, 100000.0f, " of metres");
                       if (k == "size") {
                           glm::vec2 sz = h.size;
                           if (read_vec2(f, q, diag, sz)) {
                               if (sz.x > 0.0f && sz.y > 0.0f) {
                                   h.size = sz;
                               } else {
                                   diag.error(q, "box sizes must be positive; using the default");
                               }
                           }
                       }
                       if (k == "rotation") read_number(f, q, diag, h.rotation, -360.0f, 360.0f, " of degrees");
                   });
        if (ok) out.push_back(h);
    }
}

void read_terrain(const Value& v, std::string_view path, Diagnostics& diag, Scene& scene, entt::entity e) {
    if (!expect_object(v, path, diag)) return;
    Terrain t;
    terrain::TerrainShape& s = t.desc.shape;
    terrain::TerrainMaterial& m = t.desc.material;
    each_field(v, path,
               {"size", "resolution", "height", "seed", "feature_size", "octaves", "lacunarity", "gain", "ridges", "warp",
                "erosion", "valley_shape", "border", "island", "heightmap", "material", "casts_shadows", "lod_distance", "collider",
                "friction", "hydraulic", "thermal", "holes", "hole_mask"},
               diag, [&](const std::string& key, const Value& f, const std::string& p) {
                   if (key == "size") read_number(f, p, diag, s.size, 16.0f, 65536.0f, " of metres");
                   if (key == "resolution") {
                       std::uint32_t r = s.resolution;
                       if (read_uint(f, p, diag, r, terrain::kMinResolution, terrain::kMaxResolution)) {
                           if (terrain::is_power_of_two(r)) {
                               s.resolution = r;
                           } else {
                               diag.error(p, std::format("must be a power of two (256, 512, 1024, 2048, 4096 or 8192 grid "
                                                         "cells per side), got {}; using {}",
                                                         r, s.resolution));
                           }
                       }
                   }
                   if (key == "height") read_number(f, p, diag, s.height, 0.0f, 20000.0f, " of metres");
                   if (key == "seed") read_uint(f, p, diag, s.seed, 0u, 0xFFFFFFFFu);
                   if (key == "feature_size") read_number(f, p, diag, s.feature_size, 10.0f, 100000.0f, " of metres");
                   if (key == "octaves") read_uint(f, p, diag, s.octaves, 1u, 12u);
                   if (key == "lacunarity") read_number(f, p, diag, s.lacunarity, 1.5f, 3.0f, "");
                   if (key == "gain") read_number(f, p, diag, s.gain, 0.2f, 0.8f, "");
                   if (key == "ridges") read_number(f, p, diag, s.ridges, 0.0f, 1.0f, "");
                   if (key == "warp") read_number(f, p, diag, s.warp, 0.0f, 2.0f, "");
                   if (key == "erosion") read_number(f, p, diag, s.erosion, 0.0f, 1.0f, "");
                   if (key == "valley_shape") read_number(f, p, diag, s.valley_shape, 0.5f, 3.0f, "");
                   if (key == "border") read_number(f, p, diag, s.border, 0.0f, 0.4f, "");
                   if (key == "island") read_number(f, p, diag, s.island, 0.0f, 1.0f, "");
                   if (key == "heightmap") read_game_path(f, p, diag, s.heightmap, "assets/terrain/height.png");
                   if (key == "hydraulic") read_terrain_erosion(f, p, diag, s.erosion_sim, false);
                   if (key == "thermal") read_terrain_erosion(f, p, diag, s.erosion_sim, true);
                   if (key == "holes") read_terrain_holes(f, p, diag, s.holes);
                   if (key == "hole_mask") read_game_path(f, p, diag, s.hole_mask, "assets/terrain/holes.png");
                   if (key == "casts_shadows") read_bool(f, p, diag, t.desc.casts_shadows);
                   if (key == "lod_distance") read_number(f, p, diag, t.desc.lod_distance, 1.5f, 4.0f, "");
                   if (key == "collider") read_bool(f, p, diag, t.collider);
                   if (key == "friction") read_number(f, p, diag, t.friction, 0.0f, 10.0f, "");
                   if (key == "material") {
                       if (!expect_object(f, p, diag)) return;
                       each_field(f, p,
                                  {"snow_height", "snow_blend", "rock_slope", "rock_blend", "dirt_amount", "texture_scale",
                                   "beach_height", "grass_tint", "dirt_tint", "rock_tint", "snow_tint"},
                                  diag, [&](const std::string& k, const Value& g, const std::string& q) {
                                      if (k == "snow_height") read_number(g, q, diag, m.snow_height, 0.0f, 2.0f, "");
                                      if (k == "snow_blend") read_number(g, q, diag, m.snow_blend, 0.0f, 1.0f, "");
                                      if (k == "rock_slope") read_number(g, q, diag, m.rock_slope, 5.0f, 85.0f, " of degrees");
                                      if (k == "rock_blend") read_number(g, q, diag, m.rock_blend, 0.5f, 30.0f, " of degrees");
                                      if (k == "dirt_amount") read_number(g, q, diag, m.dirt_amount, 0.0f, 1.0f, "");
                                      if (k == "texture_scale") read_number(g, q, diag, m.texture_scale, 0.25f, 4.0f, "");
                                      if (k == "beach_height") read_number(g, q, diag, m.beach_height, 0.0f, 20000.0f, " of metres");
                                      glm::vec3* tint = k == "grass_tint" ? &m.grass_tint
                                                        : k == "dirt_tint" ? &m.dirt_tint
                                                        : k == "rock_tint" ? &m.rock_tint
                                                        : k == "snow_tint" ? &m.snow_tint
                                                                           : nullptr;
                                      if (tint != nullptr) {
                                          glm::vec3 c = *tint;
                                          if (read_vec3(g, q, diag, c)) {
                                              if (c.x < 0.0f || c.y < 0.0f || c.z < 0.0f) {
                                                  diag.error(q, "tint values must not be negative; using white");
                                              } else {
                                                  *tint = c;
                                              }
                                          }
                                      }
                                  });
                   }
               });
    // Several terrains per scene (README "Several terrains"): each entity has its own.
    std::size_t count = scene.registry().view<const Terrain>().size();
    if (count >= terrain::kMaxTerrains) {
        diag.warn(path, std::format("a scene has at most {} terrains; this one is ignored", terrain::kMaxTerrains));
        return;
    }
    scene.registry().emplace<Terrain>(e, std::move(t));
}

bool read_color(const Value& v, std::string_view path, Diagnostics& diag, glm::vec3& out) {
    glm::vec3 c = out;
    if (!read_vec3(v, path, diag, c)) return false;
    if (c.x < 0.0f || c.y < 0.0f || c.z < 0.0f) {
        diag.error(path, "color components must not be negative; using the default");
        return false;
    }
    out = c;
    return true;
}

void read_ocean(const Value& v, std::string_view path, Diagnostics& diag, Scene& scene, entt::entity e) {
    if (!expect_object(v, path, diag)) return;
    Ocean o;
    ocean::WaveDesc& w = o.desc.waves;
    ocean::OceanLook& l = o.desc.look;
    each_field(v, path,
               {"wind_speed", "wind_direction", "fetch", "wave_scale", "choppiness", "spread", "seed", "waves", "quality",
                "deep_color", "shallow_color", "clarity", "foam_amount", "shore_foam", "foam_color", "subsurface",
                "refraction", "wakes", "shore_waves", "caustics", "light_shafts"},
               diag, [&](const std::string& key, const Value& f, const std::string& p) {
                   if (key == "wind_speed") read_number(f, p, diag, w.wind_speed, 0.0f, 40.0f, " of m/s");
                   if (key == "wind_direction") read_number(f, p, diag, w.wind_direction, -360.0f, 360.0f, " of degrees");
                   if (key == "fetch") read_number(f, p, diag, w.fetch, 1000.0f, 1.0e7f, " of metres");
                   if (key == "wave_scale") read_number(f, p, diag, w.wave_scale, 0.0f, 4.0f, "");
                   if (key == "choppiness") read_number(f, p, diag, w.choppiness, 0.0f, 2.0f, "");
                   if (key == "spread") read_number(f, p, diag, w.spread, 0.0f, 1.0f, "");
                   if (key == "seed") read_uint(f, p, diag, w.seed, 0u, 0xFFFFFFFFu);
                   if (key == "waves") {
                       const std::string t = f.is_string() ? f.get<std::string>() : std::string();
                       if (t == "fft") {
                           w.model = ocean::WaveModel::Fft;
                       } else if (t == "gerstner") {
                           w.model = ocean::WaveModel::Gerstner;
                       } else {
                           diag.error(p, std::format("expected \"fft\" or \"gerstner\", got {}; using \"fft\"", got(f)));
                       }
                   }
                   if (key == "quality") {
                       const std::string t = f.is_string() ? f.get<std::string>() : std::string();
                       if (t == "low") {
                           o.desc.quality = ocean::Quality::Low;
                       } else if (t == "medium") {
                           o.desc.quality = ocean::Quality::Medium;
                       } else if (t == "high") {
                           o.desc.quality = ocean::Quality::High;
                       } else {
                           diag.error(p, std::format("expected \"low\", \"medium\" or \"high\", got {}; using \"medium\"",
                                                     got(f)));
                       }
                   }
                   if (key == "deep_color") read_color(f, p, diag, l.deep_color);
                   if (key == "shallow_color") read_color(f, p, diag, l.shallow_color);
                   if (key == "foam_color") read_color(f, p, diag, l.foam_color);
                   if (key == "clarity") read_number(f, p, diag, l.clarity, 0.5f, 50.0f, " of metres");
                   if (key == "foam_amount") read_number(f, p, diag, l.foam_amount, 0.0f, 1.0f, "");
                   if (key == "shore_foam") read_number(f, p, diag, l.shore_foam, 0.0f, 1.0f, "");
                   if (key == "subsurface") read_number(f, p, diag, l.subsurface, 0.0f, 2.0f, "");
                   if (key == "refraction") read_number(f, p, diag, l.refraction, 0.0f, 2.0f, "");
                   if (key == "wakes") read_number(f, p, diag, l.wakes, 0.0f, 2.0f, "");
                   if (key == "shore_waves") read_number(f, p, diag, l.shore_waves, 0.0f, 2.0f, "");
                   if (key == "caustics") read_number(f, p, diag, l.caustics, 0.0f, 2.0f, "");
                   if (key == "light_shafts") read_number(f, p, diag, l.light_shafts, 0.0f, 2.0f, "");
               });
    for (auto [other, existing, id] : scene.registry().view<const Ocean, const EntityId>().each()) {
        (void)other;
        (void)existing;
        diag.warn(path, std::format("a scene has one ocean and entity \"{}\" already has it; this one is ignored",
                                    id.value));
        return;
    }
    o.wind_from_scene = !v.contains("wind_speed") && !v.contains("wind_direction");
    scene.registry().emplace<Ocean>(e, o);
}

// ---- Terrain water (lakes, rivers; simulation/ShallowWater.h) ---------------------------------

template <typename T, typename ReadFn>
void read_fluid_list(const Value& f, std::string_view p, Diagnostics& diag, std::vector<T>& out, std::size_t max,
                     std::string_view what, ReadFn&& read);

bool read_water_quality(const Value& f, std::string_view p, Diagnostics& diag, ocean::Quality& out) {
    const std::string t = f.is_string() ? f.get<std::string>() : std::string();
    if (t == "low") {
        out = ocean::Quality::Low;
    } else if (t == "medium") {
        out = ocean::Quality::Medium;
    } else if (t == "high") {
        out = ocean::Quality::High;
    } else {
        diag.error(p, std::format("expected \"low\", \"medium\" or \"high\", got {}; using \"medium\"", got(f)));
        return false;
    }
    return true;
}

void read_water_borders(const Value& v, std::string_view path, Diagnostics& diag, water::Border (&out)[4]) {
    if (!expect_object(v, path, diag)) return;
    each_field(v, path, {"-x", "+x", "-z", "+z"}, diag, [&](const std::string& k, const Value& f, const std::string& p) {
        const int side = k == "-x" ? 0 : k == "+x" ? 1 : k == "-z" ? 2 : 3;
        const std::string t = f.is_string() ? f.get<std::string>() : std::string();
        if (t == "closed") {
            out[side] = water::Border::Closed;
        } else if (t == "open") {
            out[side] = water::Border::Open;
        } else {
            diag.error(p, std::format("expected \"closed\" or \"open\", got {}; using \"closed\"", got(f)));
        }
    });
}

void read_water(const Value& v, std::string_view path, Diagnostics& diag, Scene& scene, entt::entity e) {
    if (!expect_object(v, path, diag)) return;
    Water wc;
    water::WaterDesc& d = wc.desc;
    ocean::WaveDesc& w = d.waves;
    water::WaterLook& l = d.look;
    each_field(
        v, path,
        {"size", "cell_size", "level", "fill_from", "borders", "damping", "bed_drag", "max_speed", "wet_decay", "sources",
         "drains", "rain", "rain_from_weather", "weather_rain", "wind_speed", "wind_direction", "fetch", "wave_scale",
         "choppiness", "spread", "seed", "quality", "deep_color", "shallow_color", "clarity", "foam_color", "foam_amount",
         "shore_foam", "flow_foam", "subsurface", "refraction", "wakes", "caustics", "wetness"},
        diag, [&](const std::string& key, const Value& f, const std::string& p) {
            if (key == "size") {
                glm::vec2 s = d.size;
                if (read_vec2(f, p, diag, s)) {
                    if (s.x >= 4.0f && s.y >= 4.0f && s.x <= 65536.0f && s.y <= 65536.0f) {
                        d.size = s;
                    } else {
                        diag.error(p, std::format("sizes must be in [4, 65536] metres, got [{}, {}]; using [{}, {}]",
                                                  json::tidy(s.x), json::tidy(s.y), json::tidy(d.size.x), json::tidy(d.size.y)));
                    }
                }
            }
            if (key == "cell_size") read_number(f, p, diag, d.cell_size, 0.25f, 64.0f, " of metres");
            if (key == "level") d.has_level = read_number(f, p, diag, d.level, -100000.0f, 100000.0f, " of metres");
            if (key == "fill_from") d.has_fill_from = read_vec2(f, p, diag, d.fill_from);
            if (key == "borders") read_water_borders(f, p, diag, d.border);
            if (key == "damping") read_number(f, p, diag, d.damping, 0.0f, 10.0f, " per second");
            if (key == "bed_drag") read_number(f, p, diag, d.bed_drag, 0.0f, 10.0f, " of m/s");
            if (key == "max_speed") read_number(f, p, diag, d.max_speed, 0.1f, 200.0f, " of m/s");
            if (key == "wet_decay") read_number(f, p, diag, d.wet_decay, 0.0f, 86400.0f, " of seconds");
            if (key == "sources") {
                read_fluid_list(f, p, diag, d.sources, water::kMaxSources, "source",
                                [&](const Value& o, const std::string& q, water::WaterSource& s) {
                                    each_field(o, q, {"id", "position", "radius", "rate", "enabled"}, diag,
                                               [&](const std::string& k, const Value& g, const std::string& r) {
                                                   if (k == "id") read_string(g, r, diag, s.id, "river");
                                                   if (k == "position") read_vec2(g, r, diag, s.center);
                                                   if (k == "radius") read_number(g, r, diag, s.radius, 0.1f, 10000.0f, " of metres");
                                                   if (k == "rate") read_number(g, r, diag, s.rate, 0.0f, 1.0e6f, " of m3/s");
                                                   if (k == "enabled") read_bool(g, r, diag, s.enabled);
                                               });
                                    return true;
                                });
            }
            if (key == "drains") {
                read_fluid_list(f, p, diag, d.drains, water::kMaxDrains, "drain",
                                [&](const Value& o, const std::string& q, water::WaterDrain& s) {
                                    each_field(o, q,
                                               {"id", "position", "radius", "rate", "reach", "enabled", "swirl", "core_radius",
                                                "max_funnel"},
                                               diag, [&](const std::string& k, const Value& g, const std::string& r) {
                                                   if (k == "id") read_string(g, r, diag, s.id, "spillway");
                                                   if (k == "position") read_vec2(g, r, diag, s.center);
                                                   if (k == "radius") read_number(g, r, diag, s.radius, 0.1f, 10000.0f, " of metres");
                                                   if (k == "rate") read_number(g, r, diag, s.rate, 0.0f, 1.0e7f, " of m3/s");
                                                   if (k == "reach") read_number(g, r, diag, s.reach, 0.0f, 100000.0f, " of metres");
                                                   if (k == "enabled") read_bool(g, r, diag, s.enabled);
                                                   if (k == "swirl") read_number(g, r, diag, s.swirl, -100000.0f, 100000.0f, " of m2/s");
                                                   if (k == "core_radius") read_number(g, r, diag, s.core_radius, 0.1f, 1000.0f, " of metres");
                                                   if (k == "max_funnel") read_number(g, r, diag, s.max_funnel, 0.0f, 100.0f, " of metres");
                                               });
                                    return true;
                                });
            }
            if (key == "rain") read_number(f, p, diag, d.rain_mm_h, 0.0f, 1000.0f, " of mm/h");
            if (key == "rain_from_weather") read_bool(f, p, diag, d.rain_from_weather);
            if (key == "weather_rain") read_number(f, p, diag, d.weather_rain_mm_h, 0.0f, 1000.0f, " of mm/h");
            if (key == "wind_speed") read_number(f, p, diag, w.wind_speed, 0.0f, 40.0f, " of m/s");
            if (key == "wind_direction") read_number(f, p, diag, w.wind_direction, -360.0f, 360.0f, " of degrees");
            if (key == "fetch") read_number(f, p, diag, w.fetch, 10.0f, 1.0e7f, " of metres");
            if (key == "wave_scale") read_number(f, p, diag, w.wave_scale, 0.0f, 4.0f, "");
            if (key == "choppiness") read_number(f, p, diag, w.choppiness, 0.0f, 2.0f, "");
            if (key == "spread") read_number(f, p, diag, w.spread, 0.0f, 1.0f, "");
            if (key == "seed") read_uint(f, p, diag, w.seed, 0u, 0xFFFFFFFFu);
            if (key == "quality") read_water_quality(f, p, diag, d.quality);
            if (key == "deep_color") read_color(f, p, diag, l.deep_color);
            if (key == "shallow_color") read_color(f, p, diag, l.shallow_color);
            if (key == "foam_color") read_color(f, p, diag, l.foam_color);
            if (key == "clarity") read_number(f, p, diag, l.clarity, 0.5f, 50.0f, " of metres");
            if (key == "foam_amount") read_number(f, p, diag, l.foam_amount, 0.0f, 1.0f, "");
            if (key == "shore_foam") read_number(f, p, diag, l.shore_foam, 0.0f, 1.0f, "");
            if (key == "flow_foam") read_number(f, p, diag, l.flow_foam, 0.0f, 1.0f, "");
            if (key == "subsurface") read_number(f, p, diag, l.subsurface, 0.0f, 2.0f, "");
            if (key == "refraction") read_number(f, p, diag, l.refraction, 0.0f, 2.0f, "");
            if (key == "wakes") read_number(f, p, diag, l.wakes, 0.0f, 2.0f, "");
            if (key == "caustics") read_number(f, p, diag, l.caustics, 0.0f, 2.0f, "");
            if (key == "wetness") read_number(f, p, diag, l.wetness, 0.0f, 1.0f, "");
        });
    // The grid: at least 2 cells and at most kMaxCellsPerSide per side (the simulation's limits).
    const float per_side = std::max(d.size.x, d.size.y) / d.cell_size;
    if (per_side > static_cast<float>(water::kMaxCellsPerSide)) {
        const float cell = std::max(d.size.x, d.size.y) / static_cast<float>(water::kMaxCellsPerSide);
        diag.error(json::join(path, "cell_size"),
                   std::format("size / cell_size gives {} cells per side, more than {}; use a cell_size of at least {} "
                               "or a smaller size; water skipped",
                               static_cast<std::uint64_t>(std::ceil(per_side)), water::kMaxCellsPerSide, json::tidy(cell)));
        return;
    }
    if (std::min(d.size.x, d.size.y) / d.cell_size < 2.0f) {
        diag.error(json::join(path, "cell_size"), "size / cell_size must give at least 2 cells per side; water skipped");
        return;
    }
    // Ids name the sources and drains for scripts (water.set_drain("spillway", ...)): unique.
    const auto unique_ids = [&](auto& list, const char* what) {
        for (std::size_t i = 0; i < list.size(); ++i) {
            for (std::size_t j = 0; j < i; ++j) {
                if (!list[i].id.empty() && list[i].id == list[j].id) {
                    diag.warn(std::format("{}.{}s[{}]", path, what, i),
                              std::format("the id \"{}\" is already used by {} {}; scripts find the first", list[i].id, what, j));
                    break;
                }
            }
        }
    };
    unique_ids(d.sources, "source");
    unique_ids(d.drains, "drain");
    if (d.has_fill_from && !d.has_level) {
        diag.warn(json::join(path, "fill_from"), "\"fill_from\" needs a \"level\" to fill up to; ignored");
        d.has_fill_from = false;
    }
    for (auto [other, existing, id] : scene.registry().view<const Water, const EntityId>().each()) {
        (void)other;
        (void)existing;
        diag.warn(path, std::format("a scene has one water and entity \"{}\" already has it; this one is ignored", id.value));
        return;
    }
    d.wind_from_scene = !v.contains("wind_speed") && !v.contains("wind_direction");
    scene.registry().emplace<Water>(e, std::move(wc));
}

// ---- Wind and vegetation (Phase 9c) -----------------------------------------------------------

void read_wind(const Value& v, std::string_view path, Diagnostics& diag, Scene& scene, entt::entity e) {
    if (!expect_object(v, path, diag)) return;
    Wind w;
    wind::WindDesc& d = w.desc;
    each_field(v, path, {"direction", "speed", "gusts", "gust_size", "turbulence", "updraft"}, diag,
               [&](const std::string& key, const Value& f, const std::string& p) {
                   if (key == "direction") read_number(f, p, diag, d.direction, -360.0f, 360.0f, " of degrees");
                   if (key == "speed") read_number(f, p, diag, d.speed, 0.0f, 60.0f, " of m/s");
                   if (key == "gusts") read_number(f, p, diag, d.gusts, 0.0f, 1.0f, "");
                   if (key == "gust_size") read_number(f, p, diag, d.gust_size, 5.0f, 1000.0f, " of metres");
                   if (key == "turbulence") read_number(f, p, diag, d.turbulence, 0.0f, 1.0f, "");
                   if (key == "updraft") read_number(f, p, diag, d.updraft, -20.0f, 20.0f, " of m/s");
               });
    for (auto [other, existing, id] : scene.registry().view<const Wind, const EntityId>().each()) {
        (void)other;
        (void)existing;
        diag.warn(path, std::format("a scene has one wind and entity \"{}\" already has it; this one is ignored", id.value));
        return;
    }
    scene.registry().emplace<Wind>(e, w);
}

// ---- Clouds and weather (Phase 9c) -------------------------------------------------------------

void read_clouds(const Value& v, std::string_view path, Diagnostics& diag, Scene& scene, entt::entity e) {
    if (!expect_object(v, path, diag)) return;
    Clouds c;
    clouds::CloudsDesc& d = c.desc;
    each_field(v, path,
               {"coverage", "density", "type", "bottom", "top", "speed", "size", "evolution", "darkness", "shadows",
                "shadow_strength", "quality"},
               diag, [&](const std::string& key, const Value& f, const std::string& p) {
                   if (key == "coverage") read_number(f, p, diag, d.coverage, 0.0f, 1.0f, "");
                   if (key == "density") read_number(f, p, diag, d.density, 0.1f, 4.0f, "");
                   if (key == "type") read_number(f, p, diag, d.type, 0.0f, 1.0f, "");
                   if (key == "bottom") read_number(f, p, diag, d.bottom, 0.0f, 20000.0f, " of metres");
                   if (key == "top") read_number(f, p, diag, d.top, 100.0f, 30000.0f, " of metres");
                   if (key == "speed") read_number(f, p, diag, d.speed, 0.0f, 10.0f, "");
                   if (key == "size") read_number(f, p, diag, d.size, 0.25f, 4.0f, "");
                   if (key == "evolution") read_number(f, p, diag, d.evolution, 0.0f, 4.0f, "");
                   if (key == "darkness") read_number(f, p, diag, d.darkness, 0.0f, 1.0f, "");
                   if (key == "shadows") read_bool(f, p, diag, d.shadows);
                   if (key == "shadow_strength") read_number(f, p, diag, d.shadow_strength, 0.0f, 1.0f, "");
                   if (key == "quality") {
                       const std::string t = f.is_string() ? f.get<std::string>() : std::string();
                       if (t == "low") {
                           d.quality = clouds::Quality::Low;
                       } else if (t == "medium") {
                           d.quality = clouds::Quality::Medium;
                       } else if (t == "high") {
                           d.quality = clouds::Quality::High;
                       } else {
                           diag.error(p, std::format("expected \"low\", \"medium\" or \"high\", got {}; using \"medium\"",
                                                     got(f)));
                       }
                   }
               });
    if (d.top < d.bottom + 100.0f) {
        diag.error(json::join(path, "top"), std::format("must be at least 100 m above \"bottom\" ({}); using {}",
                                                        json::tidy(d.bottom), json::tidy(d.bottom + 1000.0f)));
        d.top = d.bottom + 1000.0f;
    }
    for (auto [other, existing, id] : scene.registry().view<const Clouds, const EntityId>().each()) {
        (void)other;
        (void)existing;
        diag.warn(path, std::format("a scene has one cloud layer and entity \"{}\" already has it; this one is ignored",
                                    id.value));
        return;
    }
    scene.registry().emplace<Clouds>(e, c);
}

void read_weather(const Value& v, std::string_view path, Diagnostics& diag, Scene& scene, entt::entity e) {
    if (!expect_object(v, path, diag)) return;
    Weather w;
    weather::WeatherDesc& d = w.desc;
    // The fixed keys, then every blended parameter as a starting value.
    for (auto it = v.begin(); it != v.end(); ++it) {
        const std::string& key = it.key();
        const Value& f = it.value();
        const std::string p = json::join(path, key);
        if (key == "state") {
            const std::string s = f.is_string() ? f.get<std::string>() : std::string();
            if (const std::optional<weather::State> st = weather::parse_state(s)) {
                d.state = *st;
            } else {
                diag.error(p, std::format("expected one of {}, got {}; using \"clear\"", weather::state_names(), got(f)));
            }
        } else if (key == "drive_wind") {
            read_bool(f, p, diag, d.drive_wind);
        } else if (key == "wetness") {
            read_number(f, p, diag, d.wetness, 0.0f, 1.0f, "");
        } else if (key == "snow_cover") {
            read_number(f, p, diag, d.snow_cover, 0.0f, 1.0f, "");
        } else if (key == "seed") {
            read_uint(f, p, diag, d.seed, 0u, 0xFFFFFFFFu);
        } else if (key == "thunder") {
            if (f.is_string()) {
                w.thunder = f.get<std::string>();
            } else {
                diag.error(p, std::format("expected a sound file path, got {}; no thunder", got(f)));
            }
        } else if (key == "thunder_volume") {
            read_number(f, p, diag, w.thunder_volume, 0.0f, 4.0f, "");
        } else if (const std::optional<weather::Param> param = weather::parse_param(key)) {
            const auto i = static_cast<std::size_t>(*param);
            const weather::ParamInfo& info = weather::params()[i];
            float value = weather::preset(d.state)[i];
            if (read_number(f, p, diag, value, info.min, info.max, "")) {
                d.has_override[i] = true;
                d.overrides[i] = value;
            }
        } else {
            diag.warn(p, std::format("unknown key \"{}\" (state, drive_wind, wetness, snow_cover, seed, thunder, thunder_volume, {}); ignored",
                                     key, weather::param_names()));
        }
    }
    for (auto [other, existing, id] : scene.registry().view<const Weather, const EntityId>().each()) {
        (void)other;
        (void)existing;
        diag.warn(path, std::format("a scene has one weather and entity \"{}\" already has it; this one is ignored",
                                    id.value));
        return;
    }
    scene.registry().emplace<Weather>(e, w);
}

// ---- Light probes (Phase 10a) ----------------------------------------------------------------

// A box size: three numbers >= 0 (all zero = automatic where allowed).
bool read_size(const Value& v, std::string_view path, Diagnostics& diag, glm::vec3& out, float min, float max) {
    glm::vec3 s(0.0f);
    if (!read_vec3(v, path, diag, s)) return false;
    if (glm::any(glm::lessThan(s, glm::vec3(min))) || glm::any(glm::greaterThan(s, glm::vec3(max)))) {
        diag.error(path, std::format("expected sizes in [{}, {}] metres, got [{}, {}, {}]; using the default", min, max,
                                     json::tidy(s.x), json::tidy(s.y), json::tidy(s.z)));
        return false;
    }
    out = s;
    return true;
}

void read_light_probes(const Value& v, std::string_view path, Diagnostics& diag, Scene& scene, entt::entity e) {
    if (!expect_object(v, path, diag)) return;
    LightProbes c;
    probes::LightProbeVolumeDesc& d = c.desc;
    each_field(v, path,
               {"size", "spacing", "max_probes", "rays_per_probe", "probes_per_frame", "hysteresis", "intensity", "bias",
                "bounce", "relocate", "classify", "priority", "follow"},
               diag, [&](const std::string& key, const Value& f, const std::string& p) {
                   if (key == "size") read_size(f, p, diag, d.size, 0.0f, 10000.0f);
                   if (key == "spacing") {
                       if (f.is_number()) {
                           float s = d.spacing.x;
                           if (read_number(f, p, diag, s, 0.1f, 100.0f, " of metres")) d.spacing = glm::vec3(s);
                       } else {
                           read_size(f, p, diag, d.spacing, 0.1f, 100.0f);
                       }
                   }
                   if (key == "max_probes") read_uint(f, p, diag, d.max_probes, 8u, probes::kMaxProbes);
                   if (key == "rays_per_probe") {
                       if (read_uint(f, p, diag, d.rays_per_probe, probes::kMinRaysPerProbe, probes::kMaxRaysPerProbe) &&
                           d.rays_per_probe % 32 != 0) {
                           d.rays_per_probe = (d.rays_per_probe + 31) / 32 * 32;
                           diag.warn(p, std::format("rays_per_probe is rounded up to a multiple of 32: {}",
                                                    d.rays_per_probe));
                       }
                   }
                   if (key == "probes_per_frame") read_uint(f, p, diag, d.probes_per_frame, 0u, probes::kMaxProbes);
                   if (key == "hysteresis") read_number(f, p, diag, d.hysteresis, 0.0f, 0.995f, "");
                   if (key == "intensity") read_number(f, p, diag, d.intensity, 0.0f, 16.0f, "");
                   if (key == "bias") read_number(f, p, diag, d.bias, 0.0f, 2.0f, "");
                   if (key == "bounce") read_number(f, p, diag, d.bounce, 0.0f, 1.0f, "");
                   if (key == "relocate") read_bool(f, p, diag, d.relocate);
                   if (key == "classify") read_bool(f, p, diag, d.classify);
                   if (key == "priority") {
                       if (!f.is_number_integer() || f.get<std::int64_t>() < -1000 || f.get<std::int64_t>() > 1000) {
                           diag.error(p, std::format("expected a whole number in [-1000, 1000], got {}; using the "
                                                     "default {}",
                                                     got(f), d.priority));
                       } else {
                           d.priority = static_cast<std::int32_t>(f.get<std::int64_t>());
                       }
                   }
                   if (key == "follow") read_string(f, p, diag, d.follow, "camera");
               });
    std::size_t volumes = 0;
    for (auto [other, existing] : scene.registry().view<const LightProbes>().each()) {
        (void)other;
        (void)existing;
        ++volumes;
    }
    if (volumes >= probes::kMaxProbeVolumes) {
        diag.warn(path, std::format("a scene has at most {} light probe volumes; this one is ignored",
                                    probes::kMaxProbeVolumes));
        return;
    }
    scene.registry().emplace<LightProbes>(e, c);
}

void read_lightmaps(const Value& v, std::string_view path, Diagnostics& diag, Scene& scene, entt::entity e) {
    if (!expect_object(v, path, diag)) return;
    Lightmaps c;
    lightmap::LightmapSettings& s = c.settings;
    each_field(v, path,
               {"enabled", "path", "mode", "intensity", "directional", "bake_probes", "texels_per_unit",
                "terrain_texels_per_unit", "samples", "bounces"},
               diag, [&](const std::string& key, const Value& f, const std::string& p) {
                   if (key == "enabled") read_bool(f, p, diag, s.enabled);
                   if (key == "path") {
                       std::string folder;
                       if (read_string(f, p, diag, folder, "baked/main")) {
                           if (folder.empty() || folder.front() == '/' || folder.find("..") != std::string::npos) {
                               diag.error(p, "must be a folder inside the game, e.g. \"baked/main\"; using the default");
                           } else {
                               s.path = folder;
                           }
                       }
                   }
                   if (key == "mode") {
                       if (f.is_string() && (f.get<std::string>() == "indirect" || f.get<std::string>() == "full")) {
                           s.mode = f.get<std::string>() == "full" ? lightmap::Mode::Full : lightmap::Mode::Indirect;
                       } else {
                           diag.error(p, "must be \"indirect\" or \"full\"; using \"indirect\"");
                       }
                   }
                   if (key == "intensity") read_number(f, p, diag, s.intensity, 0.0f, 16.0f, "");
                   if (key == "directional") read_bool(f, p, diag, s.directional);
                   if (key == "bake_probes") read_bool(f, p, diag, s.bake_probes);
                   if (key == "texels_per_unit") read_number(f, p, diag, s.texels_per_unit, 0.0f, 256.0f, " per metre");
                   if (key == "terrain_texels_per_unit") {
                       read_number(f, p, diag, s.terrain_texels_per_unit, 0.0f, 16.0f, " per metre");
                   }
                   if (key == "samples") read_uint(f, p, diag, s.samples, 0u, 65536u);
                   if (key == "bounces") read_uint(f, p, diag, s.bounces, 0u, 16u);
               });
    for (auto [other, existing, id] : scene.registry().view<const Lightmaps, const EntityId>().each()) {
        (void)other;
        (void)existing;
        diag.warn(path, std::format("a scene has one lightmaps component and entity \"{}\" already has it; this one "
                                    "is ignored",
                                    id.value));
        return;
    }
    scene.registry().emplace<Lightmaps>(e, c);
}

void read_destructible(const Value& v, std::string_view path, Diagnostics& diag, Scene& scene, entt::entity e) {
    Destructible c;
    fracture::DestructibleDesc& d = c.desc;
    if (v.is_boolean()) {
        if (!v.get<bool>()) return;  // false: not destructible
    } else {
        if (!expect_object(v, path, diag)) return;
        each_field(v, path,
                   {"chunks", "seed", "strength", "debris_lifetime", "debris_mass", "interior_material", "effect",
                    "fracture_children", "impact_fracture", "impact_radius", "impact_share"},
                   diag, [&](const std::string& key, const Value& f, const std::string& p) {
                       if (key == "chunks") read_uint(f, p, diag, d.chunks, fracture::kMinChunks, fracture::kMaxChunks);
                       if (key == "seed") read_uint(f, p, diag, d.seed, 0u, 4294967295u);
                       if (key == "strength") read_number(f, p, diag, d.strength, 0.0f, 1.0e6f, " of N*s (0 = only scripts break it)");
                       if (key == "debris_lifetime") read_number(f, p, diag, d.debris_lifetime, 0.0f, 3600.0f, " of seconds (0 = forever)");
                       if (key == "debris_mass") read_number(f, p, diag, d.debris_mass, 0.0f, 1.0e6f, " of kg (0 = automatic)");
                       if (key == "interior_material" || key == "effect") {
                           std::string& target = key == "effect" ? d.effect : d.interior_material;
                           if (f.is_string()) {
                               target = f.get<std::string>();  // "" = none / automatic
                           } else {
                               diag.error(p, std::format("expected a string, got {}; using the default \"{}\"", got(f), target));
                           }
                       }
                       if (key == "fracture_children") read_bool(f, p, diag, d.fracture_children);
                       if (key == "impact_fracture") read_bool(f, p, diag, d.impact_fracture);
                       if (key == "impact_radius") read_number(f, p, diag, d.impact_radius, 0.0f, 1.0e4f, " of metres (0 = automatic)");
                       if (key == "impact_share") read_number(f, p, diag, d.impact_share, 0.0f, 1.0f, "");
                   });
    }
    scene.registry().emplace<Destructible>(e, std::move(c));
}

void read_reflection_probe(const Value& v, std::string_view path, Diagnostics& diag, Scene& scene, entt::entity e) {
    if (!expect_object(v, path, diag)) return;
    ReflectionProbe c;
    probes::ReflectionProbeDesc& d = c.desc;
    each_field(v, path, {"size", "fade", "priority", "intensity", "parallax"}, diag,
               [&](const std::string& key, const Value& f, const std::string& p) {
                   if (key == "size") read_size(f, p, diag, d.size, 0.1f, 10000.0f);
                   if (key == "fade") read_number(f, p, diag, d.fade, 0.0f, 1000.0f, " of metres");
                   if (key == "priority") {
                       if (!f.is_number_integer() || f.get<std::int64_t>() < -1000 || f.get<std::int64_t>() > 1000) {
                           diag.error(p, std::format("expected a whole number in [-1000, 1000], got {}; using the "
                                                     "default {}",
                                                     got(f), d.priority));
                       } else {
                           d.priority = static_cast<std::int32_t>(f.get<std::int64_t>());
                       }
                   }
                   if (key == "intensity") read_number(f, p, diag, d.intensity, 0.0f, 16.0f, "");
                   if (key == "parallax") read_bool(f, p, diag, d.parallax);
               });
    const auto existing = scene.registry().view<const ReflectionProbe>();
    if (existing.size() >= probes::kMaxReflectionProbes) {
        diag.warn(path, std::format("a scene uses at most {} reflection probes; this one is ignored",
                                    probes::kMaxReflectionProbes));
        return;
    }
    scene.registry().emplace<ReflectionProbe>(e, c);
}

// ---- Fluid (Phase 9d) -------------------------------------------------------------------------

bool read_fluid_box(const Value& v, std::string_view path, Diagnostics& diag, glm::vec3& min, glm::vec3& max) {
    if (!expect_object(v, path, diag)) return false;
    bool has_min = false, has_max = false;
    each_field(v, path, {"min", "max"}, diag, [&](const std::string& key, const Value& f, const std::string& p) {
        if (key == "min") has_min = read_vec3(f, p, diag, min);
        if (key == "max") has_max = read_vec3(f, p, diag, max);
    });
    if (!has_min || !has_max) {
        diag.error(path, "needs \"min\" and \"max\" corners such as [-1, 0, -1] and [1, 1, 1]");
        return false;
    }
    if (!(max.x > min.x && max.y > min.y && max.z > min.z)) {
        diag.error(path, "\"max\" must be greater than \"min\" on every axis");
        return false;
    }
    return true;
}

bool read_fluid_color(const Value& v, std::string_view path, Diagnostics& diag, glm::vec3& out) {
    glm::vec3 c = out;
    if (!read_vec3(v, path, diag, c)) return false;
    if (!(c.x > 0.0f && c.y > 0.0f && c.z > 0.0f && c.x <= 1.0f && c.y <= 1.0f && c.z <= 1.0f)) {
        diag.error(path, "color components must be in (0, 1]; using the default");
        return false;
    }
    out = c;
    return true;
}

template <typename T, typename ReadFn>
void read_fluid_list(const Value& f, std::string_view p, Diagnostics& diag, std::vector<T>& out, std::size_t max,
                     std::string_view what, ReadFn&& read) {
    if (!f.is_array()) {
        diag.error(p, std::format("expected a list of {}s [ {{ ... }}, ... ], got {}", what, got(f)));
        return;
    }
    for (std::size_t i = 0; i < f.size(); ++i) {
        const std::string q = std::format("{}[{}]", p, i);
        if (!f[i].is_object()) {
            diag.error(q, std::format("expected an object {{ ... }}, got {}; {} skipped", got(f[i]), what));
            continue;
        }
        if (out.size() >= max) {
            diag.error(q, std::format("at most {} {}s; {} skipped", max, what, what));
            continue;
        }
        T item;
        if (read(f[i], q, item)) out.push_back(std::move(item));
    }
}

void read_fluid(const Value& v, std::string_view path, Diagnostics& diag, Scene& scene, entt::entity e) {
    if (!expect_object(v, path, diag)) return;
    Fluid fc;
    fluid::FluidDesc& d = fc.desc;
    fluid::FluidLook& l = d.look;
    each_field(
        v, path,
        {"bounds", "container", "particle_radius", "max_particles", "substeps", "iterations", "viscosity", "vorticity",
         "cohesion", "friction", "gravity", "density", "coupling", "collide_terrain", "collide_bodies", "color",
         "clarity", "scatter", "foam", "refraction", "smoothing", "anisotropic", "half_resolution", "buoyancy",
         "emitters", "blocks", "drains"},
        diag, [&](const std::string& key, const Value& f, const std::string& p) {
            if (key == "bounds") {
                glm::vec3 lo = d.bounds_min, hi = d.bounds_max;
                if (read_fluid_box(f, p, diag, lo, hi)) {
                    d.bounds_min = lo;
                    d.bounds_max = hi;
                }
            }
            if (key == "container") {
                const std::string t = f.is_string() ? f.get<std::string>() : std::string();
                if (t == "box") {
                    d.container = fluid::Container::Box;
                } else if (t == "open") {
                    d.container = fluid::Container::Open;
                } else {
                    diag.error(p, std::format("expected \"box\" or \"open\", got {}; using \"box\"", got(f)));
                }
            }
            if (key == "particle_radius") read_number(f, p, diag, d.particle_radius, 0.005f, 0.25f, " of metres");
            if (key == "max_particles") read_uint(f, p, diag, d.max_particles, fluid::kMinParticles, fluid::kMaxParticles);
            if (key == "substeps") read_uint(f, p, diag, d.substeps, 1u, 4u);
            if (key == "iterations") read_uint(f, p, diag, d.iterations, 1u, 6u);
            if (key == "viscosity") read_number(f, p, diag, d.viscosity, 0.0f, 0.5f, "");
            if (key == "vorticity") read_number(f, p, diag, d.vorticity, 0.0f, 2.0f, "");
            if (key == "cohesion") read_number(f, p, diag, d.cohesion, 0.0f, 1.0f, "");
            if (key == "friction") read_number(f, p, diag, d.friction, 0.0f, 1.0f, "");
            if (key == "gravity") read_vec3(f, p, diag, d.gravity);
            if (key == "density") read_number(f, p, diag, d.density, 100.0f, 20000.0f, " of kg/m^3");
            if (key == "coupling") read_number(f, p, diag, d.coupling, 0.0f, 4.0f, "");
            if (key == "collide_terrain") read_bool(f, p, diag, d.collide_terrain);
            if (key == "collide_bodies") read_bool(f, p, diag, d.collide_bodies);
            if (key == "color") read_fluid_color(f, p, diag, l.color);
            if (key == "clarity") read_number(f, p, diag, l.clarity, 0.05f, 20.0f, " of metres");
            if (key == "scatter") read_color(f, p, diag, l.scatter);
            if (key == "foam") read_number(f, p, diag, l.foam, 0.0f, 1.0f, "");
            if (key == "refraction") read_number(f, p, diag, l.refraction, 0.0f, 2.0f, "");
            if (key == "smoothing") read_number(f, p, diag, l.smoothing, 0.25f, 3.0f, " of particle radii");
            if (key == "anisotropic") read_bool(f, p, diag, l.anisotropic);
            if (key == "half_resolution") read_bool(f, p, diag, l.half_resolution);
            if (key == "buoyancy") {
                const std::string t = f.is_string() ? f.get<std::string>() : std::string();
                if (t == "volume") {
                    d.buoyancy = fluid::Buoyancy::Volume;
                } else if (t == "surface") {
                    d.buoyancy = fluid::Buoyancy::Surface;
                } else {
                    diag.error(p, std::format("expected \"volume\" or \"surface\", got {}; using \"volume\"", got(f)));
                }
            }
            if (key == "emitters") {
                read_fluid_list(f, p, diag, d.emitters, fluid::kMaxEmitters, "emitter",
                                [&](const Value& o, const std::string& q, fluid::Emitter& em) {
                                    bool ok = true;
                                    each_field(o, q, {"name", "position", "direction", "radius", "speed", "rate", "enabled"},
                                               diag, [&](const std::string& k, const Value& g, const std::string& r) {
                                                   if (k == "name") read_string(g, r, diag, em.name, "tap");
                                                   if (k == "position") read_vec3(g, r, diag, em.position);
                                                   if (k == "direction") {
                                                       glm::vec3 dir(0.0f);
                                                       if (read_vec3(g, r, diag, dir)) {
                                                           const float len = glm::length(dir);
                                                           if (!(len > 1e-6f)) {
                                                               diag.error(r, "the direction must not be zero; emitter skipped");
                                                               ok = false;
                                                           } else {
                                                               em.direction = dir / len;
                                                           }
                                                       }
                                                   }
                                                   if (k == "radius") read_number(g, r, diag, em.radius, 0.005f, 2.0f, " of metres");
                                                   if (k == "speed") read_number(g, r, diag, em.speed, 0.05f, 30.0f, " of m/s");
                                                   if (k == "rate") read_number(g, r, diag, em.rate, 0.0f, 1.0e7f, " of particles per second");
                                                   if (k == "enabled") read_bool(g, r, diag, em.enabled);
                                               });
                                    return ok;
                                });
            }
            if (key == "blocks") {
                read_fluid_list(f, p, diag, d.blocks, fluid::kMaxBlocks, "block",
                                [&](const Value& o, const std::string& q, fluid::Block& b) {
                                    bool has_min = false, has_max = false;
                                    each_field(o, q, {"min", "max", "velocity"}, diag,
                                               [&](const std::string& k, const Value& g, const std::string& r) {
                                                   if (k == "min") has_min = read_vec3(g, r, diag, b.min);
                                                   if (k == "max") has_max = read_vec3(g, r, diag, b.max);
                                                   if (k == "velocity") read_vec3(g, r, diag, b.velocity);
                                               });
                                    if (!has_min || !has_max || !(b.max.x > b.min.x && b.max.y > b.min.y && b.max.z > b.min.z)) {
                                        diag.error(q, "a block needs \"min\" and \"max\" corners with max > min on every "
                                                      "axis; block skipped");
                                        return false;
                                    }
                                    return true;
                                });
            }
            if (key == "drains") {
                read_fluid_list(f, p, diag, d.drains, fluid::kMaxDrains, "drain",
                                [&](const Value& o, const std::string& q, fluid::Drain& b) {
                                    bool has_min = false, has_max = false;
                                    each_field(o, q, {"min", "max", "enabled"}, diag,
                                               [&](const std::string& k, const Value& g, const std::string& r) {
                                                   if (k == "min") has_min = read_vec3(g, r, diag, b.min);
                                                   if (k == "max") has_max = read_vec3(g, r, diag, b.max);
                                                   if (k == "enabled") read_bool(g, r, diag, b.enabled);
                                               });
                                    if (!has_min || !has_max || !(b.max.x > b.min.x && b.max.y > b.min.y && b.max.z > b.min.z)) {
                                        diag.error(q, "a drain needs \"min\" and \"max\" corners with max > min on every "
                                                      "axis; drain skipped");
                                        return false;
                                    }
                                    return true;
                                });
            }
        });
    std::string error;
    if (!fluid::validate(d, error)) {
        diag.error(path, std::format("{}; fluid skipped", error));
        return;
    }
    for (auto [other, existing, id] : scene.registry().view<const Fluid, const EntityId>().each()) {
        (void)other;
        (void)existing;
        diag.warn(path, std::format("a scene has one fluid and entity \"{}\" already has it; this one is ignored",
                                    id.value));
        return;
    }
    scene.registry().emplace<Fluid>(e, std::move(fc));
}

// [min, max] pair of numbers within [lo, hi].
bool read_range(const Value& v, std::string_view path, Diagnostics& diag, glm::vec2& out, float lo, float hi,
                std::string_view unit) {
    bool ok = v.is_array() && v.size() == 2;
    if (ok) {
        for (const Value& x : v) ok = ok && x.is_number() && std::isfinite(x.get<double>());
    }
    if (!ok) {
        diag.error(path, std::format("expected [min, max] (two numbers{}), got {}; using the default", unit, got(v)));
        return false;
    }
    const float a = v[0].get<float>(), b = v[1].get<float>();
    if (a > b || a < lo || b > hi) {
        diag.error(path, std::format("expected [min, max] with {} <= min <= max <= {}{}, got [{}, {}]; using the default",
                                     lo, hi, unit, a, b));
        return false;
    }
    out = glm::vec2(a, b);
    return true;
}

// "on": ["grass", "dirt"]: terrain material layers.
bool read_surfaces(const Value& v, std::string_view path, Diagnostics& diag, std::uint32_t& out) {
    if (!v.is_array() || v.empty()) {
        diag.error(path, std::format("expected a list of terrain layers such as [\"grass\", \"dirt\"] (grass, dirt, "
                                     "rock, snow), got {}; using the default",
                                     got(v)));
        return false;
    }
    std::uint32_t mask = 0;
    for (const Value& x : v) {
        const std::uint32_t bit = x.is_string() ? vegetation::surface_from_name(x.get<std::string>()) : 0u;
        if (bit == 0) {
            diag.error(path, std::format("unknown terrain layer {}: expected \"grass\", \"dirt\", \"rock\" or \"snow\"; "
                                         "using the default",
                                         got(x)));
            return false;
        }
        mask |= bit;
    }
    out = mask;
    return true;
}

void read_grass(const Value& v, std::string_view path, Diagnostics& diag, vegetation::GrassDesc& g) {
    if (v.is_boolean()) {
        g.enabled = v.get<bool>();
        return;
    }
    if (!expect_object(v, path, diag)) return;
    g.enabled = true;
    each_field(v, path,
               {"enabled", "density", "height", "height_variation", "width", "distance", "shadow_distance", "bend",
                "sway", "color", "tip_color", "on", "max_slope", "height_range", "water_margin"},
               diag, [&](const std::string& key, const Value& f, const std::string& p) {
                   if (key == "enabled") read_bool(f, p, diag, g.enabled);
                   if (key == "density") read_number(f, p, diag, g.density, 1.0f, 200.0f, " of blades per square metre");
                   if (key == "height") read_number(f, p, diag, g.height, 0.05f, 2.0f, " of metres");
                   if (key == "height_variation") read_number(f, p, diag, g.height_variation, 0.0f, 1.0f, "");
                   if (key == "width") read_number(f, p, diag, g.width, 0.005f, 0.3f, " of metres");
                   if (key == "distance") read_number(f, p, diag, g.distance, 10.0f, 250.0f, " of metres");
                   if (key == "shadow_distance") read_number(f, p, diag, g.shadow_distance, 0.0f, 100.0f, " of metres");
                   if (key == "bend") read_number(f, p, diag, g.bend, 0.0f, 1.0f, "");
                   if (key == "sway") read_number(f, p, diag, g.sway, 0.0f, 3.0f, "");
                   if (key == "color") read_color(f, p, diag, g.color);
                   if (key == "tip_color") read_color(f, p, diag, g.tip_color);
                   if (key == "on") read_surfaces(f, p, diag, g.surfaces);
                   if (key == "max_slope") read_number(f, p, diag, g.max_slope, 0.0f, 90.0f, " of degrees");
                   if (key == "height_range") {
                       glm::vec2 r(g.min_height, g.max_height);
                       if (read_range(f, p, diag, r, -1.0e9f, 1.0e9f, " of metres")) {
                           g.min_height = r.x;
                           g.max_height = r.y;
                       }
                   }
                   if (key == "water_margin") read_number(f, p, diag, g.water_margin, -100.0f, 100.0f, " of metres");
               });
}

void read_impostor(const Value& v, std::string_view path, Diagnostics& diag, vegetation::ImpostorDesc& im) {
    if (v.is_boolean()) {
        im.enabled = v.get<bool>();
        return;
    }
    if (!expect_object(v, path, diag)) return;
    each_field(v, path, {"enabled", "distance", "frames", "resolution", "hemisphere"}, diag,
               [&](const std::string& key, const Value& f, const std::string& p) {
                   if (key == "enabled") read_bool(f, p, diag, im.enabled);
                   if (key == "distance") read_number(f, p, diag, im.distance, 0.0f, 100000.0f, " of metres (0 = automatic)");
                   if (key == "frames") read_uint(f, p, diag, im.frames, 4u, 16u);
                   if (key == "resolution") {
                       std::uint32_t r = im.resolution;
                       if (read_uint(f, p, diag, r, 32u, 512u)) {
                           if ((r & (r - 1)) == 0) {
                               im.resolution = r;
                           } else {
                               diag.error(p, std::format("must be a power of two (32, 64, 128, 256 or 512), got {}; using {}",
                                                         r, im.resolution));
                           }
                       }
                   }
                   if (key == "hemisphere") read_bool(f, p, diag, im.hemisphere);
               });
}

void read_trunk_collider(const Value& v, std::string_view path, Diagnostics& diag, vegetation::TrunkCollider& c) {
    if (v.is_boolean() && !v.get<bool>()) {
        c = {};
        return;
    }
    if (!expect_object(v, path, diag)) return;
    each_field(v, path, {"radius", "height"}, diag, [&](const std::string& key, const Value& f, const std::string& p) {
        if (key == "radius") read_number(f, p, diag, c.radius, 0.0f, 1000.0f, " of model units (0 = no collider)");
        if (key == "height") read_number(f, p, diag, c.height, 0.0f, 10000.0f, " of model units (0 = 8 x radius)");
    });
}

void read_model_layer(const Value& v, std::string_view path, Diagnostics& diag, vegetation::ModelLayer& l) {
    each_field(v, path,
               {"name", "model", "density", "spacing", "scale", "slope", "height", "on", "water_margin", "cluster",
                "cluster_size", "align", "sink", "sway", "casts_shadows", "max_distance", "lod_bias", "impostor", "collider", "seed"},
               diag, [&](const std::string& key, const Value& f, const std::string& p) {
                   if (key == "name") read_string(f, p, diag, l.name, "pines");
                   if (key == "model") read_game_path(f, p, diag, l.model, "assets/trees/pine.gltf");
                   if (key == "density") read_number(f, p, diag, l.density, 0.0f, 10.0f, " of instances per square metre");
                   if (key == "spacing") read_number(f, p, diag, l.spacing, 0.0f, 1000.0f, " of metres");
                   if (key == "scale") {
                       if (f.is_number()) {
                           float s = l.scale.x;
                           if (read_number(f, p, diag, s, 0.01f, 100.0f, "")) l.scale = glm::vec2(s);
                       } else {
                           read_range(f, p, diag, l.scale, 0.01f, 100.0f, "");
                       }
                   }
                   if (key == "slope") read_range(f, p, diag, l.slope, 0.0f, 90.0f, " of degrees");
                   if (key == "height") read_range(f, p, diag, l.height, -1.0e9f, 1.0e9f, " of metres");
                   if (key == "on") read_surfaces(f, p, diag, l.surfaces);
                   if (key == "water_margin") read_number(f, p, diag, l.water_margin, -100.0f, 100.0f, " of metres");
                   if (key == "cluster") read_number(f, p, diag, l.cluster, 0.0f, 1.0f, "");
                   if (key == "cluster_size") read_number(f, p, diag, l.cluster_size, 1.0f, 10000.0f, " of metres");
                   if (key == "align") read_number(f, p, diag, l.align, 0.0f, 1.0f, "");
                   if (key == "sink") read_number(f, p, diag, l.sink, -10.0f, 10.0f, " of metres");
                   if (key == "sway") read_number(f, p, diag, l.sway, 0.0f, 3.0f, "");
                   if (key == "casts_shadows") read_bool(f, p, diag, l.casts_shadows);
                   if (key == "max_distance") read_number(f, p, diag, l.max_distance, 0.0f, 100000.0f, " of metres (0 = no limit)");
                   if (key == "lod_bias") read_number(f, p, diag, l.lod_bias, -4.0f, 4.0f, "");
                   if (key == "impostor") read_impostor(f, p, diag, l.impostor);
                   if (key == "collider") read_trunk_collider(f, p, diag, l.collider);
                   if (key == "seed") read_uint(f, p, diag, l.seed, 0u, 0xFFFFFFFFu);
               });
}

void read_vegetation(const Value& v, std::string_view path, Diagnostics& diag, Scene& scene, entt::entity e) {
    if (!expect_object(v, path, diag)) return;
    Vegetation veg;
    vegetation::VegetationDesc& d = veg.desc;
    each_field(v, path, {"grass", "layers", "seed", "trunks"}, diag, [&](const std::string& key, const Value& f, const std::string& p) {
        if (key == "grass") read_grass(f, p, diag, d.grass);
        if (key == "trunks") {
            if (!expect_object(f, p, diag)) return;
            each_field(f, p, {"pool", "budget", "distance"}, diag, [&](const std::string& k, const Value& g, const std::string& q) {
                if (k == "pool") read_bool(g, q, diag, d.trunks.enabled);
                if (k == "budget") read_uint(g, q, diag, d.trunks.budget, 1u, 1024u);
                if (k == "distance") read_number(g, q, diag, d.trunks.distance, 1.0f, 1000.0f, " m");
            });
        }
        if (key == "seed") read_uint(f, p, diag, d.seed, 0u, 0xFFFFFFFFu);
        if (key == "layers") {
            if (!f.is_array()) {
                diag.error(p, std::format("expected a list of layers [ {{ \"model\": ... }}, ... ], got {}", got(f)));
                return;
            }
            for (std::size_t i = 0; i < f.size(); ++i) {
                const std::string q = std::format("{}[{}]", p, i);
                if (!f[i].is_object()) {
                    diag.error(q, std::format("expected an object {{ \"model\": ..., \"density\": ... }}, got {}; layer "
                                              "skipped",
                                              got(f[i])));
                    continue;
                }
                vegetation::ModelLayer l;
                read_model_layer(f[i], q, diag, l);
                if (l.model.empty()) {
                    diag.error(q, "a layer needs a \"model\" (a glTF file such as \"assets/trees/pine.gltf\"); layer skipped");
                    continue;
                }
                if (d.layers.size() >= vegetation::kMaxLayers) {
                    diag.error(q, std::format("at most {} layers; layer skipped", vegetation::kMaxLayers));
                    continue;
                }
                if (l.name.empty()) l.name = std::filesystem::path(l.model).stem().string();
                d.layers.push_back(std::move(l));
            }
        }
    });
    for (auto [other, existing, id] : scene.registry().view<const Vegetation, const EntityId>().each()) {
        (void)other;
        (void)existing;
        diag.warn(path, std::format("a scene has one vegetation component and entity \"{}\" already has it; this one is "
                                    "ignored",
                                    id.value));
        return;
    }
    scene.registry().emplace<Vegetation>(e, std::move(veg));
}

void read_buoyancy(const Value& v, std::string_view path, Diagnostics& diag, Scene& scene, entt::entity e) {
    if (!expect_object(v, path, diag)) return;
    Buoyancy b;
    each_field(v, path, {"water_density", "volume", "drag", "angular_drag", "samples"}, diag,
               [&](const std::string& key, const Value& f, const std::string& p) {
                   if (key == "water_density") read_number(f, p, diag, b.water_density, 1.0f, 20000.0f, " of kg/m^3");
                   if (key == "volume") read_number(f, p, diag, b.volume, 0.0f, 1.0e6f, " of m^3 (0 = the collider's)");
                   if (key == "drag") read_number(f, p, diag, b.drag, 0.0f, 100.0f, " per second");
                   if (key == "angular_drag") read_number(f, p, diag, b.angular_drag, 0.0f, 100.0f, " per second");
                   if (key == "samples") read_uint(f, p, diag, b.samples, 1u, 4u);
               });
    scene.registry().emplace<Buoyancy>(e, b);
}

void read_animator(const Value& v, std::string_view path, Diagnostics& diag, Scene& scene, entt::entity e) {
    if (!expect_object(v, path, diag)) return;
    Animator a;
    each_field(v, path, {"clip", "speed", "loop", "play_on_start", "state_machine", "parameters", "root_motion", "ik"}, diag,
               [&](const std::string& key, const Value& f, const std::string& p) {
                   if (key == "clip") {
                       read_string(f, p, diag, a.clip, "Walk");
                   } else if (key == "speed") {
                       read_number(f, p, diag, a.speed, 0.0f, 100.0f);
                   } else if (key == "loop") {
                       read_bool(f, p, diag, a.loop);
                   } else if (key == "play_on_start") {
                       read_bool(f, p, diag, a.play_on_start);
                   } else if (key == "state_machine") {
                       if (f.is_object()) {
                           a.inline_graph = anim::parse_animation_graph(f, p, diag);
                           if (a.inline_graph) a.inline_graph_json = f.dump();
                       } else {
                           read_game_path(f, p, diag, a.state_machine, "animations/locomotion.json");
                       }
                   } else if (key == "root_motion") {
                       if (anim::parse_root_motion(f, p, diag, a.root_motion)) a.root_motion_json = f.dump();
                   } else if (key == "ik") {
                       if (anim::parse_ik(f, p, diag, a.ik)) a.ik_json = f.dump();
                   } else if (key == "parameters") {
                       if (!f.is_object()) {
                           diag.error(p, std::format("expected an object of starting values such as {{ \"speed\": 0, "
                                                     "\"grounded\": true }}, got {}; ignored",
                                                     got(f)));
                           return;
                       }
                       for (auto it = f.begin(); it != f.end(); ++it) {
                           if (it.value().is_boolean()) {
                               a.parameters.push_back({it.key(), it.value().get<bool>() ? 1.0f : 0.0f, true});
                           } else if (it.value().is_number() && std::isfinite(it.value().get<double>())) {
                               a.parameters.push_back({it.key(), it.value().get<float>(), false});
                           } else {
                               diag.error(json::join(p, it.key()),
                                          std::format("expected a number or true / false, got {}; ignored", got(it.value())));
                           }
                       }
                   }
               });
    const bool has_graph = a.inline_graph != nullptr || !a.state_machine.empty();
    if (has_graph && (v.contains("clip") || v.contains("loop"))) {
        diag.warn(path, "\"clip\" and \"loop\" are used only without a state machine (the state machine's start "
                        "state plays); ignored");
    }
    if (!has_graph && v.contains("parameters")) {
        diag.warn(json::join(path, "parameters"), "parameters belong to a state machine, and this animator has none; ignored");
    }
    scene.registry().emplace<Animator>(e, std::move(a));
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


// ---- Physics components -----------------------------------------------------------------

std::string layer_list() {
    std::string out;
    for (std::uint8_t i = 0; i < kPhysicsLayerCount; ++i) {
        out += std::format("{}\"{}\"", i == 0 ? "" : ", ", kPhysicsLayerNames[i]);
    }
    return out;
}

bool layer_from_value(const Value& v, std::uint8_t& out) {
    if (v.is_number_integer() && v.get<std::int64_t>() >= 0 && v.get<std::int64_t>() < kPhysicsLayerCount) {
        out = static_cast<std::uint8_t>(v.get<std::int64_t>());
        return true;
    }
    if (v.is_string()) {
        for (std::uint8_t i = 0; i < kPhysicsLayerCount; ++i) {
            if (v.get_ref<const std::string&>() == kPhysicsLayerNames[i]) {
                out = i;
                return true;
            }
        }
    }
    return false;
}

void read_layer(const Value& v, std::string_view path, Diagnostics& diag, std::uint8_t& out) {
    if (!layer_from_value(v, out)) {
        diag.error(path, std::format("expected a layer name ({}) or a number 0 to {}, got {}; using the default",
                                     layer_list(), kPhysicsLayerCount - 1, got(v)));
    }
}

void read_layer_mask(const Value& v, std::string_view path, Diagnostics& diag, std::uint8_t& out) {
    if (v.is_string() && v.get_ref<const std::string&>() == "all") {
        out = kPhysicsAllLayers;
        return;
    }
    if (!v.is_array()) {
        diag.error(path, std::format("expected a list of layers such as [\"default\", \"static\"] or \"all\", got {}; "
                                     "using all layers",
                                     got(v)));
        return;
    }
    std::uint8_t mask = 0;
    for (std::size_t i = 0; i < v.size(); ++i) {
        std::uint8_t layer = 0;
        if (!layer_from_value(v[i], layer)) {
            diag.error(std::format("{}[{}]", path, i),
                       std::format("expected a layer name ({}) or a number 0 to {}, got {}; skipped", layer_list(),
                                   kPhysicsLayerCount - 1, got(v[i])));
            continue;
        }
        mask = static_cast<std::uint8_t>(mask | (1u << layer));
    }
    out = mask;
}

// ["x", "z"] -> (true, false, true)
void read_axes(const Value& v, std::string_view path, Diagnostics& diag, glm::bvec3& out) {
    if (!v.is_array()) {
        diag.error(path, std::format("expected a list of axes such as [\"x\", \"z\"], got {}; nothing locked", got(v)));
        return;
    }
    glm::bvec3 axes(false);
    for (std::size_t i = 0; i < v.size(); ++i) {
        const std::string a = v[i].is_string() ? v[i].get<std::string>() : std::string();
        if (a == "x") {
            axes.x = true;
        } else if (a == "y") {
            axes.y = true;
        } else if (a == "z") {
            axes.z = true;
        } else {
            diag.error(std::format("{}[{}]", path, i),
                       std::format("expected \"x\", \"y\" or \"z\", got {}; skipped", got(v[i])));
        }
    }
    out = axes;
}

void read_rigid_body(const Value& v, std::string_view path, Diagnostics& diag, Scene& scene, entt::entity e) {
    if (!expect_object(v, path, diag)) return;
    RigidBody rb;
    each_field(v, path,
               {"type", "mass", "velocity", "angular_velocity", "linear_damping", "angular_damping", "gravity_scale",
                "lock_position", "lock_rotation", "continuous"},
               diag, [&](const std::string& key, const Value& f, const std::string& p) {
                   if (key == "type") {
                       const std::string t = f.is_string() ? f.get<std::string>() : std::string();
                       if (t == "dynamic") {
                           rb.type = RigidBodyType::Dynamic;
                       } else if (t == "kinematic") {
                           rb.type = RigidBodyType::Kinematic;
                       } else if (t == "static") {
                           rb.type = RigidBodyType::Static;
                       } else {
                           diag.error(p, std::format("expected \"dynamic\", \"kinematic\" or \"static\", got {}; using "
                                                     "\"dynamic\"",
                                                     got(f)));
                       }
                   }
                   if (key == "mass") read_number(f, p, diag, rb.mass, 1e-6f, 1e9f, " of kilograms (more than 0)");
                   if (key == "velocity") read_vec3(f, p, diag, rb.velocity);
                   if (key == "angular_velocity") read_vec3(f, p, diag, rb.angular_velocity);
                   if (key == "linear_damping") read_number(f, p, diag, rb.linear_damping, 0.0f, 1e3f);
                   if (key == "angular_damping") read_number(f, p, diag, rb.angular_damping, 0.0f, 1e3f);
                   if (key == "gravity_scale") read_number(f, p, diag, rb.gravity_scale, -1e3f, 1e3f);
                   if (key == "lock_position") read_axes(f, p, diag, rb.lock_position);
                   if (key == "lock_rotation") read_axes(f, p, diag, rb.lock_rotation);
                   if (key == "continuous") read_bool(f, p, diag, rb.continuous);
               });
    if (rb.type == RigidBodyType::Dynamic && glm::all(rb.lock_position) && glm::all(rb.lock_rotation)) {
        diag.error(json::join(path, "lock_rotation"), "every axis is locked; a body that cannot move should be "
                                                      "\"static\" or \"kinematic\"; nothing locked");
        rb.lock_position = rb.lock_rotation = glm::bvec3(false);
    }
    scene.registry().emplace<RigidBody>(e, rb);
}

void read_collider(const Value& v, std::string_view path, Diagnostics& diag, Scene& scene, entt::entity e) {
    if (!expect_object(v, path, diag)) return;
    Collider c;
    bool have_shape = false;
    each_field(v, path,
               {"shape", "size", "radius", "height", "points", "mesh", "offset", "rotation", "is_trigger", "material",
                "layer", "collides_with"},
               diag, [&](const std::string& key, const Value& f, const std::string& p) {
                   if (key == "shape") {
                       const std::string t = f.is_string() ? f.get<std::string>() : std::string();
                       have_shape = true;
                       if (t == "box") {
                           c.shape = ColliderShape::Box;
                       } else if (t == "sphere") {
                           c.shape = ColliderShape::Sphere;
                       } else if (t == "capsule") {
                           c.shape = ColliderShape::Capsule;
                       } else if (t == "convex_hull") {
                           c.shape = ColliderShape::ConvexHull;
                       } else if (t == "mesh") {
                           c.shape = ColliderShape::Mesh;
                           c.from_model = true;
                       } else {
                           have_shape = false;
                           diag.error(p, std::format("expected \"box\", \"sphere\", \"capsule\", \"convex_hull\" or "
                                                     "\"mesh\", got {}; using \"box\"",
                                                     got(f)));
                       }
                   }
                   if (key == "size") {
                       glm::vec3 size;
                       if (read_vec3(f, p, diag, size)) {
                           if (size.x > 0.0f && size.y > 0.0f && size.z > 0.0f) {
                               c.size = size;
                           } else {
                               diag.error(p, "every size must be more than 0; using [1, 1, 1]");
                           }
                       }
                   }
                   if (key == "radius") read_number(f, p, diag, c.radius, 1e-4f, 1e5f, " of metres (more than 0)");
                   if (key == "height") read_number(f, p, diag, c.height, 1e-4f, 1e5f, " of metres (more than 0)");
                   if (key == "points") {
                       if (!f.is_array()) {
                           diag.error(p, std::format("expected a list of points such as [[0, 0, 0], [1, 0, 0], ...], "
                                                     "got {}",
                                                     got(f)));
                       } else {
                           for (std::size_t i = 0; i < f.size(); ++i) {
                               glm::vec3 pt;
                               if (read_vec3(f[i], std::format("{}[{}]", p, i), diag, pt)) c.points.push_back(pt);
                           }
                       }
                   }
                   if (key == "mesh") read_bool(f, p, diag, c.from_model);
                   if (key == "offset") read_vec3(f, p, diag, c.offset);
                   if (key == "rotation") read_vec3(f, p, diag, c.rotation);
                   if (key == "is_trigger") read_bool(f, p, diag, c.is_trigger);
                   if (key == "material") {
                       if (!f.is_object()) {
                           diag.error(p, std::format("expected an object such as {{ \"friction\": 0.5, \"restitution\": "
                                                     "0 }}, got {}; using the defaults",
                                                     got(f)));
                       } else {
                           each_field(f, p, {"friction", "restitution"}, diag,
                                      [&](const std::string& k, const Value& m, const std::string& mp) {
                                          if (k == "friction") read_number(m, mp, diag, c.friction, 0.0f, 100.0f);
                                          if (k == "restitution") read_number(m, mp, diag, c.restitution, 0.0f, 1.0f);
                                      });
                       }
                   }
                   if (key == "layer") read_layer(f, p, diag, c.layer);
                   if (key == "collides_with") read_layer_mask(f, p, diag, c.collides_with);
               });
    if (c.from_model) {
        if (!have_shape) c.shape = ColliderShape::Mesh;
        if (c.shape != ColliderShape::Mesh && c.shape != ColliderShape::ConvexHull) {
            diag.error(json::join(path, "mesh"), "a model collider is a triangle mesh (\"shape\": \"mesh\") or its "
                                                 "convex hull (\"shape\": \"convex_hull\"); using the triangle mesh");
            c.shape = ColliderShape::Mesh;
        }
    } else if (c.shape == ColliderShape::ConvexHull && c.points.size() < 4) {
        diag.error(json::join(path, "points"),
                   std::format("a convex hull needs \"points\" (at least 4, not all in one plane) or \"mesh\": true for "
                               "the hull of the entity's model, got {} points; component skipped",
                               c.points.size()));
        return;
    }
    if (c.shape == ColliderShape::Capsule && c.height < 2.0f * c.radius) {
        diag.error(json::join(path, "height"),
                   std::format("a capsule's height ({}) includes both caps and must be at least twice the radius ({}); "
                               "using {}",
                               json::tidy(c.height), json::tidy(c.radius), json::tidy(2.0f * c.radius)));
        c.height = 2.0f * c.radius;
    }
    scene.registry().emplace<Collider>(e, std::move(c));
}

void read_character(const Value& v, std::string_view path, Diagnostics& diag, Scene& scene, entt::entity e) {
    if (!expect_object(v, path, diag)) return;
    CharacterController c;
    each_field(v, path, {"radius", "height", "step_height", "max_slope", "mass", "layer", "collides_with"}, diag,
               [&](const std::string& key, const Value& f, const std::string& p) {
                   if (key == "radius") read_number(f, p, diag, c.radius, 0.01f, 100.0f, " of metres");
                   if (key == "height") read_number(f, p, diag, c.height, 0.02f, 200.0f, " of metres");
                   if (key == "step_height") read_number(f, p, diag, c.step_height, 0.0f, 10.0f, " of metres");
                   if (key == "max_slope") read_number(f, p, diag, c.max_slope, 0.0f, 89.0f, " of degrees");
                   if (key == "mass") read_number(f, p, diag, c.mass, 1e-3f, 1e6f, " of kilograms");
                   if (key == "layer") read_layer(f, p, diag, c.layer);
                   if (key == "collides_with") read_layer_mask(f, p, diag, c.collides_with);
               });
    if (c.height < 2.0f * c.radius) {
        diag.error(json::join(path, "height"),
                   std::format("the height ({}) includes both caps and must be at least twice the radius ({}); using {}",
                               json::tidy(c.height), json::tidy(c.radius), json::tidy(2.0f * c.radius)));
        c.height = 2.0f * c.radius;
    }
    scene.registry().emplace<CharacterController>(e, c);
}

// Rules between the physics components of one entity (after all of its keys are read).
void check_physics(std::string_view path, Diagnostics& diag, Scene& scene, entt::entity e) {
    auto& reg = scene.registry();
    if (reg.all_of<CharacterController>(e) && reg.any_of<RigidBody, Collider>(e)) {
        diag.error(json::join(path, "character"), "an entity with a character cannot also have a rigid_body or a "
                                                  "collider (the character is its collider); they are ignored");
        reg.remove<RigidBody>(e);
        reg.remove<Collider>(e);
    }
    if (reg.all_of<Buoyancy>(e)) {
        const RigidBody* rb = reg.try_get<RigidBody>(e);
        if (rb == nullptr || rb->type != RigidBodyType::Dynamic || !reg.all_of<Collider>(e)) {
            diag.error(json::join(path, "buoyancy"), "buoyancy floats a dynamic body: the entity needs a \"rigid_body\" "
                                                     "of type \"dynamic\" and a \"collider\"; buoyancy is ignored");
            reg.remove<Buoyancy>(e);
        }
    }
    if (reg.all_of<RigidBody>(e) && !reg.all_of<Collider>(e)) {
        diag.error(json::join(path, "rigid_body"), "a rigid_body needs a collider (its shape); the rigid_body is "
                                                   "ignored");
        reg.remove<RigidBody>(e);
    }
    Collider* c = reg.try_get<Collider>(e);
    if (c == nullptr || !c->from_model) return;
    if (!reg.all_of<MeshRenderer>(e)) {
        diag.error(json::join(path, "collider.mesh"), "a model collider uses the entity's mesh_renderer model, and the "
                                                      "entity has none; the collider is ignored");
        reg.remove<RigidBody>(e);
        reg.remove<Collider>(e);
        return;
    }
    const RigidBody* rb = reg.try_get<RigidBody>(e);
    if (c->shape == ColliderShape::Mesh && rb != nullptr && rb->type == RigidBodyType::Dynamic) {
        diag.error(json::join(path, "collider.shape"), "a triangle mesh cannot be dynamic (it would not collide with "
                                                       "other meshes); using its convex hull (\"shape\": "
                                                       "\"convex_hull\")");
        c->shape = ColliderShape::ConvexHull;
    }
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
               {"id", "name", "parent", "parent_bone", "transform", "mesh_renderer", "camera", "light", "environment",
                "script", "tags", "rigid_body", "collider", "character", "particles", "animator", "terrain", "ocean",
                "buoyancy", "wind", "vegetation", "clouds", "weather", "fluid", "light_probes", "reflection_probe",
                "lightmaps", "destructible", "audio_source", "audio_listener", "water"},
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
                   } else if (key == "particles") {
                       read_particles(f, p, diag, scene, e);
                   } else if (key == "animator") {
                       read_animator(f, p, diag, scene, e);
                   } else if (key == "terrain") {
                       read_terrain(f, p, diag, scene, e);
                   } else if (key == "ocean") {
                       read_ocean(f, p, diag, scene, e);
                   } else if (key == "water") {
                       read_water(f, p, diag, scene, e);
                   } else if (key == "buoyancy") {
                       read_buoyancy(f, p, diag, scene, e);
                   } else if (key == "wind") {
                       read_wind(f, p, diag, scene, e);
                   } else if (key == "vegetation") {
                       read_vegetation(f, p, diag, scene, e);
                   } else if (key == "clouds") {
                       read_clouds(f, p, diag, scene, e);
                   } else if (key == "weather") {
                       read_weather(f, p, diag, scene, e);
                   } else if (key == "fluid") {
                       read_fluid(f, p, diag, scene, e);
                   } else if (key == "light_probes") {
                       read_light_probes(f, p, diag, scene, e);
                   } else if (key == "reflection_probe") {
                       read_reflection_probe(f, p, diag, scene, e);
                   } else if (key == "lightmaps") {
                       read_lightmaps(f, p, diag, scene, e);
                   } else if (key == "destructible") {
                       read_destructible(f, p, diag, scene, e);
                   } else if (key == "audio_source") {
                       audio_json::read_audio_source(f, p, diag, scene, e);
                   } else if (key == "audio_listener") {
                       audio_json::read_audio_listener(f, p, diag, scene, e);
                   } else if (key == "parent_bone") {
                       std::string bone;
                       if (!read_string(f, p, diag, bone, "b_Head_05")) return;
                       if (!v.contains("parent")) {
                           diag.error(p, "\"parent_bone\" needs a \"parent\": the entity with the animator whose bone "
                                         "it follows; ignored");
                           return;
                       }
                       reg.emplace<BoneAttachment>(e).bone = std::move(bone);
                       reg.get<Transform>(e).set_bone_attached(true);
                   } else if (key == "rigid_body") {
                       read_rigid_body(f, p, diag, scene, e);
                   } else if (key == "collider") {
                       read_collider(f, p, diag, scene, e);
                   } else if (key == "character") {
                       read_character(f, p, diag, scene, e);
                   }
               });
    check_physics(path, diag, scene, e);
    if (reg.all_of<Animator>(e) && !reg.all_of<MeshRenderer>(e)) {
        diag.error(json::join(path, "animator"), "an animator animates the entity's model: it needs a \"mesh_renderer\" "
                                                 "on the same entity; the animator is ignored");
        reg.remove<Animator>(e);
    }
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

Value write_fluid(const fluid::FluidDesc& f) {
    const fluid::FluidDesc d;
    Value j = Value::object();
    Value b = Value::object();
    b["min"] = vec3_json(f.bounds_min);
    b["max"] = vec3_json(f.bounds_max);
    j["bounds"] = std::move(b);
    if (f.container != d.container) j["container"] = f.container == fluid::Container::Open ? "open" : "box";
    if (f.particle_radius != d.particle_radius) j["particle_radius"] = json::tidy(f.particle_radius);
    if (f.max_particles != d.max_particles) j["max_particles"] = f.max_particles;
    if (f.substeps != d.substeps) j["substeps"] = f.substeps;
    if (f.iterations != d.iterations) j["iterations"] = f.iterations;
    if (f.viscosity != d.viscosity) j["viscosity"] = json::tidy(f.viscosity);
    if (f.vorticity != d.vorticity) j["vorticity"] = json::tidy(f.vorticity);
    if (f.cohesion != d.cohesion) j["cohesion"] = json::tidy(f.cohesion);
    if (f.friction != d.friction) j["friction"] = json::tidy(f.friction);
    if (f.gravity != d.gravity) j["gravity"] = vec3_json(f.gravity);
    if (f.density != d.density) j["density"] = json::tidy(f.density);
    if (f.coupling != d.coupling) j["coupling"] = json::tidy(f.coupling);
    if (f.collide_terrain != d.collide_terrain) j["collide_terrain"] = f.collide_terrain;
    if (f.collide_bodies != d.collide_bodies) j["collide_bodies"] = f.collide_bodies;
    const fluid::FluidLook& l = f.look;
    if (l.color != d.look.color) j["color"] = vec3_json(l.color);
    if (l.clarity != d.look.clarity) j["clarity"] = json::tidy(l.clarity);
    if (l.scatter != d.look.scatter) j["scatter"] = vec3_json(l.scatter);
    if (l.foam != d.look.foam) j["foam"] = json::tidy(l.foam);
    if (l.refraction != d.look.refraction) j["refraction"] = json::tidy(l.refraction);
    if (l.smoothing != d.look.smoothing) j["smoothing"] = json::tidy(l.smoothing);
    if (l.anisotropic != d.look.anisotropic) j["anisotropic"] = l.anisotropic;
    if (l.half_resolution != d.look.half_resolution) j["half_resolution"] = l.half_resolution;
    if (f.buoyancy != d.buoyancy) j["buoyancy"] = f.buoyancy == fluid::Buoyancy::Volume ? "volume" : "surface";
    if (!f.emitters.empty()) {
        const fluid::Emitter de;
        Value list = Value::array();
        for (const fluid::Emitter& e : f.emitters) {
            Value ej = Value::object();
            if (!e.name.empty()) ej["name"] = e.name;
            ej["position"] = vec3_json(e.position);
            ej["direction"] = vec3_json(e.direction);
            ej["radius"] = json::tidy(e.radius);
            ej["speed"] = json::tidy(e.speed);
            if (e.rate >= 0.0f) ej["rate"] = json::tidy(e.rate);
            if (e.enabled != de.enabled) ej["enabled"] = e.enabled;
            list.push_back(std::move(ej));
        }
        j["emitters"] = std::move(list);
    }
    if (!f.blocks.empty()) {
        Value list = Value::array();
        for (const fluid::Block& bl : f.blocks) {
            Value bj = Value::object();
            bj["min"] = vec3_json(bl.min);
            bj["max"] = vec3_json(bl.max);
            if (bl.velocity != glm::vec3(0.0f)) bj["velocity"] = vec3_json(bl.velocity);
            list.push_back(std::move(bj));
        }
        j["blocks"] = std::move(list);
    }
    if (!f.drains.empty()) {
        Value list = Value::array();
        for (const fluid::Drain& dr : f.drains) {
            Value dj = Value::object();
            dj["min"] = vec3_json(dr.min);
            dj["max"] = vec3_json(dr.max);
            if (!dr.enabled) dj["enabled"] = false;
            list.push_back(std::move(dj));
        }
        j["drains"] = std::move(list);
    }
    return j;
}

Value surfaces_json(std::uint32_t mask) {
    Value out = Value::array();
    for (std::uint32_t bit : {vegetation::kGrass, vegetation::kDirt, vegetation::kRock, vegetation::kSnow}) {
        if ((mask & bit) != 0) out.push_back(vegetation::surface_name(bit));
    }
    return out;
}

Value range_json(const glm::vec2& r) { return Value::array({json::tidy(r.x), json::tidy(r.y)}); }

// Values at their defaults are left out.
Value write_vegetation(const vegetation::VegetationDesc& v) {
    Value out = Value::object();
    if (v.seed != vegetation::VegetationDesc{}.seed) out["seed"] = v.seed;
    if (v.trunks != vegetation::TrunkPool{}) {
        Value tj = Value::object();
        const vegetation::TrunkPool td;
        if (v.trunks.enabled) tj["pool"] = true;
        if (v.trunks.budget != td.budget) tj["budget"] = v.trunks.budget;
        if (v.trunks.distance != td.distance) tj["distance"] = json::tidy(v.trunks.distance);
        out["trunks"] = std::move(tj);
    }
    const vegetation::GrassDesc& g = v.grass;
    const vegetation::GrassDesc gd;
    if (g.enabled) {
        Value gj = Value::object();
        if (g.density != gd.density) gj["density"] = json::tidy(g.density);
        if (g.height != gd.height) gj["height"] = json::tidy(g.height);
        if (g.height_variation != gd.height_variation) gj["height_variation"] = json::tidy(g.height_variation);
        if (g.width != gd.width) gj["width"] = json::tidy(g.width);
        if (g.distance != gd.distance) gj["distance"] = json::tidy(g.distance);
        if (g.shadow_distance != gd.shadow_distance) gj["shadow_distance"] = json::tidy(g.shadow_distance);
        if (g.bend != gd.bend) gj["bend"] = json::tidy(g.bend);
        if (g.sway != gd.sway) gj["sway"] = json::tidy(g.sway);
        if (g.color != gd.color) gj["color"] = vec3_json(g.color);
        if (g.tip_color != gd.tip_color) gj["tip_color"] = vec3_json(g.tip_color);
        if (g.surfaces != gd.surfaces) gj["on"] = surfaces_json(g.surfaces);
        if (g.max_slope != gd.max_slope) gj["max_slope"] = json::tidy(g.max_slope);
        if (g.min_height != gd.min_height || g.max_height != gd.max_height) {
            gj["height_range"] = range_json(glm::vec2(g.min_height, g.max_height));
        }
        if (g.water_margin != gd.water_margin) gj["water_margin"] = json::tidy(g.water_margin);
        out["grass"] = std::move(gj);
    }
    if (!v.layers.empty()) {
        Value layers = Value::array();
        const vegetation::ModelLayer ld;
        for (const vegetation::ModelLayer& l : v.layers) {
            Value lj = Value::object();
            lj["name"] = l.name;
            lj["model"] = l.model;
            lj["density"] = json::tidy(l.density);
            if (l.spacing != ld.spacing) lj["spacing"] = json::tidy(l.spacing);
            if (l.scale != ld.scale) lj["scale"] = range_json(l.scale);
            if (l.slope != ld.slope) lj["slope"] = range_json(l.slope);
            if (l.height != ld.height) lj["height"] = range_json(l.height);
            if (l.surfaces != ld.surfaces) lj["on"] = surfaces_json(l.surfaces);
            if (l.water_margin != ld.water_margin) lj["water_margin"] = json::tidy(l.water_margin);
            if (l.cluster != ld.cluster) lj["cluster"] = json::tidy(l.cluster);
            if (l.cluster_size != ld.cluster_size) lj["cluster_size"] = json::tidy(l.cluster_size);
            if (l.align != ld.align) lj["align"] = json::tidy(l.align);
            if (l.sink != ld.sink) lj["sink"] = json::tidy(l.sink);
            if (l.sway != ld.sway) lj["sway"] = json::tidy(l.sway);
            if (!l.casts_shadows) lj["casts_shadows"] = false;
            if (l.max_distance != ld.max_distance) lj["max_distance"] = json::tidy(l.max_distance);
            if (l.lod_bias != ld.lod_bias) lj["lod_bias"] = json::tidy(l.lod_bias);
            if (l.seed != ld.seed) lj["seed"] = l.seed;
            if (l.collider.radius > 0.0f) {
                Value cj = Value::object();
                cj["radius"] = json::tidy(l.collider.radius);
                if (l.collider.height > 0.0f) cj["height"] = json::tidy(l.collider.height);
                lj["collider"] = std::move(cj);
            }
            const vegetation::ImpostorDesc& im = l.impostor;
            const vegetation::ImpostorDesc imd;
            if (!im.enabled) {
                lj["impostor"] = false;
            } else if (im != imd) {
                Value ij = Value::object();
                if (im.distance != imd.distance) ij["distance"] = json::tidy(im.distance);
                if (im.frames != imd.frames) ij["frames"] = im.frames;
                if (im.resolution != imd.resolution) ij["resolution"] = im.resolution;
                if (im.hemisphere != imd.hemisphere) ij["hemisphere"] = im.hemisphere;
                lj["impostor"] = std::move(ij);
            }
            layers.push_back(std::move(lj));
        }
        out["layers"] = std::move(layers);
    }
    return out;
}

Value axes_json(const glm::bvec3& a) {
    Value out = Value::array();
    if (a.x) out.push_back("x");
    if (a.y) out.push_back("y");
    if (a.z) out.push_back("z");
    return out;
}

Value layer_mask_json(std::uint8_t mask) {
    Value out = Value::array();
    for (std::uint8_t i = 0; i < kPhysicsLayerCount; ++i) {
        if ((mask & (1u << i)) != 0) out.push_back(kPhysicsLayerNames[i]);
    }
    return out;
}

// Physics components; values at their defaults are left out (except the shape's own sizes).
void write_physics(const entt::registry& reg, entt::entity e, Value& out) {
    if (const RigidBody* rb = reg.try_get<RigidBody>(e)) {
        const RigidBody d;
        Value j = Value::object();
        j["type"] = rb->type == RigidBodyType::Static ? "static" : rb->type == RigidBodyType::Kinematic ? "kinematic"
                                                                                                         : "dynamic";
        if (rb->mass != d.mass) j["mass"] = json::tidy(rb->mass);
        if (rb->velocity != d.velocity) j["velocity"] = vec3_json(rb->velocity);
        if (rb->angular_velocity != d.angular_velocity) j["angular_velocity"] = vec3_json(rb->angular_velocity);
        if (rb->linear_damping != d.linear_damping) j["linear_damping"] = json::tidy(rb->linear_damping);
        if (rb->angular_damping != d.angular_damping) j["angular_damping"] = json::tidy(rb->angular_damping);
        if (rb->gravity_scale != d.gravity_scale) j["gravity_scale"] = json::tidy(rb->gravity_scale);
        if (glm::any(rb->lock_position)) j["lock_position"] = axes_json(rb->lock_position);
        if (glm::any(rb->lock_rotation)) j["lock_rotation"] = axes_json(rb->lock_rotation);
        if (rb->continuous) j["continuous"] = true;
        out["rigid_body"] = std::move(j);
    }
    if (const Collider* c = reg.try_get<Collider>(e)) {
        const Collider d;
        Value j = Value::object();
        if (c->from_model) {
            if (c->shape == ColliderShape::ConvexHull) j["shape"] = "convex_hull";
            j["mesh"] = true;
        } else {
            switch (c->shape) {
                case ColliderShape::Box:
                    j["shape"] = "box";
                    j["size"] = vec3_json(c->size);
                    break;
                case ColliderShape::Sphere:
                    j["shape"] = "sphere";
                    j["radius"] = json::tidy(c->radius);
                    break;
                case ColliderShape::Capsule:
                    j["shape"] = "capsule";
                    j["radius"] = json::tidy(c->radius);
                    j["height"] = json::tidy(c->height);
                    break;
                case ColliderShape::ConvexHull:
                case ColliderShape::Mesh: {
                    j["shape"] = "convex_hull";
                    Value pts = Value::array();
                    for (const glm::vec3& p : c->points) pts.push_back(vec3_json(p));
                    j["points"] = std::move(pts);
                    break;
                }
            }
        }
        if (c->offset != d.offset) j["offset"] = vec3_json(c->offset);
        if (c->rotation != d.rotation) j["rotation"] = vec3_json(c->rotation);
        if (c->is_trigger) j["is_trigger"] = true;
        if (c->friction != d.friction || c->restitution != d.restitution) {
            j["material"] = Value::object({{"friction", json::tidy(c->friction)},
                                           {"restitution", json::tidy(c->restitution)}});
        }
        if (c->layer != kLayerUnset) j["layer"] = kPhysicsLayerNames[c->layer];
        if (c->collides_with != kPhysicsAllLayers) j["collides_with"] = layer_mask_json(c->collides_with);
        out["collider"] = std::move(j);
    }
    if (const CharacterController* c = reg.try_get<CharacterController>(e)) {
        const CharacterController d;
        Value j = Value::object({{"radius", json::tidy(c->radius)},
                                 {"height", json::tidy(c->height)},
                                 {"step_height", json::tidy(c->step_height)},
                                 {"max_slope", json::tidy(c->max_slope)}});
        if (c->mass != d.mass) j["mass"] = json::tidy(c->mass);
        if (c->layer != d.layer) j["layer"] = kPhysicsLayerNames[c->layer];
        if (c->collides_with != kPhysicsAllLayers) j["collides_with"] = layer_mask_json(c->collides_with);
        out["character"] = std::move(j);
    }
}

}  // namespace

// An effect reference: "builtin:<name>" or a path to an effect file relative to the game folder.
bool read_effect_reference(const json::Value& v, std::string_view path, json::Diagnostics& diag, std::string& out) {
    std::string ref;
    if (!read_string(v, path, diag, ref, "effects/campfire.json")) return false;
    if (fx::is_builtin_reference(ref)) {
        const std::string_view name = std::string_view(ref).substr(fx::kBuiltinPrefix.size());
        if (!fx::builtin_effect(name)) {
            std::string list;
            for (std::string_view n : fx::builtin_effect_names()) list += (list.empty() ? "" : ", ") + std::string(n);
            diag.error(path, std::format("there is no built-in effect \"{}\"; expected \"builtin:\" and one of: {}",
                                         name, list));
            return false;
        }
        out = std::move(ref);
        return true;
    }
    return read_game_path(v, path, diag, out, "effects/campfire.json");
}

Value write_entity(const Scene& scene, entt::entity e) {
    const auto& reg = scene.registry();
    Value out = Value::object();
    out["id"] = reg.get<EntityId>(e).value;
    if (const Name* n = reg.try_get<Name>(e)) out["name"] = n->value;
    if (const entt::entity parent = scene.parent(e); parent != entt::null) out["parent"] = scene.id_of(parent);
    if (const BoneAttachment* b = reg.try_get<BoneAttachment>(e)) out["parent_bone"] = b->bone;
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
        if (!m->virtual_geometry) mj["virtual_geometry"] = false;
        if (m->impostor.enabled) {
            const vegetation::ImpostorDesc& im = m->impostor;
            const vegetation::ImpostorDesc imd;
            if (im == imd) {
                mj["impostor"] = true;
            } else {
                Value ij = Value::object();
                if (im.distance != imd.distance) ij["distance"] = json::tidy(im.distance);
                if (im.frames != imd.frames) ij["frames"] = im.frames;
                if (im.resolution != imd.resolution) ij["resolution"] = im.resolution;
                if (im.hemisphere != imd.hemisphere) ij["hemisphere"] = im.hemisphere;
                mj["impostor"] = std::move(ij);
            }
        }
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
        if (env->auto_exposure != exposure::AutoExposureDesc{}) {
            const exposure::AutoExposureDesc& ae = env->auto_exposure;
            const exposure::AutoExposureDesc defaults;
            if (ae == exposure::AutoExposureDesc{.enabled = false}) {
                ej["auto_exposure"] = false;
            } else {
                Value aj = Value::object();
                if (ae.enabled != defaults.enabled) aj["enabled"] = ae.enabled;
                if (ae.min_ev != defaults.min_ev) aj["min_ev"] = json::tidy(ae.min_ev);
                if (ae.max_ev != defaults.max_ev) aj["max_ev"] = json::tidy(ae.max_ev);
                if (ae.speed_up != defaults.speed_up) aj["speed_up"] = json::tidy(ae.speed_up);
                if (ae.speed_down != defaults.speed_down) aj["speed_down"] = json::tidy(ae.speed_down);
                if (ae.target != defaults.target) aj["target"] = json::tidy(ae.target);
                ej["auto_exposure"] = std::move(aj);
            }
        }
        if (env->atmosphere) {
            ej["sky"] = "atmosphere";
            if (env->hdri_blend > 0.0f) ej["hdri_blend"] = json::tidy(env->hdri_blend);
        }
        if (env->fog_density > 0.0f) {
            Value fj = Value::object();
            fj["density"] = json::tidy(env->fog_density);
            fj["anisotropy"] = json::tidy(env->fog_anisotropy);
            fj["height"] = json::tidy(env->fog_height);
            fj["height_falloff"] = json::tidy(env->fog_height_falloff);
            fj["albedo"] = vec3_json(env->fog_albedo);
            fj["ambient"] = json::tidy(env->fog_ambient);
            fj["range"] = json::tidy(env->fog_range);
            ej["fog"] = std::move(fj);
        }
        if (env->wind != glm::vec3(0.0f)) ej["wind"] = vec3_json(env->wind);
        out["environment"] = std::move(ej);
    }
    if (const Particles* pc = reg.try_get<Particles>(e)) {
        Value pj = Value::object();
        pj["effect"] = pc->effect;
        if (!pc->play_on_start) pj["play_on_start"] = false;
        if (pc->loop != Particles::LoopOverride::Effect) pj["loop"] = pc->loop == Particles::LoopOverride::On;
        if (pc->rate_scale != 1.0f) pj["rate_scale"] = json::tidy(pc->rate_scale);
        if (pc->tint != glm::vec4(1.0f)) {
            Value tj = vec3_json(glm::vec3(pc->tint));
            if (pc->tint.a != 1.0f) tj.push_back(json::tidy(pc->tint.a));
            pj["tint"] = std::move(tj);
        }
        if (pc->intensity != 1.0f) pj["intensity"] = json::tidy(pc->intensity);
        if (pc->scale != 1.0f) pj["scale"] = json::tidy(pc->scale);
        if (pc->offset != glm::vec3(0.0f)) pj["offset"] = vec3_json(pc->offset);
        if (pc->auto_destroy) pj["auto_destroy"] = true;
        if (!pc->emit_from.empty()) pj["emit_from"] = pc->emit_from;
        out["particles"] = std::move(pj);
    }
    if (const Animator* a = reg.try_get<Animator>(e)) {
        Value aj = Value::object();
        const bool has_graph = a->inline_graph != nullptr || !a->state_machine.empty();
        if (!has_graph && !a->clip.empty()) aj["clip"] = a->clip;
        if (a->speed != 1.0f) aj["speed"] = json::tidy(a->speed);
        if (!has_graph && !a->loop) aj["loop"] = false;
        if (!a->play_on_start) aj["play_on_start"] = false;
        if (!a->state_machine.empty()) {
            aj["state_machine"] = a->state_machine;
        } else if (!a->inline_graph_json.empty()) {
            json::ParseResult inline_graph = json::parse(a->inline_graph_json);
            if (inline_graph.ok()) aj["state_machine"] = std::move(inline_graph.value);
        }
        if (has_graph && !a->parameters.empty()) {
            Value pj = Value::object();
            for (const Animator::StartParameter& p : a->parameters) {
                if (p.boolean) {
                    pj[p.name] = p.value != 0.0f;
                } else {
                    pj[p.name] = json::tidy(p.value);
                }
            }
            aj["parameters"] = std::move(pj);
        }
        for (const auto& [key, text] : {std::pair<const char*, const std::string*>{"root_motion", &a->root_motion_json},
                                        std::pair<const char*, const std::string*>{"ik", &a->ik_json}}) {
            if (text->empty()) continue;
            json::ParseResult parsed = json::parse(*text);
            if (parsed.ok()) aj[key] = std::move(parsed.value);
        }
        out["animator"] = std::move(aj);
    }
    if (const Terrain* tc = reg.try_get<Terrain>(e)) {
        const terrain::TerrainShape& s = tc->desc.shape;
        const terrain::TerrainMaterial& m = tc->desc.material;
        const Terrain d;
        Value tj = Value::object();
        tj["size"] = json::tidy(s.size);
        tj["resolution"] = s.resolution;
        tj["height"] = json::tidy(s.height);
        tj["seed"] = s.seed;
        if (!s.heightmap.empty()) {
            tj["heightmap"] = s.heightmap;
        } else {
            tj["feature_size"] = json::tidy(s.feature_size);
            tj["octaves"] = s.octaves;
            tj["lacunarity"] = json::tidy(s.lacunarity);
            tj["gain"] = json::tidy(s.gain);
            tj["ridges"] = json::tidy(s.ridges);
            tj["warp"] = json::tidy(s.warp);
            tj["erosion"] = json::tidy(s.erosion);
            tj["valley_shape"] = json::tidy(s.valley_shape);
            if (s.border > 0.0f) tj["border"] = json::tidy(s.border);
            if (s.island > 0.0f) tj["island"] = json::tidy(s.island);
        }
        const terrain::TerrainErosion de;
        const terrain::TerrainErosion& er = s.erosion_sim;
        if (er.droplets_per_km2 != de.droplets_per_km2 || er.steps != de.steps || er.inertia != de.inertia ||
            er.capacity != de.capacity || er.erode != de.erode || er.deposit != de.deposit ||
            er.evaporate != de.evaporate || er.radius != de.radius || er.strength != de.strength || er.seed != de.seed) {
            Value hj = Value::object();
            hj["droplets"] = json::tidy(er.droplets_per_km2);
            hj["steps"] = er.steps;
            hj["inertia"] = json::tidy(er.inertia);
            hj["capacity"] = json::tidy(er.capacity);
            hj["erode"] = json::tidy(er.erode);
            hj["deposit"] = json::tidy(er.deposit);
            hj["evaporate"] = json::tidy(er.evaporate);
            hj["radius"] = json::tidy(er.radius);
            hj["strength"] = json::tidy(er.strength);
            if (er.seed != 0) hj["seed"] = er.seed;
            tj["hydraulic"] = std::move(hj);
        }
        if (er.thermal_iterations != de.thermal_iterations || er.talus != de.talus || er.thermal_rate != de.thermal_rate) {
            Value thj = Value::object();
            thj["iterations"] = er.thermal_iterations;
            thj["talus"] = json::tidy(er.talus);
            thj["rate"] = json::tidy(er.thermal_rate);
            tj["thermal"] = std::move(thj);
        }
        if (!s.holes.empty()) {
            Value hl = Value::array();
            for (const terrain::TerrainHole& h : s.holes) {
                Value hj = Value::object();
                hj["shape"] = h.shape == terrain::TerrainHole::Shape::Circle ? "circle" : "box";
                hj["center"] = Value::array({json::tidy(h.center.x), json::tidy(h.center.y)});
                if (h.shape == terrain::TerrainHole::Shape::Circle) {
                    hj["radius"] = json::tidy(h.radius);
                } else {
                    hj["size"] = Value::array({json::tidy(h.size.x), json::tidy(h.size.y)});
                    if (h.rotation != 0.0f) hj["rotation"] = json::tidy(h.rotation);
                }
                hl.push_back(std::move(hj));
            }
            tj["holes"] = std::move(hl);
        }
        if (!s.hole_mask.empty()) tj["hole_mask"] = s.hole_mask;
        if (!tc->desc.casts_shadows) tj["casts_shadows"] = false;
        if (tc->desc.lod_distance != d.desc.lod_distance) tj["lod_distance"] = json::tidy(tc->desc.lod_distance);
        if (!tc->collider) tj["collider"] = false;
        if (tc->friction != d.friction) tj["friction"] = json::tidy(tc->friction);
        if (m != d.desc.material) {
            Value mj = Value::object();
            mj["snow_height"] = json::tidy(m.snow_height);
            mj["snow_blend"] = json::tidy(m.snow_blend);
            mj["rock_slope"] = json::tidy(m.rock_slope);
            mj["rock_blend"] = json::tidy(m.rock_blend);
            mj["dirt_amount"] = json::tidy(m.dirt_amount);
            mj["texture_scale"] = json::tidy(m.texture_scale);
            if (m.beach_height > 0.0f) mj["beach_height"] = json::tidy(m.beach_height);
            for (const auto& [name, tint] : {std::pair{"grass_tint", m.grass_tint}, std::pair{"dirt_tint", m.dirt_tint},
                                             std::pair{"rock_tint", m.rock_tint}, std::pair{"snow_tint", m.snow_tint}}) {
                if (tint != glm::vec3(1.0f)) mj[name] = vec3_json(tint);
            }
            tj["material"] = std::move(mj);
        }
        out["terrain"] = std::move(tj);
    }
    if (const Ocean* oc = reg.try_get<Ocean>(e)) {
        const ocean::WaveDesc& w = oc->desc.waves;
        const ocean::OceanLook& l = oc->desc.look;
        const Ocean d;
        Value oj = Value::object();
        if (!oc->wind_from_scene) {
            oj["wind_speed"] = json::tidy(w.wind_speed);
            oj["wind_direction"] = json::tidy(w.wind_direction);
        }
        oj["fetch"] = json::tidy(w.fetch);
        if (w.wave_scale != d.desc.waves.wave_scale) oj["wave_scale"] = json::tidy(w.wave_scale);
        if (w.choppiness != d.desc.waves.choppiness) oj["choppiness"] = json::tidy(w.choppiness);
        if (w.spread != d.desc.waves.spread) oj["spread"] = json::tidy(w.spread);
        if (w.seed != d.desc.waves.seed) oj["seed"] = w.seed;
        if (w.model == ocean::WaveModel::Gerstner) oj["waves"] = "gerstner";
        if (oc->desc.quality != d.desc.quality) {
            oj["quality"] = oc->desc.quality == ocean::Quality::Low ? "low" : oc->desc.quality == ocean::Quality::High ? "high" : "medium";
        }
        if (l.deep_color != d.desc.look.deep_color) oj["deep_color"] = vec3_json(l.deep_color);
        if (l.shallow_color != d.desc.look.shallow_color) oj["shallow_color"] = vec3_json(l.shallow_color);
        if (l.clarity != d.desc.look.clarity) oj["clarity"] = json::tidy(l.clarity);
        if (l.foam_amount != d.desc.look.foam_amount) oj["foam_amount"] = json::tidy(l.foam_amount);
        if (l.shore_foam != d.desc.look.shore_foam) oj["shore_foam"] = json::tidy(l.shore_foam);
        if (l.foam_color != d.desc.look.foam_color) oj["foam_color"] = vec3_json(l.foam_color);
        if (l.subsurface != d.desc.look.subsurface) oj["subsurface"] = json::tidy(l.subsurface);
        if (l.refraction != d.desc.look.refraction) oj["refraction"] = json::tidy(l.refraction);
        if (l.wakes != d.desc.look.wakes) oj["wakes"] = json::tidy(l.wakes);
        if (l.shore_waves != d.desc.look.shore_waves) oj["shore_waves"] = json::tidy(l.shore_waves);
        if (l.caustics != d.desc.look.caustics) oj["caustics"] = json::tidy(l.caustics);
        if (l.light_shafts != d.desc.look.light_shafts) oj["light_shafts"] = json::tidy(l.light_shafts);
        out["ocean"] = std::move(oj);
    }
    if (const Water* wc = reg.try_get<Water>(e)) {
        const water::WaterDesc& d = wc->desc;
        const water::WaterDesc def;
        const ocean::WaveDesc& w = d.waves;
        const water::WaterLook& l = d.look;
        Value wj = Value::object();
        // The grid is always written: it is what the water is.
        wj["size"] = Value::array({json::tidy(d.size.x), json::tidy(d.size.y)});
        wj["cell_size"] = json::tidy(d.cell_size);
        if (d.has_level) wj["level"] = json::tidy(d.level);
        if (d.has_fill_from) wj["fill_from"] = Value::array({json::tidy(d.fill_from.x), json::tidy(d.fill_from.y)});
        if (!std::equal(std::begin(d.border), std::end(d.border), std::begin(def.border))) {
            Value bj = Value::object();
            const char* names[4] = {"-x", "+x", "-z", "+z"};
            for (int s = 0; s < 4; ++s) bj[names[s]] = d.border[s] == water::Border::Open ? "open" : "closed";
            wj["borders"] = std::move(bj);
        }
        if (d.damping != def.damping) wj["damping"] = json::tidy(d.damping);
        if (d.bed_drag != def.bed_drag) wj["bed_drag"] = json::tidy(d.bed_drag);
        if (d.max_speed != def.max_speed) wj["max_speed"] = json::tidy(d.max_speed);
        if (d.wet_decay != def.wet_decay) wj["wet_decay"] = json::tidy(d.wet_decay);
        if (!d.sources.empty()) {
            const water::WaterSource sd;
            Value list = Value::array();
            for (const water::WaterSource& s : d.sources) {
                Value sj = Value::object();
                if (!s.id.empty()) sj["id"] = s.id;
                sj["position"] = Value::array({json::tidy(s.center.x), json::tidy(s.center.y)});
                if (s.radius != sd.radius) sj["radius"] = json::tidy(s.radius);
                sj["rate"] = json::tidy(s.rate);
                if (s.enabled != sd.enabled) sj["enabled"] = s.enabled;
                list.push_back(std::move(sj));
            }
            wj["sources"] = std::move(list);
        }
        if (!d.drains.empty()) {
            const water::WaterDrain dd;
            Value list = Value::array();
            for (const water::WaterDrain& s : d.drains) {
                Value sj = Value::object();
                if (!s.id.empty()) sj["id"] = s.id;
                sj["position"] = Value::array({json::tidy(s.center.x), json::tidy(s.center.y)});
                if (s.radius != dd.radius) sj["radius"] = json::tidy(s.radius);
                sj["rate"] = json::tidy(s.rate);
                if (s.reach != dd.reach) sj["reach"] = json::tidy(s.reach);
                sj["enabled"] = s.enabled;
                if (s.swirl != dd.swirl) sj["swirl"] = json::tidy(s.swirl);
                if (s.core_radius != dd.core_radius) sj["core_radius"] = json::tidy(s.core_radius);
                if (s.max_funnel != dd.max_funnel) sj["max_funnel"] = json::tidy(s.max_funnel);
                list.push_back(std::move(sj));
            }
            wj["drains"] = std::move(list);
        }
        if (d.rain_mm_h != def.rain_mm_h) wj["rain"] = json::tidy(d.rain_mm_h);
        if (d.rain_from_weather != def.rain_from_weather) wj["rain_from_weather"] = d.rain_from_weather;
        if (d.weather_rain_mm_h != def.weather_rain_mm_h) wj["weather_rain"] = json::tidy(d.weather_rain_mm_h);
        if (!d.wind_from_scene) {
            wj["wind_speed"] = json::tidy(w.wind_speed);
            wj["wind_direction"] = json::tidy(w.wind_direction);
        }
        if (w.fetch != def.waves.fetch) wj["fetch"] = json::tidy(w.fetch);
        if (w.wave_scale != def.waves.wave_scale) wj["wave_scale"] = json::tidy(w.wave_scale);
        if (w.choppiness != def.waves.choppiness) wj["choppiness"] = json::tidy(w.choppiness);
        if (w.spread != def.waves.spread) wj["spread"] = json::tidy(w.spread);
        if (w.seed != def.waves.seed) wj["seed"] = w.seed;
        if (d.quality != def.quality) {
            wj["quality"] = d.quality == ocean::Quality::Low ? "low" : d.quality == ocean::Quality::High ? "high" : "medium";
        }
        if (l.deep_color != def.look.deep_color) wj["deep_color"] = vec3_json(l.deep_color);
        if (l.shallow_color != def.look.shallow_color) wj["shallow_color"] = vec3_json(l.shallow_color);
        if (l.clarity != def.look.clarity) wj["clarity"] = json::tidy(l.clarity);
        if (l.foam_color != def.look.foam_color) wj["foam_color"] = vec3_json(l.foam_color);
        if (l.foam_amount != def.look.foam_amount) wj["foam_amount"] = json::tidy(l.foam_amount);
        if (l.shore_foam != def.look.shore_foam) wj["shore_foam"] = json::tidy(l.shore_foam);
        if (l.flow_foam != def.look.flow_foam) wj["flow_foam"] = json::tidy(l.flow_foam);
        if (l.subsurface != def.look.subsurface) wj["subsurface"] = json::tidy(l.subsurface);
        if (l.refraction != def.look.refraction) wj["refraction"] = json::tidy(l.refraction);
        if (l.wakes != def.look.wakes) wj["wakes"] = json::tidy(l.wakes);
        if (l.caustics != def.look.caustics) wj["caustics"] = json::tidy(l.caustics);
        if (l.wetness != def.look.wetness) wj["wetness"] = json::tidy(l.wetness);
        out["water"] = std::move(wj);
    }
    if (const Wind* wc = reg.try_get<Wind>(e)) {
        const wind::WindDesc& w = wc->desc;
        const wind::WindDesc d;
        Value wj = Value::object();
        wj["direction"] = json::tidy(w.direction);
        wj["speed"] = json::tidy(w.speed);
        if (w.gusts != d.gusts) wj["gusts"] = json::tidy(w.gusts);
        if (w.gust_size != d.gust_size) wj["gust_size"] = json::tidy(w.gust_size);
        if (w.turbulence != d.turbulence) wj["turbulence"] = json::tidy(w.turbulence);
        if (w.updraft != d.updraft) wj["updraft"] = json::tidy(w.updraft);
        out["wind"] = std::move(wj);
    }
    if (const Vegetation* vc = reg.try_get<Vegetation>(e)) {
        out["vegetation"] = write_vegetation(vc->desc);
    }
    if (const Clouds* cc = reg.try_get<Clouds>(e)) {
        const clouds::CloudsDesc& c = cc->desc;
        const clouds::CloudsDesc d;
        Value cj = Value::object();
        cj["coverage"] = json::tidy(c.coverage);
        if (c.density != d.density) cj["density"] = json::tidy(c.density);
        if (c.type != d.type) cj["type"] = json::tidy(c.type);
        if (c.bottom != d.bottom) cj["bottom"] = json::tidy(c.bottom);
        if (c.top != d.top) cj["top"] = json::tidy(c.top);
        if (c.speed != d.speed) cj["speed"] = json::tidy(c.speed);
        if (c.size != d.size) cj["size"] = json::tidy(c.size);
        if (c.evolution != d.evolution) cj["evolution"] = json::tidy(c.evolution);
        if (c.darkness != d.darkness) cj["darkness"] = json::tidy(c.darkness);
        if (c.shadows != d.shadows) cj["shadows"] = c.shadows;
        if (c.shadow_strength != d.shadow_strength) cj["shadow_strength"] = json::tidy(c.shadow_strength);
        if (c.quality != d.quality) cj["quality"] = c.quality == clouds::Quality::Low ? "low" : "high";
        out["clouds"] = std::move(cj);
    }
    if (const Weather* wc = reg.try_get<Weather>(e)) {
        const weather::WeatherDesc& w = wc->desc;
        Value wj = Value::object();
        wj["state"] = std::string(weather::state_name(w.state));
        if (!w.drive_wind) wj["drive_wind"] = false;
        if (w.wetness >= 0.0f) wj["wetness"] = json::tidy(w.wetness);
        if (w.snow_cover >= 0.0f) wj["snow_cover"] = json::tidy(w.snow_cover);
        if (w.seed != 1u) wj["seed"] = w.seed;
        if (!wc->thunder.empty()) wj["thunder"] = wc->thunder;
        if (wc->thunder_volume != 1.0f) wj["thunder_volume"] = json::tidy(wc->thunder_volume);
        for (std::size_t i = 0; i < weather::kParamCount; ++i) {
            if (w.has_override[i]) wj[std::string(weather::params()[i].name)] = json::tidy(w.overrides[i]);
        }
        out["weather"] = std::move(wj);
    }
    if (const Fluid* fc = reg.try_get<Fluid>(e)) {
        out["fluid"] = write_fluid(fc->desc);
    }
    if (const LightProbes* lp = reg.try_get<LightProbes>(e)) {
        const probes::LightProbeVolumeDesc& d = lp->desc;
        const probes::LightProbeVolumeDesc def;
        Value j = Value::object();
        if (d.size != def.size) j["size"] = vec3_json(d.size);
        if (d.spacing != def.spacing) {
            j["spacing"] = d.spacing.x == d.spacing.y && d.spacing.y == d.spacing.z ? Value(json::tidy(d.spacing.x))
                                                                                       : vec3_json(d.spacing);
        }
        if (d.max_probes != def.max_probes) j["max_probes"] = d.max_probes;
        if (d.rays_per_probe != def.rays_per_probe) j["rays_per_probe"] = d.rays_per_probe;
        if (d.probes_per_frame != def.probes_per_frame) j["probes_per_frame"] = d.probes_per_frame;
        if (d.hysteresis != def.hysteresis) j["hysteresis"] = json::tidy(d.hysteresis);
        if (d.intensity != def.intensity) j["intensity"] = json::tidy(d.intensity);
        if (d.bias != def.bias) j["bias"] = json::tidy(d.bias);
        if (d.bounce != def.bounce) j["bounce"] = json::tidy(d.bounce);
        if (d.relocate != def.relocate) j["relocate"] = d.relocate;
        if (d.classify != def.classify) j["classify"] = d.classify;
        if (d.priority != def.priority) j["priority"] = d.priority;
        if (!d.follow.empty()) j["follow"] = d.follow;
        out["light_probes"] = std::move(j);
    }
    if (const Lightmaps* lm = reg.try_get<Lightmaps>(e)) {
        const lightmap::LightmapSettings& s = lm->settings;
        const lightmap::LightmapSettings def;
        Value j = Value::object();
        if (s.enabled != def.enabled) j["enabled"] = s.enabled;
        if (!s.path.empty()) j["path"] = s.path;
        if (s.mode != def.mode) j["mode"] = lightmap::mode_name(s.mode);
        if (s.intensity != def.intensity) j["intensity"] = json::tidy(s.intensity);
        if (s.directional != def.directional) j["directional"] = s.directional;
        if (s.bake_probes != def.bake_probes) j["bake_probes"] = s.bake_probes;
        if (s.texels_per_unit != def.texels_per_unit) j["texels_per_unit"] = json::tidy(s.texels_per_unit);
        if (s.terrain_texels_per_unit != def.terrain_texels_per_unit) {
            j["terrain_texels_per_unit"] = json::tidy(s.terrain_texels_per_unit);
        }
        if (s.samples != def.samples) j["samples"] = s.samples;
        if (s.bounces != def.bounces) j["bounces"] = s.bounces;
        out["lightmaps"] = std::move(j);
    }
    if (const Destructible* ds = reg.try_get<Destructible>(e)) {
        const fracture::DestructibleDesc& d = ds->desc;
        const fracture::DestructibleDesc def;
        Value j = Value::object();
        if (d.chunks != def.chunks) j["chunks"] = d.chunks;
        if (d.seed != def.seed) j["seed"] = d.seed;
        if (d.strength != def.strength) j["strength"] = json::tidy(d.strength);
        if (d.debris_lifetime != def.debris_lifetime) j["debris_lifetime"] = json::tidy(d.debris_lifetime);
        if (d.debris_mass != def.debris_mass) j["debris_mass"] = json::tidy(d.debris_mass);
        if (d.interior_material != def.interior_material) j["interior_material"] = d.interior_material;
        if (d.effect != def.effect) j["effect"] = d.effect;
        if (d.fracture_children != def.fracture_children) j["fracture_children"] = d.fracture_children;
        if (d.impact_fracture != def.impact_fracture) j["impact_fracture"] = d.impact_fracture;
        if (d.impact_radius != def.impact_radius) j["impact_radius"] = json::tidy(d.impact_radius);
        if (d.impact_share != def.impact_share) j["impact_share"] = json::tidy(d.impact_share);
        if (j.empty()) {
            out["destructible"] = true;
        } else {
            out["destructible"] = std::move(j);
        }
    }
    if (const ReflectionProbe* rp = reg.try_get<ReflectionProbe>(e)) {
        const probes::ReflectionProbeDesc& d = rp->desc;
        const probes::ReflectionProbeDesc def;
        Value j = Value::object();
        j["size"] = vec3_json(d.size);
        if (d.fade != def.fade) j["fade"] = json::tidy(d.fade);
        if (d.priority != def.priority) j["priority"] = d.priority;
        if (d.intensity != def.intensity) j["intensity"] = json::tidy(d.intensity);
        if (d.parallax != def.parallax) j["parallax"] = d.parallax;
        out["reflection_probe"] = std::move(j);
    }
    if (const Buoyancy* b = reg.try_get<Buoyancy>(e)) {
        const Buoyancy d;
        Value bj = Value::object();
        if (b->water_density != d.water_density) bj["water_density"] = json::tidy(b->water_density);
        if (b->volume != d.volume) bj["volume"] = json::tidy(b->volume);
        if (b->drag != d.drag) bj["drag"] = json::tidy(b->drag);
        if (b->angular_drag != d.angular_drag) bj["angular_drag"] = json::tidy(b->angular_drag);
        if (b->samples != d.samples) bj["samples"] = b->samples;
        out["buoyancy"] = std::move(bj);
    }
    if (const Script* sc = reg.try_get<Script>(e)) {
        Value sj = Value::object();
        sj["path"] = sc->path;
        const auto* props = sc->properties.as_object();
        if (props != nullptr && !props->empty()) sj["properties"] = to_json(sc->properties);
        out["script"] = std::move(sj);
    }
    write_physics(reg, e, out);
    audio_json::write_audio(reg, e, out);
    return out;
}

}  // namespace engine::scene_json
