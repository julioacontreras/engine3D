// Terrain water (lakes, reservoirs, rivers; the scene's `water` component, simulation/ShallowWater.h).
// World x / z in metres. The queries read the simulation as of the last fixed step (the same
// water that floating bodies feel); the setters apply from the next fixed step. Without water in
// the scene the queries return nil (or false) and the setters return false.
//
// water.*:
//   water.exists() -> bool
//   water.height(x, z) -> number or nil      surface y (whirlpool funnels included); nil where dry
//   water.depth(x, z) -> number              m (0 where dry or outside)
//   water.velocity(x, z) -> vec3 or nil      (vx, 0, vz) m/s, whirlpools included
//   water.wet(x, z) -> bool, water.wetness(x, z) -> 0..1
//   water.bed(x, z) -> number or nil         the ground under the water
//   water.volume() -> m3
//   water.stats() -> { max_depth, max_speed, wet_cells, substeps, step_ms }
//   water.source(id) / water.drain(id) -> table or nil
//   water.set_source(id, { rate =, enabled = }) / water.set_drain(id, { rate =, enabled = }) -> bool
//   water.set_rain(mm_h), water.rain() -> mm/h (script rain; the scene's and the weather's add)
//   water.fill_to(level, rate, x, z) -> bool, water.filling() -> bool
//   water.add(x, z, radius, m3) -> m3 moved
//   water.ripple(x, z, strength [, radius]) -> bool
//   water.raycast(origin, dir [, max]) -> vec3 or nil
//   water.set_look{ ... } -> bool, water.set_wind(speed [, direction]) -> bool, water.wind()
//
// ocean.set_sea_level and ocean.set_look are here too (bind_water_ocean_extras): they share the
// look parsing with water.set_look.

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <optional>
#include <string>
#include <tuple>

#include "scripting/bindings/Bindings.h"
#include "simulation/OceanDesc.h"
#include "simulation/OceanWaves.h"
#include "simulation/ShallowWater.h"
#include "simulation/WaterControl.h"

namespace engine::bindings {
namespace {

float finite_arg(double v, const char* fn, const char* name) {
    if (!std::isfinite(v)) throw sol::error(std::format("{}: {} must be a finite number", fn, name));
    return static_cast<float>(v);
}

water::ShallowWater* sim_of(ScriptHost::Impl* h) {
    return h->context.water != nullptr ? h->context.water->sim : nullptr;
}

// A color: a vec3 or a table of 3 numbers {r, g, b} (linear, not negative).
glm::vec3 color_arg(const sol::object& v, const char* fn, const char* key) {
    glm::vec3 c(0.0f);
    if (v.is<glm::vec3>()) {
        c = v.as<glm::vec3>();
    } else if (v.get_type() == sol::type::table) {
        const sol::table t = v.as<sol::table>();
        for (int i = 0; i < 3; ++i) {
            const sol::object x = t[i + 1];
            if (!x.is<double>()) throw sol::error(std::format("{}: {} must be a vec3 or {{r, g, b}}", fn, key));
            c[i] = finite_arg(x.as<double>(), fn, key);
        }
    } else {
        throw sol::error(std::format("{}: {} must be a vec3 or {{r, g, b}}", fn, key));
    }
    if (!std::isfinite(c.x) || !std::isfinite(c.y) || !std::isfinite(c.z) || c.x < 0.0f || c.y < 0.0f || c.z < 0.0f) {
        throw sol::error(std::format("{}: {} components must be finite and not negative", fn, key));
    }
    return c;
}

// Reads the keys of `settings` into a look (water::WaterLook or ocean::OceanLook): every key must
// be known; numbers in the scene file's ranges.
template <typename Look, typename Fields>
void read_look(const sol::table& settings, const char* fn, Look& look, const Fields& fields) {
    for (const auto& [key, value] : settings) {
        if (!key.is<std::string>()) throw sol::error(std::format("{}: keys must be names", fn));
        const std::string k = key.as<std::string>();
        bool known = false;
        for (const auto& f : fields) {
            if (k != f.name) continue;
            known = true;
            if (f.color != nullptr) {
                look.*(f.color) = color_arg(value, fn, f.name);
            } else {
                if (!value.is<double>()) throw sol::error(std::format("{}: {} must be a number", fn, f.name));
                const float x = finite_arg(value.as<double>(), fn, f.name);
                if (x < f.lo || x > f.hi) {
                    throw sol::error(std::format("{}: {} must be in [{}, {}], got {}", fn, f.name, f.lo, f.hi, x));
                }
                look.*(f.number) = x;
            }
        }
        if (!known) {
            std::string names;
            for (const auto& f : fields) names += (names.empty() ? "" : ", ") + std::string(f.name);
            throw sol::error(std::format("{}: unknown key \"{}\"; expected {}", fn, k, names));
        }
    }
}

template <typename Look>
struct LookField {
    const char* name;
    float Look::*number = nullptr;
    glm::vec3 Look::*color = nullptr;
    float lo = 0.0f, hi = 1.0f;
};

const std::array<LookField<water::WaterLook>, 12> kWaterLook = {{
    {"deep_color", nullptr, &water::WaterLook::deep_color},
    {"shallow_color", nullptr, &water::WaterLook::shallow_color},
    {"foam_color", nullptr, &water::WaterLook::foam_color},
    {"clarity", &water::WaterLook::clarity, nullptr, 0.5f, 50.0f},
    {"foam_amount", &water::WaterLook::foam_amount, nullptr, 0.0f, 1.0f},
    {"shore_foam", &water::WaterLook::shore_foam, nullptr, 0.0f, 1.0f},
    {"flow_foam", &water::WaterLook::flow_foam, nullptr, 0.0f, 1.0f},
    {"subsurface", &water::WaterLook::subsurface, nullptr, 0.0f, 2.0f},
    {"refraction", &water::WaterLook::refraction, nullptr, 0.0f, 2.0f},
    {"wakes", &water::WaterLook::wakes, nullptr, 0.0f, 2.0f},
    {"caustics", &water::WaterLook::caustics, nullptr, 0.0f, 2.0f},
    {"wetness", &water::WaterLook::wetness, nullptr, 0.0f, 1.0f},
}};

const std::array<LookField<ocean::OceanLook>, 12> kOceanLook = {{
    {"deep_color", nullptr, &ocean::OceanLook::deep_color},
    {"shallow_color", nullptr, &ocean::OceanLook::shallow_color},
    {"foam_color", nullptr, &ocean::OceanLook::foam_color},
    {"clarity", &ocean::OceanLook::clarity, nullptr, 0.5f, 50.0f},
    {"foam_amount", &ocean::OceanLook::foam_amount, nullptr, 0.0f, 1.0f},
    {"shore_foam", &ocean::OceanLook::shore_foam, nullptr, 0.0f, 1.0f},
    {"subsurface", &ocean::OceanLook::subsurface, nullptr, 0.0f, 2.0f},
    {"refraction", &ocean::OceanLook::refraction, nullptr, 0.0f, 2.0f},
    {"wakes", &ocean::OceanLook::wakes, nullptr, 0.0f, 2.0f},
    {"shore_waves", &ocean::OceanLook::shore_waves, nullptr, 0.0f, 2.0f},
    {"caustics", &ocean::OceanLook::caustics, nullptr, 0.0f, 2.0f},
    {"light_shafts", &ocean::OceanLook::light_shafts, nullptr, 0.0f, 2.0f},
}};

// { rate =, enabled = } (any subset), a boolean (enabled) or a number (the rate, and enabled).
struct RateEnabled {
    std::optional<float> rate;
    std::optional<bool> enabled;
};
RateEnabled rate_enabled_arg(const sol::object& v, const char* fn) {
    RateEnabled out;
    if (v.is<bool>()) {
        out.enabled = v.as<bool>();
    } else if (v.is<double>()) {
        out.rate = finite_arg(v.as<double>(), fn, "rate");
        out.enabled = true;
    } else if (v.get_type() == sol::type::table) {
        const sol::table t = v.as<sol::table>();
        for (const auto& [key, value] : t) {
            const std::string k = key.is<std::string>() ? key.as<std::string>() : std::string();
            if (k == "rate") {
                if (!value.is<double>()) throw sol::error(std::format("{}: rate must be a number (m3/s)", fn));
                out.rate = finite_arg(value.as<double>(), fn, "rate");
            } else if (k == "enabled") {
                if (!value.is<bool>()) throw sol::error(std::format("{}: enabled must be true or false", fn));
                out.enabled = value.as<bool>();
            } else {
                throw sol::error(std::format("{}: unknown key \"{}\"; expected rate or enabled", fn, k));
            }
        }
    } else {
        throw sol::error(std::format("{}: expected {{ rate = m3/s, enabled = bool }}, a boolean or a number", fn));
    }
    if (out.rate && *out.rate < 0.0f) throw sol::error(std::format("{}: rate must not be negative", fn));
    return out;
}

}  // namespace

void bind_water(ScriptHost::Impl& host) {
    ScriptHost::Impl* h = &host;
    sol::table t = host.lua.create_named_table("water");
    t["exists"] = [h]() { return sim_of(h) != nullptr; };
    t["height"] = [h](double x, double z) -> std::optional<float> {
        const water::ShallowWater* w = sim_of(h);
        if (w == nullptr) return std::nullopt;
        const water::WaterSample s =
            w->sample(finite_arg(x, "water.height(x, z)", "x"), finite_arg(z, "water.height(x, z)", "z"));
        if (!s.wet) return std::nullopt;
        return s.height;
    };
    t["depth"] = [h](double x, double z) -> std::optional<float> {
        const water::ShallowWater* w = sim_of(h);
        if (w == nullptr) return std::nullopt;
        return w->sample(finite_arg(x, "water.depth(x, z)", "x"), finite_arg(z, "water.depth(x, z)", "z")).depth;
    };
    t["velocity"] = [h](double x, double z) -> std::optional<glm::vec3> {
        const water::ShallowWater* w = sim_of(h);
        if (w == nullptr) return std::nullopt;
        const water::WaterSample s =
            w->sample(finite_arg(x, "water.velocity(x, z)", "x"), finite_arg(z, "water.velocity(x, z)", "z"));
        return glm::vec3(s.velocity.x, 0.0f, s.velocity.y);
    };
    t["wet"] = [h](double x, double z) {
        const water::ShallowWater* w = sim_of(h);
        if (w == nullptr) return false;
        return w->sample(finite_arg(x, "water.wet(x, z)", "x"), finite_arg(z, "water.wet(x, z)", "z")).wet;
    };
    t["wetness"] = [h](double x, double z) -> std::optional<float> {
        const water::ShallowWater* w = sim_of(h);
        if (w == nullptr) return std::nullopt;
        return w->sample(finite_arg(x, "water.wetness(x, z)", "x"), finite_arg(z, "water.wetness(x, z)", "z")).wetness;
    };
    t["bed"] = [h](double x, double z) -> std::optional<float> {
        const water::ShallowWater* w = sim_of(h);
        if (w == nullptr) return std::nullopt;
        const float fx = finite_arg(x, "water.bed(x, z)", "x"), fz = finite_arg(z, "water.bed(x, z)", "z");
        if (!w->contains(fx, fz)) return std::nullopt;
        return w->sample(fx, fz).bed;
    };
    t["volume"] = [h]() -> std::optional<double> {
        const water::ShallowWater* w = sim_of(h);
        if (w == nullptr) return std::nullopt;
        return w->volume();
    };
    t["stats"] = [h](sol::this_state s) -> sol::object {
        const water::ShallowWater* w = sim_of(h);
        sol::state_view lua(s);
        if (w == nullptr) return sol::make_object(lua, sol::lua_nil);
        const water::ShallowWaterStats& st = w->stats();
        sol::table out = lua.create_table();
        out["max_depth"] = st.max_depth;
        out["max_speed"] = st.max_speed;
        out["wet_cells"] = st.wet_cells;
        out["substeps"] = st.substeps;
        out["step_ms"] = st.step_ms;
        return out;
    };
    t["source"] = [h](const std::string& id, sol::this_state s) -> sol::object {
        const water::ShallowWater* w = sim_of(h);
        sol::state_view lua(s);
        const int i = w != nullptr ? w->find_source(id) : -1;
        if (i < 0) return sol::make_object(lua, sol::lua_nil);
        const water::WaterSource& src = w->source(static_cast<std::size_t>(i));
        sol::table out = lua.create_table();
        out["rate"] = src.rate;
        out["enabled"] = src.enabled;
        out["x"] = src.center.x;
        out["z"] = src.center.y;
        out["radius"] = src.radius;
        return out;
    };
    t["drain"] = [h](const std::string& id, sol::this_state s) -> sol::object {
        const water::ShallowWater* w = sim_of(h);
        sol::state_view lua(s);
        const int i = w != nullptr ? w->find_drain(id) : -1;
        if (i < 0) return sol::make_object(lua, sol::lua_nil);
        const water::WaterDrain& d = w->drain(static_cast<std::size_t>(i));
        sol::table out = lua.create_table();
        out["rate"] = d.rate;
        out["enabled"] = d.enabled;
        out["outflow"] = w->drain_outflow(static_cast<std::size_t>(i));
        out["x"] = d.center.x;
        out["z"] = d.center.y;
        out["radius"] = d.radius;
        out["reach"] = d.reach;
        out["swirl"] = d.swirl;
        return out;
    };
    t["set_source"] = [h](const std::string& id, sol::object settings) {
        water::ShallowWater* w = sim_of(h);
        const int i = w != nullptr ? w->find_source(id) : -1;
        if (i < 0) return false;
        const RateEnabled r = rate_enabled_arg(settings, "water.set_source(id, settings)");
        if (r.rate) w->set_source_rate(static_cast<std::size_t>(i), *r.rate);
        if (r.enabled) w->set_source_enabled(static_cast<std::size_t>(i), *r.enabled);
        return true;
    };
    t["set_drain"] = [h](const std::string& id, sol::object settings) {
        water::ShallowWater* w = sim_of(h);
        const int i = w != nullptr ? w->find_drain(id) : -1;
        if (i < 0) return false;
        const RateEnabled r = rate_enabled_arg(settings, "water.set_drain(id, settings)");
        if (r.rate) w->set_drain_rate(static_cast<std::size_t>(i), *r.rate);
        if (r.enabled) w->set_drain_enabled(static_cast<std::size_t>(i), *r.enabled);
        return true;
    };
    t["set_rain"] = [h](double mm_h) {
        if (sim_of(h) == nullptr) return false;
        const float r = finite_arg(mm_h, "water.set_rain(mm_h)", "mm_h");
        if (r < 0.0f || r > 1000.0f) throw sol::error(std::format("water.set_rain: mm_h must be in [0, 1000], got {}", r));
        h->context.water->script_rain_mm_h = r;
        return true;
    };
    t["rain"] = [h]() -> std::optional<float> {
        if (sim_of(h) == nullptr) return std::nullopt;
        return h->context.water->script_rain_mm_h;
    };
    t["fill_to"] = [h](double level, double rate, double x, double z) {
        water::ShallowWater* w = sim_of(h);
        if (w == nullptr) return false;
        const char* fn = "water.fill_to(level, rate, x, z)";
        const float r = finite_arg(rate, fn, "rate");
        if (r < 0.0f) throw sol::error("water.fill_to: rate must not be negative (0 stops a fill)");
        w->fill_to(finite_arg(level, fn, "level"), r, finite_arg(x, fn, "x"), finite_arg(z, fn, "z"));
        return w->filling();
    };
    t["filling"] = [h]() {
        const water::ShallowWater* w = sim_of(h);
        return w != nullptr && w->filling();
    };
    t["add"] = [h](double x, double z, double radius, double m3) -> double {
        water::ShallowWater* w = sim_of(h);
        if (w == nullptr) return 0.0;
        const char* fn = "water.add(x, z, radius, m3)";
        const float r = finite_arg(radius, fn, "radius");
        if (r < 0.0f) throw sol::error("water.add: radius must not be negative");
        if (!std::isfinite(m3)) throw sol::error("water.add: m3 must be a finite number");
        return w->add_water(finite_arg(x, fn, "x"), finite_arg(z, fn, "z"), r, m3);
    };
    t["ripple"] = [h](double x, double z, double strength, sol::optional<double> radius) {
        water::ShallowWater* w = sim_of(h);
        if (w == nullptr) return false;
        const char* fn = "water.ripple(x, z, strength, radius)";
        const float fx = finite_arg(x, fn, "x"), fz = finite_arg(z, fn, "z");
        const float a = finite_arg(strength, fn, "strength");
        if (a < 0.0f || a > 10.0f) throw sol::error(std::format("water.ripple: strength must be in [0, 10] m, got {}", a));
        float r = radius ? finite_arg(*radius, fn, "radius") : 4.0f;
        if (r <= 0.0f || r > 1000.0f) throw sol::error(std::format("water.ripple: radius must be in (0, 1000] m, got {}", r));
        // The solver needs a few cells to make a ring that runs out.
        r = std::max(r, 2.0f * w->cell_size());
        if (!w->sample(fx, fz).wet) return false;
        w->disturb(fx, fz, r, a);
        const double now = h->context.time != nullptr ? h->context.time->elapsed : 0.0;
        h->context.water->add_ripple(glm::vec2(fx, fz), r, a, now);
        return true;
    };
    t["raycast"] = [h](const glm::vec3& origin, const glm::vec3& dir, sol::optional<double> max) -> std::optional<glm::vec3> {
        const water::ShallowWater* w = sim_of(h);
        if (w == nullptr) return std::nullopt;
        const char* fn = "water.raycast(origin, dir, max)";
        const float len = glm::length(dir);
        if (!std::isfinite(len) || len <= 0.0f) throw sol::error("water.raycast: dir must be a non-zero vec3");
        const float reach = max ? finite_arg(*max, fn, "max") : 2000.0f;
        if (reach <= 0.0f) return std::nullopt;
        const glm::vec3 d = dir / len;
        // March in half cells; at the first step that goes from above the water to below it,
        // bisect for the surface. A dry point has no surface (keeps marching).
        const auto below = [&](float t, float& surface) {
            const glm::vec3 p = origin + d * t;
            const water::WaterSample s = w->sample(p.x, p.z);
            surface = s.height;
            return s.wet && p.y <= s.height;
        };
        const float step = 0.5f * w->cell_size();
        const int steps = static_cast<int>(std::min(std::ceil(reach / step), 200000.0f));
        float surface = 0.0f;
        bool was_below = below(0.0f, surface);
        for (int i = 1; i <= steps; ++i) {
            const float t1 = std::min(reach, static_cast<float>(i) * step);
            const bool now_below = below(t1, surface);
            if (now_below && !was_below) {
                float a = t1 - step, b = t1;
                for (int k = 0; k < 16; ++k) {
                    const float m = 0.5f * (a + b);
                    (below(m, surface) ? b : a) = m;
                }
                below(b, surface);
                const glm::vec3 p = origin + d * b;
                return glm::vec3(p.x, surface, p.z);
            }
            was_below = now_below;
        }
        return std::nullopt;
    };
    t["set_look"] = [h](sol::table settings) {
        if (sim_of(h) == nullptr) return false;
        read_look(settings, "water.set_look", h->context.water->look, kWaterLook);
        return true;
    };
    t["set_wind"] = [h](double speed, sol::optional<double> direction) {
        if (sim_of(h) == nullptr) return false;
        const char* fn = "water.set_wind(speed, direction)";
        const float s = finite_arg(speed, fn, "speed");
        if (s < 0.0f || s > 40.0f) throw sol::error(std::format("water.set_wind: speed must be in [0, 40] m/s, got {}", s));
        water::WaterControl& c = *h->context.water;
        c.waves.wind_speed = s;
        if (direction) c.waves.wind_direction = finite_arg(*direction, fn, "direction");
        c.wind_from_scene = false;  // the script's wind from now on
        return true;
    };
    t["wind"] = [h]() -> std::tuple<std::optional<float>, std::optional<float>> {
        if (sim_of(h) == nullptr) return {std::nullopt, std::nullopt};
        const ocean::WaveDesc& w = h->context.water->waves;
        return {w.wind_speed, w.wind_direction};
    };

    // The ocean's two run-time additions (the `ocean` table is made by bind_ocean, before this).
    sol::table o = host.lua["ocean"].get_or_create<sol::table>();
    o["set_sea_level"] = [h](double y) {
        ocean::OceanWaves* oc = h->context.ocean;
        if (oc == nullptr) throw sol::error("ocean.set_sea_level: the scene has no ocean");
        oc->set_sea_level(finite_arg(y, "ocean.set_sea_level(y)", "y"));
    };
    o["set_look"] = [h](sol::table settings) {
        if (h->context.ocean_look == nullptr) throw sol::error("ocean.set_look: the scene has no ocean");
        read_look(settings, "ocean.set_look", *h->context.ocean_look, kOceanLook);
    };
}

}  // namespace engine::bindings
