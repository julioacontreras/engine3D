// Ocean queries and wind (Phase 9b). World coordinates in metres; the scene's `ocean` component
// (docs/scene-format.md). The heights are the CPU waves that buoyancy uses (the long waves of
// the GPU simulation; ripples shorter than a few metres are not included).
//
// ocean.*:
//   ocean.exists() -> bool                   the scene has an ocean
//   ocean.height(x, z) -> number or nil      world height of the water surface at (x, z) now
//                                            (nil without an ocean)
//   ocean.normal(x, z) -> vec3 or nil        unit normal of the surface at (x, z)
//   ocean.velocity(x, z) -> vec3 or nil      velocity of the water at the surface (m/s)
//   ocean.sea_level() -> number or nil       height of the calm sea (the ocean entity's y)
//   ocean.wind() -> speed, direction         m/s and yaw in degrees (nil without an ocean)
//   ocean.set_wind(speed[, direction])       new wind: the waves change at once (GPU, buoyancy
//                                            and these queries); direction keeps its value when
//                                            omitted. Speed 0..40 m/s.
//   ocean.set_waves{ wave_scale = , choppiness = , fetch = , spread = }
//                                            other wave settings (any subset), applied at once

#include <algorithm>
#include <cmath>
#include <format>
#include <optional>
#include <tuple>

#include "scripting/bindings/Bindings.h"
#include "simulation/OceanWaves.h"

namespace engine::bindings {
namespace {

float finite_arg(double v, const char* fn, const char* name) {
    if (!std::isfinite(v)) throw sol::error(std::format("{}: {} must be a finite number", fn, name));
    return static_cast<float>(v);
}

}  // namespace

void bind_ocean(ScriptHost::Impl& host) {
    ScriptHost::Impl* h = &host;
    sol::table t = host.lua.create_named_table("ocean");
    t["exists"] = [h]() { return h->context.ocean != nullptr; };
    t["height"] = [h](double x, double z) -> std::optional<float> {
        ocean::OceanWaves* o = h->context.ocean;
        if (o == nullptr) return std::nullopt;
        return o->height(finite_arg(x, "ocean.height(x, z)", "x"), finite_arg(z, "ocean.height(x, z)", "z"));
    };
    t["normal"] = [h](double x, double z) -> std::optional<glm::vec3> {
        ocean::OceanWaves* o = h->context.ocean;
        if (o == nullptr) return std::nullopt;
        return o->normal(finite_arg(x, "ocean.normal(x, z)", "x"), finite_arg(z, "ocean.normal(x, z)", "z"));
    };
    t["velocity"] = [h](double x, double z) -> std::optional<glm::vec3> {
        ocean::OceanWaves* o = h->context.ocean;
        if (o == nullptr) return std::nullopt;
        return o->sample(finite_arg(x, "ocean.velocity(x, z)", "x"), finite_arg(z, "ocean.velocity(x, z)", "z")).velocity;
    };
    t["sea_level"] = [h]() -> std::optional<float> {
        if (h->context.ocean == nullptr) return std::nullopt;
        return h->context.ocean->sea_level();
    };
    t["wind"] = [h]() -> std::tuple<std::optional<float>, std::optional<float>> {
        if (h->context.ocean == nullptr) return {std::nullopt, std::nullopt};
        const ocean::WaveDesc& w = h->context.ocean->waves();
        return {w.wind_speed, w.wind_direction};
    };
    t["set_wind"] = [h](double speed, sol::optional<double> direction) {
        ocean::OceanWaves* o = h->context.ocean;
        if (o == nullptr) throw sol::error("ocean.set_wind: the scene has no ocean");
        ocean::WaveDesc w = o->waves();
        const float s = finite_arg(speed, "ocean.set_wind(speed, direction)", "speed");
        if (s < 0.0f || s > 40.0f) {
            throw sol::error(std::format("ocean.set_wind: speed must be in [0, 40] m/s, got {}", s));
        }
        w.wind_speed = s;
        if (direction) w.wind_direction = finite_arg(*direction, "ocean.set_wind(speed, direction)", "direction");
        if (w != o->waves()) o->configure(w, o->sea_level());
    };
    t["set_waves"] = [h](sol::table settings) {
        ocean::OceanWaves* o = h->context.ocean;
        if (o == nullptr) throw sol::error("ocean.set_waves: the scene has no ocean");
        ocean::WaveDesc w = o->waves();
        auto read = [&](const char* key, float& out, float lo, float hi) {
            const sol::object v = settings[key];
            if (!v.valid()) return;
            if (!v.is<double>()) throw sol::error(std::format("ocean.set_waves: {} must be a number", key));
            const float x = finite_arg(v.as<double>(), "ocean.set_waves", key);
            if (x < lo || x > hi) throw sol::error(std::format("ocean.set_waves: {} must be in [{}, {}], got {}", key, lo, hi, x));
            out = x;
        };
        read("wave_scale", w.wave_scale, 0.0f, 4.0f);
        read("choppiness", w.choppiness, 0.0f, 2.0f);
        read("fetch", w.fetch, 1000.0f, 1.0e7f);
        read("spread", w.spread, 0.0f, 1.0f);
        if (w != o->waves()) o->configure(w, o->sea_level());
    };
}

}  // namespace engine::bindings
