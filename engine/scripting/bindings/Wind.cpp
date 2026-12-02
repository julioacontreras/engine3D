// The scene's wind (Phase 9c): the `wind` component (docs/scene-format.md), shared by particles,
// vegetation and (when its file gives no wind) the ocean. Changes apply on the next frame
// everywhere. Directions are yaw in degrees of where the wind blows toward (0 = -Z, 90 = -X).
//
// wind.*:
//   wind.speed() -> number                 mean speed (m/s)
//   wind.set_speed(s)                      0..60 m/s
//   wind.direction() -> number             degrees
//   wind.set_direction(degrees)
//   wind.gusts() -> strength, size         gust strength (0..1) and gust size (m)
//   wind.set_gusts(strength[, size])       strength 0..1, size 5..1000 m
//   wind.turbulence() -> number            0..1
//   wind.set_turbulence(x)
//   wind.set{ speed =, direction =, gusts =, gust_size =, turbulence =, updraft = }
//                                          any subset at once
//   wind.velocity() -> vec3                the mean wind as a velocity (m/s)
//   wind.at(position) -> vec3              the wind at a world position now, gusts and swirls
//                                          included (what particles and plants feel there)
//   wind.gust(position) -> number          the gust factor there (1 = the mean speed)
// scene.set_wind(v) / scene.wind() (Phase 6c) set and read the mean wind as a velocity.

#include <cmath>
#include <format>
#include <tuple>

#include "scripting/bindings/Bindings.h"

namespace engine::bindings {
namespace {

float checked(double v, const char* fn, const char* name, double lo, double hi) {
    if (!std::isfinite(v)) throw sol::error(std::format("{}: {} must be a finite number", fn, name));
    if (v < lo || v > hi) throw sol::error(std::format("{}: {} must be in [{}, {}], got {}", fn, name, lo, hi, v));
    return static_cast<float>(v);
}

wind::WindDesc& desc(ScriptHost::Impl* h, const char* fn) {
    if (h->context.wind == nullptr) throw sol::error(std::format("{}: the wind is not available here", fn));
    return *h->context.wind;
}

}  // namespace

void bind_wind(ScriptHost::Impl& host) {
    ScriptHost::Impl* h = &host;
    sol::table t = host.lua.create_named_table("wind");
    t["speed"] = [h]() { return h->context.wind != nullptr ? h->context.wind->speed : 0.0f; };
    t["set_speed"] = [h](double s) { desc(h, "wind.set_speed").speed = checked(s, "wind.set_speed(s)", "s", 0.0, 60.0); };
    t["direction"] = [h]() { return h->context.wind != nullptr ? h->context.wind->direction : 0.0f; };
    t["set_direction"] = [h](double d) {
        desc(h, "wind.set_direction").direction = checked(d, "wind.set_direction(degrees)", "degrees", -1.0e6, 1.0e6);
    };
    t["gusts"] = [h]() -> std::tuple<float, float> {
        if (h->context.wind == nullptr) return {0.0f, 0.0f};
        return {h->context.wind->gusts, h->context.wind->gust_size};
    };
    t["set_gusts"] = [h](double strength, sol::optional<double> size) {
        wind::WindDesc& w = desc(h, "wind.set_gusts");
        w.gusts = checked(strength, "wind.set_gusts(strength, size)", "strength", 0.0, 1.0);
        if (size) w.gust_size = checked(*size, "wind.set_gusts(strength, size)", "size", 5.0, 1000.0);
    };
    t["turbulence"] = [h]() { return h->context.wind != nullptr ? h->context.wind->turbulence : 0.0f; };
    t["set_turbulence"] = [h](double x) {
        desc(h, "wind.set_turbulence").turbulence = checked(x, "wind.set_turbulence(x)", "x", 0.0, 1.0);
    };
    t["set"] = [h](sol::table settings) {
        wind::WindDesc w = desc(h, "wind.set");
        auto read = [&](const char* key, float& out, double lo, double hi) {
            const sol::object v = settings[key];
            if (!v.valid()) return;
            if (!v.is<double>()) throw sol::error(std::format("wind.set: {} must be a number", key));
            out = checked(v.as<double>(), "wind.set", key, lo, hi);
        };
        for (const auto& [k, v] : settings) {
            const std::string key = k.is<std::string>() ? k.as<std::string>() : std::string();
            if (key != "speed" && key != "direction" && key != "gusts" && key != "gust_size" && key != "turbulence" &&
                key != "updraft") {
                throw sol::error(std::format("wind.set: unknown key \"{}\" (speed, direction, gusts, gust_size, "
                                             "turbulence, updraft)",
                                             key));
            }
            (void)v;
        }
        read("speed", w.speed, 0.0, 60.0);
        read("direction", w.direction, -1.0e6, 1.0e6);
        read("gusts", w.gusts, 0.0, 1.0);
        read("gust_size", w.gust_size, 5.0, 1000.0);
        read("turbulence", w.turbulence, 0.0, 1.0);
        read("updraft", w.updraft, -20.0, 20.0);
        *h->context.wind = w;  // all or nothing: a bad value above changed nothing
    };
    t["velocity"] = [h]() { return h->context.wind != nullptr ? wind::mean_velocity(*h->context.wind) : glm::vec3(0.0f); };
    t["at"] = [h](const glm::vec3& p) {
        if (h->context.wind == nullptr) return glm::vec3(0.0f);
        if (!std::isfinite(p.x + p.y + p.z)) throw sol::error("wind.at(position): position must be finite");
        const wind::WindPhase phase = h->context.wind_phase != nullptr ? *h->context.wind_phase : wind::WindPhase{};
        return wind::wind_at(*h->context.wind, phase, p);
    };
    t["gust"] = [h](const glm::vec3& p) {
        if (h->context.wind == nullptr) return 1.0f;
        if (!std::isfinite(p.x + p.y + p.z)) throw sol::error("wind.gust(position): position must be finite");
        const wind::WindPhase phase = h->context.wind_phase != nullptr ? *h->context.wind_phase : wind::WindPhase{};
        return wind::gust_factor(*h->context.wind, phase, p);
    };
}

}  // namespace engine::bindings
