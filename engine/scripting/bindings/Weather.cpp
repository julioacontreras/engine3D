// The scene's weather (Phase 9c): the `weather` component (docs/scene-format.md), blended between
// states, that drives clouds, light, fog, wind, rain and snow, wet surfaces and lightning
// together (simulation/Weather.h). Changes start blending on the next frame.
//
// weather.*:
//   weather.state() -> string               the state last asked for ("clear", "cloudy", "rain",
//                                           "fog", "storm", "snow")
//   weather.set_state(name[, seconds])      blend every parameter to that state's preset over
//                                           `seconds` (default 10; 0 = at once); drops earlier
//                                           weather.set changes
//   weather.progress() -> number            0..1 through the last set_state transition
//   weather.get(name) -> number             a parameter's current (blended) value
//   weather.target(name) -> number          where it is heading
//   weather.set(name, value[, seconds])     blend one parameter (default 5 s)
//   weather.set{ name = value, ..., seconds = s }  several at once (all or nothing)
//   weather.wetness() / weather.set_wetness(x)        wet surfaces, 0..1 (rain soaks, sun dries)
//   weather.snow_cover() / weather.set_snow_cover(x)  settled snow, 0..1
//   weather.lightning() -> number           flash brightness this frame (0 = none)
//   weather.flash()                         a lightning burst now
//   weather.drives_wind() / weather.set_drives_wind(on)
//   weather.states() -> table               the state names
//   weather.parameters() -> table           the parameter names
// Parameters: cloud_coverage, cloud_density, cloud_darkness, sun, sky, exposure, fog,
// wind_speed, gusts, turbulence, rain, snow, lightning (ranges in docs/making-a-simulation.md).

#include <cmath>
#include <format>
#include <string>

#include "scripting/bindings/Bindings.h"

namespace engine::bindings {
namespace {

weather::WeatherSystem& system(ScriptHost::Impl* h, const char* fn) {
    if (h->context.weather == nullptr) {
        throw sol::error(std::format("{}: the scene has no weather; give an entity a \"weather\" component", fn));
    }
    return *h->context.weather;
}

weather::Param param(const std::string& name, const char* fn) {
    const std::optional<weather::Param> p = weather::parse_param(name);
    if (!p) throw sol::error(std::format("{}: unknown parameter \"{}\" ({})", fn, name, weather::param_names()));
    return *p;
}

float number(double v, const char* fn, const char* what, double lo, double hi) {
    if (!std::isfinite(v)) throw sol::error(std::format("{}: {} must be a finite number", fn, what));
    if (v < lo || v > hi) throw sol::error(std::format("{}: {} must be in [{}, {}], got {}", fn, what, lo, hi, v));
    return static_cast<float>(v);
}

float value_in_range(weather::Param p, double v, const char* fn) {
    const weather::ParamInfo& info = weather::params()[static_cast<std::size_t>(p)];
    return number(v, fn, std::string(info.name).c_str(), info.min, info.max);
}

}  // namespace

void bind_weather(ScriptHost::Impl& host) {
    ScriptHost::Impl* h = &host;
    sol::table t = host.lua.create_named_table("weather");
    t["state"] = [h]() -> std::string {
        if (h->context.weather == nullptr) return "clear";
        return std::string(weather::state_name(h->context.weather->state()));
    };
    t["set_state"] = [h](const std::string& name, sol::optional<double> seconds) {
        weather::WeatherSystem& w = system(h, "weather.set_state");
        const std::optional<weather::State> s = weather::parse_state(name);
        if (!s) {
            throw sol::error(std::format("weather.set_state: unknown state \"{}\" ({})", name, weather::state_names()));
        }
        w.set_state(*s, seconds ? number(*seconds, "weather.set_state(name, seconds)", "seconds", 0.0, 3600.0) : 10.0f);
    };
    t["progress"] = [h]() { return h->context.weather != nullptr ? h->context.weather->progress() : 1.0f; };
    t["get"] = [h](const std::string& name) {
        return system(h, "weather.get").value(param(name, "weather.get"));
    };
    t["target"] = [h](const std::string& name) {
        return system(h, "weather.target").target(param(name, "weather.target"));
    };
    t["set"] = sol::overload(
        [h](const std::string& name, double value, sol::optional<double> seconds) {
            weather::WeatherSystem& w = system(h, "weather.set");
            const weather::Param p = param(name, "weather.set");
            const float v = value_in_range(p, value, "weather.set(name, value, seconds)");
            w.set(p, v, seconds ? number(*seconds, "weather.set(name, value, seconds)", "seconds", 0.0, 3600.0) : 5.0f);
        },
        [h](sol::table settings) {
            weather::WeatherSystem& w = system(h, "weather.set");
            float seconds = 5.0f;
            // Checked first, applied after: a bad entry changes nothing.
            std::array<bool, weather::kParamCount> given{};
            weather::Values values{};
            for (const auto& [k, v] : settings) {
                if (!k.is<std::string>()) throw sol::error("weather.set{...}: keys must be parameter names");
                const std::string key = k.as<std::string>();
                if (!v.is<double>()) throw sol::error(std::format("weather.set{{...}}: {} must be a number", key));
                if (key == "seconds") {
                    seconds = number(v.as<double>(), "weather.set{...}", "seconds", 0.0, 3600.0);
                    continue;
                }
                const weather::Param p = param(key, "weather.set{...}");
                given[static_cast<std::size_t>(p)] = true;
                values[static_cast<std::size_t>(p)] = value_in_range(p, v.as<double>(), "weather.set{...}");
            }
            for (std::size_t i = 0; i < weather::kParamCount; ++i) {
                if (given[i]) w.set(static_cast<weather::Param>(i), values[i], seconds);
            }
        });
    t["wetness"] = [h]() { return h->context.weather != nullptr ? h->context.weather->wetness() : 0.0f; };
    t["set_wetness"] = [h](double x) {
        system(h, "weather.set_wetness").set_wetness(number(x, "weather.set_wetness(x)", "x", 0.0, 1.0));
    };
    t["snow_cover"] = [h]() { return h->context.weather != nullptr ? h->context.weather->snow_cover() : 0.0f; };
    t["set_snow_cover"] = [h](double x) {
        system(h, "weather.set_snow_cover").set_snow_cover(number(x, "weather.set_snow_cover(x)", "x", 0.0, 1.0));
    };
    t["lightning"] = [h]() { return h->context.weather != nullptr ? h->context.weather->flash() : 0.0f; };
    t["flash"] = [h]() { system(h, "weather.flash").flash_now(); };
    t["drives_wind"] = [h]() { return h->context.weather != nullptr && h->context.weather->drive_wind(); };
    t["set_drives_wind"] = [h](bool on) { system(h, "weather.set_drives_wind").set_drive_wind(on); };
    t["states"] = [h]() {
        sol::table names = h->lua.create_table();
        for (std::size_t i = 0; i < weather::kStateCount; ++i) {
            names[i + 1] = std::string(weather::state_name(static_cast<weather::State>(i)));
        }
        return names;
    };
    t["parameters"] = [h]() {
        sol::table names = h->lua.create_table();
        for (std::size_t i = 0; i < weather::kParamCount; ++i) names[i + 1] = std::string(weather::params()[i].name);
        return names;
    };
}

}  // namespace engine::bindings
