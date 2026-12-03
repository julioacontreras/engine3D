// Light probes (Phase 10a): the scene's irradiance probe volume (`light_probes` component) and
// local reflection probes (`reflection_probe` components); docs/scene-format.md. Changes apply on
// the next frame. Without a GPU that ray traces, the calls still work but nothing changes on
// screen (the renderer keeps the sky's light).
//
// light_probes.*:
//   light_probes.exists() -> bool           the scene has a probe volume
//   light_probes.enabled() -> bool
//   light_probes.set_enabled(on)            off: the volume is not updated or used (sky light only)
//   light_probes.intensity() -> number
//   light_probes.set_intensity(x)           0..16, multiplies the volume's own intensity
//   light_probes.update_rate() -> number
//   light_probes.set_update_rate(x)         0..4, multiplies the probes updated per frame (0 = frozen)
//   light_probes.update()                   every probe relearns its light quickly (one sweep without
//                                           hysteresis): after a big change, a door opening, lights on
// reflection_probe.*:
//   reflection_probe.count() -> number      reflection probes in use
//   reflection_probe.update([entity])       recapture every probe, or the entity's (spread over frames)

#include <algorithm>
#include <cmath>
#include <format>

#include "ecs/Components.h"
#include "scripting/bindings/Bindings.h"

namespace engine::bindings {
namespace {

probes::ProbeControl& control(ScriptHost::Impl* h, const char* fn) {
    if (h->context.probe_control == nullptr) throw sol::error(std::format("{}: light probes are not available here", fn));
    return *h->context.probe_control;
}

float checked(double v, const char* fn, double lo, double hi) {
    if (!std::isfinite(v)) throw sol::error(std::format("{}: the value must be a finite number", fn));
    if (v < lo || v > hi) throw sol::error(std::format("{}: the value must be in [{}, {}], got {}", fn, lo, hi, v));
    return static_cast<float>(v);
}

}  // namespace

void bind_probes(ScriptHost::Impl& host) {
    ScriptHost::Impl* h = &host;
    sol::table lp = host.lua.create_named_table("light_probes");
    lp["exists"] = [h]() { return h->context.light_probe_volume; };
    lp["enabled"] = [h]() { return h->context.probe_control != nullptr && h->context.probe_control->enabled; };
    lp["set_enabled"] = [h](bool on) { control(h, "light_probes.set_enabled").enabled = on; };
    lp["intensity"] = [h]() { return h->context.probe_control != nullptr ? h->context.probe_control->intensity : 1.0f; };
    lp["set_intensity"] = [h](double x) {
        control(h, "light_probes.set_intensity").intensity = checked(x, "light_probes.set_intensity(x)", 0.0, 16.0);
    };
    lp["update_rate"] = [h]() {
        return h->context.probe_control != nullptr ? h->context.probe_control->update_rate : 1.0f;
    };
    lp["set_update_rate"] = [h](double x) {
        control(h, "light_probes.set_update_rate").update_rate = checked(x, "light_probes.set_update_rate(x)", 0.0, 4.0);
    };
    lp["update"] = [h]() { ++control(h, "light_probes.update").relight_serial; };

    sol::table rp = host.lua.create_named_table("reflection_probe");
    rp["count"] = [h]() { return static_cast<std::uint32_t>(h->context.reflection_probes.size()); };
    rp["update"] = [h](sol::optional<const LuaEntity&> target) {
        probes::ProbeControl& c = control(h, "reflection_probe.update");
        if (!target) {
            ++c.capture_serial;
            return;
        }
        target->require_alive("reflection_probe.update");
        const std::vector<entt::entity>& list = h->context.reflection_probes;
        const auto it = std::find(list.begin(), list.end(), target->e);
        if (it == list.end()) {
            throw sol::error("reflection_probe.update(entity): the entity has no reflection_probe component (or it is "
                             "past the scene's first 8)");
        }
        ++c.probe_capture_serial[static_cast<std::size_t>(it - list.begin())];
    };
}

}  // namespace engine::bindings
