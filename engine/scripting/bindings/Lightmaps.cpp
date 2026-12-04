// Baked lightmaps at run time (Phase 10b; docs/scene-format.md "lightmaps"). Changes apply on the
// next frame.
//
// lightmaps.*:
//   lightmaps.exists() -> bool        the scene runs with a bake (its `lightmaps` component found the files)
//   lightmaps.enabled() -> bool
//   lightmaps.set_enabled(on)         off: static surfaces are lit by the probes and the sky as without
//                                     a bake (comparisons, a light switched on that the bake did not see)
//   lightmaps.intensity() -> number
//   lightmaps.set_intensity(x)        0..16, multiplies the scene's lightmaps.intensity

#include <cmath>
#include <format>

#include "scripting/bindings/Bindings.h"

namespace engine::bindings {

void bind_lightmaps(ScriptHost::Impl& host) {
    ScriptHost::Impl* h = &host;
    auto control = [h](const char* fn) -> lightmap::LightmapControl& {
        if (h->context.lightmap_control == nullptr) throw sol::error(std::format("{}: lightmaps are not available here", fn));
        return *h->context.lightmap_control;
    };
    sol::table lm = host.lua.create_named_table("lightmaps");
    lm["exists"] = [h]() { return h->context.lightmaps_baked; };
    lm["enabled"] = [h]() { return h->context.lightmap_control != nullptr && h->context.lightmap_control->enabled; };
    lm["set_enabled"] = [control](bool on) { control("lightmaps.set_enabled").enabled = on; };
    lm["intensity"] = [h]() {
        return h->context.lightmap_control != nullptr ? h->context.lightmap_control->intensity : 1.0f;
    };
    lm["set_intensity"] = [control](double x) {
        if (!std::isfinite(x) || x < 0.0 || x > 16.0) {
            throw sol::error(std::format("lightmaps.set_intensity(x): x must be a number in [0, 16], got {}", x));
        }
        control("lightmaps.set_intensity").intensity = static_cast<float>(x);
    };
}

}  // namespace engine::bindings
