// Exposure at run time (README "Automatic exposure" in engine/rendering, docs/scene-format.md
// "environment"). Changes apply on the next frame.
//
// exposure.*:
//   exposure.auto() -> bool           the automatic exposure (eye adaptation) is on: the scene's
//                                     environment.auto_exposure unless a script switched it
//   exposure.set_auto(on)             on or off whatever the scene says (off: the exposure is the
//                                     calibration plus environment.exposure, as before)
//   exposure.offset() -> number
//   exposure.set_offset(ev)           stops added on top of the scene's exposure, -8..8 (a fade to
//                                     black, a flash); the automatic exposure adapts on top
//   exposure.adaptation() -> number   stops the automatic exposure adds right now (read back from
//                                     the GPU a few frames late; 0 when off or not measured yet)

#include <cmath>
#include <format>

#include "scripting/bindings/Bindings.h"

namespace engine::bindings {
namespace {

exposure::ExposureControl& control(ScriptHost::Impl* h, const char* fn) {
    if (h->context.exposure_control == nullptr) throw sol::error(std::format("{}: exposure is not available here", fn));
    return *h->context.exposure_control;
}

}  // namespace

void bind_exposure(ScriptHost::Impl& host) {
    ScriptHost::Impl* h = &host;
    sol::table ex = host.lua.create_named_table("exposure");
    ex["auto"] = [h]() {
        const exposure::ExposureControl* c = h->context.exposure_control;
        if (c == nullptr || c->auto_override == exposure::AutoOverride::Scene) return h->context.scene_auto_exposure;
        return c->auto_override == exposure::AutoOverride::On;
    };
    ex["set_auto"] = [h](bool on) {
        control(h, "exposure.set_auto").auto_override = on ? exposure::AutoOverride::On : exposure::AutoOverride::Off;
    };
    ex["offset"] = [h]() { return h->context.exposure_control != nullptr ? h->context.exposure_control->offset_ev : 0.0f; };
    ex["set_offset"] = [h](double ev) {
        if (!std::isfinite(ev) || ev < -8.0 || ev > 8.0) {
            throw sol::error(std::format("exposure.set_offset(ev): ev must be a number in [-8, 8], got {}", ev));
        }
        control(h, "exposure.set_offset").offset_ev = static_cast<float>(ev);
    };
    ex["adaptation"] = [h]() {
        const exposure::ExposureFeedback* f = h->context.exposure_feedback;
        return f != nullptr && f->valid ? f->adaptation_ev : 0.0f;
    };
}

}  // namespace engine::bindings
