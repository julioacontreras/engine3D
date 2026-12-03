#pragma once

// Automatic exposure (eye adaptation): what a scene asks for and what scripts change at run
// time. Plain data shared by the scene format (ecs/Components.h, scene/SceneJson.cpp), the
// session, Lua and the renderer; no GPU types. See docs/scene-format.md "environment" and
// engine/rendering/README.md "Automatic exposure".
//
// The image's exposure in stops is
//     calibration + environment.exposure + weather + script offset + adaptation
// where the calibration maps a white surface lit by the sun and the sky to ~1 (README "Lights
// and exposure") and the adaptation is what the automatic exposure adds: it meters the frame (a
// center-weighted luminance histogram on the GPU, the darkest and brightest parts left out),
// computes the stops that bring the metered average to `target`, clamps them to
// [min_ev, max_ev] and moves toward them over time. The defaults never darken below the
// calibration (min_ev 0: a sunlit view looks as without it) and open up to 3 stops in dark
// interiors; environment.exposure stays the scene's compensation on top.

#include <cstdint>

namespace engine::exposure {

struct AutoExposureDesc {
    bool enabled = true;
    // Stops the adaptation may add, relative to the calibrated exposure plus compensation.
    float min_ev = 0.0f;
    float max_ev = 3.0f;
    // Adaptation rates (1/s, exponential): `speed_up` while the exposure opens (entering a dark
    // place, slower, as eyes do), `speed_down` while it closes (stepping into light).
    float speed_up = 1.5f;
    float speed_down = 3.0f;
    // Metered average (center-weighted, percentile-clipped luminance after the calibration and
    // compensation) that the adaptation brings the image to. A sunlit outdoor view meters
    // above it (no change with min_ev 0); a shaded interior far below.
    float target = 0.08f;
    friend bool operator==(const AutoExposureDesc&, const AutoExposureDesc&) = default;
};

inline constexpr float kMinEvLimit = -8.0f;  // range accepted for min_ev / max_ev
inline constexpr float kMaxEvLimit = 8.0f;

// What the renderer measured, read back a few frames late (no wait): for the overlay and Lua.
struct ExposureFeedback {
    bool valid = false;
    float adaptation_ev = 0.0f;  // stops the automatic exposure adds right now (0 when off)
    float metered = 0.0f;        // metered average luminance (calibrated, compensated)
};

// Run-time control (session state, changed by Lua exposure.*; the renderer reads it every
// frame).
enum class AutoOverride : std::uint8_t { Scene, On, Off };

struct ExposureControl {
    AutoOverride auto_override = AutoOverride::Scene;  // exposure.set_auto(): on or off whatever the scene says
    float offset_ev = 0.0f;     // stops added on top of the scene's exposure (like the weather's)
    ExposureFeedback* feedback = nullptr;  // where the renderer writes what it measured; owned by the session
};

}  // namespace engine::exposure
