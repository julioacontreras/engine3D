#pragma once

// Run-time control of the scene's terrain water (Lua water.*): what scripts change besides the
// simulation itself. Owned by the GameSession next to its water::ShallowWater; the Lua binding
// writes it, the session applies it at the fixed steps (rain) and hands it to the renderer
// every frame (look, wind, ripples). Plain data, main thread only, no allocation after start.

#include <array>
#include <cstddef>

#include <glm/glm.hpp>

#include "simulation/WaterDesc.h"

namespace engine::water {

class ShallowWater;

// A splash a script made (water.ripple): the solver got its `disturb` at once; the renderer's
// local wave simulation is pushed by it while it fades (kRippleSeconds).
struct WaterRipple {
    glm::vec2 position{0.0f};  // world x, z
    float radius = 2.0f;       // m
    float strength = 1.0f;     // m (amplitude)
    double time = -1.0e9;      // game time (s) it was made
};

inline constexpr std::size_t kMaxRipples = 16;
inline constexpr double kRippleSeconds = 1.0;

struct WaterControl {
    ShallowWater* sim = nullptr;  // null: the scene has no water (Lua answers nil / false)
    // Script rain (water.set_rain), mm/h: added to the scene's `rain` and the weather's.
    float script_rain_mm_h = 0.0f;
    // The look and the detail waves as scripts changed them (water.set_look, water.set_wind).
    WaterLook look;
    ocean::WaveDesc waves;
    // The detail waves follow the scene's wind (the file gave none and no script set one).
    bool wind_from_scene = false;
    // The most recent script ripples (a ring; the oldest is replaced).
    std::array<WaterRipple, kMaxRipples> ripples{};
    std::size_t next_ripple = 0;

    void add_ripple(glm::vec2 position, float radius, float strength, double now) {
        ripples[next_ripple] = WaterRipple{position, radius, strength, now};
        next_ripple = (next_ripple + 1) % ripples.size();
    }
};

}  // namespace engine::water
