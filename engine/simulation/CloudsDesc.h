#pragma once

// The scene's cloud layer (Phase 9c): plain data shared by the scene component, the weather
// system and the renderer (rendering/CloudRenderer.h; README "Volumetric clouds"). No GPU, Lua
// or JSON types. See docs/scene-format.md ("clouds").
//
// The layer is a shell of the planet between `bottom` and `top` metres above the scene's y = 0.
// Its shapes come from noise tiles that repeat every kTilePeriod metres (x `size`); the field
// drifts downwind with the scene's wind (x `speed`), so the session keeps the drift wrapped
// to that period and floats stay exact however long the game runs.

#include <cstdint>

namespace engine::clouds {

enum class Quality : std::uint8_t { Low, Medium, High };

struct CloudsDesc {
    float coverage = 0.45f;        // share of the sky covered (0 clear .. 1 overcast)
    float density = 1.0f;          // optical thickness multiplier (0.1..4): thin wisps .. dark heavy clouds
    float type = 0.5f;             // 0 flat stratus layers .. 1 towering cumulus
    float bottom = 1500.0f;        // cloud base, metres above y = 0
    float top = 4000.0f;           // cloud tops
    float speed = 1.5f;            // drift = wind x speed (winds aloft are faster than at the ground); 0 = still
    float size = 1.0f;             // feature scale (0.25..4): 2 = clouds twice as large
    float evolution = 1.0f;        // how fast shapes change as they drift (0..4)
    float darkness = 0.0f;         // darker, rain-bearing undersides (0..1); the weather drives it
    bool shadows = true;           // the layer shades the ground (sun light, fog shafts)
    float shadow_strength = 1.0f;  // 0..1
    Quality quality = Quality::Medium;
    friend bool operator==(const CloudsDesc&, const CloudsDesc&) = default;
};

// Metres after which the cloud field (weather map, base and detail noise) repeats exactly, at
// size 1. The drift offset wraps at kTilePeriod x size.
inline constexpr double kTilePeriod = 32768.0;

}  // namespace engine::clouds
