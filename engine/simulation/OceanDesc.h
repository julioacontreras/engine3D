#pragma once

// Parameters of the ocean (Phase 9b): plain data shared by the scene format (the `ocean`
// component), the CPU wave model (buoyancy, Lua queries: simulation/OceanWaves.h) and the
// renderer (rendering/OceanRenderer.h). No GPU, Jolt, Lua or JSON types. See
// docs/scene-format.md ("ocean") and engine/rendering/README.md ("Ocean").
//
// The sea is an infinite plane at the ocean entity's height with waves on it. The waves are
// three periodic tiles ("cascades") of different sizes added together, each the sum of many
// wind-driven waves (an FFT of a JONSWAP spectrum, or a few Gerstner waves in the cheap mode).
// The same deterministic spectrum drives the GPU (every wave) and the CPU (the long waves that
// move floating bodies), so the two agree on the large-scale surface.

#include <cstdint>

#include <glm/glm.hpp>

namespace engine::ocean {

inline constexpr std::uint32_t kCascades = 3;
// FFT size per cascade on the GPU (texels per tile side).
inline constexpr std::uint32_t kGpuResolution = 256;
// Tile sizes in metres. Not multiples of each other, so the tiles never line up into a
// visible repeat. Each cascade carries the wavelengths of its band (OceanSpectrum.h).
inline constexpr float kCascadeSize[kCascades] = {400.0f, 63.0f, 11.0f};
// The waves repeat exactly after this many seconds (frequencies are quantized to it), so the
// wave clock can wrap without a jump and float precision never degrades.
inline constexpr double kRepeatSeconds = 256.0;

enum class WaveModel : std::uint8_t {
    Fft,       // thousands of waves per cascade (GPU FFT); the CPU evaluates the long ones
    Gerstner,  // 8 Gerstner waves per cascade: cheaper, less natural (exact on the CPU too)
};

enum class Quality : std::uint8_t { Low, Medium, High };

// Everything that shapes the waves: two oceans with equal WaveDesc have identical waves (CPU
// and GPU). Scripts may change the wind at run time (weather); the waves follow at once.
struct WaveDesc {
    float wind_speed = 8.0f;       // m/s, 10 m above the sea; 0 = a flat sea
    float wind_direction = 0.0f;   // yaw in degrees of where the wind blows toward (0 = -Z, 90 = -X)
    float fetch = 100000.0f;       // metres of open water upwind: longer = bigger, longer waves
    float wave_scale = 1.0f;       // multiplies the wave heights (0..4)
    float choppiness = 1.0f;       // horizontal displacement: sharper crests, flatter troughs (0..2)
    float spread = 0.15f;          // share of waves that ignore the wind direction (0..1): a confused sea
    std::uint32_t seed = 1;
    WaveModel model = WaveModel::Fft;
    friend bool operator==(const WaveDesc&, const WaveDesc&) = default;
};

// How the water looks. Colors are linear RGB.
struct OceanLook {
    // Color of light scattered back by deep water (the color of the open sea under a white sky).
    glm::vec3 deep_color{0.010f, 0.045f, 0.085f};
    // What a white sea floor looks like through `clarity` metres of water: the absorption per
    // metre is -ln(shallow_color) / clarity, so shallows look turquoise and depth goes blue.
    glm::vec3 shallow_color{0.30f, 0.80f, 0.78f};
    float clarity = 3.0f;           // metres (0.5..50)
    float foam_amount = 0.5f;       // whitecaps on steep crests (0 = none, 1 = stormy)
    float shore_foam = 0.6f;        // foam where the water meets the ground (0..1)
    glm::vec3 foam_color{0.85f, 0.88f, 0.9f};
    float subsurface = 1.0f;        // light through the wave crests (0..2)
    float refraction = 1.0f;        // distortion of what is seen under the surface (0..2)
    // Local detail (0 = off, 1 = default, up to 2).
    float wakes = 1.0f;             // ripples and wakes of floating bodies and wading characters
    float shore_waves = 1.0f;       // waves that run up and break on the terrain's beaches
    float caustics = 1.0f;          // light the waves focus on the floor of shallow water
    float light_shafts = 1.0f;      // sunbeams under water
    friend bool operator==(const OceanLook&, const OceanLook&) = default;
};

struct OceanDesc {
    WaveDesc waves;
    OceanLook look;
    Quality quality = Quality::Medium;  // mesh density (LOD distance)
    friend bool operator==(const OceanDesc&, const OceanDesc&) = default;
};

// Unit horizontal vector the wind blows toward (x, z), from WaveDesc::wind_direction.
glm::vec2 wind_vector(float wind_direction_degrees);

}  // namespace engine::ocean
