#pragma once

// Parameters of terrain water (lakes, reservoirs, rivers): plain data shared by the scene
// format (the `water` component), the shallow-water simulation (simulation/ShallowWater.h)
// and the renderer (rendering/WaterRenderer.h). No GPU, Jolt, Lua or JSON types.
//
// Unlike the ocean (an endless plane at one height), this water lives on a rectangle of the
// terrain and finds its own level: it fills basins, runs down valleys, pours out of open
// borders and drains, and is filled by sources and rain. The simulation runs on the CPU and is
// deterministic; `quality` only changes how it is drawn, never how it moves.
//
// Coordinates: the rectangle is centred on the water entity's world x / z (its y, rotation and
// scale are ignored). Source and drain positions in the scene file are relative to that centre;
// at run time (Lua, the simulation) they are world x / z.

#include <cstdint>
#include <string>
#include <vector>

#include <glm/glm.hpp>

#include "simulation/OceanDesc.h"

namespace engine::water {

inline constexpr std::uint32_t kMaxCellsPerSide = 4096;
inline constexpr std::uint32_t kMaxSources = 16;
inline constexpr std::uint32_t kMaxDrains = 16;

// Water poured in over a disc (a river entering the grid, a spring, a tap).
struct WaterSource {
    std::string id;
    glm::vec2 center{0.0f};  // x, z
    float radius = 4.0f;     // m
    float rate = 10.0f;      // m^3/s
    bool enabled = true;
};

// Water taken out over a disc (a spillway, a plughole, an outlet).
struct WaterDrain {
    std::string id;
    glm::vec2 center{0.0f};
    float radius = 4.0f;      // m
    float rate = 50.0f;       // most m^3/s it can take (less when there is not enough water)
    bool enabled = false;
    // Where the water is taken from: 0 = only the disc. Larger: also from the water within
    // `reach` metres (evenly, fading over the last quarter), so a big lake drains in seconds with
    // its level falling evenly instead of a hole forming at the drain. The whirlpool still turns
    // at the centre.
    float reach = 0.0f;       // m
    // Whirlpool: circulation (m^2/s) when the drain takes its full rate (less with less water);
    // the sign is the turning direction (positive = counter-clockwise seen from above).
    // 0 = no whirlpool.
    float swirl = 60.0f;
    float core_radius = 3.0f;   // m: the vortex turns as a solid body inside this radius
    float max_funnel = 4.0f;    // m: deepest the funnel can be
};

enum class Border : std::uint8_t {
    Closed,  // a wall: no water crosses it
    Open,    // water flows out freely
};

// How the water looks. Colors are linear RGB. The same meaning as ocean::OceanLook (and the
// same shading), plus what only moving terrain water has.
struct WaterLook {
    glm::vec3 deep_color{0.012f, 0.050f, 0.060f};
    glm::vec3 shallow_color{0.45f, 0.75f, 0.62f};
    float clarity = 4.0f;          // metres (0.5..50)
    glm::vec3 foam_color{0.9f, 0.92f, 0.95f};
    float foam_amount = 0.3f;      // whitecaps from the wind waves (0..1)
    float shore_foam = 0.4f;       // foam where the water meets the ground (0..1)
    float flow_foam = 0.6f;        // foam on fast, rough flow (rapids, the spillway) (0..1)
    float subsurface = 1.0f;       // 0..2
    float refraction = 1.0f;       // 0..2
    float wakes = 1.0f;            // 0..2
    float caustics = 1.0f;         // 0..2
    float wetness = 1.0f;          // how dark and glossy the ground stays after the water leaves (0..1)
    friend bool operator==(const WaterLook&, const WaterLook&) = default;
};

struct WaterDesc {
    glm::vec2 size{1024.0f, 1024.0f};  // m (x, z)
    float cell_size = 2.0f;            // m; cells per side = size / cell_size (<= kMaxCellsPerSide)
    // Simulation (see ShallowWaterDesc).
    float damping = 0.05f;
    float bed_drag = 0.02f;
    float max_speed = 25.0f;
    float wet_decay = 180.0f;
    // Borders: -x, +x, -z, +z.
    Border border[4] = {Border::Closed, Border::Closed, Border::Closed, Border::Closed};
    // Initial water: fill up to `level` (world y), only the basin connected to `fill_from`
    // (relative x, z) when it is set.
    bool has_level = false;
    float level = 0.0f;
    bool has_fill_from = false;
    glm::vec2 fill_from{0.0f};
    std::vector<WaterSource> sources;  // centres relative to the entity in the scene file
    std::vector<WaterDrain> drains;
    // Rain on the water's rectangle, mm/h. With rain_from_weather the scene's weather rain
    // (0..1) adds weather_rain_mm_h at full rain.
    float rain_mm_h = 0.0f;
    bool rain_from_weather = true;
    float weather_rain_mm_h = 40.0f;
    // Small wind waves drawn on top (the ocean's spectrum with a short fetch); they do not move
    // the water or floating bodies. When the file gives no wind, they follow the scene's wind.
    ocean::WaveDesc waves{.wind_speed = 5.0f, .wind_direction = 0.0f, .fetch = 3000.0f, .wave_scale = 1.0f,
                          .choppiness = 0.8f, .spread = 0.2f, .seed = 7, .model = ocean::WaveModel::Fft};
    bool wind_from_scene = true;
    WaterLook look;
    ocean::Quality quality = ocean::Quality::Medium;
};

// 1 mm/h in m/s.
inline constexpr float kMillimetresPerHour = 1.0f / 3600000.0f;

}  // namespace engine::water
