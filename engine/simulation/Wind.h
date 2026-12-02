#pragma once

// The scene's wind (Phase 9c): one shared wind field that particles, vegetation and the ocean
// read. Plain data and pure functions: no GPU, Lua or JSON types. The GPU evaluates the same
// field in shaders/include/wind.slang (a line-for-line mirror of wind_at()), so grass and trees
// sway in the gusts that push the particles. See docs/scene-format.md ("wind").
//
// The field: a mean wind (direction, speed) plus
//   - gusts: patches of stronger and weaker wind about `gust_size` metres across that travel
//     downwind with the mean wind (a gust visibly rolls over a field of grass);
//   - turbulence: smaller swirls (about 6 m) that wobble the direction and the speed;
//   - an optional vertical component (`updraft`, for particles).
// Time enters through a WindPhase that the session advances every frame by the current speed
// (advance()), so a script that changes the speed never makes the gusts jump. Both phases wrap
// at the noise lattice's period (kLatticePeriod cells), where the noise repeats exactly, so
// floats on the GPU keep full precision however long the game runs.

#include <cstdint>

#include <glm/glm.hpp>

namespace engine::wind {

struct WindDesc {
    // Yaw in degrees of where the wind blows toward (0 = -Z, 90 = -X), the ocean's convention.
    float direction = 0.0f;
    float speed = 0.0f;        // mean speed (m/s) near the ground; 0 = calm
    float gusts = 0.35f;       // gust strength: share of the mean speed added at a gust's peak (0..1)
    float gust_size = 45.0f;   // metres across a gust front (5..1000)
    float turbulence = 0.25f;  // swirls: direction and speed wobble (0..1)
    float updraft = 0.0f;      // vertical wind (m/s), for particles
    friend bool operator==(const WindDesc&, const WindDesc&) = default;
};

// Where the moving parts of the field are: gust fronts (in gust_size units travelled downwind)
// and the swirls' clock (lattice cells). Both in [0, kLatticePeriod).
struct WindPhase {
    double gust = 0.0;
    double swirl = 0.0;
};

inline constexpr std::uint32_t kLatticePeriod = 256;  // noise cells before the noise repeats
inline constexpr double kSwirlRate = 0.45;            // swirl lattice cells per second
inline constexpr float kSwirlSize = 6.0f;             // metres per swirl lattice cell

// Unit horizontal vector (x, z) the wind blows toward.
glm::vec2 direction_vector(float direction_degrees);

// Moves the gusts downwind by speed * dt and the swirls by dt (wrapped).
void advance(WindPhase& phase, const WindDesc& w, double dt_seconds);

// Gust factor at p (multiplies the mean speed): from 1 - 0.5 gusts (lulls) to 1 + 1.5 gusts.
float gust_factor(const WindDesc& w, const WindPhase& phase, const glm::vec3& p);

// Wind velocity (m/s, world space) at p.
glm::vec3 wind_at(const WindDesc& w, const WindPhase& phase, const glm::vec3& p);

// The mean wind as a velocity (no gusts or turbulence).
glm::vec3 mean_velocity(const WindDesc& w);

// A velocity -> direction, speed and updraft (the other fields are kept). Used by
// scene.set_wind(v) and environment.wind, which predate the wind component. A vector without
// horizontal speed keeps the direction.
void set_from_velocity(WindDesc& w, const glm::vec3& velocity);

// Value noise on an integer lattice that repeats every kLatticePeriod cells, in [0, 1];
// identical in wind.slang. Exposed for tests.
float value_noise(float x, float y, std::uint32_t seed);

}  // namespace engine::wind
