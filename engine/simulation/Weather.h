#pragma once

// The scene's weather (Phase 9c): one set of parameters that drives clouds, light, fog, wind,
// precipitation and wet surfaces together, blended over time between named states. Plain data
// and a small state machine: no GPU, Lua or JSON types (the session applies the values to the
// wind, the renderer and the rain / snow effects; scripts use weather.*). See
// docs/scene-format.md ("weather") and engine/scripting/README.md ("Weather").
//
// Every parameter blends on its own (from its value when the change was asked to the target,
// smoothstep over the transition time), so a script can start a storm and, halfway through,
// lower the rain alone without a jump. set_state() targets the state's preset for every
// parameter and drops earlier per-parameter changes; set() changes one parameter until the next
// set_state().
//
// Slow quantities are integrated, not blended: surfaces get wet while it rains (about 25 s to
// soak) and dry slowly afterwards (about 2 minutes), snow settles while it snows and melts
// after it stops. Lightning flashes come at random (a seeded generator: deterministic) at the
// `lightning` rate, each a burst of two or three strokes.

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

#include <glm/glm.hpp>

namespace engine::weather {

enum class State : std::uint8_t { Clear, Cloudy, Rain, Fog, Storm, Snow };
inline constexpr std::size_t kStateCount = 6;

std::string_view state_name(State s);
std::optional<State> parse_state(std::string_view name);
// "clear, cloudy, rain, fog, storm, snow" (error messages).
std::string_view state_names();

// The blended parameters. Units and ranges in kParams.
enum class Param : std::uint8_t {
    CloudCoverage,  // share of the sky covered by clouds (0..1)
    CloudDensity,   // optical thickness multiplier of the clouds (0.1..4)
    CloudDarkness,  // darker cloud undersides (0..1)
    Sun,            // multiplier on the sun's direct light (0..2), on top of the cloud shadows
    Sky,            // multiplier on the sky's light (ambient, background) (0..2)
    Exposure,       // exposure offset in stops (-4..4): overcast scenes open up
    Fog,            // height fog density added to the scene's fog (1/m, 0..0.1)
    WindSpeed,      // mean wind (m/s, 0..60); with drive_wind
    Gusts,          // gust strength (0..1)
    Turbulence,     // swirls (0..1)
    Rain,           // rain intensity (0..1.5): the rain effect's rate, wetting
    Snow,           // snowfall intensity (0..1.5)
    Lightning,      // flashes per minute (0..30)
    Count
};
inline constexpr std::size_t kParamCount = static_cast<std::size_t>(Param::Count);
using Values = std::array<float, kParamCount>;

struct ParamInfo {
    std::string_view name;  // JSON key and weather.set key
    float min = 0.0f, max = 1.0f;
};
const std::array<ParamInfo, kParamCount>& params();
std::optional<Param> parse_param(std::string_view name);
// "cloud_coverage, cloud_density, ..." (error messages).
std::string_view param_names();

// The preset values of a state.
Values preset(State s);

// The scene component (docs/scene-format.md "weather").
struct WeatherDesc {
    State state = State::Clear;
    bool drive_wind = true;    // the weather sets the wind's speed, gusts and turbulence
    float wetness = -1.0f;     // starting wetness (0..1); < 0 = from the state (rain and storm start wet)
    float snow_cover = -1.0f;  // starting snow cover (0..1); < 0 = from the state
    std::uint32_t seed = 1;    // lightning
    // Starting values that replace the state's preset (weather.set from the first frame).
    std::array<bool, kParamCount> has_override{};
    Values overrides{};
    friend bool operator==(const WeatherDesc&, const WeatherDesc&) = default;
};

class WeatherSystem {
public:
    static constexpr float kSoakSeconds = 25.0f;    // full rain wets a dry surface in this time
    static constexpr float kDrySeconds = 120.0f;    // a soaked surface dries in this time without rain
    static constexpr float kSettleSeconds = 60.0f;  // full snowfall covers the ground in this time
    static constexpr float kMeltSeconds = 180.0f;

    // Jumps to the description's state and starting values (no transition).
    void reset(const WeatherDesc& desc);
    // Blends every parameter toward the state's preset over `seconds` (0 = at once) and drops
    // earlier set() changes.
    void set_state(State s, float seconds);
    // Blends one parameter toward `value` (clamped to its range) over `seconds`.
    void set(Param p, float value, float seconds);
    // Advances the blends, wetness, snow cover and lightning.
    void update(double dt_seconds);
    // Starts a lightning flash now (scripts, tests).
    void flash_now();

    float value(Param p) const { return current_[static_cast<std::size_t>(p)]; }
    const Values& values() const { return current_; }
    float target(Param p) const { return to_[static_cast<std::size_t>(p)]; }
    State state() const { return state_; }
    // 0 at the start of the last set_state() transition, 1 when every parameter has arrived.
    float progress() const;
    bool drive_wind() const { return drive_wind_; }
    void set_drive_wind(bool on) { drive_wind_ = on; }
    float wetness() const { return wetness_; }
    float snow_cover() const { return snow_cover_; }
    void set_wetness(float w);
    void set_snow_cover(float s);
    // Lightning brightness this frame (0 = none, about 1 at a stroke's peak) and where the
    // strokes are, relative to the listener (x, z metres; the session adds the camera).
    float flash() const { return flash_; }
    glm::vec2 flash_offset() const { return flash_offset_; }
    std::uint64_t flash_count() const { return flash_count_; }  // bursts started so far

private:
    void start_burst();
    float random01();
    void recompute(std::size_t i);

    State state_ = State::Clear;
    bool drive_wind_ = true;
    Values from_{}, to_{}, current_{}, elapsed_{}, duration_{};
    float wetness_ = 0.0f, snow_cover_ = 0.0f;
    std::uint64_t rng_ = 1;
    double until_next_flash_ = 0.0;  // seconds; set when the rate becomes positive
    bool flash_scheduled_ = false;
    // The current burst: stroke start times (s since the burst began) and peaks.
    std::array<float, 3> stroke_time_{}, stroke_peak_{};
    std::uint32_t strokes_ = 0;
    double burst_age_ = 1e9;
    float flash_ = 0.0f;
    glm::vec2 flash_offset_{0.0f};
    std::uint64_t flash_count_ = 0;
};

}  // namespace engine::weather
