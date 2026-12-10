#pragma once

// Thunder after lightning (Phase 9; README "Weather"): each flash the weather starts is heard
// later, by the time sound takes to come from the flash to the listener (343 m/s), quieter and
// lower the farther it is (distant thunder is a low rumble: the air absorbs the high
// frequencies). This is the timing and the mix only; the session plays the sound through the
// audio engine when an event is due. Deterministic: no randomness, no clock.

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

#include <glm/vec3.hpp>

namespace engine::weather {

inline constexpr float kSpeedOfSound = 343.0f;  // m/s, air at 20 C

struct ThunderEvent {
    float delay = 0.0f;       // seconds left until it is heard
    float distance = 0.0f;    // m from the listener when it flashed
    float volume = 0.0f;      // linear gain
    float pitch = 1.0f;       // playback rate (lower = farther)
    glm::vec3 direction{0.0f, 1.0f, 0.0f};  // from the listener toward the flash (normalized)
};

class ThunderScheduler {
public:
    // Events waiting at once; a flash beyond this replaces the one due last (the farthest).
    static constexpr std::size_t kMaxPending = 8;
    // Full volume up to this distance, then 1/d; never below kMinVolume of `volume`.
    static constexpr float kReferenceDistance = 1500.0f;
    static constexpr float kMinVolume = 0.08f;

    // A flash at `flash` heard from `listener`; `volume` scales the result.
    void flash(const glm::vec3& listener, const glm::vec3& flash, float volume = 1.0f);
    // Advances the clock by `dt` seconds and writes the events that are now due into `out`
    // (oldest first); returns how many (at most out.size(); the rest stay due for next time).
    std::size_t update(float dt, std::span<ThunderEvent> out);
    void clear() { count_ = 0; }
    std::size_t pending() const { return count_; }
    const ThunderEvent& event(std::size_t i) const { return pending_[i]; }

    // The mix for a distance (also used by tests).
    static float volume_at(float distance);
    static float pitch_at(float distance);

private:
    std::array<ThunderEvent, kMaxPending> pending_{};
    std::size_t count_ = 0;
};

}  // namespace engine::weather
