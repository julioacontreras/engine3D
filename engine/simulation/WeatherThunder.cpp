#include "simulation/WeatherThunder.h"

#include <algorithm>

#include <glm/geometric.hpp>

namespace engine::weather {

float ThunderScheduler::volume_at(float distance) {
    const float d = std::max(distance, 1.0f);
    return std::clamp(kReferenceDistance / d, kMinVolume, 1.0f);
}

float ThunderScheduler::pitch_at(float distance) {
    // 1 up to 1 km, down to 0.7 at 8 km and beyond: the rumble of a far storm.
    const float t = std::clamp((distance - 1000.0f) / 7000.0f, 0.0f, 1.0f);
    return 1.0f - 0.3f * t;
}

void ThunderScheduler::flash(const glm::vec3& listener, const glm::vec3& flash, float volume) {
    const glm::vec3 to = flash - listener;
    const float distance = glm::length(to);
    ThunderEvent e;
    e.distance = distance;
    e.delay = distance / kSpeedOfSound;
    e.volume = volume_at(distance) * std::max(volume, 0.0f);
    e.pitch = pitch_at(distance);
    e.direction = distance > 1e-3f ? to / distance : glm::vec3(0.0f, 1.0f, 0.0f);
    if (count_ == kMaxPending) {
        // Full: drop the event due last (it is the farthest and quietest) if the new one comes first.
        std::size_t last = 0;
        for (std::size_t i = 1; i < count_; ++i) {
            if (pending_[i].delay > pending_[last].delay) last = i;
        }
        if (pending_[last].delay <= e.delay) return;
        pending_[last] = e;
        return;
    }
    pending_[count_++] = e;
}

std::size_t ThunderScheduler::update(float dt, std::span<ThunderEvent> out) {
    for (std::size_t i = 0; i < count_; ++i) pending_[i].delay -= dt;
    // Due events, oldest (most overdue) first.
    std::sort(pending_.begin(), pending_.begin() + static_cast<std::ptrdiff_t>(count_),
              [](const ThunderEvent& a, const ThunderEvent& b) { return a.delay < b.delay; });
    std::size_t n = 0;
    while (n < count_ && n < out.size() && pending_[n].delay <= 0.0f) {
        out[n] = pending_[n];
        ++n;
    }
    std::move(pending_.begin() + static_cast<std::ptrdiff_t>(n), pending_.begin() + static_cast<std::ptrdiff_t>(count_),
              pending_.begin());
    count_ -= n;
    return n;
}

}  // namespace engine::weather
