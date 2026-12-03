#pragma once

// Present-rate controller (README "Present rate"). Pure logic, no RHI or platform types
// (unit tested in tests/rendering/PresentPacerTests.cpp).
//
// With vsync a frame that misses a refresh is shown for two, so a GPU that needs a little
// more than one refresh period shows frames for 1 and 2 periods in an irregular mix (8.3
// and 16.7 ms on a 120 Hz display), which looks worse than a steady lower rate. The
// controller picks an interval in refreshes per presented frame (1 = every refresh):
//
// - Drop (interval + 1): at least `drop_over_count` of the last `window_frames` frames had
//   a GPU time above the current budget (interval x refresh period).
// - Raise (interval - 1) directly when the GPU time fits the faster budget with a wide
//   margin (`raise_fraction`) for a full window, at the current interval. GPU clocks drop
//   when the GPU has slack (the governor lowers them until the frame just fits), so GPU
//   time measured at a lower rate overstates the cost; hence also:
// - Probe: after `probe_delay` seconds at a lower rate, try the faster rate. After
//   `probe_settle_frames` frames (clocks ramp up) it is judged like a drop: too many
//   frames over budget within `window_frames` and it returns to the lower rate with the
//   probe delay doubled (up to `probe_delay_max`); otherwise it stays.
//   The delay returns to its base only after `stable_seconds` at the faster rate, so a
//   scene on the edge settles at the lower rate with rare probes instead of flipping.
//
// Modes: Auto (the above, never below `min_auto_hz`), Display (every refresh, the old
// behaviour), Fixed (a constant interval: the display rate divided down to at most
// `fixed_hz`). No allocation; update() is called once per rendered frame.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace engine {

enum class PresentRateMode : std::uint8_t {
    Auto,     // adaptive (default)
    Display,  // present at every refresh (frames that miss one show for two)
    Fixed,    // the display rate divided down to at most PresentPacerConfig::fixed_hz
};

struct PresentPacerConfig {
    PresentRateMode mode = PresentRateMode::Auto;
    double fixed_hz = 60.0;            // Fixed mode: target rate
    double min_auto_hz = 55.0;         // Auto never presents slower than this (60 Hz displays: never reduces)
    std::uint32_t window_frames = 60;  // frames judged together
    std::uint32_t drop_over_count = 6; // frames over budget in the window that make it drop (10%)
    double raise_fraction = 0.75;      // raise directly when every frame of a window fits this x the faster budget
    std::uint32_t raise_allowed_over = 2;  // ...except this many
    double min_dwell_seconds = 2.0;    // no direct raise sooner than this after a change
    // Auto: the rate after reset() (0 = the display's). Starting low and raising (directly
    // when the GPU fits with a wide margin, else by a probe) avoids the first seconds of a
    // heavy scene at a rate it cannot hold: frames queued ahead, then a long wait.
    double start_hz = 0.0;
    double probe_delay = 5.0;          // seconds at a lower rate before trying the faster one
    double probe_delay_max = 60.0;
    std::uint32_t probe_settle_frames = 30;  // ignored at the start of a probe (clocks ramp up)
    double grace_seconds = 1.5;        // frames ignored after reset() and hold() (startup, scene swaps)
    double stable_seconds = 30.0;      // at a faster rate this long: the probe delay resets
};

enum class PresentPacerEvent : std::uint8_t { None, Dropped, Raised, ProbeStarted, ProbeFailed, ProbePassed };

class PresentPacer {
public:
    static constexpr std::uint32_t kMaxWindow = 240;
    static constexpr std::uint32_t kMaxInterval = 8;

    PresentPacer() = default;
    explicit PresentPacer(const PresentPacerConfig& config) : config_(config) {}

    // (Re)starts for a display of `refresh_hz` (<= 0: unknown, treated as 60). Keeps the
    // configuration. Fixed and Display modes take their interval at once.
    void reset(double refresh_hz, double now_seconds) {
        refresh_hz_ = refresh_hz > 0.0 ? refresh_hz : 60.0;
        max_interval_ = 1;
        while (max_interval_ < kMaxInterval && refresh_hz_ / (max_interval_ + 1) >= config_.min_auto_hz - 1e-6) {
            ++max_interval_;
        }
        switch (config_.mode) {
            case PresentRateMode::Display: interval_ = 1; break;
            case PresentRateMode::Fixed:
                interval_ = std::clamp(static_cast<std::uint32_t>(std::ceil(refresh_hz_ / config_.fixed_hz - 1e-3)), 1u,
                                       kMaxInterval);
                break;
            case PresentRateMode::Auto:
                interval_ = config_.start_hz > 0.0
                                ? std::clamp(static_cast<std::uint32_t>(std::ceil(refresh_hz_ / config_.start_hz - 1e-3)), 1u,
                                             max_interval_)
                                : std::min(interval_, max_interval_);
                break;
        }
        probe_delay_ = config_.probe_delay;
        probing_ = false;
        grace_until_ = now_seconds + config_.grace_seconds;
        changed_at_ = now_seconds;
        faster_since_ = -1e9;  // a first drop is not a flip after a raise
        clear_window();
    }

    void set_config(const PresentPacerConfig& config, double now_seconds) {
        config_ = config;
        config_.window_frames = std::clamp(config_.window_frames, 1u, kMaxWindow);
        reset(refresh_hz_, now_seconds);
    }
    const PresentPacerConfig& config() const { return config_; }

    // Ignore frames for grace_seconds (a scene swap or upload: slow frames that say nothing
    // about the steady state). Keeps the current interval.
    void hold(double now_seconds) {
        grace_until_ = now_seconds + config_.grace_seconds;
        clear_window();
        if (probing_) probe_frames_ = 0;
    }

    // One rendered frame: its GPU cost in ms (negative = unknown, ignored) and the time now.
    PresentPacerEvent update(double gpu_ms, double now_seconds) {
        if (config_.mode != PresentRateMode::Auto || gpu_ms < 0.0) return PresentPacerEvent::None;
        if (now_seconds < grace_until_) {
            changed_at_ = std::max(changed_at_, now_seconds);  // the probe delay counts from the end
            return PresentPacerEvent::None;
        }
        const double period_ms = 1000.0 / refresh_hz_;
        const double budget = interval_ * period_ms;
        const double faster_budget = (interval_ - 1) * period_ms;
        if (probing_ && probe_frames_ < config_.probe_settle_frames) {
            ++probe_frames_;
            return PresentPacerEvent::None;
        }
        push(gpu_ms > budget, interval_ > 1 && gpu_ms > faster_budget * config_.raise_fraction);
        const std::uint32_t window = std::min(config_.window_frames, kMaxWindow);

        if (probing_) {
            if (over_count_ >= config_.drop_over_count) {
                probing_ = false;
                set_interval(interval_ + 1, now_seconds);
                probe_delay_ = std::min(probe_delay_ * 2.0, config_.probe_delay_max);
                return PresentPacerEvent::ProbeFailed;
            }
            if (count_ >= window) {
                probing_ = false;  // it holds: stay (the window keeps being judged as usual)
                return PresentPacerEvent::ProbePassed;
            }
            return PresentPacerEvent::None;
        }
        if (interval_ < max_interval_ && over_count_ >= config_.drop_over_count) {
            // Dropping soon after a raise means the faster rate does not hold: back off.
            if (now_seconds - faster_since_ < config_.stable_seconds) {
                probe_delay_ = std::min(probe_delay_ * 2.0, config_.probe_delay_max);
            } else {
                probe_delay_ = config_.probe_delay;
            }
            set_interval(interval_ + 1, now_seconds);
            return PresentPacerEvent::Dropped;
        }
        if (interval_ > 1) {
            if (count_ >= window && slow_count_ <= config_.raise_allowed_over &&
                now_seconds - changed_at_ >= config_.min_dwell_seconds) {
                set_interval(interval_ - 1, now_seconds);
                faster_since_ = now_seconds;
                return PresentPacerEvent::Raised;
            }
            if (now_seconds - changed_at_ >= probe_delay_) {
                set_interval(interval_ - 1, now_seconds);
                faster_since_ = now_seconds;
                probing_ = true;
                probe_frames_ = 0;
                return PresentPacerEvent::ProbeStarted;
            }
        }
        return PresentPacerEvent::None;
    }

    std::uint32_t interval() const { return interval_; }  // refreshes per presented frame
    double refresh_hz() const { return refresh_hz_; }
    double present_hz() const { return refresh_hz_ / interval_; }
    double period_seconds() const { return interval_ / refresh_hz_; }
    bool probing() const { return probing_; }
    double probe_delay() const { return probe_delay_; }
    std::uint32_t max_interval() const { return max_interval_; }

private:
    void set_interval(std::uint32_t interval, double now_seconds) {
        interval_ = std::clamp(interval, 1u, std::max(max_interval_, 1u));
        changed_at_ = now_seconds;
        clear_window();
    }
    void clear_window() {
        count_ = 0;
        over_count_ = 0;
        slow_count_ = 0;
        head_ = 0;
    }
    // Sliding window of the last window_frames frames: over the current budget / too slow
    // for a direct raise.
    void push(bool over, bool slow) {
        const std::uint32_t window = std::min(config_.window_frames, kMaxWindow);
        if (count_ == window) {
            const std::uint8_t old = flags_[head_];
            over_count_ -= old & 1u;
            slow_count_ -= (old >> 1) & 1u;
        } else {
            ++count_;
        }
        flags_[head_] = static_cast<std::uint8_t>((over ? 1u : 0u) | (slow ? 2u : 0u));
        over_count_ += over ? 1u : 0u;
        slow_count_ += slow ? 1u : 0u;
        head_ = (head_ + 1) % window;
    }

    PresentPacerConfig config_;
    double refresh_hz_ = 60.0;
    std::uint32_t interval_ = 1;
    std::uint32_t max_interval_ = 1;
    double probe_delay_ = 5.0;
    bool probing_ = false;
    std::uint32_t probe_frames_ = 0;
    double changed_at_ = 0.0;
    double grace_until_ = 0.0;
    double faster_since_ = -1e9;  // when the current faster rate was entered
    std::array<std::uint8_t, kMaxWindow> flags_{};
    std::uint32_t count_ = 0, over_count_ = 0, slow_count_ = 0, head_ = 0;
};

}  // namespace engine
