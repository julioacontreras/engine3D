#include "core/Time.h"

#include <algorithm>
#include <chrono>

namespace engine {

std::int64_t Clock::now_ns() {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

void FrameTimer::reset(std::int64_t now_ns) {
    last_ns_ = now_ns;
    delta_ns_ = 0;
    raw_delta_ns_ = 0;
    total_ns_ = 0;
    frame_count_ = 0;
    cadence_debt_ns_ = 0;
    ahead_ns_ = 0;
    started_ = true;
}

void FrameTimer::tick(std::int64_t now_ns) {
    if (!started_) {
        reset(now_ns);
    }
    // A non-monotonic timestamp (should not happen with steady_clock) yields 0.
    raw_delta_ns_ = std::max<std::int64_t>(0, now_ns - last_ns_);
    if (fixed_delta_ns_ > 0) {
        delta_ns_ = fixed_delta_ns_;
    } else {
        const std::int64_t measured = std::min(raw_delta_ns_, max_delta_ns_);
        const std::int64_t tolerance = cadence_ns_ / 5;
        if (cadence_ns_ > 0 && measured >= cadence_ns_ - tolerance && measured <= cadence_ns_ + tolerance) {
            delta_ns_ = cadence_ns_;
            cadence_debt_ns_ += measured - cadence_ns_;
            if (cadence_debt_ns_ >= cadence_ns_ / 2 || cadence_debt_ns_ <= -cadence_ns_ / 2) {
                delta_ns_ = std::max<std::int64_t>(0, delta_ns_ + cadence_debt_ns_);
                cadence_debt_ns_ = 0;
            }
        } else if (cadence_ns_ > 0 && measured < cadence_ns_ - tolerance &&
                   ahead_ns_ + (cadence_ns_ - measured) <= kMaxAheadFrames * cadence_ns_) {
            // Ran ahead of the display (queue filling): shown one cadence after the last frame.
            delta_ns_ = cadence_ns_;
            ahead_ns_ += cadence_ns_ - measured;
        } else if (cadence_ns_ > 0 && measured > cadence_ns_ + tolerance && ahead_ns_ > 0) {
            // Waited for the queue to drain: give back the time reported ahead, keeping at
            // least one cadence; the rest was latency and is forgiven.
            delta_ns_ = std::max(cadence_ns_, measured - ahead_ns_);
            ahead_ns_ = 0;
        } else {
            delta_ns_ = measured;
        }
    }
    last_ns_ = now_ns;
    total_ns_ += delta_ns_;
    ++frame_count_;
}

FixedTimestep::FixedTimestep(double step_seconds, std::uint32_t max_steps)
    : step_ns_(std::max<std::int64_t>(1, seconds_to_ns(step_seconds))), max_steps_(std::max(1u, max_steps)) {}

std::uint32_t FixedTimestep::advance(std::int64_t frame_delta_ns) {
    accumulator_ns_ += std::max<std::int64_t>(0, frame_delta_ns);
    std::int64_t steps = accumulator_ns_ / step_ns_;
    if (steps > static_cast<std::int64_t>(max_steps_)) {
        // Keep the fractional remainder so alpha stays meaningful; drop whole steps.
        const std::int64_t excess = (steps - max_steps_) * step_ns_;
        dropped_ns_ += excess;
        accumulator_ns_ -= excess;
        steps = max_steps_;
    }
    accumulator_ns_ -= steps * step_ns_;
    total_steps_ += static_cast<std::uint64_t>(steps);
    return static_cast<std::uint32_t>(steps);
}

void FixedTimestep::reset() {
    accumulator_ns_ = 0;
    dropped_ns_ = 0;
    total_steps_ = 0;
}

void FrameStats::Accum::add(std::int64_t ns) {
    if (frames == 0) {
        best_ns = ns;
        worst_ns = ns;
    } else {
        best_ns = std::min(best_ns, ns);
        worst_ns = std::max(worst_ns, ns);
    }
    ++frames;
    sum_ns += ns;
}

FrameStatsReport FrameStats::Accum::report() const {
    FrameStatsReport r;
    r.frames = frames;
    if (frames == 0) return r;
    r.average_ms = ns_to_ms(sum_ns) / static_cast<double>(frames);
    r.best_ms = ns_to_ms(best_ns);
    r.worst_ms = ns_to_ms(worst_ns);
    r.fps = sum_ns > 0 ? static_cast<double>(frames) / ns_to_seconds(sum_ns) : 0.0;
    return r;
}

bool FrameStats::add(std::int64_t frame_ns) {
    window_.add(frame_ns);
    lifetime_.add(frame_ns);
    if (window_.sum_ns < window_ns_) return false;
    last_report_ = window_.report();
    window_ = Accum{};
    return true;
}

FrameStatsReport FrameStats::lifetime() const { return lifetime_.report(); }

}  // namespace engine
