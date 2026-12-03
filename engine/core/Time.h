#pragma once

#include <cstdint>

// Time management: a monotonic clock, the per-frame timer, a fixed-timestep
// accumulator for physics, and frame-time statistics. Everything except
// Clock::now_ns() is pure arithmetic on timestamps you pass in, so it is
// deterministic and unit-testable. Nothing here allocates.
//
// Internally time is kept as signed 64-bit nanoseconds; seconds are exposed as
// double for gameplay convenience.
namespace engine {

inline constexpr std::int64_t kNanosPerSecond = 1'000'000'000;

constexpr double ns_to_seconds(std::int64_t ns) { return static_cast<double>(ns) / 1e9; }
constexpr double ns_to_ms(std::int64_t ns) { return static_cast<double>(ns) / 1e6; }
constexpr std::int64_t seconds_to_ns(double s) { return static_cast<std::int64_t>(s * 1e9); }

struct Clock {
    // Monotonic, high resolution (std::chrono::steady_clock; mach_absolute_time on macOS).
    static std::int64_t now_ns();
};

// Produces the per-frame delta.
//
//   timer.reset(Clock::now_ns());
//   loop { timer.tick(Clock::now_ns()); update(timer.delta_seconds()); }
//
// The delta is clamped to max_delta (default 100 ms) so a breakpoint, a window drag
// or a long load does not hand gameplay and physics a multi-second step. The raw,
// unclamped value stays available for frame-time statistics.
class FrameTimer {
public:
    static constexpr std::int64_t kDefaultMaxDeltaNs = 100'000'000;  // 100 ms

    explicit FrameTimer(std::int64_t max_delta_ns = kDefaultMaxDeltaNs) : max_delta_ns_(max_delta_ns) {}

    // Starts timing from `now_ns` and zeroes total time and the frame counter.
    void reset(std::int64_t now_ns);

    // Ends the current frame at `now_ns`. Increments the frame counter.
    void tick(std::int64_t now_ns);

    std::int64_t delta_ns() const { return delta_ns_; }          // clamped, or the fixed delta
    std::int64_t raw_delta_ns() const { return raw_delta_ns_; }  // unclamped wall-clock time
    std::int64_t total_ns() const { return total_ns_; }          // sum of clamped deltas
    double delta_seconds() const { return ns_to_seconds(delta_ns_); }
    double total_seconds() const { return ns_to_seconds(total_ns_); }
    std::uint64_t frame_count() const { return frame_count_; }   // ticks since reset
    // True when the 100 ms (max_delta) clamp cut this frame; snapping to the present cadence is not clamping.
    bool was_clamped() const { return fixed_delta_ns_ == 0 && raw_delta_ns_ > max_delta_ns_; }

    std::int64_t max_delta_ns() const { return max_delta_ns_; }
    void set_max_delta_ns(std::int64_t ns) { max_delta_ns_ = ns; }

    // Simulated time (headless runs): every tick advances delta_ns() and total_ns() by
    // exactly `ns`, whatever the wall clock says, so game time is repeatable. raw_delta_ns()
    // still measures the wall clock (frame statistics). 0 = measured time (the default).
    void set_fixed_delta_ns(std::int64_t ns) { fixed_delta_ns_ = ns > 0 ? ns : 0; }
    std::int64_t fixed_delta_ns() const { return fixed_delta_ns_; }

    // Present cadence (vsync): the expected time between presented frames, 0 = unknown.
    // A measured delta within 20% of it is replaced by exactly the cadence, so game time
    // advances in even steps that match what the display shows instead of carrying the
    // loop's jitter. The difference is kept as a debt and paid back once it reaches half
    // a cadence, so game time does not drift from the wall clock. Ignored with a fixed delta.
    //
    // A delta shorter than that means the loop ran ahead of the display (the swapchain's
    // queue filling, as at startup): the display still shows the frame one cadence after the
    // last, so it also counts as one cadence, and the time gained is remembered (at most
    // kMaxAheadFrames cadences). The next long frame (the loop waiting for the queue to
    // drain) gives it back, but never reports less than one cadence; what is left is
    // forgiven, since it is latency (frames queued ahead), not displayed time.
    static constexpr std::int64_t kMaxAheadFrames = 4;  // the drawables queued plus the one being recorded
    void set_cadence_ns(std::int64_t ns) { cadence_ns_ = ns > 0 ? ns : 0; }
    std::int64_t cadence_ns() const { return cadence_ns_; }

private:
    std::int64_t max_delta_ns_;
    std::int64_t fixed_delta_ns_ = 0;
    std::int64_t cadence_ns_ = 0;
    std::int64_t cadence_debt_ns_ = 0;  // measured minus reported time while snapping
    std::int64_t ahead_ns_ = 0;         // reported minus measured time of frames that ran ahead (>= 0)
    std::int64_t last_ns_ = 0;
    std::int64_t delta_ns_ = 0;
    std::int64_t raw_delta_ns_ = 0;
    std::int64_t total_ns_ = 0;
    std::uint64_t frame_count_ = 0;
    bool started_ = false;
};

// Fixed-timestep accumulator ("fix your timestep"). Physics and other simulation
// steps run at a constant rate independent of the frame rate; rendering
// interpolates between the last two simulation states with alpha().
//
//   FixedTimestep fixed(1.0 / 60.0);
//   const std::uint32_t steps = fixed.advance(timer.delta_ns());
//   for (std::uint32_t i = 0; i < steps; ++i) physics.step(fixed.step_seconds());
//   render(lerp(previous_state, current_state, fixed.alpha()));
//
// Integer nanoseconds keep the step count deterministic for a given sequence of
// frame deltas. If a frame would need more than max_steps, the extra time is
// dropped (the simulation runs slower than real time instead of spiralling into
// ever longer frames) and dropped_ns() reports how much.
class FixedTimestep {
public:
    static constexpr std::uint32_t kDefaultMaxSteps = 8;

    explicit FixedTimestep(double step_seconds, std::uint32_t max_steps = kDefaultMaxSteps);

    // Adds a frame's time and returns how many fixed steps to run now.
    std::uint32_t advance(std::int64_t frame_delta_ns);

    // Fraction of a step left in the accumulator, in [0, 1).
    double alpha() const { return static_cast<double>(accumulator_ns_) / static_cast<double>(step_ns_); }

    std::int64_t step_ns() const { return step_ns_; }
    double step_seconds() const { return ns_to_seconds(step_ns_); }
    std::int64_t accumulator_ns() const { return accumulator_ns_; }
    std::uint32_t max_steps() const { return max_steps_; }
    std::int64_t dropped_ns() const { return dropped_ns_; }  // total, since construction/reset
    std::uint64_t total_steps() const { return total_steps_; }

    void reset();

private:
    std::int64_t step_ns_;
    std::uint32_t max_steps_;
    std::int64_t accumulator_ns_ = 0;
    std::int64_t dropped_ns_ = 0;
    std::uint64_t total_steps_ = 0;
};

// Frame-time statistics over a reporting window (default one second).
//
//   if (stats.add(timer.raw_delta_ns())) log(stats.last_report());
struct FrameStatsReport {
    std::uint64_t frames = 0;
    double average_ms = 0.0;
    double best_ms = 0.0;
    double worst_ms = 0.0;
    double fps = 0.0;
};

class FrameStats {
public:
    explicit FrameStats(std::int64_t window_ns = kNanosPerSecond) : window_ns_(window_ns) {}

    // Records one frame. Returns true when a window closed; last_report() then holds
    // the window's numbers. Lifetime totals keep accumulating across windows.
    bool add(std::int64_t frame_ns);

    const FrameStatsReport& last_report() const { return last_report_; }
    FrameStatsReport lifetime() const;  // every frame since construction

private:
    struct Accum {
        std::uint64_t frames = 0;
        std::int64_t sum_ns = 0;
        std::int64_t best_ns = 0;
        std::int64_t worst_ns = 0;
        void add(std::int64_t ns);
        FrameStatsReport report() const;
    };

    std::int64_t window_ns_;
    Accum window_;
    Accum lifetime_;
    FrameStatsReport last_report_;
};

}  // namespace engine
