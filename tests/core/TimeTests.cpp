#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cstdlib>

#include "core/Time.h"

using namespace engine;

namespace {
constexpr std::int64_t ms(std::int64_t v) { return v * 1'000'000; }
}  // namespace

TEST_CASE("Clock is monotonic", "[time]") {
    const auto a = Clock::now_ns();
    const auto b = Clock::now_ns();
    REQUIRE(b >= a);
}

TEST_CASE("FrameTimer measures deltas, totals and frames", "[time]") {
    FrameTimer timer;
    timer.reset(ms(1000));
    REQUIRE(timer.frame_count() == 0);
    REQUIRE(timer.total_ns() == 0);

    timer.tick(ms(1016));
    REQUIRE(timer.delta_ns() == ms(16));
    REQUIRE(timer.delta_seconds() == Catch::Approx(0.016));
    REQUIRE(timer.frame_count() == 1);

    timer.tick(ms(1033));
    REQUIRE(timer.delta_ns() == ms(17));
    REQUIRE(timer.total_ns() == ms(33));
    REQUIRE(timer.total_seconds() == Catch::Approx(0.033));
    REQUIRE(timer.frame_count() == 2);
    REQUIRE_FALSE(timer.was_clamped());
}

TEST_CASE("FrameTimer clamps huge deltas but keeps the raw value", "[time]") {
    FrameTimer timer(ms(100));
    timer.reset(0);
    timer.tick(ms(5000));  // e.g. resumed from a breakpoint
    REQUIRE(timer.delta_ns() == ms(100));
    REQUIRE(timer.raw_delta_ns() == ms(5000));
    REQUIRE(timer.was_clamped());
    REQUIRE(timer.total_ns() == ms(100));
}

TEST_CASE("FrameTimer treats a backwards timestamp as zero", "[time]") {
    FrameTimer timer;
    timer.reset(ms(50));
    timer.tick(ms(40));
    REQUIRE(timer.delta_ns() == 0);
}

TEST_CASE("FrameTimer starts itself on the first tick without reset", "[time]") {
    FrameTimer timer;
    timer.tick(ms(123));
    REQUIRE(timer.delta_ns() == 0);
    REQUIRE(timer.frame_count() == 1);
    timer.tick(ms(133));
    REQUIRE(timer.delta_ns() == ms(10));
}

TEST_CASE("FixedTimestep runs whole steps and keeps the remainder as alpha", "[time]") {
    FixedTimestep fixed(0.010);  // 10 ms steps
    REQUIRE(fixed.step_ns() == ms(10));

    REQUIRE(fixed.advance(ms(4)) == 0);
    REQUIRE(fixed.alpha() == Catch::Approx(0.4));

    REQUIRE(fixed.advance(ms(8)) == 1);  // 12 ms accumulated -> 1 step, 2 ms left
    REQUIRE(fixed.accumulator_ns() == ms(2));
    REQUIRE(fixed.alpha() == Catch::Approx(0.2));

    REQUIRE(fixed.advance(ms(28)) == 3);  // 30 ms -> 3 steps, 0 left
    REQUIRE(fixed.alpha() == Catch::Approx(0.0));
    REQUIRE(fixed.total_steps() == 4);
}

TEST_CASE("FixedTimestep alpha stays in [0, 1)", "[time]") {
    FixedTimestep fixed(1.0 / 60.0);
    for (int i = 0; i < 1000; ++i) {
        fixed.advance(ms(7) + i * 13'337);
        REQUIRE(fixed.alpha() >= 0.0);
        REQUIRE(fixed.alpha() < 1.0);
    }
}

TEST_CASE("FixedTimestep is deterministic for the same frame deltas", "[time]") {
    FixedTimestep a(1.0 / 60.0), b(1.0 / 60.0);
    std::uint64_t steps_a = 0, steps_b = 0;
    for (int i = 0; i < 500; ++i) {
        const std::int64_t dt = ms(5) + (i % 7) * 1'234'567;
        steps_a += a.advance(dt);
        steps_b += b.advance(dt);
    }
    REQUIRE(steps_a == steps_b);
    REQUIRE(a.accumulator_ns() == b.accumulator_ns());
}

TEST_CASE("FixedTimestep caps steps per frame and drops the excess", "[time]") {
    FixedTimestep fixed(0.010, 4);
    REQUIRE(fixed.advance(ms(105)) == 4);  // would be 10 steps
    REQUIRE(fixed.dropped_ns() == ms(60));
    REQUIRE(fixed.accumulator_ns() == ms(5));  // fractional part kept
    REQUIRE(fixed.advance(ms(5)) == 1);
}

TEST_CASE("FixedTimestep ignores negative deltas and resets", "[time]") {
    FixedTimestep fixed(0.010);
    REQUIRE(fixed.advance(-ms(50)) == 0);
    REQUIRE(fixed.accumulator_ns() == 0);
    fixed.advance(ms(25));
    fixed.reset();
    REQUIRE(fixed.accumulator_ns() == 0);
    REQUIRE(fixed.total_steps() == 0);
}

TEST_CASE("FrameStats reports average, best and worst per window", "[time]") {
    FrameStats stats(ms(100));
    REQUIRE_FALSE(stats.add(ms(10)));
    REQUIRE_FALSE(stats.add(ms(30)));
    REQUIRE_FALSE(stats.add(ms(20)));
    REQUIRE(stats.add(ms(40)));  // 100 ms reached

    const FrameStatsReport& r = stats.last_report();
    REQUIRE(r.frames == 4);
    REQUIRE(r.average_ms == Catch::Approx(25.0));
    REQUIRE(r.best_ms == Catch::Approx(10.0));
    REQUIRE(r.worst_ms == Catch::Approx(40.0));
    REQUIRE(r.fps == Catch::Approx(40.0));

    REQUIRE_FALSE(stats.add(ms(50)));
    const FrameStatsReport life = stats.lifetime();
    REQUIRE(life.frames == 5);
    REQUIRE(life.worst_ms == Catch::Approx(50.0));
    REQUIRE(life.average_ms == Catch::Approx(30.0));
}

TEST_CASE("A fixed delta makes game time independent of the wall clock (headless)", "[time]") {
    const std::int64_t dt = seconds_to_ns(1.0 / 60.0);
    FrameTimer timer;
    timer.set_fixed_delta_ns(dt);
    FixedTimestep fixed(1.0 / 60.0);
    timer.reset(0);
    // Wall-clock frames of very different lengths (headless frames run as fast as the GPU
    // allows, with occasional long ones), including one past the 100 ms clamp.
    const std::int64_t wall[] = {ms(1), ms(3), ms(250), ms(2), ms(40), ms(1), ms(7), ms(16), ms(0), ms(5)};
    std::int64_t now = 0;
    for (const std::int64_t w : wall) {
        now += w;
        timer.tick(now);
        REQUIRE(timer.delta_ns() == dt);
        REQUIRE(timer.raw_delta_ns() == w);  // statistics still see the wall clock
        REQUIRE_FALSE(timer.was_clamped());
        REQUIRE(fixed.advance(timer.delta_ns()) == 1);  // exactly one 60 Hz step per frame
        REQUIRE(fixed.alpha() == 0.0);
    }
    REQUIRE(timer.total_ns() == 10 * dt);
    REQUIRE(fixed.total_steps() == 10);

    timer.set_fixed_delta_ns(0);  // back to measured time
    timer.tick(now + ms(5));
    REQUIRE(timer.delta_ns() == ms(5));
}

TEST_CASE("FrameTimer snaps deltas near the present cadence and repays the drift", "[time]") {
    FrameTimer timer;
    timer.reset(0);
    const std::int64_t period = 16'666'667;  // 60 Hz
    timer.set_cadence_ns(period);

    // Jittery intervals around the period advance game time by exactly one period.
    std::int64_t now = 0;
    for (std::int64_t jitter : {ms(1), -ms(1), ms(2), -ms(2)}) {
        now += period + jitter;
        timer.tick(now);
        REQUIRE(timer.delta_ns() == period);
        REQUIRE_FALSE(timer.was_clamped());  // snapping is not clamping
    }
    REQUIRE(timer.total_ns() == now);  // the jitter summed to zero

    // A consistent bias is repaid once it reaches half a period, so game time tracks the clock.
    for (int i = 0; i < 10; ++i) {
        now += period + ms(2);
        timer.tick(now);
    }
    REQUIRE(std::abs(timer.total_ns() - now) < period / 2);

    // Far from the cadence (a hitch), the measured time is used.
    now += ms(40);
    const std::int64_t before = timer.total_ns();
    timer.tick(now);
    REQUIRE(timer.delta_ns() == ms(40));
    REQUIRE(timer.total_ns() == before + ms(40));
}

TEST_CASE("FrameTimer ignores the cadence with a fixed delta or none", "[time]") {
    FrameTimer timer;
    timer.reset(0);
    timer.tick(ms(17));
    REQUIRE(timer.delta_ns() == ms(17));  // no cadence: measured
    timer.set_cadence_ns(ms(16));
    timer.set_fixed_delta_ns(ms(10));
    timer.tick(ms(34));
    REQUIRE(timer.delta_ns() == ms(10));
}

TEST_CASE("FrameTimer: frames that run ahead of the display count as one cadence", "[time]") {
    FrameTimer timer;
    timer.reset(0);
    const std::int64_t period = 16'666'667;  // 60 Hz
    timer.set_cadence_ns(period);

    // Startup in a window (measured): the loop fills the swapchain's queue in 5, 7 and 9 ms,
    // then waits 33 ms for it to drain. The display shows those frames one period apart.
    std::int64_t now = 0;
    for (std::int64_t d : {ms(5), ms(7), ms(9)}) {
        now += d;
        timer.tick(now);
        REQUIRE(timer.delta_ns() == period);
    }
    now += ms(33);
    timer.tick(now);
    REQUIRE(timer.delta_ns() == period);  // the wait gives back the time run ahead, keeping one period
    // Then steady frames: one period each, and no debt left over that would bend them.
    for (int i = 0; i < 5; ++i) {
        now += period;
        timer.tick(now);
        REQUIRE(timer.delta_ns() == period);
    }

    // A real hitch with nothing run ahead still reports the measured time.
    now += ms(50);
    timer.tick(now);
    REQUIRE(timer.delta_ns() == ms(50));

    // A loop that keeps running faster than the cadence (the cadence is wrong) stops being
    // snapped after kMaxAheadFrames periods ahead: game time then follows the clock.
    FrameTimer fast;
    fast.reset(0);
    fast.set_cadence_ns(period);
    std::int64_t t = 0;
    int snapped = 0;
    for (int i = 0; i < 20; ++i) {
        t += ms(8);
        fast.tick(t);
        if (fast.delta_ns() == period) ++snapped;
    }
    REQUIRE(snapped <= 8);  // 8.7 ms ahead each: 7 fit in 4 periods
    REQUIRE(fast.delta_ns() == ms(8));
}
