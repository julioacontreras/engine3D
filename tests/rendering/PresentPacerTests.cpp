#include <catch2/catch_test_macros.hpp>

#include "rendering/PresentPacer.h"

using namespace engine;

namespace {

// Feeds `frames` frames of `gpu_ms` at the pacer's current present rate; returns the events.
struct Feed {
    double now = 0.0;
    int drops = 0, raises = 0, probes = 0, probe_failures = 0, probe_passes = 0;

    void run(PresentPacer& p, double gpu_ms, int frames) {
        for (int i = 0; i < frames; ++i) {
            switch (p.update(gpu_ms, now)) {
                case PresentPacerEvent::Dropped: ++drops; break;
                case PresentPacerEvent::Raised: ++raises; break;
                case PresentPacerEvent::ProbeStarted: ++probes; break;
                case PresentPacerEvent::ProbeFailed: ++probe_failures; break;
                case PresentPacerEvent::ProbePassed: ++probe_passes; break;
                case PresentPacerEvent::None: break;
            }
            now += p.period_seconds();
        }
    }
    // Runs for `seconds` of time instead of a frame count.
    void run_for(PresentPacer& p, double gpu_ms, double seconds) {
        const double end = now + seconds;
        while (now < end) run(p, gpu_ms, 1);
    }
};

PresentPacer make(double refresh_hz, PresentRateMode mode = PresentRateMode::Auto) {
    PresentPacerConfig c;
    c.mode = mode;
    c.grace_seconds = 0.0;
    PresentPacer p(c);
    p.reset(refresh_hz, 0.0);
    return p;
}

}  // namespace

TEST_CASE("present pacer stays at the display rate while the GPU fits", "[present]") {
    PresentPacer p = make(120.0);
    Feed f;
    f.run(p, 7.0, 2000);
    CHECK(p.interval() == 1);
    CHECK(f.drops == 0);
    // A few isolated slow frames (one every second) are not enough to drop.
    for (int i = 0; i < 10; ++i) {
        f.run(p, 12.0, 1);
        f.run(p, 7.0, 119);
    }
    CHECK(p.interval() == 1);
}

TEST_CASE("present pacer drops to half rate when the GPU cannot hold the display rate", "[present]") {
    PresentPacer p = make(120.0);
    Feed f;
    f.run(p, 9.7, 30);
    CHECK(p.interval() == 2);
    CHECK(f.drops == 1);
    CHECK(p.present_hz() == 60.0);
    CHECK(p.period_seconds() == 2.0 / 120.0);
}

TEST_CASE("present pacer never drops below the auto floor", "[present]") {
    SECTION("60 Hz display: auto never reduces") {
        PresentPacer p = make(60.0);
        Feed f;
        f.run(p, 25.0, 600);
        CHECK(p.interval() == 1);
        CHECK(p.max_interval() == 1);
    }
    SECTION("120 Hz display: at most every second refresh") {
        PresentPacer p = make(120.0);
        Feed f;
        f.run(p, 30.0, 600);
        CHECK(p.interval() == 2);
    }
    SECTION("240 Hz display: steps down one divisor at a time") {
        PresentPacer p = make(240.0);
        CHECK(p.max_interval() == 4);
        Feed f;
        f.run(p, 6.0, 300);  // 4.2 ms > 4.17 budget, fits 8.3: 120 Hz
        CHECK(p.interval() == 2);
        f.run(p, 13.0, 300);  // over 8.3 and 12.5: 80 Hz, then 60 Hz
        CHECK(p.interval() == 4);
    }
}

TEST_CASE("present pacer raises directly when the GPU fits with a wide margin", "[present]") {
    PresentPacer p = make(120.0);
    Feed f;
    f.run(p, 9.7, 60);
    REQUIRE(p.interval() == 2);
    // A light scene: 4 ms is well under 0.75 x 8.33 ms. Not before the minimum dwell time.
    f.run(p, 4.0, 60);
    CHECK(p.interval() == 2);
    f.run_for(p, 4.0, 2.0);
    CHECK(p.interval() == 1);
    CHECK(f.raises == 1);
    CHECK(f.probes == 0);
}

TEST_CASE("present pacer probes the faster rate with exponential back-off", "[present]") {
    PresentPacer p = make(120.0);
    Feed f;
    f.run(p, 9.7, 6);  // drops on the sixth frame over budget
    REQUIRE(p.interval() == 2);
    const double first_delay = p.probe_delay();
    // 7 ms at the lower rate: maybe inflated by lowered clocks, so no direct raise, but a probe.
    f.run_for(p, 7.0, first_delay + 0.1);
    CHECK(f.probes == 1);
    CHECK(p.interval() == 1);
    CHECK(p.probing());
    // The GPU still needs 9.7 ms at full clock: the probe fails and the delay doubles.
    for (int i = 0; i < 40 && f.probe_failures == 0; ++i) f.run(p, 9.7, 1);
    CHECK(f.probe_failures == 1);
    CHECK(p.interval() == 2);
    CHECK(p.probe_delay() == first_delay * 2.0);
    // No probe before the longer delay; then another one.
    f.run_for(p, 7.0, first_delay * 2.0 - 0.5);
    CHECK(f.probes == 1);
    f.run_for(p, 7.0, 1.0);
    CHECK(f.probes == 2);
    // This time it holds at full clock (7 ms < 8.33 ms): the pacer stays at the display rate.
    f.run(p, 7.0, 200);
    CHECK(f.probe_passes == 1);
    CHECK(p.interval() == 1);
    CHECK_FALSE(p.probing());
}

TEST_CASE("present pacer backs off further when a scene flips soon after a raise", "[present]") {
    PresentPacer p = make(120.0);
    Feed f;
    f.run(p, 9.7, 60);
    const double base = p.probe_delay();
    f.run_for(p, 4.0, 2.5);  // raise
    REQUIRE(p.interval() == 1);
    f.run(p, 9.7, 30);  // drops again within stable_seconds
    CHECK(p.interval() == 2);
    CHECK(p.probe_delay() == base * 2.0);
    // Repeated failures saturate at the maximum delay.
    for (int i = 0; i < 10; ++i) {
        f.run_for(p, 7.0, p.probe_delay() + 0.1);
        f.run(p, 9.7, 40);
    }
    CHECK(p.probe_delay() == p.config().probe_delay_max);
    CHECK(p.interval() == 2);
    // After a long stable stretch at the full rate, a later drop starts from the base delay.
    f.run_for(p, 4.0, 3.0);
    REQUIRE(p.interval() == 1);
    f.run_for(p, 4.0, 40.0);
    f.run(p, 9.7, 30);
    CHECK(p.interval() == 2);
    CHECK(p.probe_delay() == base);
}

TEST_CASE("present pacer fixed and display modes", "[present]") {
    CHECK(make(120.0, PresentRateMode::Fixed).interval() == 2);
    CHECK(make(60.0, PresentRateMode::Fixed).interval() == 1);
    CHECK(make(144.0, PresentRateMode::Fixed).interval() == 3);  // at most 60 Hz: 48 Hz
    PresentPacer display = make(120.0, PresentRateMode::Display);
    Feed f;
    f.run(display, 12.0, 600);
    CHECK(display.interval() == 1);
    CHECK(f.drops == 0);
    PresentPacer fixed = make(120.0, PresentRateMode::Fixed);
    f.run(fixed, 3.0, 600);
    CHECK(fixed.interval() == 2);
}

TEST_CASE("present pacer ignores unknown GPU times and restarts on a new display", "[present]") {
    PresentPacer p = make(120.0);
    Feed f;
    f.run(p, -1.0, 600);
    CHECK(p.interval() == 1);
    f.run(p, 9.7, 60);
    REQUIRE(p.interval() == 2);
    p.reset(60.0, f.now);
    CHECK(p.interval() == 1);
    CHECK(p.refresh_hz() == 60.0);
    p.reset(0.0, f.now);  // unknown: treated as 60 Hz
    CHECK(p.refresh_hz() == 60.0);
}

TEST_CASE("present pacer ignores frames during the grace period", "[present]") {
    PresentPacerConfig c;
    c.grace_seconds = 1.5;
    PresentPacer p(c);
    p.reset(120.0, 0.0);
    Feed f;
    f.run(p, 20.0, 120);  // the first second: startup, slow frames
    CHECK(p.interval() == 1);
    f.run_for(p, 7.0, 2.0);
    CHECK(p.interval() == 1);
    // A scene swap: hold() ignores its slow frames too.
    p.hold(f.now);
    f.run(p, 20.0, 60);
    CHECK(p.interval() == 1);
    f.run_for(p, 2.0, 1.0);
    f.run(p, 9.7, 30);
    CHECK(p.interval() == 2);
}

TEST_CASE("present pacer: auto can start at 60 Hz on a 120 Hz display and raise from there", "[present]") {
    PresentPacerConfig c;
    c.mode = PresentRateMode::Auto;
    c.start_hz = 60.0;
    PresentPacer p(c);
    p.reset(120.0, 0.0);
    CHECK(p.interval() == 2);  // 60 Hz
    // A light scene (GPU well inside the 120 Hz budget) is raised directly after the dwell.
    double t = 0.0;
    for (int i = 0; i < 600 && p.interval() == 2; ++i) {
        t += 1.0 / 60.0;
        p.update(4.0, t);
    }
    CHECK(p.interval() == 1);
    CHECK(t < 5.0);  // before the first probe would have been due
    // A 60 Hz display starts at its own rate; a 144 Hz one at the nearest rate not below 55 Hz.
    p.reset(60.0, 0.0);
    CHECK(p.interval() == 1);
    p.reset(144.0, 0.0);
    CHECK(p.interval() == 2);  // 72 Hz
}
