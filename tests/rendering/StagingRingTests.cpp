#include <catch2/catch_test_macros.hpp>

#include "rendering/StagingRing.h"

using namespace engine;

TEST_CASE("staging ring allocates aligned ranges and fails when full", "[upload]") {
    StagingRing ring(1024);
    CHECK(ring.allocate(0, 256) == StagingRing::kNoSpace);
    CHECK(ring.allocate(2048, 256) == StagingRing::kNoSpace);
    CHECK(ring.allocate(100, 256) == 0);
    CHECK(ring.allocate(100, 256) == 256);  // aligned up past the first
    CHECK(ring.used() == 356);
    CHECK(ring.allocate(600, 256) == StagingRing::kNoSpace);  // 512 + 600 > 1024, and no wrap room
    CHECK(ring.allocate(512, 256) == 512);
    CHECK(ring.used() == 1024);
    CHECK(ring.allocate(1, 1) == StagingRing::kNoSpace);
}

TEST_CASE("staging ring frees whole submissions in ticket order", "[upload]") {
    StagingRing ring(1024);
    REQUIRE(ring.allocate(256, 256) == 0);
    ring.close(1);
    REQUIRE(ring.allocate(256, 256) == 256);
    ring.close(2);
    ring.release(0);  // nothing finished
    CHECK(ring.used() == 512);
    ring.release(1);
    CHECK(ring.used() == 256);
    ring.release(5);
    CHECK(ring.empty());
    // Empty again: allocation restarts at the beginning (no fragmentation left behind).
    CHECK(ring.allocate(1024, 256) == 0);
}

TEST_CASE("staging ring wraps around and counts the skipped tail as used", "[upload]") {
    StagingRing ring(1000);
    REQUIRE(ring.allocate(400, 1) == 0);
    ring.close(1);
    REQUIRE(ring.allocate(400, 1) == 400);
    ring.close(2);
    ring.release(1);  // [0, 400) free, [400, 800) in use, [800, 1000) free
    // 300 bytes do not fit at the end (200 left): wrap to 0, the 200 skipped bytes belong
    // to this submission.
    CHECK(ring.allocate(300, 1) == 0);
    CHECK(ring.used() == 400 + 200 + 300);
    ring.close(3);
    CHECK(ring.allocate(200, 1) == StagingRing::kNoSpace);  // only [300, 400) is free
    CHECK(ring.allocate(100, 1) == 300);
    ring.close(4);
    ring.release(2);
    CHECK(ring.used() == 600);  // submission 2 freed; the skipped tail stays with submission 3
    ring.release(3);
    CHECK(ring.used() == 100);
    ring.release(4);
    CHECK(ring.empty());
}

TEST_CASE("staging ring frees unsubmitted ranges (ticket 0) and merges fences when out of slots", "[upload]") {
    StagingRing ring(1 << 20);
    REQUIRE(ring.allocate(64, 64) == 0);
    ring.close(0);  // the submit failed: nobody reads it
    ring.release(0);
    CHECK(ring.empty());

    // More closes than fence slots: the newest fence absorbs the rest, with the newest ticket.
    for (std::uint64_t t = 1; t <= 100; ++t) {
        REQUIRE(ring.allocate(16, 16) != StagingRing::kNoSpace);
        ring.close(t);
    }
    CHECK(ring.used() == 1600);
    ring.release(63);
    CHECK(ring.used() == 1600 - 63 * 16);
    ring.release(99);
    CHECK(ring.used() == 1600 - 63 * 16);  // merged range waits for ticket 100
    ring.release(100);
    CHECK(ring.empty());
}

TEST_CASE("staging ring cycles many times without losing space", "[upload]") {
    StagingRing ring(4096);
    std::uint64_t ticket = 0;
    for (int i = 0; i < 1000; ++i) {
        const std::size_t size = 100 + static_cast<std::size_t>(i * 37) % 900;
        if (ring.allocate(size, 256) == StagingRing::kNoSpace) {
            ring.release(ticket);  // the GPU caught up
            REQUIRE(ring.empty());
            REQUIRE(ring.allocate(size, 256) == 0);
        }
        ring.close(++ticket);
        if (i % 3 == 0) ring.release(ticket - 1);  // the GPU runs one submission behind
        REQUIRE(ring.used() <= ring.capacity());
    }
    ring.release(ticket);
    CHECK(ring.empty());
}
