#include <catch2/catch_test_macros.hpp>

#include <cstdint>

#include "rendering/DrawBatching.h"
#include "rendering/LodCrossFade.h"

using namespace engine;

TEST_CASE("LOD cross-fade: fade state follows level changes", "[lod]") {
    LodFade f;
    lod_fade_step(f, 0, 0, true);
    CHECK(f.frames == 0);

    lod_fade_step(f, 0, 1, true);  // level change: fade out level 0
    CHECK(f.from == 0);
    CHECK(f.frames == 1);
    for (std::uint32_t i = 2; i < kLodFadeFrames; ++i) {
        lod_fade_step(f, 1, 1, true);
        CHECK(f.frames == i);
    }
    lod_fade_step(f, 1, 1, true);  // after kLodFadeFrames - 1 frames of overlap: done
    CHECK(f.frames == 0);

    // A change during a fade restarts it from the level shown last frame.
    lod_fade_step(f, 1, 2, true);
    lod_fade_step(f, 2, 2, true);
    lod_fade_step(f, 2, 1, true);
    CHECK(f.from == 2);
    CHECK(f.frames == 1);

    // Disabled: no fade at all.
    lod_fade_step(f, 1, 0, false);
    CHECK(f.frames == 0);
}

TEST_CASE("LOD cross-fade: entry bits leave instance, level and shadow flag intact", "[lod]") {
    const std::uint32_t base = pack_draw_entry(0xABCDEF, 3) | 0x80000000u;
    for (std::uint32_t t = 1; t < kLodFadeFrames; ++t) {
        for (const bool out : {false, true}) {
            const std::uint32_t e = base | lod_fade_bits(t, out);
            CHECK((e & kEntryInstanceMask) == 0xABCDEFu);
            CHECK(((e >> 24) & 3u) == 3u);  // entryLod() in shaders/include/instancing.slang
            CHECK((e >> 31) == 1u);
            CHECK(((e >> kLodFadeShift) & 0xFu) == t);
            CHECK(((e & kLodFadeOutBit) != 0) == out);
        }
    }
    CHECK(lod_fade_bits(0, true) == 0u);
}

TEST_CASE("LOD cross-fade: dither patterns are complementary and cover t / 16", "[lod]") {
    // The Bayer matrix holds each threshold once.
    std::uint32_t seen = 0;
    for (std::uint32_t y = 0; y < 4; ++y) {
        for (std::uint32_t x = 0; x < 4; ++x) seen |= 1u << lod_bayer4(x, y);
    }
    CHECK(seen == 0xFFFFu);

    for (std::uint32_t phase = 0; phase < 16; ++phase) {
        for (std::uint32_t t = 1; t < kLodFadeFrames; ++t) {
            const std::uint32_t in = lod_fade_bits(t, false), out = lod_fade_bits(t, true);
            std::uint32_t kept_in = 0;
            for (std::uint32_t y = 0; y < 8; ++y) {
                for (std::uint32_t x = 0; x < 8; ++x) {
                    const bool a = lod_dither_keep(in, x, y, phase);
                    const bool b = lod_dither_keep(out, x, y, phase);
                    CHECK(a != b);  // every pixel is drawn by exactly one of the two levels
                    kept_in += a ? 1u : 0u;
                }
            }
            CHECK(kept_in == 4u * t);  // 8x8 pixels = four 4x4 tiles, t pixels kept per tile
        }
    }
    // Not fading: always drawn.
    CHECK(lod_dither_keep(pack_draw_entry(5, 1), 3, 2, 7));

    // The per-frame shift moves every pixel through all 16 thresholds: averaged over 16
    // frames (TAA), each pixel shows the incoming level t / 16 of the time.
    for (std::uint32_t t = 1; t < kLodFadeFrames; ++t) {
        for (std::uint32_t y = 0; y < 4; ++y) {
            for (std::uint32_t x = 0; x < 4; ++x) {
                std::uint32_t frames_in = 0;
                for (std::uint32_t phase = 0; phase < 16; ++phase) {
                    frames_in += lod_dither_keep(lod_fade_bits(t, false), x, y, phase) ? 1u : 0u;
                }
                CHECK(frames_in == t);
            }
        }
    }
}
