#pragma once

// Dithered LOD cross-fade (README "Level of detail", Phase 6b). Opt-in (RenderSettings
// lod_crossfade, overlay "LOD cross-fade", ENGINE_LOD_CROSSFADE=1).
//
// When an object's level changes, both levels are drawn for kLodFadeFrames frames: the new
// one with a screen-door mask that covers more pixels every frame and the old one with the
// complementary mask, so every pixel is covered by exactly one of them (no holes, no
// double coverage). The mask is a 4x4 ordered (Bayer) pattern; on screen it is shifted
// every frame so TAA averages it into a smooth blend. Shadow maps use the same masks
// without the shift (phase 0): the shadow stays still, and the PCF filter blurs the mask.
//
// The fade travels in the visible-list entry (DrawBatching.h pack_draw_entry):
//   bits 26..29  t, frames since the change (1..15; 0 = not fading)
//   bit  30      the outgoing (old) level
// Same logic in shaders/include/lod_dither.slang.

#include <cstdint>

namespace engine {

inline constexpr std::uint32_t kLodFadeFrames = 16;  // t runs 1..15, so 15 frames of overlap
inline constexpr std::uint32_t kLodFadeShift = 26;
inline constexpr std::uint32_t kLodFadeOutBit = 1u << 30;
inline constexpr std::uint32_t kLodFadeMask = 0x1Fu << kLodFadeShift;  // t and the outgoing bit

// Per object fade state, carried from frame to frame next to the hysteresis state.
struct LodFade {
    std::uint8_t from = 0;    // the level being faded out
    std::uint8_t frames = 0;  // frames since the change (0 = not fading)
};

// Advances the fade by one frame: `previous` is last frame's level, `lod` this frame's. A
// change (re)starts the fade from the previous level; a fade ends after kLodFadeFrames - 1
// frames of overlap. Disabled: never fading.
inline void lod_fade_step(LodFade& f, std::uint32_t previous, std::uint32_t lod, bool enabled) {
    if (!enabled) {
        f = {};
        return;
    }
    if (lod != previous) {
        f.from = static_cast<std::uint8_t>(previous);
        f.frames = 1;
    } else if (f.frames > 0 && ++f.frames >= kLodFadeFrames) {
        f = {};
    }
}

// Entry bits of the incoming (new level) or outgoing (old level) copy.
inline std::uint32_t lod_fade_bits(std::uint32_t t, bool outgoing) {
    if (t == 0) return 0u;
    return ((t & 0xFu) << kLodFadeShift) | (outgoing ? kLodFadeOutBit : 0u);
}

// 4x4 Bayer matrix: each of 0..15 once, ordered so any threshold spreads its pixels evenly.
inline std::uint32_t lod_bayer4(std::uint32_t x, std::uint32_t y) {
    static constexpr std::uint8_t kBayer[16] = {0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5};
    return kBayer[(y & 3u) * 4u + (x & 3u)];
}

// True when the pixel (x, y) keeps the fragment of an entry with these fade bits. `phase`
// shifts the pattern (the frame index on screen, 0 in shadow maps). Not fading: always.
// Incoming copies keep the t lowest thresholds, outgoing copies the other 16 - t.
inline bool lod_dither_keep(std::uint32_t entry, std::uint32_t x, std::uint32_t y, std::uint32_t phase) {
    const std::uint32_t t = (entry >> kLodFadeShift) & 0xFu;
    if (t == 0) return true;
    // The shift visits the 16 offsets of the 4x4 tile, one per frame.
    const std::uint32_t threshold = lod_bayer4(x + phase, y + (phase >> 2));
    const bool incoming = threshold < t;
    return (entry & kLodFadeOutBit) != 0 ? !incoming : incoming;
}

}  // namespace engine
