// Dithered LOD cross-fade (engine/rendering/LodCrossFade.h, README "Level of detail").
//
// Entry bits 26..29: t (frames since the level changed, 1..15; 0 = not fading); bit 30:
// the outgoing level. Incoming copies keep the pixels whose 4x4 Bayer threshold is below
// t, outgoing copies the others, so the two levels never overlap or leave holes. `phase`
// shifts the pattern per frame on screen (TAA resolves it); shadow maps use phase 0.

#pragma once

static const uint kLodFadeShift = 26u;
static const uint kLodFadeOutBit = 1u << 30u;

uint lodBayer4(uint x, uint y)
{
    static const uint kBayer[16] = { 0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5 };
    return kBayer[(y & 3u) * 4u + (x & 3u)];
}

bool lodDitherKeep(uint entry, uint2 pixel, uint phase)
{
    uint t = (entry >> kLodFadeShift) & 0xFu;
    if (t == 0u) return true;
    uint threshold = lodBayer4(pixel.x + phase, pixel.y + (phase >> 2u));
    bool incoming = threshold < t;
    return (entry & kLodFadeOutBit) != 0u ? !incoming : incoming;
}
