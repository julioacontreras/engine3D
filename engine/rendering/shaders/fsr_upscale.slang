// FSR 1-style spatial upscaling (README "Spatial upscaling (FSR 1)", SpatialUpscaler.h): the
// engine's own implementation of the two passes AMD published as FidelityFX Super Resolution 1
// (edge-adaptive spatial upsampling, then robust contrast-adaptive sharpening). Written from the
// published description of the algorithm; no AMD source is used.
//
// Input: TAA's anti-aliased HDR image at the render resolution. Both passes work on
// exposure-scaled colors compressed by 1 / (1 + max(r, g, b)) (invertible, in [0, 1)), so the
// negative lobes and the sharpening act on what the tone mapper will show, and a single bright
// texel cannot ring across its neighbours.
//
// easu (one thread per output pixel): the 12 input texels around the output pixel's position
// (a 4x4 block without its corners). The four center texels each estimate a gradient direction
// and an "edge-ness" (|right - left| over the larger one-sided difference: 1 on edges and ramps,
// 0 on lone peaks and noise), weighted bilinearly by the output position. The 12 taps are then
// filtered with a windowed Lanczos-2 approximation in a frame rotated to the gradient: on edges
// the kernel stretches along the edge and narrows across it (sharp edges without staircases),
// on noise it stays round. The result is clamped to the four center texels (no ringing).
//
// rcas (one thread per output pixel, on easu's output): a 5-tap cross sharpening whose negative
// lobe is the largest that keeps every channel inside [0, 1) of the neighbourhood (so it can
// never clip or ring), scaled by the requested sharpness and lowered on noise-like pixels. It
// writes the decompressed HDR color.
//
// Bindings: b0 FsrParams, t0 input (easu: TAA output; rcas: easu output), u1 output,
// storage t8 automatic exposure state.

#include "include/common.slang"

struct FsrParams
{
    float4 input;   // xy input size (pixels), zw reciprocal
    float4 output;  // xy output size (pixels), zw reciprocal
    float4 params;  // x exposure (linear, fixed part), y automatic exposure (1: x 2^state.x),
                    // z RCAS sharpness (0 = none, 1 = strongest), w unused
};

[[vk::binding(0)]] ConstantBuffer<FsrParams> params : register(b0);
[[vk::binding(16)]] Texture2D<float4> inputColor : register(t0);
// u1, not u0: on Metal t and u registers share the texture argument table.
[[vk::binding(49)]] RWTexture2D<float4> outputColor : register(u1);
[[vk::binding(72)]] StructuredBuffer<float4> exposureState : register(t8, space1);

float exposureScale()
{
    float e = params.params.x;
    if (params.params.y > 0.5) e *= exp2(exposureState[0].x);
    return max(e, 1e-8);
}

float3 compress(float3 c, float e)
{
    c = max(c * e, 0.0);  // NaN and negatives (a broken pixel) become 0
    return c / (1.0 + max(c.r, max(c.g, c.b)));
}

float3 decompress(float3 c, float e)
{
    return c / (max(1.0 - max(c.r, max(c.g, c.b)), 1.0 / 65504.0) * e);
}

float lumaOf(float3 c)
{
    return 0.5 * c.r + c.g + 0.5 * c.b;  // cheap, enough for directions
}

float3 fetchInput(int2 p, float e)
{
    int2 size = int2(params.input.xy);
    return compress(inputColor.Load(int3(clamp(p, int2(0, 0), size - 1), 0)).rgb, e);
}

// One center texel's gradient direction and edge-ness, accumulated with weight `w`.
void analyse(inout float2 dir, inout float len, float w, float lU, float lL, float lC, float lR, float lD)
{
    float dx = lR - lL;
    float dy = lD - lU;
    dir += float2(dx, dy) * w;
    float lenX = saturate(abs(dx) / max(max(abs(lR - lC), abs(lC - lL)), 1.0 / 32768.0));
    float lenY = saturate(abs(dy) / max(max(abs(lD - lC), abs(lC - lU)), 1.0 / 32768.0));
    len += (lenX * lenX + lenY * lenY) * w;
}

// Accumulates one tap of the rotated, stretched Lanczos-2 approximation.
void tap(inout float3 sum, inout float sumW, float2 offset, float2 dir, float2 len2, float lob, float clp, float3 c)
{
    float2 v = float2(dot(offset, dir), dot(offset, float2(-dir.y, dir.x))) * len2;
    float d2 = min(dot(v, v), clp);
    // Lanczos-2 approximated by polynomials: base (25/16 (2/5 x^2 - 1)^2 - 9/16) windowed by
    // (lob x^2 - 1)^2; lob = 1/4 is the classic window, smaller values widen it on edges.
    float base = 0.4 * d2 - 1.0;
    float window = lob * d2 - 1.0;
    float w = (1.5625 * base * base - 0.5625) * (window * window);
    sum += c * w;
    sumW += w;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void easu(uint3 id : SV_DispatchThreadID)
{
    if (any(float2(id.xy) >= params.output.xy)) return;
    float e = exposureScale();
    // Output pixel center in input texel space (texel centers at integers).
    float2 pp = (float2(id.xy) + 0.5) * params.input.xy * params.output.zw - 0.5;
    float2 fp = floor(pp);
    float2 t = pp - fp;
    int2 p = int2(fp);
    //      b c
    //    e f g h
    //    i j k l
    //      n o
    float3 b = fetchInput(p + int2(0, -1), e), c = fetchInput(p + int2(1, -1), e);
    float3 ce = fetchInput(p + int2(-1, 0), e), f = fetchInput(p, e);
    float3 g = fetchInput(p + int2(1, 0), e), h = fetchInput(p + int2(2, 0), e);
    float3 i = fetchInput(p + int2(-1, 1), e), j = fetchInput(p + int2(0, 1), e);
    float3 k = fetchInput(p + int2(1, 1), e), l = fetchInput(p + int2(2, 1), e);
    float3 n = fetchInput(p + int2(0, 2), e), o = fetchInput(p + int2(1, 2), e);
    float lb = lumaOf(b), lc = lumaOf(c), le = lumaOf(ce), lf = lumaOf(f), lg = lumaOf(g), lh = lumaOf(h);
    float li = lumaOf(i), lj = lumaOf(j), lk = lumaOf(k), ll = lumaOf(l), ln = lumaOf(n), lo = lumaOf(o);

    float2 dir = 0.0;
    float len = 0.0;
    analyse(dir, len, (1.0 - t.x) * (1.0 - t.y), lb, le, lf, lg, lj);
    analyse(dir, len, t.x * (1.0 - t.y), lc, lf, lg, lh, lk);
    analyse(dir, len, (1.0 - t.x) * t.y, lf, li, lj, lk, ln);
    analyse(dir, len, t.x * t.y, lg, lj, lk, ll, lo);

    float dir2 = dot(dir, dir);
    bool noDir = dir2 < 1.0 / 32768.0;
    dir = noDir ? float2(1.0, 0.0) : dir * rsqrt(dir2);
    len = 0.5 * len;  // lenX + lenY were summed
    len *= len;
    // Stretch of a unit square rotated to `dir` (1 on the axes, sqrt(2) on diagonals), applied
    // along the gradient as edge-ness grows; the kernel narrows across it.
    float stretch = 1.0 / max(abs(dir.x), abs(dir.y));
    float2 len2 = float2(1.0 + (stretch - 1.0) * len, 1.0 - 0.5 * len);
    float lob = 0.5 + ((1.0 / 4.0 - 0.04) - 0.5) * len;
    float clp = 1.0 / lob;

    float3 sum = 0.0;
    float sumW = 0.0;
    tap(sum, sumW, float2(0.0, -1.0) - t, dir, len2, lob, clp, b);
    tap(sum, sumW, float2(1.0, -1.0) - t, dir, len2, lob, clp, c);
    tap(sum, sumW, float2(-1.0, 1.0) - t, dir, len2, lob, clp, i);
    tap(sum, sumW, float2(0.0, 1.0) - t, dir, len2, lob, clp, j);
    tap(sum, sumW, float2(0.0, 0.0) - t, dir, len2, lob, clp, f);
    tap(sum, sumW, float2(-1.0, 0.0) - t, dir, len2, lob, clp, ce);
    tap(sum, sumW, float2(1.0, 1.0) - t, dir, len2, lob, clp, k);
    tap(sum, sumW, float2(2.0, 1.0) - t, dir, len2, lob, clp, l);
    tap(sum, sumW, float2(2.0, 0.0) - t, dir, len2, lob, clp, h);
    tap(sum, sumW, float2(1.0, 0.0) - t, dir, len2, lob, clp, g);
    tap(sum, sumW, float2(1.0, 2.0) - t, dir, len2, lob, clp, o);
    tap(sum, sumW, float2(0.0, 2.0) - t, dir, len2, lob, clp, n);

    float3 lo3 = min(min(f, g), min(j, k));
    float3 hi3 = max(max(f, g), max(j, k));
    float3 result = clamp(sum / max(sumW, 1e-6), lo3, hi3);
    // Stays compressed: rcas reads it. Alpha 1.
    outputColor[id.xy] = float4(result, 1.0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void rcas(uint3 id : SV_DispatchThreadID)
{
    int2 size = int2(params.output.xy);
    if (id.x >= uint(size.x) || id.y >= uint(size.y)) return;
    int2 p = int2(id.xy);
    //    b
    //  d e f
    //    h
    float3 b = inputColor.Load(int3(clamp(p + int2(0, -1), int2(0, 0), size - 1), 0)).rgb;
    float3 d = inputColor.Load(int3(clamp(p + int2(-1, 0), int2(0, 0), size - 1), 0)).rgb;
    float3 ec = inputColor.Load(int3(p, 0)).rgb;
    float3 f = inputColor.Load(int3(clamp(p + int2(1, 0), int2(0, 0), size - 1), 0)).rgb;
    float3 h = inputColor.Load(int3(clamp(p + int2(0, 1), int2(0, 0), size - 1), 0)).rgb;
    float3 mn = min(min(b, d), min(f, h));
    float3 mx = max(max(b, d), max(f, h));
    // The negative lobe w (result = (e + w (b + d + f + h)) / (1 + 4 w)) that keeps the result
    // in [0, 1) per channel: limited by the darkest and the brightest neighbour.
    float3 hitMin = min(mn, ec) / max(4.0 * mx, 1e-6);
    float3 hitMax = (1.0 - max(mx, ec)) / min(4.0 * mn - 4.0, -1e-6);
    float3 lobe3 = max(-hitMin, hitMax);
    // 0.1875 = 1/4 - 1/16: the strongest lobe that stays stable on flat-ish areas.
    float lobe = max(-0.1875, min(max(lobe3.r, max(lobe3.g, lobe3.b)), 0.0)) * params.params.z;
    // Noise: a center far from the average of its neighbours relative to the local range is
    // probably noise, not detail; sharpen it half as much.
    float lB = lumaOf(b), lD = lumaOf(d), lE = lumaOf(ec), lF = lumaOf(f), lH = lumaOf(h);
    float range = max(max(max(lB, lD), max(lF, lH)), lE) - min(min(min(lB, lD), min(lF, lH)), lE);
    float nz = saturate(abs(0.25 * (lB + lD + lF + lH) - lE) / max(range, 1e-6));
    lobe *= 1.0 - 0.5 * nz;
    float3 result = (lobe * (b + d + f + h) + ec) / (4.0 * lobe + 1.0);
    outputColor[id.xy] = float4(decompress(saturate(result), exposureScale()), 1.0);
}
