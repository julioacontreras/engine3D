// Light probes (Phase 10a; README "Light probes"): blends this update's rays into the probes.
// One thread group per updated probe; its rays (radiance, distance) are loaded into group
// memory once, then
//   - 196 threads update the distance-moment texels (mean and mean squared distance of the
//     rays around each texel's direction, cosine^50 weights, distances clamped),
//   - 36 threads the irradiance texels (cosine-weighted mean radiance = E / pi; back-face hits
//     skipped),
// each blended with the probe's previous value by the hysteresis (not on its first update; less
// when the value changed a lot, so lights switched on show up quickly) and copied to the tile's
// border texels that repeat it (ProbeGrid.cpp border_copies), and
//   - one thread relocates the probe (out of walls, away from close surfaces) and classifies it
//     (inactive while most of its rays hit back faces).
//
// Bindings: b1 ProbeTraceParams, b2 ProbeLightingData; storage t13 (space1) ray results; u0
// probe atlas (RW).

#include "include/common.slang"
#include "include/probe_common.slang"

struct ProbeTraceParams
{
    float4 rotation0;
    float4 rotation1;
    float4 rotation2;
    uint4 range;       // x first probe, y probes this update, z rays per probe, w probes in the volume
    float4 params;     // x max ray distance, y sky scale, z sky mip, w bounce
    uint4 flags;       // x lights, y frame, z albedo mip, w (blend) bit 0 relocate, bit 1 classify, bit 2 relearn
    float4 capture;
    uint4 slab;        // x axis + 1 of a slab of entering layers (0 = round robin), y its first logical layer (probe_common updatedProbeSlot)
};

[[vk::binding(1)]] ConstantBuffer<ProbeTraceParams> trace : register(b1);
[[vk::binding(2)]] ConstantBuffer<ProbeLightingData> lighting : register(b2);
[[vk::binding(77)]] StructuredBuffer<float4> rayResults : register(t13, space1);
[[vk::binding(48)]] RWTexture2D<float4> atlas : register(u0);

static const uint kMaxRays = 256;
groupshared float4 sRays[kMaxRays];
groupshared float3 sDirections[kMaxRays];
groupshared float4 sData;

float3 fibonacciDirection(uint i, uint n)
{
    const float golden = 0.6180339887498949;
    float frac = float(i) * golden;
    frac -= floor(frac);
    float phi = 2.0 * PI * frac;
    float z = 1.0 - (2.0 * float(i) + 1.0) / float(n);
    float r = sqrt(max(0.0, 1.0 - z * z));
    return float3(r * cos(phi), r * sin(phi), z);
}

float3 octTexelDirection(uint2 texel, uint n)
{
    return probeOctDecode((float2(texel) + 0.5) / float(n) * 2.0 - 1.0);
}

// Writes an interior texel and the border texels that repeat it.
void writeTexel(uint2 tile, uint2 texel, uint n, float4 value)
{
    atlas[tile + 1 + texel] = value;
    uint i = texel.x, j = texel.y;
    if (j == 0) atlas[tile + uint2(n - i, 0)] = value;
    if (j == n - 1) atlas[tile + uint2(n - i, n + 1)] = value;
    if (i == 0) atlas[tile + uint2(0, n - j)] = value;
    if (i == n - 1) atlas[tile + uint2(n + 1, n - j)] = value;
    if (i == n - 1 && j == n - 1) atlas[tile] = value;
    if (i == 0 && j == n - 1) atlas[tile + uint2(n + 1, 0)] = value;
    if (i == n - 1 && j == 0) atlas[tile + uint2(0, n + 1)] = value;
    if (i == 0 && j == 0) atlas[tile + uint2(n + 1, n + 1)] = value;
}

// Previous value against the new one: the hysteresis, lowered where the value changed a lot.
float4 blendValue(float4 previous, float4 value, bool fresh)
{
    if (fresh) return value;
    float h = lighting.volume.params.z;
    float3 delta = abs(value.rgb - previous.rgb);
    float scale = max(max(previous.r, previous.g), max(previous.b, 1e-3));
    if (max(max(delta.r, delta.g), delta.b) > 0.5 * scale) h = max(h - 0.25, 0.0);
    return lerp(value, previous, h);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void blendProbes(uint3 group : SV_GroupID, uint3 thread : SV_GroupThreadID)
{
    ProbeVolume v = lighting.volume;
    uint slot = group.x;
    uint probe = updatedProbeSlot(v, trace.range, trace.slab, slot);
    uint rays = trace.range.z;
    uint t = thread.x;
    if (t < rays)
    {
        sRays[t] = rayResults[slot * rays + t];
        float3 d = fibonacciDirection(t, rays);
        sDirections[t] = normalize(float3(dot(trace.rotation0.xyz, d), dot(trace.rotation1.xyz, d),
                                          dot(trace.rotation2.xyz, d)));
    }
    if (t == 0) sData = atlas[dataTexel(v, probe)];
    GroupMemoryBarrierWithGroupSync();
    float4 data = sData;
    bool fresh = data.w == kProbeFresh || (trace.flags.w & 4u) != 0u;

    if (t < kDepthTexels * kDepthTexels)
    {
        uint2 texel = uint2(t % kDepthTexels, t / kDepthTexels);
        float3 dir = octTexelDirection(texel, kDepthTexels);
        float maxDistance = v.params.y;
        float2 sum = 0.0;
        float weightSum = 0.0;
        for (uint r = 0; r < rays; ++r)
        {
            float w = dot(dir, sDirections[r]);
            if (w <= 0.85) continue;  // cos^50 < 3e-4: no weight
            float w2 = w * w, w4 = w2 * w2, w8 = w4 * w4, w16 = w8 * w8;
            w = w16 * w16 * w16 * w2;  // cos^50
            float d = min(abs(sRays[r].w), maxDistance);
            sum += float2(d, d * d) * w;
            weightSum += w;
        }
        if (weightSum > 1e-6)
        {
            uint2 tile = depthTile(v, probe);
            float2 value = sum / weightSum;
            float4 previous = atlas[tile + 1 + texel];
            float h = fresh || any(isnan(previous.xy)) ? 0.0 : v.params.z;
            writeTexel(tile, texel, kDepthTexels, float4(lerp(value, previous.xy, h), 0.0, 1.0));
        }
    }
    else if (t < kDepthTexels * kDepthTexels + kIrradianceTexels * kIrradianceTexels)
    {
        uint k = t - kDepthTexels * kDepthTexels;
        uint2 texel = uint2(k % kIrradianceTexels, k / kIrradianceTexels);
        float3 dir = octTexelDirection(texel, kIrradianceTexels);
        float3 sum = 0.0;
        float weightSum = 0.0;
        for (uint r = 0; r < rays; ++r)
        {
            float w = saturate(dot(dir, sDirections[r]));
            if (w <= 0.0 || sRays[r].w < 0.0) continue;  // back faces (inside geometry) are left out
            weightSum += w;
            sum += sRays[r].rgb * w;
        }
        float4 value = float4(weightSum > 0.0 ? sum / weightSum : 0.0, 1.0);
        uint2 tile = irradianceTile(v, probe);
        float4 previous = atlas[tile + 1 + texel];
        float4 blended = blendValue(previous, value, fresh || any(isnan(previous)));
        if (any(isnan(blended))) blended = float4(0.0, 0.0, 0.0, 1.0);
        writeTexel(tile, texel, kIrradianceTexels, blended);
    }
    else if (t == 255)
    {
        // Relocation and classification (Majercik et al. 2021, "Scaling Probe-Based Real-Time
        // Dynamic Global Illumination for Production").
        uint backfaces = 0;
        float closestBack = 1e27, closestFront = 1e27, farthestFront = 0.0;
        float3 closestBackDir = 0.0, closestFrontDir = 0.0;
        for (uint r = 0; r < rays; ++r)
        {
            float d = sRays[r].w;
            if (d < 0.0)
            {
                ++backfaces;
                d = -d * 5.0;  // stored as -0.2 x distance
                if (d < closestBack) { closestBack = d; closestBackDir = sDirections[r]; }
            }
            else
            {
                if (d < closestFront) { closestFront = d; closestFrontDir = sDirections[r]; }
                farthestFront = max(farthestFront, d);
            }
        }
        float3 offset = any(isnan(data.xyz)) ? 0.0 : data.xyz;
        float backRatio = float(backfaces) / float(rays);
        float minFront = 0.25 * v.spacing.w;
        if ((trace.flags.w & 1u) != 0u)
        {
            if (backRatio > 0.25)
            {
                // Inside geometry: step through the closest back face.
                offset += closestBackDir * (closestBack + minFront * 0.5);
            }
            else if (closestFront < minFront && farthestFront > minFront)
            {
                // Too close to a surface: back away from it (there is open space elsewhere).
                offset -= closestFrontDir * (minFront - closestFront);
            }
            // Stay within the cell (45% of the spacing on each axis).
            float3 limit = v.spacing.xyz * 0.45;
            offset = clamp(offset, -limit, limit);
        }
        else
        {
            offset = 0.0;
        }
        float state = kProbeActive;
        if ((trace.flags.w & 2u) != 0u && backRatio > 0.25) state = kProbeInactive;
        atlas[dataTexel(v, probe)] = float4(offset, state);
    }
}

// Layers that entered a volume that follows (README "Light probes", "Volumes that follow"): their
// slots held probes that left the grid; zero them (fresh: not sampled until their first update,
// which is not blended, no relocation offset). One group per probe of the slab (range.x first,
// range.y count; slab as in updatedProbeSlot); 256 threads cover the distance tile, 64 the
// irradiance tile, thread 0 the data texel.
[shader("compute")]
[numthreads(256, 1, 1)]
void resetProbes(uint3 group : SV_GroupID, uint3 thread : SV_GroupThreadID)
{
    ProbeVolume v = lighting.volume;
    if (group.x >= trace.range.y) return;
    uint probe = updatedProbeSlot(v, trace.range, trace.slab, group.x);
    uint t = thread.x;
    atlas[depthTile(v, probe) + uint2(t % kDepthTile, t / kDepthTile)] = 0.0;
    if (t < kIrradianceTile * kIrradianceTile)
    {
        atlas[irradianceTile(v, probe) + uint2(t % kIrradianceTile, t / kIrradianceTile)] = 0.0;
    }
    if (t == 0) atlas[dataTexel(v, probe)] = 0.0;
}

// A new atlas: zero (every probe "fresh": no light, not sampled, its first update not blended).
[shader("compute")]
[numthreads(8, 8, 1)]
void clearAtlas(uint3 id : SV_DispatchThreadID)
{
    uint w, h;
    atlas.GetDimensions(w, h);
    if (id.x < w && id.y < h) atlas[id.xy] = 0.0;
}
