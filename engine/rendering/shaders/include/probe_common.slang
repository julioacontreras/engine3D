// Light probes (Phase 10a; README "Light probes"): the probe volume's and reflection probes'
// uniform layout, the octahedral mapping of probe texels, irradiance sampling with Chebyshev
// visibility (DDGI) and the box-projected reflection probe blend. Mirrors
// rendering/ProbeGrid.h (tested on the CPU) and gpu::ProbeLightingData in ShaderTypes.h.
// Functions take their textures as parameters so every shader binds them where it likes.
#pragma once

static const uint kIrradianceTexels = 6;
static const uint kDepthTexels = 14;
static const uint kIrradianceTile = 8;
static const uint kDepthTile = 16;
static const uint kMaxReflectionProbes = 8;
static const uint kMaxProbeVolumes = 4;

// Probe states (data texel w).
static const float kProbeFresh = 0.0;     // never updated: not sampled, its first update is not blended
static const float kProbeActive = 1.0;
static const float kProbeInactive = 2.0;  // inside geometry: not sampled

struct ProbeVolume
{
    float4 origin;      // xyz world position of probe (0, 0, 0), w 1 = sample the volume
    float4 spacing;     // xyz metres between probes, w smallest spacing
    uint4 counts;       // xyz probes per axis, w total
    uint4 atlas;        // x tile columns, y first distance-tile row (texels), z first data row, w atlas width
    float4 atlasSize;   // xy 1 / atlas size, z intensity, w volume edge fade (m)
    float4 params;      // x self-shadow bias (fraction of spacing), y max ray distance (m), z hysteresis, w sky specular occlusion (0/1)
    uint4 base;         // x first probe of this volume in the shared atlas (probe indices below are the volume's own), yzw scroll (probeSlot)
};

struct ReflectionProbe
{
    float4 boxMin;      // xyz, w influence fade (m)
    float4 boxMax;      // xyz, w intensity
    float4 capture;     // xyz capture position, w cube index in the array
    float4 params;      // x parallax (0/1), y captured (0/1), zw unused
};

struct ProbeLightingData
{
    ProbeVolume volume;
    uint4 reflection;   // x probe count (blend order), y prefiltered mip count, z 1 = t15 holds the half-resolution gather, w unused
    ReflectionProbe probes[kMaxReflectionProbes];
    ProbeVolume volumes[kMaxProbeVolumes];  // every volume in blend order; `volume` is the one a probe pass works on
    uint4 volumeInfo;   // x volumes
};

float sqr(float x) { return x * x; }

// ---- Octahedral mapping (ProbeGrid.cpp oct_encode / oct_decode) -------------------------------
float2 signNotZero(float2 v) { return select(v >= 0.0, 1.0, -1.0); }

float2 probeOctEncode(float3 n)
{
    float2 p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
    if (n.z < 0.0) p = (1.0 - abs(p.yx)) * signNotZero(p);
    return p;
}

float3 probeOctDecode(float2 e)
{
    float3 n = float3(e, 1.0 - abs(e.x) - abs(e.y));
    if (n.z < 0.0) n.xy = (1.0 - abs(n.yx)) * signNotZero(n.xy);
    return normalize(n);
}

// ---- Grid and atlas ---------------------------------------------------------------------------
uint probeIndex(ProbeVolume v, uint3 c) { return c.x + v.counts.x * (c.y + v.counts.y * c.z); }

uint3 probeCoord(ProbeVolume v, uint index)
{
    uint plane = v.counts.x * v.counts.y;
    return uint3(index % v.counts.x, (index % plane) / v.counts.x, index / plane);
}

uint2 irradianceTile(ProbeVolume v, uint probe)
{
    probe += v.base.x;
    return uint2(probe % v.atlas.x, probe / v.atlas.x) * kIrradianceTile;
}

uint2 depthTile(ProbeVolume v, uint probe)
{
    probe += v.base.x;
    return uint2((probe % v.atlas.x) * kDepthTile, v.atlas.y + (probe / v.atlas.x) * kDepthTile);
}

uint2 dataTexel(ProbeVolume v, uint probe)
{
    probe += v.base.x;
    return uint2(probe % v.atlas.w, v.atlas.z + probe / v.atlas.w);
}

// Probe data: xyz relocation offset (m), w state.
float4 probeData(Texture2D<float4> atlas, ProbeVolume v, uint probe)
{
    return atlas.Load(int3(dataTexel(v, probe), 0));
}

float3 probeGridPosition(ProbeVolume v, uint3 c) { return v.origin.xyz + float3(c) * v.spacing.xyz; }

// ---- Volumes that follow a point (ProbeGrid.h follow_anchor / storage_coord / logical_coord) -------
// The grid is toroidal: logical probe c (0 at `origin`) lives in atlas slot probeIndex((c + scroll)
// mod counts), scroll = base.yzw (0 for a volume that does not move), so a probe keeps its slot while
// the grid scrolls over it. Probe indices handed between passes (update ranges, debug instances) are
// slots; positions come from the logical coordinate.
uint probeSlot(ProbeVolume v, uint3 c) { return probeIndex(v, (c + v.base.yzw) % v.counts.xyz); }

uint3 probeLogicalCoord(ProbeVolume v, uint slot)
{
    return (probeCoord(v, slot) + v.counts.xyz - v.base.yzw) % v.counts.xyz;
}

// World position of the probe in `slot` (before its relocation offset).
float3 probeSlotPosition(ProbeVolume v, uint slot) { return probeGridPosition(v, probeLogicalCoord(v, slot)); }

// Probe i of a slab of entering layers (ProbeGrid.h slab_probe): `slab` x axis + 1, y the first
// logical layer on that axis; layer-major, then the lower and the higher of the two other axes.
uint3 slabProbe(ProbeVolume v, uint4 slab, uint i)
{
    uint axis = slab.x - 1u;
    uint low = axis == 0u ? 1u : 0u;
    uint high = axis == 2u ? 1u : 2u;
    uint plane = v.counts[low] * v.counts[high];
    uint3 c = 0u;
    c[axis] = slab.y + i / plane;
    uint r = i % plane;
    c[low] = r % v.counts[low];
    c[high] = r / v.counts[low];
    return c;
}

// The slot of probe i of an update (ProbeTraceParams range and slab): round robin from range.x
// (wrapping at range.w), or probe range.x + i of a slab of entering layers.
uint updatedProbeSlot(ProbeVolume v, uint4 range, uint4 slab, uint i)
{
    if (slab.x == 0u) return (range.x + i) % range.w;
    return probeSlot(v, slabProbe(v, slab, range.x + i));
}

// Atlas uv of direction `d` in a tile of `n` interior texels whose top-left (border) texel is `tile`.
float2 probeAtlasUv(ProbeVolume v, uint2 tile, uint n, float3 d)
{
    float2 oct = probeOctEncode(d) * 0.5 + 0.5;
    return (float2(tile) + 1.0 + oct * float(n)) * v.atlasSize.xy;
}

// Weight of the volume at a point (ProbeGrid.cpp volume_weight): 1 inside the probes' extent,
// fading to 0 over the fade distance outside it (surfaces on a volume's walls and floor get the
// probes' light in full; the edge probes extend a little past them).
float probeVolumeWeight(ProbeVolume v, float3 p)
{
    if (v.origin.w == 0.0) return 0.0;
    float3 lo = p - v.origin.xyz;
    float3 hi = v.origin.xyz + float3(v.counts.xyz - 1) * v.spacing.xyz - p;
    float d = min(min(min(lo.x, lo.y), min(lo.z, hi.x)), min(hi.y, hi.z));
    return saturate(1.0 + d / max(v.atlasSize.w, 1e-3));
}

// Irradiance at a surface (stored as E / pi, like the sky's irradiance cube: Lambert diffuse =
// albedo x this), from the 8 probes around it (DDGI, Majercik et al. 2019): trilinear weights
// times a smooth backface term and Chebyshev visibility from the probes' distance moments.
// `weightSum` = 0 where no probe around the point is usable (fall back to the sky). `visibility`
// is the mean Chebyshev term (debug view).
float3 sampleProbeIrradiance(ProbeVolume v, Texture2D<float4> atlas, SamplerState linearClamp, float3 position,
                             float3 normal, float3 toCamera, out float weightSum, out float visibility)
{
    weightSum = 0.0;
    visibility = 0.0;
    float3 bias = (normal * 0.2 + toCamera * 0.8) * (0.75 * v.spacing.w * v.params.x);
    float3 biased = position + bias;
    float3 local = (biased - v.origin.xyz) / v.spacing.xyz;
    float3 last = float3(v.counts.xyz) - 2.0;
    float3 baseF = clamp(floor(local), 0.0, last);
    uint3 base = uint3(baseF);
    float3 alpha = saturate(local - baseF);
    float3 sum = 0.0;
    float visSum = 0.0;
    float count = 0.0;
    [unroll]
    for (uint i = 0; i < 8; ++i)
    {
        uint3 offset = uint3(i, i >> 1, i >> 2) & 1u;
        uint3 c = base + offset;
        uint probe = probeSlot(v, c);
        float4 data = probeData(atlas, v, probe);
        if (data.w != kProbeActive) continue;
        float3 probePosition = probeGridPosition(v, c) + data.xyz;
        float3 trilinear3 = lerp(1.0 - alpha, alpha, float3(offset));
        float trilinear = max(trilinear3.x * trilinear3.y * trilinear3.z, 1e-3);

        // Smooth backface: probes behind the surface count less.
        float3 toProbe = normalize(probePosition - position);
        float w = sqr((dot(toProbe, normal) + 1.0) * 0.5) + 0.2;

        // Chebyshev visibility from the mean distance and mean squared distance the probe saw
        // toward the (biased) point.
        float3 probeToPoint = biased - probePosition;
        float distance = length(probeToPoint);
        float2 moments = atlas.SampleLevel(linearClamp, probeAtlasUv(v, depthTile(v, probe), kDepthTexels,
                                                                     probeToPoint / max(distance, 1e-4)), 0).xy;
        float chebyshev = 1.0;
        if (distance > moments.x)
        {
            float variance = abs(moments.x * moments.x - moments.y);
            float d = distance - moments.x;
            chebyshev = variance / (variance + d * d);
            chebyshev = max(chebyshev * chebyshev * chebyshev, 0.0);
        }
        visSum += chebyshev;
        count += 1.0;
        w *= max(0.05, chebyshev);
        // Crush tiny weights (light leaks through thin walls).
        const float crush = 0.2;
        if (w < crush) w *= w * w / (crush * crush);
        w *= trilinear;

        float3 irradiance = atlas.SampleLevel(linearClamp, probeAtlasUv(v, irradianceTile(v, probe), kIrradianceTexels,
                                                                        normal), 0).rgb;
        sum += irradiance * w;
        weightSum += w;
    }
    visibility = count > 0.0 ? visSum / count : 0.0;
    return weightSum > 0.0 ? sum / weightSum : 0.0;
}

// Every volume's irradiance at a surface, blended in order (ProbeGrid.cpp volume_blend_weights):
// each volume takes its weight of what the volumes before it left (a volume without a usable
// probe at the point leaves it to the next). Returns the irradiance times
// each volume's intensity, premultiplied by the weight of the volumes whose probes were usable
// (rgb), and that weight (a). `covered`: the weight of every volume around the point, usable
// probes or not (inside a volume whose probes are all fresh the sky is not used either).
float4 sampleProbeVolumes(ProbeLightingData L, Texture2D<float4> atlas, SamplerState linearClamp, float3 position,
                          float3 normal, float3 toCamera, out float covered)
{
    covered = 0.0;
    float remaining = 1.0;
    float4 sum = 0.0;
    uint n = min(L.volumeInfo.x, kMaxProbeVolumes);
    for (uint i = 0; i < n; ++i)
    {
        ProbeVolume v = L.volumes[i];
        float w = probeVolumeWeight(v, position) * remaining;
        if (w <= 0.0) continue;
        covered += w;
        float weightSum;
        float visibility;
        float3 e = sampleProbeIrradiance(v, atlas, linearClamp, position, normal, toCamera, weightSum, visibility);
        if (weightSum <= 0.0) continue;  // no usable probe here: the volumes after it fill in
        sum += float4(e * v.atlasSize.z * w, w);
        remaining -= w;
        if (remaining <= 1e-3) break;
    }
    covered = saturate(covered);
    return sum;
}

// ---- Reflection probes (ProbeGrid.cpp box_influence / box_project) ----------------------------------
float reflectionInfluence(ReflectionProbe p, float3 position)
{
    float3 lo = position - p.boxMin.xyz;
    float3 hi = p.boxMax.xyz - position;
    float d = min(min(min(lo.x, lo.y), min(lo.z, hi.x)), min(hi.y, hi.z));
    if (d <= 0.0) return 0.0;
    return p.boxMin.w > 0.0 ? saturate(d / p.boxMin.w) : 1.0;
}

float3 reflectionBoxProject(ReflectionProbe p, float3 position, float3 r)
{
    float3 inv = 1.0 / select(abs(r) < 1e-6, select(r >= 0.0, 1e-6, -1e-6), r);
    float3 tMax = max((p.boxMax.xyz - position) * inv, (p.boxMin.xyz - position) * inv);
    float t = min(min(tMax.x, tMax.y), tMax.z);
    float3 d = position + r * t - p.capture.xyz;
    float len = length(d);
    return len > 1e-6 ? d / len : r;
}

