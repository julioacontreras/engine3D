// Terrain normal map at load (README "Terrain"): per heightmap texel, the normal from central
// differences of the heights (one-sided at the border; the same formula as the CPU's
// TerrainHeightfield::sample_normal, which Lua's terrain.normal uses) and a large-scale
// occlusion term in alpha: the horizon in 8 directions up to 64 texels away, so valleys,
// gullies and the foot of cliffs get darker sky light than ridges (SSAO covers only about a
// metre). Bindings: b0 TerrainGenParams (band = rows, columns), t0 heights, u1 normal map (RGBA8:
// xyz normal * 0.5 + 0.5, a occlusion).

#include "include/terrain_noise.slang"

[[vk::binding(0)]] ConstantBuffer<TerrainGenParams> params : register(b0);
[[vk::binding(16)]] Texture2D<float> heights : register(t0);
[[vk::binding(49)]] RWTexture2D<float4> normals : register(u1);

// Sun shadow mask (generateSunShadow; terrain shadows beyond the cascades). b1, u2.
struct TerrainSunShadowParams
{
    float4 sun;   // xyz direction toward the sun, w penumbra slope (soft edge per metre of distance)
    float4 grid;  // x height samples per side, y spacing (m), z mask size (texels), w march distance (m)
    // Run-time edits (README "Run-time erosion"): z > 0 marches only the window of z x w texels
    // at (x, y), and there only the texels whose ray passes over `edit` (heights texels x0, y0,
    // x1, y1) within `reach` heights texels; the others keep their value.
    uint4 window;
    float4 edit;
    float4 reach;  // x reach (heights texels)
};
[[vk::binding(1)]] ConstantBuffer<TerrainSunShadowParams> sunParams : register(b1);
[[vk::binding(50)]] RWTexture2D<float> sunShadowOut : register(u2);

float h(int2 t)
{
    int last = int(params.counts.w) - 1;
    return heights.Load(int3(clamp(t, int2(0, 0), int2(last, last)), 0));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void generateNormals(uint3 id : SV_DispatchThreadID)
{
    uint samples = params.counts.w;
    // band: x first row, y rows, z first column, w columns (0 = every column; run-time edits
    // patch a rectangle, README "Run-time erosion").
    uint columns = params.band.w != 0u ? params.band.w : samples;
    if (id.x >= columns || id.y >= params.band.y) return;
    int i = int(params.band.z + id.x);
    int j = int(params.band.x + id.y);
    if (j >= int(samples) || i >= int(samples)) return;
    int last = int(samples) - 1;
    float spacing = params.grid.x;
    int i0 = max(i - 1, 0), i1 = min(i + 1, last);
    int j0 = max(j - 1, 0), j1 = min(j + 1, last);
    float dx = (h(int2(i1, j)) - h(int2(i0, j))) / (float(i1 - i0) * spacing);
    float dz = (h(int2(i, j1)) - h(int2(i, j0))) / (float(j1 - j0) * spacing);
    float3 n = normalize(float3(-dx, 1.0, -dz));

    // Horizon-based sky visibility: the steepest rise in 8 directions at 2..64 texels.
    float h0 = h(int2(i, j));
    float occlusion = 0.0;
    static const int2 kDirs[8] = { int2(1, 0), int2(1, 1), int2(0, 1), int2(-1, 1),
                                   int2(-1, 0), int2(-1, -1), int2(0, -1), int2(1, -1) };
    [unroll]
    for (uint d = 0u; d < 8u; ++d)
    {
        float len = (d & 1u) != 0u ? 1.41421356 : 1.0;
        float steepest = 0.0;
        for (int k = 2; k <= 64; k *= 2)
        {
            float rise = (h(int2(i, j) + kDirs[d] * k) - h0) / (float(k) * len * spacing);
            steepest = max(steepest, rise);
        }
        occlusion += steepest * rsqrt(1.0 + steepest * steepest);  // sine of the horizon angle
    }
    float visibility = saturate(1.0 - occlusion / 8.0);
    normals[uint2(i, j)] = float4(n * 0.5 + 0.5, visibility * visibility);
}

// The heightfield's own shadow from the sun, per mask texel: a march toward the sun over the
// heights (steps growing with distance), the sun's ray against the ground below it. Soft edge:
// the visibility falls from 1 to 0 as the ground rises through a cone whose width grows with
// the distance (penumbra), so the coarse mask has no hard stair steps.
float sunHeight(float2 t)
{
    float last = sunParams.grid.x - 1.0;
    t = clamp(t, 0.0, last);
    int l = int(last);
    int2 i = int2(floor(t));
    float2 f = t - float2(i);
    float h00 = heights.Load(int3(min(i, int2(l, l)), 0));
    float h10 = heights.Load(int3(min(i + int2(1, 0), int2(l, l)), 0));
    float h01 = heights.Load(int3(min(i + int2(0, 1), int2(l, l)), 0));
    float h11 = heights.Load(int3(min(i + int2(1, 1), int2(l, l)), 0));
    return lerp(lerp(h00, h10, f.x), lerp(h01, h11, f.x), f.y);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void generateSunShadow(uint3 id : SV_DispatchThreadID)
{
    uint size = uint(sunParams.grid.z);
    bool windowed = sunParams.window.z != 0u;
    if (windowed && (id.x >= sunParams.window.z || id.y >= sunParams.window.w)) return;
    uint2 texel = id.xy + (windowed ? sunParams.window.xy : uint2(0u, 0u));
    if (texel.x >= size || texel.y >= size) return;
    float last = sunParams.grid.x - 1.0;
    float spacing = sunParams.grid.y;
    float2 t = (float2(texel) + 0.5) / float(size) * last;  // heights texel coordinates
    float3 L = sunParams.sun.xyz;
    float horizontal = length(L.xz);
    if (L.y <= 0.0) { sunShadowOut[texel] = 0.0; return; }
    if (horizontal < 1e-4) { sunShadowOut[texel] = 1.0; return; }
    float2 dir = L.xz / horizontal;
    if (windowed)
    {
        // Slab test of the segment t .. t + dir * reach against the edited rectangle.
        float2 safe = float2(abs(dir.x) < 1e-6 ? 1e-6 : dir.x, abs(dir.y) < 1e-6 ? 1e-6 : dir.y);
        float2 inv = 1.0 / safe;
        float2 a = (sunParams.edit.xy - t) * inv;
        float2 b = (sunParams.edit.zw - t) * inv;
        float enter = max(max(min(a.x, b.x), min(a.y, b.y)), 0.0);
        float leave = min(min(max(a.x, b.x), max(a.y, b.y)), sunParams.reach.x);
        if (enter > leave) return;  // its ray never passes over the edit: unchanged
    }
    float rise = L.y / horizontal;               // metres up per metre along the ground
    float start = sunHeight(t) + spacing * 0.5;  // off the ground by half a texel
    float visibility = 1.0;
    float d = spacing;
    for (uint s = 0; s < 128u && d < sunParams.grid.w; ++s)
    {
        float2 p = t + dir * (d / spacing);
        if (any(p < 0.0) || any(p > last)) break;
        float above = start + d * rise - sunHeight(p);  // the ray's height over the ground there
        visibility = min(visibility, saturate(0.5 + above / (d * sunParams.sun.w)));
        if (visibility <= 0.0) break;
        d += max(spacing, d * 0.04);
    }
    sunShadowOut[texel] = visibility;
}
