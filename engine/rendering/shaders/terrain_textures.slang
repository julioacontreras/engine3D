// Terrain material layers, generated once at renderer init (README "Terrain"), so terrains
// need no texture files. Four tileable layers of 1024^2 in two RGBA8 arrays (mips are
// box-filtered by the renderer afterwards):
//   albedo: rgb = sqrt(linear albedo) (the shader squares it: about sRGB precision in 8 bits),
//           a = cavity (small-scale occlusion)
//   detail: xy = tangent-space normal * 0.5 + 0.5, z = height (layer height blending),
//           w = perceptual roughness
// Layers: 0 grass, 1 dirt with pebbles, 2 rock with cracks and strata, 3 wind-blown snow; and
// layer 4 of the albedo array: three channels of landscape-scale variation noise (not a material).
// Everything is periodic in the tile (lattice coordinates wrap), so the tiles repeat
// seamlessly. Bindings: u0 albedo array, u1 detail array (mip 0 views); z = layer.

#include "include/terrain_noise.slang"

[[vk::binding(48)]] RWTexture2DArray<float4> albedoOut : register(u0);
[[vk::binding(49)]] RWTexture2DArray<float4> detailOut : register(u1);

static const uint kSize = 1024u;

int wrap(int v, int period) { return ((v % period) + period) % period; }

// Periodic gradient noise: `period` lattice cells per tile; p in lattice units.
float pnoise(float2 p, int period, uint seed)
{
    float2 f0 = floor(p);
    int2 i = int2(f0);
    float2 f = p - f0;
    float2 s = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float2 ga = latticeGradient(latticeHash(wrap(i.x, period), wrap(i.y, period), seed));
    float2 gb = latticeGradient(latticeHash(wrap(i.x + 1, period), wrap(i.y, period), seed));
    float2 gc = latticeGradient(latticeHash(wrap(i.x, period), wrap(i.y + 1, period), seed));
    float2 gd = latticeGradient(latticeHash(wrap(i.x + 1, period), wrap(i.y + 1, period), seed));
    float va = dot(ga, f);
    float vb = dot(gb, f - float2(1.0, 0.0));
    float vc = dot(gc, f - float2(0.0, 1.0));
    float vd = dot(gd, f - float2(1.0, 1.0));
    return lerp(lerp(va, vb, s.x), lerp(vc, vd, s.x), s.y);
}

// Periodic fBm over uv in [0, 1): base period `period` cells, doubling per octave.
float pfbm(float2 uv, int period, int octaves, uint seed)
{
    float sum = 0.0, amp = 0.5, norm = 0.0;
    for (int o = 0; o < octaves; ++o)
    {
        int per = period << o;
        sum += amp * pnoise(uv * float(per), per, seed + uint(o) * 31u);
        norm += amp;
        amp *= 0.5;
    }
    return sum / norm;  // about [-0.7, 0.7]
}

// Periodic Voronoi over uv: x = distance to the nearest feature point, y = second nearest,
// z = random value of the nearest cell (cells per tile = period).
float3 pvoronoi(float2 uv, int period, uint seed)
{
    float2 p = uv * float(period);
    float2 c0 = floor(p);
    float f1 = 8.0, f2 = 8.0, id = 0.0;
    for (int y = -1; y <= 1; ++y)
    {
        for (int x = -1; x <= 1; ++x)
        {
            int2 c = int2(c0) + int2(x, y);
            uint hsh = latticeHash(wrap(c.x, period), wrap(c.y, period), seed);
            float2 jitter = float2(float(hsh & 0xFFFFu), float(hsh >> 16)) / 65535.0;
            float2 q = float2(c) + 0.1 + 0.8 * jitter;
            float d = length(q - p);
            if (d < f1)
            {
                f2 = f1;
                f1 = d;
                id = float(latticeHash(wrap(c.x, period), wrap(c.y, period), seed + 7u) & 0xFFFFu) / 65535.0;
            }
            else if (d < f2)
            {
                f2 = d;
            }
        }
    }
    return float3(f1, f2, id);
}

struct LayerTexel
{
    float height;   // 0..1
    float3 albedo;  // linear
    float roughness;
    float cavity;
};

LayerTexel grass(float2 uv)
{
    LayerTexel t;
    float clumps = pvoronoi(uv, 14, 3u).x;
    float blades = pfbm(float2(uv.x, uv.y), 48, 3, 5u);
    float fine = pnoise(uv * 160.0, 160, 9u);
    float tall = saturate(1.0 - clumps * 0.9) * 0.55 + 0.45 * (0.5 + blades) + 0.15 * fine;
    t.height = saturate(tall);
    float dry = smoothstep(-0.1, 0.4, pfbm(uv, 3, 3, 21u));
    float3 dark = float3(0.035, 0.065, 0.015);
    float3 light = float3(0.13, 0.19, 0.045);
    float3 straw = float3(0.24, 0.21, 0.09);
    t.albedo = lerp(dark, light, saturate(t.height * 1.2 - 0.1));
    t.albedo = lerp(t.albedo, straw * (0.6 + 0.6 * t.height), dry * 0.55);
    float soil = smoothstep(0.28, 0.12, t.height);
    t.albedo = lerp(t.albedo, float3(0.07, 0.05, 0.03), soil);
    t.roughness = 0.88 + 0.08 * fine;
    t.cavity = lerp(0.55, 1.0, t.height);
    return t;
}

LayerTexel dirt(float2 uv)
{
    LayerTexel t;
    float base = pfbm(uv, 6, 5, 41u);
    float fine = pfbm(uv, 64, 3, 47u);
    // Pebbles: a few cells of a warped Voronoi pattern, of varied size, half buried.
    float2 warp = float2(pfbm(uv, 12, 2, 44u), pfbm(uv + 0.5, 12, 2, 45u)) * 0.02;
    float3 v = pvoronoi(uv + warp, 48, 43u);
    float radius = lerp(0.18, 0.36, frac(v.z * 7.31));
    float pebble = smoothstep(radius, radius * 0.6, v.x) * step(0.78, v.z);
    float dome = pebble * sqrt(saturate(1.0 - v.x / radius)) * 0.6;
    t.height = saturate(0.35 + 0.3 * base + 0.1 * fine + 0.5 * dome);
    float3 soil = lerp(float3(0.075, 0.055, 0.036), float3(0.16, 0.12, 0.08), saturate(0.5 + base + 0.4 * fine));
    float3 stone = lerp(float3(0.16, 0.15, 0.13), float3(0.27, 0.25, 0.22), frac(v.z * 3.7));
    t.albedo = lerp(soil, stone, pebble * 0.85);
    t.roughness = lerp(0.95, 0.78, pebble);
    t.cavity = lerp(0.6, 1.0, saturate(t.height * 1.4));
    return t;
}

LayerTexel rock(float2 uv)
{
    LayerTexel t;
    float n = pfbm(uv, 4, 6, 61u);
    // Strata: layered bands along a slightly wavy axis, broken up by noise.
    float strataPhase = (uv.y + 0.08 * n + 0.03 * pfbm(uv, 2, 2, 63u)) * 11.0;
    float strata = abs(frac(strataPhase) - 0.5) * 2.0;
    float ridged = 1.0 - abs(pfbm(uv + 0.31, 6, 5, 67u) * 1.7);
    // Cracks: thin, warped Voronoi edges that come and go.
    float2 warp = float2(pfbm(uv, 8, 3, 74u), pfbm(uv + 0.37, 8, 3, 75u)) * 0.06;
    float3 v = pvoronoi(uv + warp, 5, 71u);
    float crackMask = smoothstep(0.0, 0.35, pfbm(uv, 3, 3, 76u) + 0.15);
    float crack = 1.0 - (1.0 - smoothstep(0.0, 0.025, v.y - v.x)) * crackMask;
    t.height = saturate(0.4 + 0.35 * n + 0.2 * ridged * ridged + 0.08 * strata) * lerp(0.55, 1.0, crack);
    float tone = saturate(0.5 + n * 0.9 + 0.12 * strata);
    float3 grey = lerp(float3(0.13, 0.125, 0.115), float3(0.27, 0.255, 0.235), tone);
    grey *= lerp(float3(1.0, 1.0, 1.0), float3(1.08, 0.98, 0.88), saturate(pfbm(uv, 3, 2, 78u) * 2.0 + 0.5));
    float lichen = smoothstep(0.22, 0.42, pfbm(uv, 10, 3, 73u)) * 0.45;
    t.albedo = lerp(grey, float3(0.22, 0.22, 0.12), lichen);
    t.albedo *= lerp(0.6, 1.0, crack);
    t.roughness = lerp(0.9, 0.7, saturate(ridged));
    t.cavity = lerp(0.45, 1.0, crack) * lerp(0.75, 1.0, t.height);
    return t;
}

LayerTexel snow(float2 uv)
{
    LayerTexel t;
    float n = pfbm(uv, 3, 5, 81u);
    float ripple = sin((uv.x * 0.8 + uv.y * 0.6 + 0.08 * n) * 6.2831853 * 14.0);
    float grain = pnoise(uv * 256.0, 256, 83u);
    t.height = saturate(0.55 + 0.45 * n + 0.06 * ripple);
    t.albedo = float3(0.82, 0.86, 0.92) * (0.94 + 0.08 * n);
    t.roughness = 0.5 + 0.12 * grain;
    t.cavity = lerp(0.85, 1.0, t.height);
    return t;
}

LayerTexel layerTexel(uint layer, float2 uv)
{
    switch (layer)
    {
    case 0u: return grass(uv);
    case 1u: return dirt(uv);
    case 2u: return rock(uv);
    default: return snow(uv);
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void generateLayers(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= kSize || id.y >= kSize) return;
    uint layer = id.z;
    float texel = 1.0 / float(kSize);
    float2 uv = (float2(id.xy) + 0.5) * texel;
    if (layer == 4u)
    {
        // Layer 4: macro variation noise for the landscape (terrain.slang samples it at a
        // 600 m repeat): r ~75 m, g ~15 m, b ~3 m wavelengths, each 0.5 + 0.5 * noise.
        float3 n = float3(pfbm(uv, 8, 3, 91u), pfbm(uv, 40, 2, 93u), pfbm(uv, 192, 2, 95u));
        albedoOut[uint3(id.xy, layer)] = float4(saturate(0.5 + 0.5 * n * 1.4), 1.0);
        detailOut[uint3(id.xy, layer)] = float4(0.5, 0.5, 0.0, 1.0);
        return;
    }
    LayerTexel c = layerTexel(layer, uv);
    float hx = layerTexel(layer, uv + float2(texel, 0.0)).height;
    float hy = layerTexel(layer, uv + float2(0.0, texel)).height;
    // Bump strength per layer: height units per texel -> slope.
    static const float kBump[4] = { 6.0, 7.0, 12.0, 3.0 };
    float2 slope = float2(hx - c.height, hy - c.height) * kBump[layer];
    float3 n = normalize(float3(-slope.x, -slope.y, 1.0));
    albedoOut[uint3(id.xy, layer)] = float4(sqrt(saturate(c.albedo)), saturate(c.cavity));
    detailOut[uint3(id.xy, layer)] = float4(n.xy * 0.5 + 0.5, c.height, saturate(c.roughness));
}
