// Terrain normal map at load (README "Terrain"): per heightmap texel, the normal from central
// differences of the heights (one-sided at the border; the same formula as the CPU's
// TerrainHeightfield::sample_normal, which Lua's terrain.normal uses) and a large-scale
// occlusion term in alpha: the horizon in 8 directions up to 64 texels away, so valleys,
// gullies and the foot of cliffs get darker sky light than ridges (SSAO covers only about a
// metre). Bindings: b0 TerrainGenParams (band = rows), t0 heights, u1 normal map (RGBA8:
// xyz normal * 0.5 + 0.5, a occlusion).

#include "include/terrain_noise.slang"

[[vk::binding(0)]] ConstantBuffer<TerrainGenParams> params : register(b0);
[[vk::binding(16)]] Texture2D<float> heights : register(t0);
[[vk::binding(49)]] RWTexture2D<float4> normals : register(u1);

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
    if (id.x >= samples || id.y >= params.band.y) return;
    int i = int(id.x);
    int j = int(params.band.x + id.y);
    if (j >= int(samples)) return;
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
