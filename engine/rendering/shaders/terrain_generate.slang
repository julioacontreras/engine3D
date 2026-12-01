// Terrain heights on the GPU at load (README "Terrain"): one thread per heightmap texel of a
// band of rows (the renderer spreads a terrain over several background submissions). The
// height function is include/terrain_noise.slang, the mirror of the CPU's.
// Bindings: b0 TerrainGenParams, u0 heights (R32F).

#include "include/terrain_noise.slang"

[[vk::binding(0)]] ConstantBuffer<TerrainGenParams> params : register(b0);
[[vk::binding(48)]] RWTexture2D<float> heights : register(u0);

[shader("compute")]
[numthreads(8, 8, 1)]
void generateHeights(uint3 id : SV_DispatchThreadID)
{
    uint samples = params.counts.w;
    if (id.x >= samples || id.y >= params.band.y) return;
    uint j = params.band.x + id.y;
    if (j >= samples) return;
    float spacing = params.grid.x;
    heights[uint2(id.x, j)] = terrainHeight(params, float(id.x) * spacing, float(j) * spacing);
}
