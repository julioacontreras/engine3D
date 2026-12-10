// Run-time terrain edits (README "Run-time erosion"): copies new heights of a rectangle from an
// upload buffer into the heights texture (R32F). Bindings: b0 TerrainGenParams (band: x first
// row, y rows, z first column, w columns), t8 space1 the heights (columns floats per row), u0
// the heights texture.

#include "include/terrain_noise.slang"

[[vk::binding(0)]] ConstantBuffer<TerrainGenParams> params : register(b0);
[[vk::binding(72)]] StructuredBuffer<float> source : register(t8, space1);
[[vk::binding(48)]] RWTexture2D<float> heights : register(u0);

[shader("compute")]
[numthreads(8, 8, 1)]
void patchHeights(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= params.band.w || id.y >= params.band.y) return;
    heights[uint2(params.band.z + id.x, params.band.x + id.y)] = source[id.y * params.band.w + id.x];
}
