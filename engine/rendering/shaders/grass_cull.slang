// Grass tile culling (Phase 9c; README "Vegetation"), every frame before the shadow passes.
// One thread per tile of the camera-centred grid (world-aligned tiles): inside the terrain,
// within the grass distance, in the view frustum (a box from the heights at five points, padded
// by the blade height). A visible tile is appended to the list of its distance band, one indexed
// indirect draw per band (LOD 0..2: fewer, wider blades further away; grass.slang):
//   args[lod * 5 + 1] += 1, entries[lod * max tiles + slot] = tile (x, z + 32768 in 16 bits each).
// Bindings: b0 GrassCullData, b1 TerrainUniforms, t0 heights, storage 10 args (RW), 11 entries (RW).

#include "include/terrain_common.slang"

struct GrassCullData
{
    float4 planes[6];
    float4 camera;     // xyz camera position, w tile size (m)
    float4 bands;      // x grass distance, y LOD 1 from, z LOD 2 from, w padding above the ground (m)
    int4 grid;         // xy first tile (world tile coordinates), z tiles per side, w max tiles per LOD list
    uint4 flags;       // x 1 frustum culling
};

[[vk::binding(0)]] ConstantBuffer<GrassCullData> grassCull : register(b0);
[[vk::binding(74)]] RWStructuredBuffer<uint> counters : register(u10, space1);
[[vk::binding(75)]] RWStructuredBuffer<uint> entries : register(u11, space1);

[shader("compute")]
[numthreads(64, 1, 1)]
void grassCullTiles(uint3 id : SV_DispatchThreadID)
{
    int side = grassCull.grid.z;
    if (id.x >= uint(side * side)) return;
    int2 tile = grassCull.grid.xy + int2(int(id.x) % side, int(id.x) / side);
    float T = grassCull.camera.w;
    float2 lo = float2(tile) * T;
    float2 hi = lo + T;
    float2 localLo = lo - terrain.origin.xz;
    float2 localHi = hi - terrain.origin.xz;
    if (any(localHi < 0.0) || any(localLo > terrain.size.x)) return;
    float spacing = terrain.origin.w;
    float h0 = terrainSampleHeight(localLo / spacing);
    float h1 = terrainSampleHeight(float2(localHi.x, localLo.y) / spacing);
    float h2 = terrainSampleHeight(float2(localLo.x, localHi.y) / spacing);
    float h3 = terrainSampleHeight(localHi / spacing);
    float h4 = terrainSampleHeight((localLo + localHi) * 0.5 / spacing);
    float y0 = min(min(min(h0, h1), min(h2, h3)), h4) + terrain.origin.y - 0.5;
    float y1 = max(max(max(h0, h1), max(h2, h3)), h4) + terrain.origin.y + grassCull.bands.w;
    float3 bmin = float3(lo.x, y0, lo.y), bmax = float3(hi.x, y1, hi.y);
    // Bands by horizontal distance, as the blades thin out (grass.slang).
    float2 c2 = grassCull.camera.xz;
    float d = length(max(max(lo - c2, c2 - hi), 0.0));
    if (d > grassCull.bands.x) return;
    if ((grassCull.flags.x & 1u) != 0u)
    {
        [unroll]
        for (int k = 0; k < 6; ++k)
        {
            float4 p = grassCull.planes[k];
            float3 v = float3(p.x >= 0.0 ? bmax.x : bmin.x, p.y >= 0.0 ? bmax.y : bmin.y, p.z >= 0.0 ? bmax.z : bmin.z);
            if (dot(p.xyz, v) + p.w < 0.0) return;
        }
    }
    uint lod = d < grassCull.bands.y ? 0u : (d < grassCull.bands.z ? 1u : 2u);
    uint slot;
    InterlockedAdd(counters[lod * 5u + 1u], 1u, slot);
    uint code = (uint(tile.x + 32768) & 0xFFFFu) | ((uint(tile.y + 32768) & 0xFFFFu) << 16);
    entries[uint(grassCull.grid.w) * lod + slot] = code;
}
