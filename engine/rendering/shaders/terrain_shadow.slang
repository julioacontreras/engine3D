// Terrain into a shadow cascade (README "Terrain"): the same morphed geometry as the main
// view (include/terrain_common.slang), depth only.
// Bindings: b0 ShadowPassData, b1 TerrainUniforms, t0 heights, storage slots 8 nodes,
// 9 visible entries (this cascade's list).

#include "include/terrain_common.slang"

struct ShadowPassData
{
    float4x4 lightViewProj;
};

[[vk::binding(0)]] ConstantBuffer<ShadowPassData> pass : register(b0);

struct ShadowInput
{
    uint vertexId     : SV_VertexID;
    uint instanceId   : SV_InstanceID;
    uint baseInstance : SV_StartInstanceLocation;
};

[shader("vertex")]
float4 terrainShadowVertex(ShadowInput input) : SV_Position
{
    TerrainVertex v = terrainVertex(input.vertexId, input.instanceId, input.baseInstance);
    if (v.hole)
        return terrainHolePosition();
    return mul(pass.lightViewProj, float4(v.local + terrain.origin.xyz, 1.0));
}
