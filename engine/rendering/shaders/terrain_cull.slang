// GPU frustum culling of the terrain's LOD nodes (README "Terrain"). One thread per node
// selected by the CPU this frame. A node goes to set 0 (main view: depth prepass and forward)
// when its box meets the view frustum, and to set 1 + c when it overlaps shadow cascade c
// (rendered this frame). Each set is one indexed indirect draw of the node grid:
//   args[set * 5 + 1] += 1 (instance count), entries[set * maxNodes + slot] = node.
// Bindings: b0 TerrainCullData; storage slots 8 nodes, 10 args (RW), 11 entries (RW).

struct TerrainCullData
{
    float4 planes[6];             // main view frustum (inside: dot >= 0)
    float4x4 cascadeViewProj[4];
    float4 origin;                // xyz world position of local (0, 0, 0), w spacing (m)
    uint4 counts;                 // x nodes, y cascade mask, z flags (1 frustum, 2 shadows), w max nodes per set
};

struct TerrainNode
{
    float4 rect;   // x, z of the first texel, size in texels, level
    float4 morph;  // x morph start, y morph end, z min height, w max height
};

[[vk::binding(0)]] ConstantBuffer<TerrainCullData> cull : register(b0);
[[vk::binding(72)]] StructuredBuffer<TerrainNode> nodes : register(t8, space1);
[[vk::binding(74)]] RWStructuredBuffer<uint> args : register(u10, space1);
[[vk::binding(75)]] RWStructuredBuffer<uint> entries : register(u11, space1);

void append(uint set, uint node)
{
    uint slot;
    InterlockedAdd(args[set * 5u + 1u], 1u, slot);
    entries[set * cull.counts.w + slot] = node;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void terrainCull(uint3 id : SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= cull.counts.x) return;
    TerrainNode n = nodes[i];
    float s = cull.origin.w;
    float3 lo = cull.origin.xyz + float3(n.rect.x * s, n.morph.z, n.rect.y * s);
    float3 hi = cull.origin.xyz + float3((n.rect.x + n.rect.z) * s, n.morph.w, (n.rect.y + n.rect.z) * s);

    bool visible = true;
    if ((cull.counts.z & 1u) != 0u)
    {
        [unroll]
        for (int k = 0; k < 6; ++k)
        {
            float4 p = cull.planes[k];
            float3 v = float3(p.x >= 0.0 ? hi.x : lo.x, p.y >= 0.0 ? hi.y : lo.y, p.z >= 0.0 ? hi.z : lo.z);
            if (dot(p.xyz, v) + p.w < 0.0) visible = false;
        }
    }
    if (visible) append(0u, i);

    if ((cull.counts.z & 2u) == 0u) return;
    for (uint c = 0u; c < 4u; ++c)
    {
        if ((cull.counts.y >> c & 1u) == 0u) continue;
        // Light-space xy overlap (as gpu_cull.slang inCascade): casters anywhere along the
        // light direction cast into the cascade.
        float2 a = float2(1e30, 1e30);
        float2 b = float2(-1e30, -1e30);
        [unroll]
        for (uint k = 0u; k < 8u; ++k)
        {
            float3 corner = float3((k & 1u) != 0u ? hi.x : lo.x, (k & 2u) != 0u ? hi.y : lo.y,
                                   (k & 4u) != 0u ? hi.z : lo.z);
            float2 q = mul(cull.cascadeViewProj[c], float4(corner, 1.0)).xy;
            a = min(a, q);
            b = max(b, q);
        }
        if (all(b >= -1.0) && all(a <= 1.0)) append(1u + c, i);
    }
}
