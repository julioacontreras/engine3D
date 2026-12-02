// Vegetation culling (Phase 9c; README "Vegetation"), every frame before the shadow passes.
//
// vegetationCull: one thread per scattered instance of one layer (one dispatch per layer).
//   Instances beyond the layer's max distance are dropped. For the main view (set 0) a frustum
//   test of the bounding sphere, then the level: the coarsest LOD whose projected error is
//   within the threshold, the impostor (level 4) beyond the cross-fade, both inside it. For each
//   shadow cascade rendered this frame (sets 1..4): the light-space overlap of the sphere, the
//   coarsest level the cascade's texels can resolve (never finer than the camera's), the
//   impostor from 40% of the impostor distance. Appends to list (level, set): its counter
//   counters[layer * 25 + level * 5 + set] += 1 and its entries (appendInstance).
// vegetationArgs: one thread per draw: the draw's instance count = its list's counter (at most
//   the list's capacity).
// The grass tiles are culled in grass_cull.slang.
//
// Bindings: vegetationCull: b0 VegetationCullData, b1 VegetationLayerData, storage slots 8
// instances, 10 counters (RW), 11 entries (RW). vegetationArgs: b0 VegetationCullData, storage
// 9 draw lists, 10 counters (RW), 12 args (RW).

#define VEG_NO_INSTANCE_BUFFERS
#include "include/vegetation_common.slang"

struct VegetationCullData
{
    float4 planes[6];             // main view frustum (inside: dot >= 0)
    float4x4 cascadeViewProj[4];
    float4 camera;                // xyz camera position, w pixels per metre at distance 1
    float4 cascadeTexel;          // world size of a shadow texel per cascade
    uint4 flags;                  // x cascade mask, y 1 frustum culling, 2 shadows; z draws, w unused
};

[[vk::binding(0)]] ConstantBuffer<VegetationCullData> cull : register(b0);
[[vk::binding(1)]] ConstantBuffer<VegetationLayerData> layer : register(b1);
[[vk::binding(72)]] StructuredBuffer<VegetationInstance> instances : register(t8, space1);
[[vk::binding(73)]] StructuredBuffer<uint2> drawLists : register(t9, space1);  // counter index, list capacity
[[vk::binding(74)]] RWStructuredBuffer<uint> counters : register(u10, space1);
[[vk::binding(75)]] RWStructuredBuffer<uint> entries : register(u11, space1);

// Lists are compact per layer: only the levels it has (its LODs, then the impostor) and only
// the shadow sets when it casts shadows, each `lists.w` entries long (a layer with a max
// distance holds fewer than all its instances; the counter may then pass the capacity and the
// draw arguments clamp it).
void appendInstance(uint level, uint set, uint index)
{
    uint slot;
    InterlockedAdd(counters[layer.info.w * 25u + level * 5u + set], 1u, slot);  // info.w: the layer index here
    if (slot >= layer.lists.w) return;
    uint levelSlot = level == kVegImpostorLevel ? max(layer.info.x, 1u) : level;
    uint sets = (layer.info.z & kVegFlagShadows) != 0u ? 5u : 1u;
    entries[layer.lists.z + (levelSlot * sets + set) * layer.lists.w + slot] = index;
}

bool sphereInFrustum(float3 c, float r)
{
    [unroll]
    for (int k = 0; k < 6; ++k)
    {
        float4 p = cull.planes[k];
        if (dot(p.xyz, c) + p.w < -r * length(p.xyz)) return false;
    }
    return true;
}

bool sphereInCascade(uint c, float3 center, float r)
{
    float4x4 m = cull.cascadeViewProj[c];
    float4 q = mul(m, float4(center, 1.0));
    // Orthographic: the radius in clip units along x and y is r times the rows' lengths.
    float rx = r * length(float3(m[0][0], m[0][1], m[0][2]));
    float ry = r * length(float3(m[1][0], m[1][1], m[1][2]));
    return abs(q.x) <= 1.0 + rx && abs(q.y) <= 1.0 + ry;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void vegetationCull(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= layer.lists.y) return;
    uint index = layer.lists.x + id.x;
    VegetationInstance inst = instances[index];
    float scale = inst.positionScale.w;
    float3 center = vegCenter(inst, layer);
    float r = layer.bounds.w * scale;
    float d = distance(center, cull.camera.xyz);
    if (layer.fade.z > 0.0 && d > layer.fade.z + r) return;

    uint lodCount = max(layer.info.x, 1u);
    bool impostor = layer.info.y != 0u;
    // Camera level: the coarsest whose error projects within the threshold.
    float ppu = cull.camera.w * scale / max(d - r, 0.1);
    uint level = 0u;
    for (uint l = 1u; l < lodCount; ++l)
    {
        if (layer.lodErrors[l] * ppu <= layer.fade.w) level = l;
    }
    if ((cull.flags.y & 1u) == 0u || sphereInFrustum(center, r))
    {
        if (!impostor || d < layer.fade.x)
        {
            appendInstance(level, 0u, index);
        }
        else if (d < layer.fade.y)
        {
            appendInstance(level, 0u, index);  // cross-fade: both, each dithers its share
            appendInstance(kVegImpostorLevel, 0u, index);
        }
        else
        {
            appendInstance(kVegImpostorLevel, 0u, index);
        }
    }
    if ((cull.flags.y & 2u) == 0u || (layer.info.z & kVegFlagShadows) == 0u) return;
    // Shadows switch to the impostor well before the view does: at 40% of the impostor
    // distance the far cascades' texels are larger than the mesh's detail.
    bool shadowImpostor = impostor && d >= 0.4 * layer.fade.y;
    for (uint c = 0u; c < 4u; ++c)
    {
        if ((cull.flags.x >> c & 1u) == 0u || !sphereInCascade(c, center, r)) continue;
        if (shadowImpostor)
        {
            appendInstance(kVegImpostorLevel, 1u + c, index);
            continue;
        }
        uint s = level;
        for (uint l = s + 1u; l < lodCount; ++l)
        {
            if (layer.lodErrors[l] * scale <= 0.5 * cull.cascadeTexel[c]) s = l;
        }
        appendInstance(s, 1u + c, index);
    }
}

[[vk::binding(76)]] RWStructuredBuffer<uint> drawArgs : register(u12, space1);

[shader("compute")]
[numthreads(64, 1, 1)]
void vegetationArgs(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= cull.flags.z) return;
    uint2 list = drawLists[id.x];
    drawArgs[id.x * 5u + 1u] = min(counters[list.x], list.y);
}
