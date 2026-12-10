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
    uint4 flags;                  // x cascade mask, y 1 frustum culling, 2 shadows, 4 no main view, 8 main view
                                  // only, against the Hi-Z; z draws, w unused
    float4x4 viewProj;            // unjittered (Hi-Z test)
    float4 hiz;                   // xy depth buffer size (pixels), z Hi-Z level count
};

// Occlusion culling (README "Vegetation", "Hi-Z occlusion"): with the renderer's two-phase
// occlusion culling, the early dispatch (before the shadows) culls the shadow views only (flag 4)
// and a late dispatch after the Hi-Z of the phase-1 depth (models and terrain) culls the main
// view (flag 8): frustum, then the sphere's screen rectangle against the Hi-Z (the same test as
// gpu_cull.slang occluded()). The main view's draws then go to the depth prepass phase 2.
static const uint kVegCullFrustum = 1u;
static const uint kVegCullShadows = 2u;
static const uint kVegCullNoMain = 4u;
static const uint kVegCullLate = 8u;
[[vk::binding(16)]] Texture2D<float> hiz : register(t0);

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

// True when the sphere is certainly hidden behind the Hi-Z depth (reverse Z: larger = nearer).
bool sphereOccluded(float3 c, float r)
{
    float2 uvMin = float2(1e30, 1e30);
    float2 uvMax = float2(-1e30, -1e30);
    float nearest = 0.0;
    [unroll]
    for (uint i = 0u; i < 8u; ++i)
    {
        float3 p = c + float3((i & 1u) != 0u ? r : -r, (i & 2u) != 0u ? r : -r, (i & 4u) != 0u ? r : -r);
        float4 clip = mul(cull.viewProj, float4(p, 1.0));
        if (clip.w <= 1e-4) return false;  // crosses the camera plane: visible
        float3 ndc = clip.xyz / clip.w;
        float2 uv = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        uvMin = min(uvMin, uv);
        uvMax = max(uvMax, uv);
        nearest = max(nearest, ndc.z);
    }
    float2 size = cull.hiz.xy;
    int2 p0 = clamp(int2(floor(uvMin * size)) - 1, int2(0, 0), int2(size) - 1);
    int2 p1 = clamp(int2(floor(uvMax * size)) + 1, int2(0, 0), int2(size) - 1);
    uint2 q0 = uint2(p0);
    uint2 q1 = uint2(p1);
    uint level = 0u;
    while (((q1.x >> (level + 1u)) - (q0.x >> (level + 1u))) > 1u || ((q1.y >> (level + 1u)) - (q0.y >> (level + 1u))) > 1u)
        ++level;
    if (level >= uint(cull.hiz.z)) return false;  // too large to test
    uint2 levelSize = max(uint2(size) >> (level + 1u), uint2(1u, 1u));
    uint2 t0 = min(q0 >> (level + 1u), levelSize - 1u);
    uint2 t1 = min(q1 >> (level + 1u), levelSize - 1u);
    float farthest = hiz.Load(int3(int2(t0), int(level)));
    farthest = min(farthest, hiz.Load(int3(int2(t1.x, t0.y), int(level))));
    farthest = min(farthest, hiz.Load(int3(int2(t0.x, t1.y), int(level))));
    farthest = min(farthest, hiz.Load(int3(int2(t1), int(level))));
    return nearest < farthest;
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
    bool late = (cull.flags.y & kVegCullLate) != 0u;
    if ((cull.flags.y & kVegCullNoMain) == 0u && ((cull.flags.y & kVegCullFrustum) == 0u || sphereInFrustum(center, r)) &&
        (!late || !sphereOccluded(center, r)))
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
    if (late || (cull.flags.y & kVegCullShadows) == 0u || (layer.info.z & kVegFlagShadows) == 0u) return;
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
