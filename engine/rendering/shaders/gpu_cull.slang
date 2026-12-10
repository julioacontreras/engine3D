// GPU culling of cull objects (engine/rendering/DrawBatching.h, README "GPU-driven
// rendering"): frustum and Hi-Z occlusion culling, two phases, plus shadow cascades.
// One thread per cull object. A visible object's entry is appended to its batch's visible
// list for a draw set, and the batch's indirect instance count is incremented:
//   args[(set * batchCount + batch) * 5 + 1] += 1 (DrawIndexedIndirectArgs.instance_count)
//   entries[args[... + 4] + slot] = entry       (first_instance, written by the CPU)
//
// Draw sets: 0 depth prepass phase 1 (visible last frame), 1 depth prepass phase 2 (newly
// visible), 2 forward (everything visible this frame), 3..6 shadow cascades.
//
// cullPhase1 (before the shadow passes): frustum test; objects that were visible last frame
// go to set 0; shadow casters overlapping each cascade rendered this frame go to 3 + c.
// cullPhase2 (after the phase 1 depth prepass and the Hi-Z build from its depth): frustum +
// occlusion against this frame's Hi-Z; set 2 gets everything drawn in phase 1 or visible
// now, set 1 what is visible now but was not drawn in phase 1; the result becomes next
// frame's visibility. An object hidden last frame that appears (camera turn, disocclusion)
// is drawn in phase 2 of the same frame, so fast camera turns leave no holes.
//
// Bindings: b0 CullData; t0 Hi-Z (all levels; phase 2); storage slots 8 objects,
// 10 args (RW), 11 entries (RW), 12 visibility (RW, persistent).
//
// This file also holds the other per-frame geometry preparation pass of the GPU-driven draws:
// skinVertices (GPU skinning, at the end of the file), which runs before the culling passes.


struct CullData
{
    float4x4 viewProj;          // unjittered
    float4 planes[6];           // frustum planes (inside: dot >= 0)
    float4x4 cascadeViewProj[4];
    uint4 counts;               // x objects, y batch count, z flags, w cascades rendered this frame (mask)
    float4 hiz;                 // xy depth buffer size (pixels), z Hi-Z level count, w unused
};

struct CullObject
{
    float3 boundsMin;
    uint entry;      // visible-list entry: instance | lod << 24; bit 31: casts shadows
    float3 boundsMax;
    uint batch;      // level-0 batch id (bits 0..21) | camera level << 22 | cascade c level << (24 + 2c)
};

uint cameraBatch(CullObject o) { return (o.batch & 0x3FFFFFu) + ((o.batch >> 22) & 3u); }
uint cascadeBatch(CullObject o, uint c) { return (o.batch & 0x3FFFFFu) + ((o.batch >> (24u + 2u * c)) & 3u); }

static const uint kFlagFrustum = 1u;
static const uint kFlagOcclusion = 2u;
static const uint kFlagShadows = 4u;

static const uint kSetPrepass1 = 0u;
static const uint kSetPrepass2 = 1u;
static const uint kSetMain = 2u;
static const uint kSetShadow0 = 3u;

// Point and spot light shadow views rendered this frame (README "Local light shadows";
// LocalShadows.h): view v appends to draw set counts.y + v at the camera's level.
static const uint kMaxLocalShadowViews = 12;
struct LocalShadowCull
{
    float4 planes[kMaxLocalShadowViews * 6];
    float4 spheres[kMaxLocalShadowViews];  // xyz light position, w range
    uint4 counts;                          // x views, y first draw set
};

[[vk::binding(0)]] ConstantBuffer<CullData> cull : register(b0);
[[vk::binding(2)]] ConstantBuffer<LocalShadowCull> localCull : register(b2);
[[vk::binding(16)]] Texture2D<float> hiz : register(t0);
[[vk::binding(72)]] StructuredBuffer<CullObject> objects : register(t8, space1);
[[vk::binding(74)]] RWStructuredBuffer<uint> args : register(u10, space1);
[[vk::binding(75)]] RWStructuredBuffer<uint> entries : register(u11, space1);
[[vk::binding(76)]] RWStructuredBuffer<uint> visibility : register(u12, space1);

void append(uint set, uint batch, uint entry)
{
    uint a = (set * cull.counts.y + batch) * 5u;
    uint slot;
    InterlockedAdd(args[a + 1u], 1u, slot);
    entries[args[a + 4u] + slot] = entry;
}

bool inFrustum(CullObject o)
{
    if ((cull.counts.z & kFlagFrustum) == 0u) return true;
    [unroll]
    for (int i = 0; i < 6; ++i)
    {
        float4 p = cull.planes[i];
        float3 v = float3(p.x >= 0.0 ? o.boundsMax.x : o.boundsMin.x, p.y >= 0.0 ? o.boundsMax.y : o.boundsMin.y,
                          p.z >= 0.0 ? o.boundsMax.z : o.boundsMin.z);
        if (dot(p.xyz, v) + p.w < 0.0) return false;
    }
    return true;
}

float3 corner(CullObject o, uint i)
{
    return float3((i & 1u) != 0u ? o.boundsMax.x : o.boundsMin.x, (i & 2u) != 0u ? o.boundsMax.y : o.boundsMin.y,
                  (i & 4u) != 0u ? o.boundsMax.z : o.boundsMin.z);
}

// Light-space xy overlap with cascade c (orthographic: casters anywhere along the light
// direction cast into it; the depth range already covers the scene). Same test as
// cascade_overlaps() in ShadowCascades.cpp.
bool inCascade(CullObject o, uint c)
{
    float2 lo = float2(1e30, 1e30);
    float2 hi = float2(-1e30, -1e30);
    [unroll]
    for (uint i = 0u; i < 8u; ++i)
    {
        float2 p = mul(cull.cascadeViewProj[c], float4(corner(o, i), 1.0)).xy;
        lo = min(lo, p);
        hi = max(hi, p);
    }
    return all(hi >= -1.0) && all(lo <= 1.0);
}

// True when the box is certainly hidden behind the Hi-Z depth (reverse Z: larger = nearer).
// Hi-Z level m texel j covers depth pixels [j * 2^(m+1), (j+1) * 2^(m+1)) and holds their
// minimum (farthest) depth; the last texel of a row also covers the row's remainder
// (DrawBatching.h).
bool occluded(CullObject o)
{
    float2 uvMin = float2(1e30, 1e30);
    float2 uvMax = float2(-1e30, -1e30);
    float nearest = 0.0;
    [unroll]
    for (uint i = 0u; i < 8u; ++i)
    {
        float4 clip = mul(cull.viewProj, float4(corner(o, i), 1.0));
        if (clip.w <= 1e-4) return false;  // crosses the camera plane: assume visible
        float3 ndc = clip.xyz / clip.w;
        float2 uv = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        uvMin = min(uvMin, uv);
        uvMax = max(uvMax, uv);
        nearest = max(nearest, ndc.z);
    }
    float2 size = cull.hiz.xy;
    // One pixel of margin on each side: the depth was rendered with sub-pixel jitter.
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
void cullPhase1(uint3 id : SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= cull.counts.x) return;
    CullObject o = objects[i];
    uint entry = o.entry & 0x7FFFFFFFu;
    bool occlusion = (cull.counts.z & kFlagOcclusion) != 0u;
    if (inFrustum(o) && (!occlusion || visibility[i] != 0u)) append(kSetPrepass1, cameraBatch(o), entry);
    if ((o.entry >> 31) != 0u && (cull.counts.z & kFlagShadows) != 0u)
    {
        for (uint c = 0u; c < 4u; ++c)
        {
            if (((cull.counts.w >> c) & 1u) != 0u && ((cull.counts.z & kFlagFrustum) == 0u || inCascade(o, c)))
                append(kSetShadow0 + c, cascadeBatch(o, c), entry);
        }
    }
    if ((o.entry >> 31) != 0u)
    {
        for (uint v = 0u; v < localCull.counts.x; ++v)
        {
            float4 s = localCull.spheres[v];
            float3 d = max(max(o.boundsMin - s.xyz, s.xyz - o.boundsMax), 0.0);
            if (dot(d, d) > s.w * s.w) continue;
            bool inside = true;
            for (uint i = 0u; i < 6u && inside; ++i)
            {
                float4 p = localCull.planes[v * 6u + i];
                float3 c = float3(p.x >= 0.0 ? o.boundsMax.x : o.boundsMin.x, p.y >= 0.0 ? o.boundsMax.y : o.boundsMin.y,
                                  p.z >= 0.0 ? o.boundsMax.z : o.boundsMin.z);
                inside = dot(p.xyz, c) + p.w >= 0.0;
            }
            if (inside) append(localCull.counts.y + v, cameraBatch(o), entry);
        }
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cullPhase2(uint3 id : SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= cull.counts.x) return;
    CullObject o = objects[i];
    uint batch = cameraBatch(o);
    uint entry = o.entry & 0x7FFFFFFFu;
    bool occlusion = (cull.counts.z & kFlagOcclusion) != 0u;
    bool frustum = inFrustum(o);
    bool drawn1 = frustum && (!occlusion || visibility[i] != 0u);
    bool visible = frustum && (!occlusion || !occluded(o));
    if (drawn1 || visible) append(kSetMain, batch, entry);
    if (visible && !drawn1) append(kSetPrepass2, batch, entry);
    visibility[i] = visible ? 1u : 0u;
}

// ---- GPU skinning (Phase 8; README "Skinning") ---------------------------------------------------
// Poses the skinned vertices of every skinned instance once per frame, before any pass draws
// them: one thread per vertex of the model's skinned range, one group row (y) per instance.
//   skinned  = sum_k w_k * palette[offset + j_k] * p      (bind space -> model space)
//   previous = sum_k w_k * previous[offset + j_k] * p     (last frame's pose: motion vectors)
// Normals and tangents use the blended matrix's upper 3x3 (the palettes of glTF characters have
// no non-uniform scale), normalized. Joint indices are clamped below the instance's palette
// size, so a mesh from an older version of a hot-reloaded model never reads past its palette.
// Vertices with zero weights (unskinned primitives inside the range) pass through unchanged.
// Output per vertex (include/instancing.slang, loadSkinnedVertex): three float4.
//
// Bindings: b1 SkinDispatch; storage slots 13 source vertices (the model's vertex buffer,
// 12 floats per vertex: position, normal, tangent, uv), 14 skin vertices (6 uints: joints as
// 4 x uint16, weights as 4 x float), 15 palettes (this frame's matrices, then last frame's),
// 9 skinned vertices (RW, this frame's region).

struct SkinJob
{
    uint outputFirst;
    uint paletteOffset;
    uint paletteCount;
    uint unused;
};

static const uint kSkinJobsPerDispatch = 64u;

struct SkinDispatch
{
    uint4 counts;  // x job count, y matrices in this frame's palette, z first vertex, w vertex count
    SkinJob jobs[kSkinJobsPerDispatch];
};

[[vk::binding(1)]] ConstantBuffer<SkinDispatch> skin : register(b1);
[[vk::binding(77)]] StructuredBuffer<float> skinSourceVertices : register(t13, space1);
[[vk::binding(78)]] StructuredBuffer<uint> skinSourceWeights : register(t14, space1);
[[vk::binding(79)]] StructuredBuffer<float4x4> skinPalettes : register(t15, space1);
[[vk::binding(73)]] RWStructuredBuffer<float4> skinnedOutput : register(u9, space1);

float3 safeNormalize(float3 v, float3 fallback)
{
    float len2 = dot(v, v);
    return len2 > 1e-20 ? v * rsqrt(len2) : fallback;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void skinVertices(uint3 id : SV_DispatchThreadID)
{
    uint v = id.x;
    uint jobIndex = id.y;
    if (v >= skin.counts.w || jobIndex >= skin.counts.x) return;
    SkinJob job = skin.jobs[jobIndex];
    uint src = skin.counts.z + v;
    uint f = src * 12u;
    float3 position = float3(skinSourceVertices[f], skinSourceVertices[f + 1u], skinSourceVertices[f + 2u]);
    float3 normal = float3(skinSourceVertices[f + 3u], skinSourceVertices[f + 4u], skinSourceVertices[f + 5u]);
    float3 tangent = float3(skinSourceVertices[f + 6u], skinSourceVertices[f + 7u], skinSourceVertices[f + 8u]);
    uint w = src * 6u;
    uint j01 = skinSourceWeights[w];
    uint j23 = skinSourceWeights[w + 1u];
    float4 weights = float4(asfloat(skinSourceWeights[w + 2u]), asfloat(skinSourceWeights[w + 3u]),
                            asfloat(skinSourceWeights[w + 4u]), asfloat(skinSourceWeights[w + 5u]));
    float3 current = position, previous = position;
    float3 skinnedNormal = normal, skinnedTangent = tangent;
    float total = weights.x + weights.y + weights.z + weights.w;
    if (total > 0.0 && job.paletteCount > 0u)
    {
        uint last = job.paletteCount - 1u;
        uint4 joints = min(uint4(j01 & 0xFFFFu, j01 >> 16, j23 & 0xFFFFu, j23 >> 16), uint4(last, last, last, last));
        uint4 c = joints + job.paletteOffset;
        uint4 p = c + skin.counts.y;
        float4x4 m = weights.x * skinPalettes[c.x] + weights.y * skinPalettes[c.y] + weights.z * skinPalettes[c.z] +
                     weights.w * skinPalettes[c.w];
        float4x4 mp = weights.x * skinPalettes[p.x] + weights.y * skinPalettes[p.y] + weights.z * skinPalettes[p.z] +
                      weights.w * skinPalettes[p.w];
        current = mul(m, float4(position, 1.0)).xyz;
        previous = mul(mp, float4(position, 1.0)).xyz;
        skinnedNormal = safeNormalize(mul(m, float4(normal, 0.0)).xyz, normal);
        skinnedTangent = safeNormalize(mul(m, float4(tangent, 0.0)).xyz, tangent);
    }
    uint o = (job.outputFirst + v) * 3u;
    skinnedOutput[o] = float4(current, previous.x);
    skinnedOutput[o + 1u] = float4(previous.yz, skinnedNormal.xy);
    skinnedOutput[o + 2u] = float4(skinnedNormal.z, skinnedTangent);
}
