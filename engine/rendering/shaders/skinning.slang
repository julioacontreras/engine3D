// GPU skinning and morph targets (Phase 8; README "Skinning"): poses the skinned vertices of every
// skinned instance once per frame, before any pass draws them: one thread per vertex of the
// model's skinned range, one group row (y) per instance.
//   morphed  = p + sum_t w_t * dp_t                       (bind space; morph targets first)
//   skinned  = sum_k w_k * palette[offset + j_k] * morphed (bind space -> model space)
//   previous = the same with last frame's morph weights and palette (motion vectors)
// Normals and tangents get their morph deltas (this frame's weights), then the blended matrix's
// upper 3x3 (the palettes of glTF characters have no non-uniform scale), normalized. Joint
// indices are clamped below the instance's palette size, so a mesh from an older version of a
// hot-reloaded model never reads past its palette. Vertices with zero weights (unskinned
// primitives inside the range) pass through unchanged (morphed, if they have targets).
// Output per vertex (include/instancing.slang, loadSkinnedVertex): three float4.
//
// Bindings: b1 SkinDispatch; storage slots 13 source vertices (the model's vertex buffer,
// 12 floats per vertex: position, normal, tangent, uv), 14 skin vertices (6 uints: joints as
// 4 x uint16, weights as 4 x float), 15 palettes (this frame's matrices, then last frame's),
// 9 skinned vertices (RW, this frame's region); morph targets: 8 morph vertices (2 uints per
// vertex: first delta, count | weight base << 8), 10 morph deltas (9 floats each: position,
// normal, tangent), 11 morph weights (this frame's, then last frame's). Without morph data
// (SkinDispatch::morph.x == 0, or a job's morphOffset == ~0) slots 8, 10 and 11 are not read.
//
// Run by the culling library's encoder with GPU culling (RendererDraws.cpp,
// record_cull_phase1), else in a pass of its own.

struct SkinJob
{
    uint outputFirst;
    uint paletteOffset;
    uint paletteCount;
    uint morphOffset;  // first weight of the instance in this frame's weights; ~0 = no morph targets
};

static const uint kSkinJobsPerDispatch = 64u;

struct SkinDispatch
{
    uint4 counts;  // x job count, y matrices in this frame's palette, z first vertex, w vertex count
    uint4 morph;   // x 1 = the model has morph targets, y weights in this frame's array, z the model's weight count
    SkinJob jobs[kSkinJobsPerDispatch];
};

[[vk::binding(1)]] ConstantBuffer<SkinDispatch> skin : register(b1);
[[vk::binding(72)]] StructuredBuffer<uint> morphVertices : register(t8, space1);
[[vk::binding(74)]] StructuredBuffer<float> morphDeltas : register(t10, space1);
[[vk::binding(75)]] StructuredBuffer<float> morphWeights : register(t11, space1);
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
    float3 previousPosition = position;

    // Morph targets: this frame's and last frame's weights over the vertex's deltas.
    if (skin.morph.x != 0u && job.morphOffset != 0xFFFFFFFFu)
    {
        uint first = morphVertices[src * 2u];
        uint packed = morphVertices[src * 2u + 1u];
        uint count = packed & 0xFFu;
        uint base = packed >> 8;
        for (uint t = 0u; t < count; ++t)
        {
            uint wi = base + t;
            if (wi >= skin.morph.z) break;
            float w = morphWeights[job.morphOffset + wi];
            float wp = morphWeights[job.morphOffset + wi + skin.morph.y];
            if (w == 0.0 && wp == 0.0) continue;
            uint d = (first + t) * 9u;
            float3 dp = float3(morphDeltas[d], morphDeltas[d + 1u], morphDeltas[d + 2u]);
            float3 dn = float3(morphDeltas[d + 3u], morphDeltas[d + 4u], morphDeltas[d + 5u]);
            float3 dt = float3(morphDeltas[d + 6u], morphDeltas[d + 7u], morphDeltas[d + 8u]);
            position += w * dp;
            previousPosition += wp * dp;
            normal += w * dn;
            tangent += w * dt;
        }
        normal = safeNormalize(normal, float3(0.0, 1.0, 0.0));
        tangent = safeNormalize(tangent, float3(1.0, 0.0, 0.0));
    }

    uint w = src * 6u;
    uint j01 = skinSourceWeights[w];
    uint j23 = skinSourceWeights[w + 1u];
    float4 weights = float4(asfloat(skinSourceWeights[w + 2u]), asfloat(skinSourceWeights[w + 3u]),
                            asfloat(skinSourceWeights[w + 4u]), asfloat(skinSourceWeights[w + 5u]));
    float3 current = position, previous = previousPosition;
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
        previous = mul(mp, float4(previousPosition, 1.0)).xyz;
        skinnedNormal = safeNormalize(mul(m, float4(normal, 0.0)).xyz, normal);
        skinnedTangent = safeNormalize(mul(m, float4(tangent, 0.0)).xyz, tangent);
    }
    uint o = (job.outputFirst + v) * 3u;
    skinnedOutput[o] = float4(current, previous.x);
    skinnedOutput[o + 1u] = float4(previous.yz, skinnedNormal.xy);
    skinnedOutput[o + 2u] = float4(skinnedNormal.z, skinnedTangent);
}
