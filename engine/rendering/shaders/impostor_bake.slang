// Impostor baking (Phase 9c; README "Impostors"), at scene load on the background queue.
// bakeVertex / bakeFragment: every draw item of the model's finest LOD, instanced once per
// frame of the octahedral grid (SV_InstanceID + the band's first view = frame index), in bands of
// views over several frames when the scene loads in the background: each instance projects the model
// orthographically from its frame's direction into its own cell of the atlas (the bounding
// sphere maps onto the cell, so nothing spills into a neighbour). Writes the base color (a = 1
// where covered) and the model-space normal (octahedral), the depth toward the viewer and a
// foliage flag (alpha-tested materials), with depth testing (reverse Z) inside each cell.
// dilateFragment: a full-screen pass that copies covered texels and fills empty ones from the
// nearest covered texel of the same cell (within 6 texels), so the mips and bilinear filtering
// never pull black into the silhouette; coverage stays in alpha.
//
// Bindings (bake): b0 BakeParams, b1 MaterialData, t0 base color, t1 metallic-roughness
// (unused), t2 normal, s0 material sampler. Dilate: b0 BakeParams, t0 raw albedo, t1 raw normal.

#include "include/common.slang"
#include "include/impostor_common.slang"

struct BakeParams
{
    float4 sphere;  // xyz centre (model space), w radius
    uint4 info;     // x frames per side, y hemisphere, z cell size (texels), w first view of this band
};

struct MaterialData
{
    float4 baseColorFactor;
    float4 emissiveFactor;  // w = alpha cutoff
    float4 params;          // z normal scale
};

[[vk::binding(0)]] ConstantBuffer<BakeParams> bake : register(b0);
[[vk::binding(1)]] ConstantBuffer<MaterialData> material : register(b1);
[[vk::binding(16)]] Texture2D baseColorTexture : register(t0);
[[vk::binding(17)]] Texture2D metallicRoughnessTexture : register(t1);
[[vk::binding(18)]] Texture2D normalTexture : register(t2);
[[vk::binding(32)]] SamplerState materialSampler : register(s0);

struct BakeInput
{
    float3 position : POSITION;
    float3 normal   : NORMAL;
    float4 tangent  : TANGENT;
    float2 uv       : TEXCOORD0;
    uint instanceId : SV_InstanceID;
};

struct BakeOutput
{
    float4 position : SV_Position;
    float3 normal   : NORMAL;
    float4 tangent  : TANGENT;
    float2 uv       : TEXCOORD0;
    float depth     : TEXCOORD1;
    nointerpolation float3 viewDir : TEXCOORD2;
};

[shader("vertex")]
BakeOutput bakeVertex(BakeInput input)
{
    uint frames = bake.info.x;
    bool hemisphere = bake.info.y != 0u;
    uint view = input.instanceId + bake.info.w;  // bands of views (VegetationRenderer::record_bakes)
    uint2 f = uint2(view % frames, view / frames);
    float3 d = impostorFrameDirection(f, frames, hemisphere);
    float2 local = impostorProjectToFrame(input.position, bake.sphere.xyz, bake.sphere.w, d);
    float depth = dot(input.position - bake.sphere.xyz, d) / bake.sphere.w;
    float2 uv = impostorAtlasUv(f, local, frames);
    BakeOutput o;
    o.position = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, saturate(0.5 + 0.5 * depth), 1.0);
    o.normal = input.normal;
    o.tangent = input.tangent;
    o.uv = input.uv;
    o.depth = depth;
    o.viewDir = d;
    return o;
}

struct BakeTargets
{
    float4 albedo : SV_Target0;
    float4 normal : SV_Target1;
};

[shader("fragment")]
BakeTargets bakeFragment(BakeOutput input)
{
    float4 base = baseColorTexture.SampleLevel(materialSampler, input.uv, 0.0) * material.baseColorFactor;
    bool foliage = material.emissiveFactor.w > 0.0;
    if (foliage && base.a < material.emissiveFactor.w) discard;
    float3 n = normalize(input.normal);
    float3 t = input.tangent.xyz;
    float3 b = cross(n, t) * input.tangent.w;
    float3 tn = normalTexture.SampleLevel(materialSampler, input.uv, 0.0).xyz * 2.0 - 1.0;
    tn.xy *= material.params.z;
    float3 N = normalize(t * tn.x + b * tn.y + n * tn.z);
    if (any(isnan(N))) N = n;
    // Two-sided leaves face the viewer.
    if (dot(N, input.viewDir) < 0.0 && foliage) N = -N;
    BakeTargets o;
    o.albedo = float4(base.rgb, 1.0);
    o.normal = float4(impostorNormalEncode(N), saturate(0.5 + 0.5 * input.depth), foliage ? 1.0 : 0.0);
    return o;
}

// ---- Dilation --------------------------------------------------------------------------------

// The raw normal atlas is bound at t1 (metallicRoughnessTexture's slot) for the dilation.

struct DilateOutput
{
    float4 position : SV_Position;
};

[shader("vertex")]
DilateOutput dilateVertex(uint vertexId : SV_VertexID)
{
    DilateOutput o;
    float2 uv;
    fullscreenTriangle(vertexId, 0.0, o.position, uv);
    return o;
}

[shader("fragment")]
BakeTargets dilateFragment(DilateOutput input)
{
    int2 p = int2(input.position.xy);
    BakeTargets o;
    float4 a = baseColorTexture.Load(int3(p, 0));
    float4 n = metallicRoughnessTexture.Load(int3(p, 0));
    if (a.a > 0.0)
    {
        o.albedo = a;
        o.normal = n;
        return o;
    }
    int cell = int(bake.info.z);
    int2 lo = (p / cell) * cell;
    int2 hi = lo + cell - 1;
    float best = 1e9;
    float4 ba = float4(0.0, 0.0, 0.0, 0.0);
    float4 bn = float4(0.5, 0.5, 0.5, 0.0);
    for (int y = -6; y <= 6; ++y)
    {
        for (int x = -6; x <= 6; ++x)
        {
            int2 q = clamp(p + int2(x, y), lo, hi);
            float4 c = baseColorTexture.Load(int3(q, 0));
            float d = float(x * x + y * y);
            if (c.a > 0.0 && d < best)
            {
                best = d;
                ba = c;
                bn = metallicRoughnessTexture.Load(int3(q, 0));
            }
        }
    }
    o.albedo = float4(ba.rgb, 0.0);
    o.normal = float4(bn.xyz, bn.w);
    return o;
}
