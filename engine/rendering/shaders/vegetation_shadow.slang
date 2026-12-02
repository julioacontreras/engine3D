// Vegetation into the shadow cascades (Phase 9c; README "Vegetation"): model layers with their
// wind sway (alpha-tested materials discard like the main view) and impostors as quads facing
// the sun, blended from the frames seen from the sun's direction.
// Bindings: b0 ShadowPassData, b1 MaterialData (meshes), b2 VegetationUniforms, b3
// VegetationLayerData; t0 base color (meshes) or impostor albedo atlas; s0 sampler; storage
// slots 8 instances, 9 visible entries (this cascade's list).

#include "include/vegetation_common.slang"

struct ShadowPassData
{
    float4x4 lightViewProj;
};

struct MaterialData
{
    float4 baseColorFactor;
    float4 emissiveFactor;  // w = alpha cutoff
    float4 params;
};

[[vk::binding(0)]] ConstantBuffer<ShadowPassData> pass : register(b0);
[[vk::binding(1)]] ConstantBuffer<MaterialData> material : register(b1);
[[vk::binding(3)]] ConstantBuffer<VegetationLayerData> layer : register(b3);
[[vk::binding(16)]] Texture2D<float4> baseColorTexture : register(t0);
[[vk::binding(32)]] SamplerState materialSampler : register(s0);

#include "include/impostor_draw.slang"

struct ShadowInput
{
    float3 position : POSITION;
    float2 uv       : TEXCOORD0;
    uint instanceId   : SV_InstanceID;
    uint baseInstance : SV_StartInstanceLocation;
};

struct ShadowOutput
{
    float4 position : SV_Position;
    float2 uv       : TEXCOORD0;
};

[shader("vertex")]
ShadowOutput vegShadowVertex(ShadowInput input)
{
    VegetationInstance inst = vegInstances[vegEntries[input.instanceId + input.baseInstance]];
    float scale = inst.positionScale.w;
    float3 local = input.position * scale;
    float height = (input.position.y - layer.shape.x) * scale;
    bool foliage = material.emissiveFactor.w > 0.0;
    float3 sway = vegSway(veg.wind, veg.camera.w, inst.positionScale.xyz, height, layer.shape.y * scale, layer.shape.z,
                          vegSeed(inst), local, foliage);
    ShadowOutput o;
    o.position = mul(pass.lightViewProj, float4(inst.positionScale.xyz + vegRotate(inst.extra, local) + sway, 1.0));
    o.uv = input.uv;
    return o;
}

[shader("fragment")]
void vegShadowMasked(ShadowOutput input)
{
    float alpha = baseColorTexture.Sample(materialSampler, input.uv).a * material.baseColorFactor.a;
    if (alpha < material.emissiveFactor.w) discard;
}

struct ImpostorShadowInput
{
    uint vertexId     : SV_VertexID;
    uint instanceId   : SV_InstanceID;
    uint baseInstance : SV_StartInstanceLocation;
};

struct ImpostorShadowOutput
{
    float4 position : SV_Position;
    float2 local0   : TEXCOORD0;
    float2 local1   : TEXCOORD1;
    float2 local2   : TEXCOORD2;
    nointerpolation uint4 frames  : TEXCOORD3;
    nointerpolation float3 weights : TEXCOORD4;
};

[shader("vertex")]
ImpostorShadowOutput impostorShadowVertex(ImpostorShadowInput input)
{
    VegetationInstance inst = vegInstances[vegEntries[input.instanceId + input.baseInstance]];
    ImpostorBillboard b = impostorBillboard(inst, input.vertexId, -veg.sun.xyz);
    ImpostorShadowOutput o;
    o.position = mul(pass.lightViewProj, float4(b.world, 1.0));
    o.local0 = b.local[0];
    o.local1 = b.local[1];
    o.local2 = b.local[2];
    o.frames = uint4(b.frames[0].x | (b.frames[0].y << 16), b.frames[1].x | (b.frames[1].y << 16),
                     b.frames[2].x | (b.frames[2].y << 16), 0u);
    o.weights = b.weights;
    return o;
}

// The shadow map only needs the coverage of the frame nearest the sun's direction (one sample).
[shader("fragment")]
void impostorShadowFragment(ImpostorShadowOutput input)
{
    float2 locals[3] = { input.local0, input.local1, input.local2 };
    uint k = input.weights.x >= input.weights.y ? (input.weights.x >= input.weights.z ? 0u : 2u)
                                                : (input.weights.y >= input.weights.z ? 1u : 2u);
    uint v = input.frames[k];
    if (impostorFrameSample(baseColorTexture, materialSampler, uint2(v & 0xFFFFu, v >> 16), locals[k], 0.0).a < 0.5) discard;
}
