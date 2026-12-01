// Shadow map depth pass (one cascade per render pass). Depth only for opaque materials
// (vertexDepth, no fragment stage); alpha-tested materials (vertexMasked +
// fragmentMasked) sample base color alpha and discard like the main pass does.
// Reverse Z like the main view: depth 1 is nearest the light, cleared to 0.
//
// Skinned instances read their posed positions from the skinning pass (include/instancing.slang).
//
// Bindings: b0 ShadowPassData, b1 MaterialData (masked only), storage slots 8 instanceData,
// 9 drawEntries and 10 skinnedVertices (include/instancing.slang), t0 base color, s0 material
// sampler.

#include "include/instancing.slang"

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
[[vk::binding(16)]] Texture2D baseColorTexture : register(t0);
[[vk::binding(32)]] SamplerState materialSampler : register(s0);

struct DepthInput
{
    float3 position : POSITION;
    uint vertexId     : SV_VertexID;
    uint instanceId   : SV_InstanceID;
    uint baseInstance : SV_StartInstanceLocation;
};

[shader("vertex")]
float4 vertexDepth(DepthInput input) : SV_Position
{
    InstanceData instance = entryInstance(drawEntry(input.instanceId, input.baseInstance));
    float3 position = instancePosition(instance, input.vertexId, input.position);
    return mul(pass.lightViewProj, mul(instance.model, float4(position, 1.0)));
}

struct MaskedInput
{
    float3 position : POSITION;
    float2 uv       : TEXCOORD0;
    uint vertexId     : SV_VertexID;
    uint instanceId   : SV_InstanceID;
    uint baseInstance : SV_StartInstanceLocation;
};

struct MaskedOutput
{
    float4 position : SV_Position;
    float2 uv       : TEXCOORD0;
};

[shader("vertex")]
MaskedOutput vertexMasked(MaskedInput input)
{
    MaskedOutput output;
    InstanceData instance = entryInstance(drawEntry(input.instanceId, input.baseInstance));
    float3 position = instancePosition(instance, input.vertexId, input.position);
    output.position = mul(pass.lightViewProj, mul(instance.model, float4(position, 1.0)));
    output.uv = input.uv;
    return output;
}

[shader("fragment")]
void fragmentMasked(MaskedOutput input)
{
    float alpha = baseColorTexture.Sample(materialSampler, input.uv).a * material.baseColorFactor.a;
    if (alpha < material.emissiveFactor.w) discard;
}
