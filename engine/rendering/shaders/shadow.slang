// Shadow map depth pass (one cascade per render pass). Depth only for opaque materials
// (vertexDepth, no fragment stage); alpha-tested materials (vertexMasked +
// fragmentMasked) sample base color alpha and discard like the main pass does.
// Reverse Z like the main view: depth 1 is nearest the light, cleared to 0.
//
// Bindings: b0 ShadowPassData, b1 MaterialData (masked only), b2 InstanceData (the drawn
// instance; same layout as in include/common.slang), t0 base color, s0 material sampler.

struct ShadowPassData
{
    float4x4 lightViewProj;
};

struct InstanceData
{
    float4x4 model;
    float4x4 prevModel;
    float4x4 normalModel;
};

struct MaterialData
{
    float4 baseColorFactor;
    float4 emissiveFactor;  // w = alpha cutoff
    float4 params;
};

[[vk::binding(0)]] ConstantBuffer<ShadowPassData> pass : register(b0);
[[vk::binding(1)]] ConstantBuffer<MaterialData> material : register(b1);
[[vk::binding(2)]] ConstantBuffer<InstanceData> instance : register(b2);
[[vk::binding(16)]] Texture2D baseColorTexture : register(t0);
[[vk::binding(32)]] SamplerState materialSampler : register(s0);

struct DepthInput
{
    float3 position : POSITION;
};

[shader("vertex")]
float4 vertexDepth(DepthInput input) : SV_Position
{
    return mul(pass.lightViewProj, mul(instance.model, float4(input.position, 1.0)));
}

struct MaskedInput
{
    float3 position : POSITION;
    float2 uv       : TEXCOORD0;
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
    output.position = mul(pass.lightViewProj, mul(instance.model, float4(input.position, 1.0)));
    output.uv = input.uv;
    return output;
}

[shader("fragment")]
void fragmentMasked(MaskedOutput input)
{
    float alpha = baseColorTexture.Sample(materialSampler, input.uv).a * material.baseColorFactor.a;
    if (alpha < material.emissiveFactor.w) discard;
}
