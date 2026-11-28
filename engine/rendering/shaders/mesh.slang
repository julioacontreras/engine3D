// Phase 2 mesh shader: base color texture times a simple directional + hemispheric
// ambient term. Full PBR arrives in Phase 3.
//
// Binding convention (engine/rendering/README.md): uniform slot N = register(bN) and
// vk::binding(N); texture slot N = register(tN) and vk::binding(16 + N); sampler slot N =
// register(sN) and vk::binding(32 + N). Matrices are glm column-major; mul(M, v).

struct FrameData
{
    float4x4 viewProj;
    float4 cameraPosition;  // xyz
    float4 lightDirection;  // xyz: direction the light travels (world space, normalized)
    float4 lightColor;      // rgb: radiance scale
    float4 skyColor;        // rgb: ambient from above
    float4 groundColor;     // rgb: ambient from below
};

struct ObjectData
{
    float4x4 model;
    float4x4 normalMatrix;  // inverse transpose of model (upper 3x3 used)
    float4 baseColorFactor;
};

[[vk::binding(0)]] ConstantBuffer<FrameData> frame : register(b0);
[[vk::binding(1)]] ConstantBuffer<ObjectData> object : register(b1);
[[vk::binding(16)]] Texture2D baseColorTexture : register(t0);
[[vk::binding(32)]] SamplerState baseColorSampler : register(s0);

struct VSInput
{
    float3 position : POSITION;
    float3 normal   : NORMAL;
    float2 uv       : TEXCOORD0;
};

struct VSOutput
{
    float4 position      : SV_Position;
    float3 worldNormal   : NORMAL;
    float2 uv            : TEXCOORD0;
};

[shader("vertex")]
VSOutput vertexMain(VSInput input)
{
    VSOutput output;
    float4 world = mul(object.model, float4(input.position, 1.0));
    output.position = mul(frame.viewProj, world);
    output.worldNormal = mul(object.normalMatrix, float4(input.normal, 0.0)).xyz;
    output.uv = input.uv;
    return output;
}

[shader("fragment")]
float4 fragmentMain(VSOutput input) : SV_Target
{
    // The texture is sRGB: sampling returns linear color.
    float4 baseColor = baseColorTexture.Sample(baseColorSampler, input.uv) * object.baseColorFactor;
    float3 n = normalize(input.worldNormal);
    float nDotL = saturate(dot(n, -frame.lightDirection.xyz));
    float3 ambient = lerp(frame.groundColor.rgb, frame.skyColor.rgb, n.y * 0.5 + 0.5);
    float3 color = baseColor.rgb * (frame.lightColor.rgb * nDotL + ambient);
    // Linear output; the sRGB render target encodes it.
    return float4(color, 1.0);
}
