// Dear ImGui draw lists. Vertex colors are sRGB-encoded bytes; the target is an sRGB
// surface, so they are converted to linear here to look as ImGui intends.
// Bindings follow the convention in engine/rendering/README.md.

struct OverlayData
{
    float4 scaleTranslate;  // xy: scale, zw: translate (points -> clip space)
};

[[vk::binding(0)]] ConstantBuffer<OverlayData> overlay : register(b0);
[[vk::binding(16)]] Texture2D fontTexture : register(t0);
[[vk::binding(32)]] SamplerState fontSampler : register(s0);

struct VSInput
{
    float2 position : POSITION;
    float2 uv       : TEXCOORD0;
    float4 color    : COLOR;
};

struct VSOutput
{
    float4 position : SV_Position;
    float2 uv       : TEXCOORD0;
    float4 color    : COLOR;
};

float3 srgbToLinear(float3 c)
{
    float3 lo = c / 12.92;
    float3 hi = pow((c + 0.055) / 1.055, 2.4);
    return select(c <= 0.04045, lo, hi);
}

[shader("vertex")]
VSOutput vertexMain(VSInput input)
{
    VSOutput output;
    output.position = float4(input.position * overlay.scaleTranslate.xy + overlay.scaleTranslate.zw, 0.0, 1.0);
    output.uv = input.uv;
    output.color = float4(srgbToLinear(input.color.rgb), input.color.a);
    return output;
}

[shader("fragment")]
float4 fragmentMain(VSOutput input) : SV_Target
{
    return input.color * fontTexture.Sample(fontSampler, input.uv);
}
