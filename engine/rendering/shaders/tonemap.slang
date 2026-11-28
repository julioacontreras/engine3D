// Exposure and tone mapping from the linear HDR scene target to the sRGB swapchain.
//
// Tone mapper: AgX (Troy Sobotka), using the 6th-order polynomial fit of its base
// contrast curve by Benjamin Wrensch. Chosen over ACES-fitted because it desaturates
// bright, saturated light toward white instead of skewing hues (ACES turns bright
// blues purple and bright oranges yellow), which matters with HDR skies and a strong
// sun; the optional "punchy" look restores contrast and saturation.
// The AgX curve outputs display-encoded values (2.2 gamma); they are linearized here
// because the sRGB swapchain encodes in hardware.
//
// Samples the HDR target by UV, so the HDR (internal) resolution may differ from the
// output resolution (bilinear for now; MetalFX/FSR upscaling replaces this in 3b).
//
// Bindings: b0 TonemapParams, t0 HDR scene color, s0 linear clamp.

#include "include/common.slang"

struct TonemapParams
{
    float4 values;  // x exposure (linear scale), y look (0 base, 1 punchy), z NaN check
};

[[vk::binding(0)]] ConstantBuffer<TonemapParams> params : register(b0);
[[vk::binding(16)]] Texture2D hdrColor : register(t0);
[[vk::binding(32)]] SamplerState linearClamp : register(s0);

struct VSOutput
{
    float4 position : SV_Position;
    float2 uv       : TEXCOORD0;
};

[shader("vertex")]
VSOutput vertexMain(uint id : SV_VertexID)
{
    VSOutput output;
    fullscreenTriangle(id, 0.0, output.position, output.uv);
    return output;
}

float3 agxContrast(float3 x)
{
    float3 x2 = x * x;
    float3 x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

float3 agx(float3 c, bool punchy)
{
    // Rows are the columns of the reference GLSL matrices; mul(v, M) == GLSL M * v.
    const float3x3 inset = float3x3(0.842479062253094, 0.0423282422610123, 0.0423756549057051,
                                    0.0784335999999992, 0.878468636469772, 0.0784336,
                                    0.0792237451477643, 0.0791661274605434, 0.879142973793104);
    const float3x3 outset = float3x3(1.19687900512017, -0.0528968517574562, -0.0529716355144438,
                                     -0.0980208811401368, 1.15190312990417, -0.0980434501171241,
                                     -0.0990297440797205, -0.0989611768448433, 1.15107367264116);
    const float minEv = -12.47393;
    const float maxEv = 4.026069;
    c = mul(c, inset);
    c = clamp(log2(max(c, 1e-10)), minEv, maxEv);
    c = (c - minEv) / (maxEv - minEv);
    c = agxContrast(c);
    if (punchy)
    {
        float luma = dot(c, float3(0.2126, 0.7152, 0.0722));
        c = pow(max(c, 0.0), 1.35);
        c = luma + 1.4 * (c - luma);
    }
    c = mul(c, outset);
    return pow(saturate(c), 2.2);  // display-encoded -> linear for the sRGB target
}

[shader("fragment")]
float4 fragmentMain(VSOutput input) : SV_Target
{
    float3 hdr = hdrColor.SampleLevel(linearClamp, input.uv, 0).rgb;
    if (params.values.z != 0.0 && (any(isnan(hdr)) || any(isinf(hdr)))) return float4(1.0, 0.0, 1.0, 1.0);
    float3 c = agx(max(hdr, 0.0) * params.values.x, params.values.y != 0.0);
    return float4(c, 1.0);
}
