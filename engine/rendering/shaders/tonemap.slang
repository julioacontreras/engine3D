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
// Before tone mapping: optional contrast-limited sharpening of the resolved image (TAA
// softens slightly; the result is clamped to the 5-tap neighbourhood so it cannot ring),
// then bloom is mixed in: lerp(color, bloom, intensity), energy conserving.
//
// Samples the resolved HDR image by UV: it is at the output resolution after MetalFX
// upscaling, or at the internal resolution with TAA (bilinear when that differs).
//
// Entry points: vertexMain, fragmentMain (to the swapchain), fragmentExposure (writes the
// exposure into a 1x1 R16F target that MetalFX reads).
// Exposure: values.x is the fixed part (calibration, compensation, weather, scripts); with
// automatic exposure (bloom.w = 1) the adaptation the auto_exposure pass computed at the end of
// the previous frame is multiplied in from its state buffer (README "Automatic exposure").
//
// Bindings: b0 TonemapParams, t0 resolved HDR color, t1 bloom (mip 0 holds the sum of all
// levels), s0 linear clamp; storage t8 automatic exposure state (x = adaptation EV).

#include "include/common.slang"

struct TonemapParams
{
    float4 values;  // x exposure (linear scale), y look (0 base, 1 punchy), z NaN check, w sharpen amount
    float4 bloom;   // x intensity, y 1 / number of summed levels, z enabled, w automatic exposure
    float4 texel;   // xy 1 / source size, zw 1 / output size
};

[[vk::binding(0)]] ConstantBuffer<TonemapParams> params : register(b0);
[[vk::binding(16)]] Texture2D hdrColor : register(t0);
[[vk::binding(17)]] Texture2D bloomTexture : register(t1);
[[vk::binding(32)]] SamplerState linearClamp : register(s0);
[[vk::binding(72)]] StructuredBuffer<float4> exposureState : register(t8, space1);

float exposureScale()
{
    return params.bloom.w != 0.0 ? params.values.x * exp2(exposureState[0].x) : params.values.x;
}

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

float3 sharpen(float2 uv, float3 center, float amount, float exposure)
{
    float2 t = params.texel.xy;
    float3 n = hdrColor.SampleLevel(linearClamp, uv + float2(0.0, -t.y), 0).rgb;
    float3 s = hdrColor.SampleLevel(linearClamp, uv + float2(0.0, t.y), 0).rgb;
    float3 e = hdrColor.SampleLevel(linearClamp, uv + float2(t.x, 0.0), 0).rgb;
    float3 w = hdrColor.SampleLevel(linearClamp, uv + float2(-t.x, 0.0), 0).rgb;
    float3 lo = min(center, min(min(n, s), min(e, w)));
    float3 hi = max(center, max(max(n, s), max(e, w)));
    // Unsharp mask on luminance-compressed values (bright edges do not dominate), limited
    // to the neighbourhood's range.
    float3 cc = center / (1.0 + luminance(center * exposure));
    float3 blur = (n + s + e + w) * 0.25;
    float3 bc = blur / (1.0 + luminance(blur * exposure));
    float3 sharpened = cc + (cc - bc) * amount;
    sharpened = sharpened / max(1.0 - luminance(sharpened * exposure), 1e-3);
    return clamp(sharpened, lo, hi);
}

[shader("fragment")]
float4 fragmentMain(VSOutput input) : SV_Target
{
    float3 hdr = hdrColor.SampleLevel(linearClamp, input.uv, 0).rgb;
    if (params.values.z != 0.0 && (any(isnan(hdr)) || any(isinf(hdr)))) return float4(1.0, 0.0, 1.0, 1.0);
    float exposure = exposureScale();
    if (params.values.w > 0.0) hdr = sharpen(input.uv, hdr, params.values.w, exposure);
    if (params.bloom.z != 0.0)
    {
        float3 bloom = bloomTexture.SampleLevel(linearClamp, input.uv, 0).rgb * params.bloom.y;
        hdr = lerp(hdr, bloom, params.bloom.x);
    }
    float3 c = agx(max(hdr, 0.0) * exposure, params.values.y != 0.0);
    return float4(c, 1.0);
}

[shader("fragment")]
float4 fragmentExposure(VSOutput input) : SV_Target
{
    return float4(exposureScale(), 0.0, 0.0, 1.0);
}
