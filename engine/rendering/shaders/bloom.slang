// Physically based bloom (Jimenez 2014, "Next Generation Post Processing in Call of Duty:
// Advanced Warfare"): no threshold; the whole HDR image is blurred at several scales and
// mixed in with a small weight, which models light scattered in the lens and eye and
// conserves energy (tonemap.slang: lerp(color, bloom, intensity)).
//
// Downsample: 13 bilinear taps (36 texels) per output texel. The first level applies a
// Karis average over its five 2x2 boxes (weights 1 / (1 + luma)) so single very bright
// pixels do not turn into flickering blobs. Upsample: 3x3 tent, added onto the next larger
// level with additive blending, so mip 0 ends up holding the sum of all levels.
//
// Entry points: vertexMain, fragmentDownsample, fragmentUpsample.
// Bindings: b0 BloomParams, t0 source level, s0 linear clamp.

#include "include/common.slang"

struct BloomParams
{
    float4 texel;  // xy 1 / source size, z upsample radius (source texels), w Karis average on
};

[[vk::binding(0)]] ConstantBuffer<BloomParams> params : register(b0);
[[vk::binding(16)]] Texture2D source : register(t0);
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

float3 tap(float2 uv, float2 offset)
{
    return source.SampleLevel(linearClamp, uv + offset * params.texel.xy, 0).rgb;
}

float karisWeight(float3 c)
{
    return 1.0 / (1.0 + luminance(c));
}

[shader("fragment")]
float4 fragmentDownsample(VSOutput input) : SV_Target
{
    float2 uv = input.uv;
    float3 a = tap(uv, float2(-2.0, -2.0));
    float3 b = tap(uv, float2(0.0, -2.0));
    float3 c = tap(uv, float2(2.0, -2.0));
    float3 d = tap(uv, float2(-2.0, 0.0));
    float3 e = tap(uv, float2(0.0, 0.0));
    float3 f = tap(uv, float2(2.0, 0.0));
    float3 g = tap(uv, float2(-2.0, 2.0));
    float3 h = tap(uv, float2(0.0, 2.0));
    float3 i = tap(uv, float2(2.0, 2.0));
    float3 j = tap(uv, float2(-1.0, -1.0));
    float3 k = tap(uv, float2(1.0, -1.0));
    float3 l = tap(uv, float2(-1.0, 1.0));
    float3 m = tap(uv, float2(1.0, 1.0));

    float3 box0 = (j + k + l + m) * 0.25;  // center, weight 0.5
    float3 box1 = (a + b + d + e) * 0.25;  // corners, 0.125 each
    float3 box2 = (b + c + e + f) * 0.25;
    float3 box3 = (d + e + g + h) * 0.25;
    float3 box4 = (e + f + h + i) * 0.25;
    float w0 = 0.5, w1 = 0.125, w2 = 0.125, w3 = 0.125, w4 = 0.125;
    if (params.texel.w != 0.0)
    {
        w0 *= karisWeight(box0);
        w1 *= karisWeight(box1);
        w2 *= karisWeight(box2);
        w3 *= karisWeight(box3);
        w4 *= karisWeight(box4);
    }
    float3 color = (box0 * w0 + box1 * w1 + box2 * w2 + box3 * w3 + box4 * w4) / (w0 + w1 + w2 + w3 + w4);
    return float4(max(color, 0.0), 1.0);
}

[shader("fragment")]
float4 fragmentUpsample(VSOutput input) : SV_Target
{
    float r = params.texel.z;
    float2 uv = input.uv;
    float3 sum = tap(uv, float2(0.0, 0.0)) * 4.0;
    sum += (tap(uv, float2(-r, 0.0)) + tap(uv, float2(r, 0.0)) + tap(uv, float2(0.0, -r)) + tap(uv, float2(0.0, r))) * 2.0;
    sum += tap(uv, float2(-r, -r)) + tap(uv, float2(r, -r)) + tap(uv, float2(-r, r)) + tap(uv, float2(r, r));
    return float4(sum / 16.0, 1.0);
}
