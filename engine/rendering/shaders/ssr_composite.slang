// Screen-space reflections, composite (internal resolution): replaces the prefiltered
// environment in each pixel's specular reflection by the screen-space reflection where it
// found one, in proportion to its confidence: adds weight x (ssr - environment x
// confidence), blended additively (One, One; the term may be negative) onto the HDR color
// the forward pass wrote. The forward pass already applied volumetric fog, so the term is
// attenuated by the fog's transmittance in front of the surface.
// Bindings: b0 FrameData, b1 SsrParams, t0 resolved SSR (half resolution), t1 normals,
// t2 reflection inputs, t3 scene depth, t4 prefiltered environment, t5 fog volume, t6 reflection
// probes (cube array), b2 ProbeLightingData, s0 linear clamp. The environment it replaces is the
// one the forward pass used: the local reflection probes, then the sky (README "Light probes").

#include "include/common.slang"
#include "include/fog_apply.slang"
#include "include/ssr_common.slang"
#include "include/probe_common.slang"

[[vk::binding(0)]] ConstantBuffer<FrameData> frame : register(b0);
[[vk::binding(1)]] ConstantBuffer<SsrParams> ssr : register(b1);
[[vk::binding(16)]] Texture2D<float4> reflections : register(t0);
[[vk::binding(17)]] Texture2D<float2> normalTexture : register(t1);
[[vk::binding(18)]] Texture2D<float4> reflectionTexture : register(t2);
[[vk::binding(19)]] Texture2D<float> depthTexture : register(t3);
[[vk::binding(20)]] TextureCube prefilteredMap : register(t4);
[[vk::binding(21)]] Texture3D<float4> fogVolume : register(t5);
[[vk::binding(22)]] TextureCubeArray<float4> reflectionProbes : register(t6);
[[vk::binding(2)]] ConstantBuffer<ProbeLightingData> probeLighting : register(b2);
[[vk::binding(32)]] SamplerState linearClamp : register(s0);
#include "include/probe_reflections.slang"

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

[shader("fragment")]
float4 fragmentMain(VSOutput input) : SV_Target0
{
    int2 pixel = int2(input.position.xy);
    float d = depthTexture.Load(int3(pixel, 0));
    if (d <= 0.0) return 0.0;
    float4 refl = reflectionTexture.Load(int3(pixel, 0));
    if (refl.a > ssr.params.x) return 0.0;

    // Depth-aware upsample: the four nearest half-resolution texels, bilinear weights times
    // depth similarity (their depth is the full-resolution depth at their top-left texel).
    float2 p = (input.position.xy) * 0.5 - 0.5;
    float2 base = floor(p);
    float2 f = p - base;
    int2 maxCoord = int2(ssr.size.xy) - 1;
    int2 full = int2(ssr.hiz.zw) - 1;
    float centreDepth = linearDepth(d, ssr.frame.z);
    float4 sum = 0.0;
    float weightSum = 0.0;
    [unroll]
    for (int i = 0; i < 4; ++i)
    {
        int2 o = int2(i & 1, i >> 1);
        int2 c = clamp(int2(base) + o, int2(0, 0), maxCoord);
        float dc = linearDepth(depthTexture.Load(int3(min(c * 2, full), 0)), ssr.frame.z);
        float bilinear = (o.x == 1 ? f.x : 1.0 - f.x) * (o.y == 1 ? f.y : 1.0 - f.y);
        float w = bilinear * exp(-abs(dc - centreDepth) / (0.02 * centreDepth + 1e-3)) + 1e-5;
        sum += reflections.Load(int3(c, 0)) * w;
        weightSum += w;
    }
    float4 r = sum / weightSum;
    if (r.a <= 1e-3) return 0.0;

    float3 N = octDecode(normalTexture.Load(int3(pixel, 0)));
    float4 wp = mul(frame.invViewProj, float4(input.uv.x * 2.0 - 1.0, 1.0 - input.uv.y * 2.0, d, 1.0));
    float3 world = wp.xyz / wp.w;
    float3 V = normalize(frame.cameraPosition.xyz - world);
    float3 R = reflect(-V, N);
    float3 environment = prefilteredMap.SampleLevel(linearClamp, R, refl.a * frame.iblParams.y).rgb * frame.iblParams.x;
    if (probeLighting.reflection.x > 0)
    {
        float local;
        environment = blendReflectionProbes(world, R, refl.a, environment, local);
    }
    if (frame.debug.x == 9) return float4(r.rgb + environment * (1.0 - r.a) * 0.25, 0.0);  // debug: SSR (IBL dimmed)
    float3 term = refl.rgb * (r.rgb * ssr.params.w - environment * r.a);
    if (frame.fogParams.x != 0.0)
    {
        float3 uvw = float3(input.position.xy * frame.renderSize.zw, fogSliceCoordinate(frame, centreDepth));
        term *= fogVolume.SampleLevel(linearClamp, uvw, 0).a;
    }
    return float4(term, 0.0);
}
