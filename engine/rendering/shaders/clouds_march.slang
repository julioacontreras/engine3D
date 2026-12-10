// Volumetric clouds, step 2 of the frame (README "Volumetric clouds"): one ray per texel of a
// reduced-resolution target, marched through the cloud layer with a start offset that changes
// every frame (the temporal pass turns the noise into a smooth integral). Each sample in a
// cloud is lit by the sun (a short march toward it for the optical depth), the sky above and
// the ground below, and a lightning flash when there is one; the result is energy-conserving
// (Hillaire 2015). Distant clouds fade into the sky behind them (aerial perspective, from the
// sky-view LUT). Rays stop at the farthest scene surface of their block of pixels.
// Output: rgb in-scattered radiance, a transmittance; the transmittance-weighted cloud distance.
// Bindings: b0 CloudData, b1 AtmosphereData, t0 weather map, t1 base noise, t2 detail noise,
// t3 scene depth, t4 sky-view LUT, s0 repeat sampler, s1 linear clamp, u5 color, u6 distance.
// With an image sky (clouds.sky.w = 1) there is no sky-view LUT: the haze fades to clouds.sky.rgb.

#include "include/clouds_common.slang"
#include "include/atmosphere.slang"

[[vk::binding(0)]] ConstantBuffer<CloudData> clouds : register(b0);
[[vk::binding(1)]] ConstantBuffer<AtmosphereData> atmosphere : register(b1);
[[vk::binding(16)]] Texture2D<float4> weatherMap : register(t0);
[[vk::binding(17)]] Texture3D<float4> baseNoise : register(t1);
[[vk::binding(18)]] Texture3D<float4> detailNoise : register(t2);
[[vk::binding(19)]] Texture2D<float> sceneDepth : register(t3);
[[vk::binding(20)]] Texture2D<float4> skyViewLut : register(t4);
[[vk::binding(32)]] SamplerState repeatSampler : register(s0);
[[vk::binding(33)]] SamplerState linearClamp : register(s1);
[[vk::binding(53)]] RWTexture2D<float4> outColor : register(u5);
[[vk::binding(54)]] RWTexture2D<float> outDistance : register(u6);

float interleavedGradientNoise(float2 p)
{
    return frac(52.9829189 * frac(dot(p, float2(0.06711056, 0.00583715))));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void computeMain(uint3 id : SV_DispatchThreadID)
{
    uint2 size = uint2(clouds.size.xy);
    if (any(id.xy >= size)) return;
    float2 uv = (float2(id.xy) + 0.5) * clouds.size.zw;
    float3 camera = clouds.camera.xyz;
    float4 nearPoint = mul(clouds.invViewProj, float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 1.0, 1.0));  // reverse Z: 1 = near
    float3 dir = normalize(nearPoint.xyz / nearPoint.w - camera);

    // The farthest scene surface in this texel's block of pixels (reverse Z: smallest depth).
    uint2 depthSize;
    sceneDepth.GetDimensions(depthSize.x, depthSize.y);
    float2 block = float2(depthSize) * clouds.size.zw;
    int2 lo = int2(float2(id.xy) * block);
    int2 hi = max(int2(float2(id.xy + 1) * block) - 1, lo);
    float d = min(min(sceneDepth.Load(int3(lo, 0)), sceneDepth.Load(int3(hi.x, lo.y, 0))),
                  min(sceneDepth.Load(int3(lo.x, hi.y, 0)), sceneDepth.Load(int3(hi, 0))));
    d = min(d, sceneDepth.Load(int3((lo + hi) / 2, 0)));
    float limit = 1e9;
    if (d > 0.0)
    {
        float4 sp = mul(clouds.invViewProj, float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0));
        limit = length(sp.xyz / sp.w - camera);
    }

    float jitter = frac(interleavedGradientNoise(float2(id.xy)) + clouds.frame.x * 0.61803398875);
    float distance;
    float4 result = cloudMarch(clouds, weatherMap, baseNoise, detailNoise, repeatSampler, dir, limit, jitter, true, distance);
    float3 sky = clouds.sky.w != 0.0  // image sky: its mean luminance (no sky-view LUT)
                     ? clouds.sky.rgb
                     : skyFromLut(atmosphere, skyViewLut, linearClamp, normalize(float3(dir.x, max(dir.y, 0.0), dir.z)));
    outColor[id.xy] = cloudHaze(clouds, result, distance, sky);
    outDistance[id.xy] = distance;
}
