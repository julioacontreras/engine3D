// Cloud shadow map (README "Volumetric clouds"): the sun's transmittance through the cloud layer,
// stored for points of a horizontal plane in the middle of the layer, in a square around where
// the sun's ray through the camera crosses that plane. A lit point looks it up where its own ray
// toward the sun crosses the plane (shaders/include/cloud_shadow.slang), so the map follows the
// camera at any sun height. One thread per texel marches the whole layer along the sun's ray
// with the base shapes (the details are too small to matter at the texel size).
// Bindings: b0 CloudData, t0 weather map, t1 base noise, t2 detail noise, s0 repeat sampler,
// u3 output (R16F transmittance).

#include "include/clouds_common.slang"

[[vk::binding(0)]] ConstantBuffer<CloudData> clouds : register(b0);
[[vk::binding(16)]] Texture2D<float4> weatherMap : register(t0);
[[vk::binding(17)]] Texture3D<float4> baseNoise : register(t1);
[[vk::binding(18)]] Texture3D<float4> detailNoise : register(t2);
[[vk::binding(32)]] SamplerState repeatSampler : register(s0);
[[vk::binding(51)]] RWTexture2D<float> output : register(u3);

[shader("compute")]
[numthreads(8, 8, 1)]
void computeMain(uint3 id : SV_DispatchThreadID)
{
    uint res = uint(clouds.shadow2.z);
    if (any(id.xy >= res)) return;
    float extent = 1.0 / clouds.shadow.z;
    float2 xz = clouds.shadow.xy + (float2(id.xy) + 0.5) * (extent / float(res));
    float plane = clouds.shadow2.x;
    float3 toSun = clouds.sunDirection.xyz;
    float sy = max(toSun.y, 0.08);
    // The slab between the layer's bottom and top along the sun's ray through the plane point.
    float below = (plane - clouds.layer.x) / sy;
    float above = (clouds.layer.y - plane) / sy;
    uint steps = uint(clouds.shadow2.w);
    float seg = (below + above) / float(steps);
    float od = 0.0;
    for (uint i = 0; i < steps; ++i)
    {
        float s = -below + (float(i) + 0.5) * seg;
        float3 p = float3(xz.x, plane, xz.y) + toSun * s;
        // Flat-planet altitude is enough here (the map spans a few km).
        od += cloudDensity(clouds, weatherMap, baseNoise, detailNoise, repeatSampler, p, p.y, false);
    }
    // Thin clouds still shade a little; a thick deck lets ~5% through (diffuse light, the sky
    // takes over in the shade).
    float T = exp(-od * seg * clouds.shape.y * 0.6);
    output[id.xy] = max(T, 0.04);
}
