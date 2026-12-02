// Procedural sky -> environment cube, the first step of the IBL precomputation when the
// scene's sky is the atmosphere (Environment::begin_procedural; then mips, irradiance and
// prefiltering as for an HDRI). Integrates the atmosphere directly (not the per-frame
// sky-view LUT: this runs on the background queue over several frames), with the ground
// below the horizon lit by the sun (albedo), and no sun disk (the sun is the analytic
// light). Optionally blended with an HDRI's environment cube. One face and a band of rows
// per dispatch, like ibl_equirect.slang.
// With a cloud layer (README "Volumetric clouds") the clouds are marched in the capture too
// (base shapes, fewer steps), so the sky's light, the reflections of the sky (water, metals,
// the SSR fallback) and the fog's ambient see them.
// Bindings: b0 IblParams, b1 AtmosphereData, b2 CloudData, t0 transmittance LUT,
// t1 multi-scattering LUT, t2 HDRI environment cube, t4 weather map, t5 base noise, t6 detail
// noise, s0 linear clamp, s1 repeat sampler, u3 output (cube mip 0 as a 2D array).

#include "include/common.slang"
#include "include/atmosphere.slang"
#include "include/clouds_common.slang"

struct IblParams
{
    uint4 sizes;    // x face size
    float4 values;
    uint4 region;   // x face, y first row
};

[[vk::binding(0)]] ConstantBuffer<IblParams> params : register(b0);
[[vk::binding(1)]] ConstantBuffer<AtmosphereData> atmosphere : register(b1);
[[vk::binding(16)]] Texture2D<float4> transmittanceLut : register(t0);
[[vk::binding(17)]] Texture2D<float4> multiScatteringLut : register(t1);
[[vk::binding(18)]] TextureCube hdri : register(t2);
[[vk::binding(2)]] ConstantBuffer<CloudData> clouds : register(b2);
[[vk::binding(20)]] Texture2D<float4> weatherMap : register(t4);
[[vk::binding(21)]] Texture3D<float4> baseNoise : register(t5);
[[vk::binding(22)]] Texture3D<float4> detailNoise : register(t6);
[[vk::binding(32)]] SamplerState linearClamp : register(s0);
[[vk::binding(33)]] SamplerState repeatSampler : register(s1);
[[vk::binding(51)]] RWTexture2DArray<float4> output : register(u3);

[shader("compute")]
[numthreads(8, 8, 1)]
void computeMain(uint3 id : SV_DispatchThreadID)
{
    uint size = params.sizes.x;
    uint face = params.region.x;
    uint2 texel = uint2(id.x, id.y + params.region.y);
    if (texel.x >= size || texel.y >= size) return;
    float3 d = cubeDirection(face, (float2(texel) + 0.5) / float(size));
    float3 cam = atmosphereCamera(atmosphere);
    ScatteringResult s = integrateScattering(atmosphere, transmittanceLut, multiScatteringLut, linearClamp,
                                             float3(0.0, length(cam), 0.0), d, atmosphere.sunDirection.xyz, 1e9,
                                             d.y < 0.0 ? 16.0 : 32.0, true);
    float3 radiance = s.luminance * atmosphere.sunIlluminance.rgb;
    if (atmosphere.hdri.x > 0.0)
        radiance = lerp(radiance, hdri.SampleLevel(linearClamp, d, 0).rgb * atmosphere.hdri.y, atmosphere.hdri.x);
    // Under a cloud layer the ground and the air below the horizon are lit through it.
    if (params.values.y != 0.0 && d.y <= 0.0) radiance *= clouds.shadow2.y;
    if (params.values.y != 0.0 && d.y > 0.0)
    {
        float distance;
        float4 c = cloudMarch(clouds, weatherMap, baseNoise, detailNoise, repeatSampler, d, 1e9, 0.5, false, distance);
        c = cloudHaze(clouds, c, distance, radiance);
        radiance = radiance * c.a + c.rgb;
    }
    output[uint3(texel, face)] = float4(radiance, 1.0);
}
