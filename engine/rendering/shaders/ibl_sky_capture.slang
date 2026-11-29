// Procedural sky -> environment cube, the first step of the IBL precomputation when the
// scene's sky is the atmosphere (Environment::begin_procedural; then mips, irradiance and
// prefiltering as for an HDRI). Integrates the atmosphere directly (not the per-frame
// sky-view LUT: this runs on the background queue over several frames), with the ground
// below the horizon lit by the sun (albedo), and no sun disk (the sun is the analytic
// light). Optionally blended with an HDRI's environment cube. One face and a band of rows
// per dispatch, like ibl_equirect.slang.
// Bindings: b0 IblParams, b1 AtmosphereData, t0 transmittance LUT, t1 multi-scattering
// LUT, t2 HDRI environment cube, s0 linear clamp, u3 output (cube mip 0 as a 2D array).

#include "include/common.slang"
#include "include/atmosphere.slang"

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
[[vk::binding(32)]] SamplerState linearClamp : register(s0);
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
    output[uint3(texel, face)] = float4(radiance, 1.0);
}
