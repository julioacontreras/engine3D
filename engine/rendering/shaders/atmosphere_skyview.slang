// Sky-view LUT (192 x 108, per frame): sky radiance around the camera by view zenith and
// azimuth from the sun, sun illuminance applied. The background and the IBL capture read it.
// Bindings: b0 AtmosphereData, t0 transmittance LUT, t1 multi-scattering LUT,
// s0 linear clamp, u2 output.

#include "include/atmosphere.slang"

[[vk::binding(0)]] ConstantBuffer<AtmosphereData> atmosphere : register(b0);
[[vk::binding(16)]] Texture2D<float4> transmittanceLut : register(t0);
[[vk::binding(17)]] Texture2D<float4> multiScatteringLut : register(t1);
[[vk::binding(32)]] SamplerState linearClamp : register(s0);
[[vk::binding(50)]] RWTexture2D<float4> output : register(u2);

[shader("compute")]
[numthreads(8, 8, 1)]
void computeMain(uint3 id : SV_DispatchThreadID)
{
    uint w, h;
    output.GetDimensions(w, h);
    if (id.x >= w || id.y >= h) return;
    float2 uv = (float2(id.xy) + 0.5) / float2(w, h);
    float3 cam = atmosphereCamera(atmosphere);
    float r = length(cam);
    float viewZenith, azimuth;
    skyViewAngles(atmosphere, r, uv, viewZenith, azimuth);
    float3 sunDir = atmosphere.sunDirection.xyz;
    float3 d = skyViewDirection(sunDir, viewZenith, azimuth);
    // The camera's local vertical is +Y (scenes are small against the planet).
    ScatteringResult s = integrateScattering(atmosphere, transmittanceLut, multiScatteringLut, linearClamp,
                                             float3(0.0, r, 0.0), d, sunDir, 1e9, 32.0, false);
    output[id.xy] = float4(s.luminance * atmosphere.sunIlluminance.rgb, 1.0);
}
