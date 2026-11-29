// Transmittance LUT (256 x 64): transmittance from altitude r along cos zenith mu to the top
// of the atmosphere (Bruneton's parameterization). Computed once, when the atmosphere's
// parameters are set. Bindings: b0 AtmosphereData, u0 output.

#include "include/atmosphere.slang"

[[vk::binding(0)]] ConstantBuffer<AtmosphereData> atmosphere : register(b0);
[[vk::binding(48)]] RWTexture2D<float4> output : register(u0);

[shader("compute")]
[numthreads(8, 8, 1)]
void computeMain(uint3 id : SV_DispatchThreadID)
{
    uint w, h;
    output.GetDimensions(w, h);
    if (id.x >= w || id.y >= h) return;
    float2 uv = (float2(id.xy) + 0.5) / float2(w, h);
    float r, mu;
    transmittanceRMu(atmosphere, uv, r, mu);
    float3 p = float3(0.0, r, 0.0);
    float3 d = float3(sqrt(max(1.0 - mu * mu, 0.0)), mu, 0.0);
    float tTop = raySphere(p, d, atmosphere.radii.y);
    const float kSteps = 40.0;
    float dt = max(tTop, 0.0) / kSteps;
    float3 opticalDepth = 0.0;
    for (float i = 0.0; i < kSteps; i += 1.0)
    {
        float3 x = p + d * ((i + 0.5) * dt);
        Medium m = sampleMedium(atmosphere, length(x) - atmosphere.radii.x);
        opticalDepth += m.extinction * dt;
    }
    output[id.xy] = float4(exp(-opticalDepth), 1.0);
}
