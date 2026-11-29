// Multiple-scattering LUT (32 x 32; Hillaire 2020, section 5.5): for a point at altitude
// (y) lit by the sun at cos zenith (x), the isotropic in-scattered radiance of all orders
// above the second, as a geometric series of the second-order term over 64 directions.
// Computed once after the transmittance LUT.
// Bindings: b0 AtmosphereData, t0 transmittance LUT, s0 linear clamp, u1 output.

#include "include/atmosphere.slang"

[[vk::binding(0)]] ConstantBuffer<AtmosphereData> atmosphere : register(b0);
[[vk::binding(16)]] Texture2D<float4> transmittanceLut : register(t0);
[[vk::binding(32)]] SamplerState linearClamp : register(s0);
[[vk::binding(49)]] RWTexture2D<float4> output : register(u1);

[shader("compute")]
[numthreads(8, 8, 1)]
void computeMain(uint3 id : SV_DispatchThreadID)
{
    uint w, h;
    output.GetDimensions(w, h);
    if (id.x >= w || id.y >= h) return;
    float2 uv = (float2(id.xy) + 0.5) / float2(w, h);
    float sunCos = uv.x * 2.0 - 1.0;
    float bottom = atmosphere.radii.x, top = atmosphere.radii.y;
    float r = bottom + saturate(uv.y) * (top - bottom);
    r = clamp(r, bottom + 0.01, top - 0.01);
    float3 p = float3(0.0, r, 0.0);
    float3 sunDir = float3(sqrt(max(1.0 - sunCos * sunCos, 0.0)), sunCos, 0.0);

    const uint kSqrtDirections = 8;
    const float kSteps = 20.0;
    float3 secondOrder = 0.0;  // L_2: radiance after one scattering toward p, isotropic phase
    float3 transfer = 0.0;     // f_ms: fraction re-scattered toward p
    for (uint i = 0; i < kSqrtDirections * kSqrtDirections; ++i)
    {
        // Uniform directions on the sphere.
        float u = (float(i % kSqrtDirections) + 0.5) / float(kSqrtDirections);
        float v = (float(i / kSqrtDirections) + 0.5) / float(kSqrtDirections);
        float cosTheta = 1.0 - 2.0 * v;
        float sinTheta = sqrt(max(1.0 - cosTheta * cosTheta, 0.0));
        float phi = 2.0 * ATMO_PI * u;
        float3 d = float3(sinTheta * cos(phi), cosTheta, sinTheta * sin(phi));

        float tGround = raySphere(p, d, bottom);
        float tTop = raySphere(p, d, top);
        float tEnd = tGround > 0.0 ? tGround : tTop;
        float dt = max(tEnd, 0.0) / kSteps;
        float3 T = 1.0;
        float3 L = 0.0, F = 0.0;
        const float isotropic = 1.0 / (4.0 * ATMO_PI);
        for (float s = 0.0; s < kSteps; s += 1.0)
        {
            float3 x = p + d * ((s + 0.3) * dt);
            float rx = length(x);
            Medium m = sampleMedium(atmosphere, rx - bottom);
            float3 scattering = m.scatteringRayleigh + m.scatteringMie;
            float3 Tsun = sunTransmittance(atmosphere, transmittanceLut, linearClamp, x, sunDir);
            float3 Tstep = exp(-m.extinction * dt);
            float3 integral = (1.0 - Tstep) / max(m.extinction, 1e-6);
            L += T * scattering * isotropic * Tsun * integral;
            F += T * scattering * integral;
            T *= Tstep;
        }
        if (tGround > 0.0)
        {
            float3 x = p + d * tGround;
            float3 n = normalize(x);
            float3 Tsun = sampleTransmittance(atmosphere, transmittanceLut, linearClamp, length(x), dot(n, sunDir));
            L += T * Tsun * saturate(dot(n, sunDir)) * atmosphere.ozoneAlbedo.yzw / ATMO_PI;
        }
        secondOrder += L;
        transfer += F * isotropic;
    }
    // Average over the sphere (each direction stands for 4 pi / N steradians).
    float norm = 4.0 * ATMO_PI / float(kSqrtDirections * kSqrtDirections);
    secondOrder *= norm * (1.0 / (4.0 * ATMO_PI));  // isotropic phase toward p
    transfer *= norm;
    float3 psi = secondOrder / max(1.0 - transfer, 1e-3);
    output[id.xy] = float4(psi, 1.0);
}
