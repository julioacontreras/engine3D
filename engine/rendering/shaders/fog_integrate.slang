// Volumetric fog, step 2: integrates each froxel column front to back (energy-conserving
// scattering integral, Hillaire 2015), writing per slice the in-scattered radiance and the
// transmittance from the camera to the slice's far boundary (include/fog_apply.slang).
// Bindings: b1 FogData, t0 scattering volume (fog_inject.slang), u1 output.

#include "include/common.slang"

struct FogData
{
    float4x4 invViewProj;
    float4x4 prevViewProj;
    float4x4 view;
    float4x4 prevView;
    float4 grid;
    float4 depth;
    float4 medium;
    float4 albedo;
    float4 jitter;
    float4 atmosphere;
};

[[vk::binding(1)]] ConstantBuffer<FogData> fog : register(b1);
[[vk::binding(16)]] Texture3D<float4> scattering : register(t0);
[[vk::binding(49)]] RWTexture3D<float4> output : register(u1);

[shader("compute")]
[numthreads(8, 8, 1)]
void computeMain(uint3 id : SV_DispatchThreadID)
{
    uint3 grid = uint3(fog.grid.xyz);
    if (id.x >= grid.x || id.y >= grid.y) return;
    // Metres along the ray per metre of view depth, for this column.
    float2 uv = (float2(id.xy) + 0.5) / float2(grid.xy);
    float4 nearPoint = mul(fog.invViewProj, float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 1.0, 1.0));
    float4 farPoint = mul(fog.invViewProj, float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.5, 1.0));
    float3 dir = normalize(farPoint.xyz / farPoint.w - nearPoint.xyz / nearPoint.w);
    float4 v0 = mul(fog.view, float4(nearPoint.xyz / nearPoint.w, 1.0));
    float4 v1 = mul(fog.view, float4(nearPoint.xyz / nearPoint.w + dir, 1.0));
    float rayPerDepth = 1.0 / max(v0.z - v1.z, 1e-4);

    float3 L = 0.0;
    float T = 1.0;
    float previousDepth = 0.0;
    for (uint k = 0; k < grid.z; ++k)
    {
        float sliceFar = fog.depth.x * exp(float(k + 1) / float(grid.z) * fog.depth.z);
        float length = (sliceFar - previousDepth) * rayPerDepth;
        previousDepth = sliceFar;
        float4 s = scattering.Load(int4(id.xy, k, 0));
        float sigma = max(s.a, 1e-7);
        float Tstep = exp(-sigma * length);
        L += T * (s.rgb - s.rgb * Tstep) / sigma;
        T *= Tstep;
        output[uint3(id.xy, k)] = float4(L, T);
    }
}
