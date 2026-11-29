// Diffuse irradiance cube (cosine convolution, stores E / pi) and the GGX-prefiltered
// specular mip chain (one dispatch per mip; roughness = mip / (mips - 1)). Both use
// filtered importance sampling (Krivanek and Colbert 2008): each sample reads the
// source mip whose texel solid angle matches the sample's, which removes fireflies and
// noise at modest sample counts.
// Image-based lighting precomputation: compute, load time only (rendering/Environment.cpp).
// One file per binding layout, because Slang lays out global parameters across all entry
// points of a file.
//
// Bindings: sampled textures first (t0), then storage textures in the next slot (u1, or
// u0 when nothing is sampled); see the storage texture rule in rhi/Types.h.

#include "include/common.slang"

struct IblParams
{
    uint4 sizes;   // x output face size, y source face size (or width), z sample count, w source mip count
    float4 values; // x roughness
    uint4 region;  // cube passes: x face, y first row (the precomputation runs in bands over frames)
};

[[vk::binding(0)]] ConstantBuffer<IblParams> params : register(b0);
[[vk::binding(32)]] SamplerState linearSampler : register(s0);

// ---- Diffuse irradiance ----------------------------------------------------------------------
[[vk::binding(16)]] TextureCube<float4> environment : register(t0);
[[vk::binding(49)]] RWTexture2DArray<float4> cubeOut : register(u1);

[shader("compute")]
[numthreads(8, 8, 1)]
void irradianceMain(uint3 id : SV_DispatchThreadID)
{
    uint size = params.sizes.x;
    uint3 p = uint3(id.x, id.y + params.region.y, params.region.x);
    if (p.x >= size || p.y >= size) return;
    float3 n = cubeDirection(p.z, (float2(p.xy) + 0.5) / float(size));
    float3 t, b;
    basis(n, t, b);
    uint count = params.sizes.z;
    float texelSolidAngle = 4.0 * PI / (6.0 * float(params.sizes.y * params.sizes.y));
    float maxLod = float(params.sizes.w - 1);
    float3 sum = 0.0;
    for (uint i = 0; i < count; ++i)
    {
        float3 l = importanceSampleCosine(hammersley(i, count));
        float pdf = max(l.z, 1e-4) / PI;
        float lod = clamp(0.5 * log2(1.0 / (float(count) * pdf * texelSolidAngle)) + 1.0, 0.0, maxLod);
        float3 dir = t * l.x + b * l.y + n * l.z;
        sum += environment.SampleLevel(linearSampler, dir, lod).rgb;
    }
    // Mean of cosine-distributed radiance = E / pi; Lambert diffuse = albedo * this.
    cubeOut[p] = float4(sum / float(count), 1.0);
}

// ---- Specular prefiltering -------------------------------------------------------------------
[shader("compute")]
[numthreads(8, 8, 1)]
void prefilterMain(uint3 id : SV_DispatchThreadID)
{
    uint size = params.sizes.x;
    uint3 p = uint3(id.x, id.y + params.region.y, params.region.x);
    if (p.x >= size || p.y >= size) return;
    float3 n = cubeDirection(p.z, (float2(p.xy) + 0.5) / float(size));
    float roughness = params.values.x;
    float maxLod = float(params.sizes.w - 1);
    if (roughness <= 0.0)
    {
        // Mirror reflection: the source at the matching resolution.
        float lod = clamp(log2(float(params.sizes.y) / float(size)), 0.0, maxLod);
        cubeOut[p] = float4(environment.SampleLevel(linearSampler, n, lod).rgb, 1.0);
        return;
    }
    float a = max(roughness * roughness, kMinRoughness * kMinRoughness);
    float3 t, b;
    basis(n, t, b);
    uint count = params.sizes.z;
    float texelSolidAngle = 4.0 * PI / (6.0 * float(params.sizes.y * params.sizes.y));
    float3 sum = 0.0;
    float weight = 0.0;
    // N = V = R (the split-sum approximation's isotropic assumption).
    for (uint i = 0; i < count; ++i)
    {
        float3 hl = importanceSampleGGX(hammersley(i, count), a);
        float3 h = t * hl.x + b * hl.y + n * hl.z;
        float noh = hl.z;
        float3 l = 2.0 * noh * h - n;
        float nol = dot(n, l);
        if (nol <= 0.0) continue;
        // pdf of l = D * NoH / (4 VoH) with V = N, so VoH = NoH.
        float pdf = D_GGX(noh, a) * 0.25;
        float lod = clamp(0.5 * log2(1.0 / (float(count) * pdf * texelSolidAngle)) + 1.0, 0.0, maxLod);
        sum += environment.SampleLevel(linearSampler, l, lod).rgb * nol;
        weight += nol;
    }
    cubeOut[p] = float4(sum / max(weight, 1e-6), 1.0);
}

