// Split-sum BRDF integration LUT: DFG terms (A, B) indexed by (NoV, roughness).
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

// ---- BRDF integration LUT ------------------------------------------------------------------------
[[vk::binding(48)]] RWTexture2D<float4> lutOut : register(u0);

[shader("compute")]
[numthreads(8, 8, 1)]
void brdfLutMain(uint3 id : SV_DispatchThreadID)
{
    uint size = params.sizes.x;
    if (id.x >= size || id.y >= size) return;
    float nov = (float(id.x) + 0.5) / float(size);
    float roughness = (float(id.y) + 0.5) / float(size);
    float a = max(roughness * roughness, kMinRoughness * kMinRoughness);
    float3 v = float3(sqrt(1.0 - nov * nov), 0.0, nov);
    uint count = params.sizes.z;
    float A = 0.0, B = 0.0;
    for (uint i = 0; i < count; ++i)
    {
        float3 h = importanceSampleGGX(hammersley(i, count), a);
        float voh = dot(v, h);
        float3 l = 2.0 * voh * h - v;
        float nol = l.z;
        float noh = h.z;
        if (nol <= 0.0 || voh <= 0.0) continue;
        // Specular BRDF * NoL / pdf without F: V * 4 * NoL * VoH / NoH.
        float gv = V_SmithGGXCorrelated(nov, nol, a) * 4.0 * nol * voh / noh;
        float fc = pow(1.0 - voh, 5.0);
        A += (1.0 - fc) * gv;
        B += fc * gv;
    }
    lutOut[id.xy] = float4(A / float(count), B / float(count), 0.0, 1.0);
}
