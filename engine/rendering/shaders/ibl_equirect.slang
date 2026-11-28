// Converts the equirectangular HDR environment to mip 0 of the environment cube map.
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
};

[[vk::binding(0)]] ConstantBuffer<IblParams> params : register(b0);
[[vk::binding(32)]] SamplerState linearSampler : register(s0);

// ---- Equirectangular -> cube ---------------------------------------------------------------
[[vk::binding(16)]] Texture2D<float4> equirect : register(t0);
[[vk::binding(49)]] RWTexture2DArray<float4> cubeOut : register(u1);

[shader("compute")]
[numthreads(8, 8, 1)]
void equirectToCubeMain(uint3 id : SV_DispatchThreadID)
{
    uint size = params.sizes.x;
    if (id.x >= size || id.y >= size) return;
    float3 d = cubeDirection(id.z, (float2(id.xy) + 0.5) / float(size));
    float4 c = equirect.SampleLevel(linearSampler, directionToEquirect(d), 0);
    cubeOut[id] = float4(c.rgb, 1.0);
}

