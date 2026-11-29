// SSAO pass 1: half-resolution linear view depth from the depth prepass (reverse Z:
// z = near / (depth * (1 - near / far) + near / far), which is near / depth for an
// infinite far plane). Each output texel takes the same one of its 2x2
// source texels (the top-left), so a sloped plane stays a plane. (A checkerboard of
// nearest/farthest texels keeps both sides of silhouettes but turns sloped surfaces into
// a sub-pixel zigzag that the horizon search reads as occlusion: flat floors went grey.)
//
// Bindings: b0 SsaoParams, t0 scene depth (D32F), u1 linear depth (R32F, half resolution).

#include "include/ssao_common.slang"

[[vk::binding(0)]] ConstantBuffer<SsaoParams> params : register(b0);
[[vk::binding(16)]] Texture2D<float> sceneDepth : register(t0);
[[vk::binding(49)]] RWTexture2D<float> linearDepth : register(u1);

float linearize(float d)
{
    float k = params.depth.x;
    return d > 0.0 ? params.proj.z / (d * (1.0 - k) + k) : kSkyDepth;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void computeMain(uint3 id : SV_DispatchThreadID)
{
    if (any(float2(id.xy) >= params.size.xy)) return;
    uint w, h;
    sceneDepth.GetDimensions(w, h);
    int2 src = min(int2(id.xy) * 2, int2(int(w) - 1, int(h) - 1));
    float z = linearize(sceneDepth.Load(int3(src, 0)));
    linearDepth[id.xy] = z;
}
