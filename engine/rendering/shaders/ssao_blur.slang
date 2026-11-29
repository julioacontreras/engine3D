// SSAO pass 3: depth-aware blur of the raw GTAO at half resolution. 5x5 taps with tent
// weights (0.5, 1, 1, 1, 0.5) per axis: every phase of the 4x4 noise pattern gets the same
// total weight and the kernel stays centered. Taps whose depth differs from the center by
// more than a few percent are rejected, so occlusion does not leak across silhouettes.
//
// Bindings: b0 SsaoParams, t0 raw AO, t1 linear depth, u2 blurred AO (R16F, half res).

#include "include/ssao_common.slang"

[[vk::binding(0)]] ConstantBuffer<SsaoParams> params : register(b0);
[[vk::binding(16)]] Texture2D<float> aoIn : register(t0);
[[vk::binding(17)]] Texture2D<float> linearDepth : register(t1);
[[vk::binding(50)]] RWTexture2D<float> aoOut : register(u2);

[shader("compute")]
[numthreads(8, 8, 1)]
void computeMain(uint3 id : SV_DispatchThreadID)
{
    if (any(float2(id.xy) >= params.size.xy)) return;
    int2 c = int2(id.xy);
    int2 maxCoord = int2(params.size.xy) - 1;
    float z = linearDepth.Load(int3(c, 0));
    float sum = 0.0;
    float weightSum = 0.0;
    for (int y = -2; y <= 2; ++y)
    {
        float wy = abs(y) == 2 ? 0.5 : 1.0;
        for (int x = -2; x <= 2; ++x)
        {
            float wx = abs(x) == 2 ? 0.5 : 1.0;
            int2 s = clamp(c + int2(x, y), int2(0, 0), maxCoord);
            float sz = linearDepth.Load(int3(s, 0));
            float w = wx * wy * saturate(1.0 - abs(sz - z) / (0.04 * z));
            sum += aoIn.Load(int3(s, 0)) * w;
            weightSum += w;
        }
    }
    aoOut[id.xy] = weightSum > 1e-4 ? sum / weightSum : aoIn.Load(int3(c, 0));
}
