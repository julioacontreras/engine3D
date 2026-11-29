// Screen-space reflections, temporal accumulation (half resolution): last frame's result,
// reprojected with the surface's motion, clamped to the current 3 x 3 neighbourhood (the
// rays are stochastic, so the box is widened a little) and blended with this frame's trace.
// Removes the GGX sampling noise; the clamp keeps moving reflections from ghosting.
// Bindings: b1 SsrParams, t0 this frame's trace, t1 history, t2 motion (full resolution),
// s0 linear clamp, u3 output (next frame's history).

#include "include/common.slang"
#include "include/ssr_common.slang"

[[vk::binding(1)]] ConstantBuffer<SsrParams> ssr : register(b1);
[[vk::binding(16)]] Texture2D<float4> current : register(t0);
[[vk::binding(17)]] Texture2D<float4> history : register(t1);
[[vk::binding(18)]] Texture2D<float2> motionTexture : register(t2);
[[vk::binding(32)]] SamplerState linearClamp : register(s0);
[[vk::binding(51)]] RWTexture2D<float4> output : register(u3);

[shader("compute")]
[numthreads(8, 8, 1)]
void computeMain(uint3 id : SV_DispatchThreadID)
{
    int2 size = int2(ssr.size.xy);
    if (id.x >= uint(size.x) || id.y >= uint(size.y)) return;
    float4 c = current.Load(int3(id.xy, 0));
    float4 lo = c, hi = c, sum = 0.0;
    for (int y = -1; y <= 1; ++y)
    {
        for (int x = -1; x <= 1; ++x)
        {
            float4 s = current.Load(int3(clamp(int2(id.xy) + int2(x, y), int2(0, 0), size - 1), 0));
            lo = min(lo, s);
            hi = max(hi, s);
            sum += s;
        }
    }
    float4 mean = sum / 9.0;
    if (ssr.frame.y == 0.0)
    {
        output[id.xy] = mean;  // no history: the spatial average
        return;
    }
    float2 uv = (float2(id.xy) + 0.5) * ssr.size.zw;
    float2 previousUv = uv + motionTexture.SampleLevel(linearClamp, uv, 0);
    float4 result = mean;
    if (all(previousUv >= 0.0) && all(previousUv <= 1.0))
    {
        float4 h = history.SampleLevel(linearClamp, previousUv, 0);
        float4 pad = (hi - lo) * 0.1;
        h = clamp(h, lo - pad, hi + pad);
        result = lerp(h, mean, ssr.frame.w);
    }
    output[id.xy] = result;
}
