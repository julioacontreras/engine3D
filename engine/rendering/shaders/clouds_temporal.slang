// Volumetric clouds, step 3 (README "Volumetric clouds"): temporal accumulation of the marched
// clouds at their reduced resolution. Each texel finds where its cloud was last frame (the point
// at its cloud distance, moved back by the field's drift, through last frame's view) and blends
// the history there with this frame's noisy sample; the history is clamped to the neighbourhood
// of this frame's samples so moving cameras and changing clouds do not ghost.
// Bindings: b0 CloudData, t0 this frame's march (rgb scattering, a transmittance), t1 its cloud
// distance, t2 last frame's history, s1 linear clamp, u3 output history.

#include "include/clouds_common.slang"

[[vk::binding(0)]] ConstantBuffer<CloudData> clouds : register(b0);
[[vk::binding(16)]] Texture2D<float4> current : register(t0);
[[vk::binding(17)]] Texture2D<float> currentDistance : register(t1);
[[vk::binding(18)]] Texture2D<float4> history : register(t2);
[[vk::binding(33)]] SamplerState linearClamp : register(s1);
[[vk::binding(51)]] RWTexture2D<float4> output : register(u3);

[shader("compute")]
[numthreads(8, 8, 1)]
void computeMain(uint3 id : SV_DispatchThreadID)
{
    int2 size = int2(clouds.size.xy);
    if (any(int2(id.xy) >= size)) return;
    float4 c = current.Load(int3(id.xy, 0));
    if (clouds.frame.z == 0.0)
    {
        output[id.xy] = c;
        return;
    }
    float4 mn = c, mx = c;
    float4 sum = 0.0;
    [unroll]
    for (int y = -1; y <= 1; ++y)
    {
        [unroll]
        for (int x = -1; x <= 1; ++x)
        {
            int2 q = clamp(int2(id.xy) + int2(x, y), int2(0, 0), size - 1);
            float4 v = current.Load(int3(q, 0));
            mn = min(mn, v);
            mx = max(mx, v);
            sum += v;
        }
    }
    float2 uv = (float2(id.xy) + 0.5) * clouds.size.zw;
    float3 camera = clouds.camera.xyz;
    float4 nearPoint = mul(clouds.invViewProj, float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 1.0, 1.0));  // reverse Z: 1 = near
    float3 dir = normalize(nearPoint.xyz / nearPoint.w - camera);
    float distance = currentDistance.Load(int3(id.xy, 0));
    float3 p = camera + dir * distance - clouds.motion.xyz;
    float4 prevClip = mul(clouds.prevViewProj, float4(p, 1.0));
    float4 result = c;
    if (prevClip.w > 0.0)
    {
        float2 prevUv = prevClip.xy / prevClip.w * float2(0.5, -0.5) + 0.5;
        if (all(prevUv >= 0.0) && all(prevUv <= 1.0))
        {
            float4 h = history.SampleLevel(linearClamp, prevUv, 0);
            // The neighbourhood box, widened a little (this frame's samples are noisy) and pulled
            // toward its mean so a lone bright sample does not stretch it.
            float4 mean = sum / 9.0;
            float4 pad = (mx - mn) * 0.25 + 0.002;
            h = clamp(h, min(mn, mean) - pad, max(mx, mean) + pad);
            result = lerp(h, c, clouds.frame.y);
        }
    }
    output[id.xy] = result;
}
