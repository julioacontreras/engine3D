// Contact shadows: a short screen-space ray from each pixel toward the sun through the
// depth buffer, for small-scale occluders that the cascaded shadow map is too coarse to
// resolve (a bottle standing on the floor, mouldings, the gap under a foot). Runs after the
// depth prepass at the internal resolution; the forward pass multiplies the sun's shadow
// by the result. The ray start is dithered per pixel and frame (TAA / the upscaler
// integrates it), and the result fades out toward the ray's end and the screen edges.
//
// A sample is occluded when the depth buffer is in front of it by more than a small bias
// and less than `thickness` (thin occluders only: a wall far in front is not one, and the
// shadow map already covers it).
//
// Bindings: b0 FrameData, b1 ContactShadowParams, t0 scene depth, u1 output (R8 visibility).

#include "include/common.slang"

struct ContactShadowParams
{
    float4 params;  // x ray length (m), y thickness (m), z steps, w frame index
    float4 size;    // xy internal resolution, zw 1 / resolution
};

[[vk::binding(0)]] ConstantBuffer<FrameData> frame : register(b0);
[[vk::binding(1)]] ConstantBuffer<ContactShadowParams> contact : register(b1);
[[vk::binding(16)]] Texture2D<float> depthTexture : register(t0);
[[vk::binding(49)]] RWTexture2D<float> output : register(u1);

// Positive view-space distance of a reverse-Z depth (works for infinite and finite far planes:
// the view-space z of the reconstructed point).
float viewDistance(float3 world)
{
    return -mul(frame.view, float4(world, 1.0)).z;
}

float3 worldPosition(float2 uv, float depth)
{
    float4 clip = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    float4 w = mul(frame.invViewProj, clip);
    return w.xyz / w.w;
}

float interleavedGradientNoise(float2 pixel, float frameIndex)
{
    pixel += 5.588238 * fmod(frameIndex, 64.0);
    return frac(52.9829189 * frac(0.06711056 * pixel.x + 0.00583715 * pixel.y));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void contactShadowMain(uint3 id : SV_DispatchThreadID)
{
    float2 size = contact.size.xy;
    if (id.x >= uint(size.x) || id.y >= uint(size.y)) return;
    float depth = depthTexture.Load(int3(int2(id.xy), 0));
    float3 L = -frame.sunDirection.xyz;
    if (depth <= 0.0 || frame.shadowParams.w == 0.0 || L.y <= 0.0)
    {
        output[id.xy] = 1.0;  // sky, or no sun shadows
        return;
    }
    float2 uv = (float2(id.xy) + 0.5) * contact.size.zw;
    float3 origin = worldPosition(uv, depth);
    float originDistance = viewDistance(origin);
    // Beyond 60 m a contact shadow is below a pixel: skip the trace (fade from 40 m). Open
    // terrain fills the screen with distant ground (README "Terrain").
    if (originDistance > 60.0)
    {
        output[id.xy] = 1.0;
        return;
    }
    float distanceFade = saturate((60.0 - originDistance) / 20.0);
    // Longer rays far away (a pixel covers more of the world there), capped.
    float rayLength = contact.params.x * clamp(originDistance * 0.1, 0.5, 2.0);
    uint steps = uint(contact.params.z);
    float stepLength = rayLength / float(steps);
    float jitter = interleavedGradientNoise(float2(id.xy), contact.params.w);
    // Start one step out (plus the self-shadowing bias that grows with distance).
    float bias = 0.002 + originDistance * 0.0005;
    float occlusion = 0.0;
    // The ray is a line in homogeneous clip space too, so step there (no matrix per step).
    // The depth buffer's view distance depends on the device depth only (rows 2 and 3 of
    // the projection; the jitter is in rows 0 and 1): d = (P23 - z P33) / (P22 - z P32).
    float4 clipOrigin = mul(frame.viewProj, float4(origin, 1.0));
    float4 clipStep = mul(frame.viewProj, float4(L, 0.0)) * stepLength;
    float4 pz = frame.proj[2];
    float4 pw = frame.proj[3];
    for (uint i = 0u; i < steps; ++i)
    {
        float4 clip = clipOrigin + clipStep * (float(i) + jitter + 0.5);
        if (clip.w <= 1e-4) break;
        float2 suv = float2(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
        if (any(suv < 0.0) || any(suv > 1.0)) break;
        float sceneDepth = depthTexture.Load(int3(int2(suv * size), 0));
        if (sceneDepth <= 0.0) continue;  // sky
        float sampleDistance = clip.w;  // view distance of the ray sample (perspective w)
        float sceneDistance = (pz.w - sceneDepth * pw.w) / (pz.z - sceneDepth * pw.z);
        float delta = sampleDistance - sceneDistance;  // > 0: the depth buffer is in front
        if (delta > bias && delta < contact.params.y)
        {
            // Fade toward the end of the ray and at the screen edges.
            float2 edge = min(suv, 1.0 - suv) * 20.0;
            occlusion = saturate(1.0 - float(i) / float(steps)) * saturate(min(edge.x, edge.y));
            break;
        }
    }
    output[id.xy] = 1.0 - occlusion * distanceFade;
}
