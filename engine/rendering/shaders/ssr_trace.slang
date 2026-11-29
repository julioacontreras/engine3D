// Screen-space reflections, trace (half the internal resolution): one ray per pixel, the
// mirror direction for smooth surfaces and a GGX-sampled one (trimmed lobe) for glossy
// ones, marched through the Hi-Z pyramid (closest depth per cell): the ray skips whole
// cells it passes in front of and refines where it may pass behind a surface, then accepts
// a hit within a thickness. The color is last frame's resolved image at the hit, reprojected
// with the motion vectors. Output: rgb color x confidence, a confidence (0 = use the IBL).
// Confidence fades near the screen edges, at the end of the ray, near the roughness cutoff
// and for rays that come back toward the camera.
// Bindings: b0 FrameData, b1 SsrParams, t0 scene depth, t1 normals, t2 reflection inputs,
// t3 Hi-Z (all mips), t4 motion, t5 last frame's color, s0 linear clamp, u6 output.

#include "include/common.slang"
#include "include/ssr_common.slang"

[[vk::binding(0)]] ConstantBuffer<FrameData> frame : register(b0);
[[vk::binding(1)]] ConstantBuffer<SsrParams> ssr : register(b1);
[[vk::binding(16)]] Texture2D<float> depthTexture : register(t0);
[[vk::binding(17)]] Texture2D<float2> normalTexture : register(t1);
[[vk::binding(18)]] Texture2D<float4> reflectionTexture : register(t2);
[[vk::binding(19)]] Texture2D<float> hiz : register(t3);
[[vk::binding(20)]] Texture2D<float2> motionTexture : register(t4);
[[vk::binding(21)]] Texture2D<float4> previousColor : register(t5);
[[vk::binding(32)]] SamplerState linearClamp : register(s0);
[[vk::binding(54)]] RWTexture2D<float4> output : register(u6);

float edgeFade(float2 uv)
{
    float2 e = min(uv, 1.0 - uv);
    return saturate(min(e.x, e.y) / 0.06);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void computeMain(uint3 id : SV_DispatchThreadID)
{
    uint2 size = uint2(ssr.size.xy);
    if (id.x >= size.x || id.y >= size.y) return;
    output[id.xy] = 0.0;
    int2 full = int2(ssr.hiz.zw);
    int2 fullPixel = min(int2(id.xy) * 2, full - 1);
    float d0 = depthTexture.Load(int3(fullPixel, 0));
    if (d0 <= 0.0) return;  // sky
    float4 refl = reflectionTexture.Load(int3(fullPixel, 0));
    float roughness = refl.a;
    float maxRoughness = ssr.params.x;
    if (roughness > maxRoughness || max(refl.r, max(refl.g, refl.b)) < 0.01) return;
    float3 N = octDecode(normalTexture.Load(int3(fullPixel, 0)));

    float2 uv0 = (float2(fullPixel) + 0.5) / float2(full);
    float4 wp = mul(frame.invViewProj, float4(uv0.x * 2.0 - 1.0, 1.0 - uv0.y * 2.0, d0, 1.0));
    float3 world = wp.xyz / wp.w;
    float3 V = normalize(frame.cameraPosition.xyz - world);

    // Direction: GGX half vector (lobe trimmed to its brighter 70% for less noise).
    float a = roughness * roughness;
    float2 u = float2(ign(float2(id.xy), ssr.frame.x), ign(float2(id.yx) + 19.0, ssr.frame.x + 7.0));
    u.y *= 0.7;
    float3 t, b;
    basis(N, t, b);
    float3 h = importanceSampleGGX(u, a);
    float3 H = normalize(t * h.x + b * h.y + N * h.z);
    float3 R = reflect(-V, H);
    if (dot(R, N) <= 0.02) R = reflect(-V, N);

    // Ray in screen space: x, y in Hi-Z mip-0 pixels, z device depth (affine in screen space).
    // Rough reflections are blurry and faint: shorter rays and fewer steps for them (most of
    // the cost is in the rough surfaces that cover most of the screen).
    float roughFraction = saturate(roughness / maxRoughness);
    float maxDistance = ssr.params.z * lerp(1.0, 0.35, roughFraction);
    float4 c0 = mul(frame.viewProj, float4(world, 1.0));
    float4 cDir = mul(frame.viewProj, float4(R, 0.0));
    // Keep the end point in front of the camera (w = view depth).
    float minW = 2.0 * ssr.frame.z;
    if (cDir.w < 0.0) maxDistance = min(maxDistance, (c0.w - minW) / -cDir.w);
    if (maxDistance <= 0.0) return;
    float4 c1 = c0 + cDir * maxDistance;
    float3 s0 = float3((c0.xy / c0.w * float2(0.5, -0.5) + 0.5) * ssr.size.xy, c0.z / c0.w);
    float3 s1 = float3((c1.xy / c1.w * float2(0.5, -0.5) + 0.5) * ssr.size.xy, c1.z / c1.w);
    float3 delta = s1 - s0;
    // Clip the segment to the screen.
    float tEnd = 1.0;
    if (delta.x > 0.0) tEnd = min(tEnd, (ssr.size.x - 0.5 - s0.x) / delta.x);
    if (delta.x < 0.0) tEnd = min(tEnd, (0.5 - s0.x) / delta.x);
    if (delta.y > 0.0) tEnd = min(tEnd, (ssr.size.y - 0.5 - s0.y) / delta.y);
    if (delta.y < 0.0) tEnd = min(tEnd, (0.5 - s0.y) / delta.y);
    float lenPixels = length(delta.xy) * tEnd;
    if (lenPixels < 1.0) return;

    int maxLevel = int(ssr.hiz.x) - 1;
    int level = 0;
    float tCur = (1.0 + ign(float2(id.xy) + 3.0, ssr.frame.x)) / length(delta.xy);  // skip the own texel
    bool hit = false;
    float tHit = 0.0;
    uint maxIterations = uint(lerp(ssr.hiz.y, ssr.hiz.y * 0.4, roughFraction));
    float2 dirSign = select(delta.xy >= 0.0, 1.0, 0.0);
    for (uint i = 0; i < maxIterations && tCur < tEnd; ++i)
    {
        float3 p = s0 + delta * tCur;
        float cellSize = float(1 << level);
        float2 cell = floor(p.xy / cellSize);
        float2 boundary = (cell + dirSign) * cellSize;
        float2 tb = (boundary - s0.xy) / select(abs(delta.xy) > 1e-6, delta.xy, 1e-6);
        float tNext = min(min(tb.x, tb.y), tEnd) + 1e-4 / max(length(delta.xy), 1e-4);
        float sceneZ = hiz.Load(int3(int2(cell), level));
        float zEnter = p.z;
        float zExit = s0.z + delta.z * tNext;
        // Reverse Z: smaller is farther. The ray may be behind the closest surface here.
        if (min(zEnter, zExit) <= sceneZ)
        {
            if (level == 0)
            {
                float tCross = delta.z != 0.0 ? clamp((sceneZ - s0.z) / delta.z, tCur, tNext) : tCur;
                float rayLinear = linearDepth(s0.z + delta.z * tNext, ssr.frame.z);
                float sceneLinear = linearDepth(sceneZ, ssr.frame.z);
                if (rayLinear - sceneLinear < ssr.params.y + 0.02 * sceneLinear)
                {
                    hit = true;
                    tHit = tCross;
                    break;
                }
                tCur = tNext;  // behind a thin surface: keep going
            }
            else
            {
                --level;  // refine
            }
        }
        else
        {
            tCur = tNext;
            level = min(level + 1, maxLevel);
        }
    }
    if (!hit) return;

    float3 ph = s0 + delta * tHit;
    float2 hitUv = ph.xy / ssr.size.xy;
    float2 previousUv = hitUv + motionTexture.SampleLevel(linearClamp, hitUv, 0);
    if (any(previousUv < 0.0) || any(previousUv > 1.0)) return;
    float3 color = previousColor.SampleLevel(linearClamp, previousUv, 0).rgb;
    float confidence = edgeFade(hitUv) * edgeFade(previousUv);
    confidence *= 1.0 - smoothstep(0.7, 1.0, tHit);                                      // end of the ray
    confidence *= 1.0 - smoothstep(0.75 * maxRoughness, maxRoughness, roughness);        // cutoff
    confidence *= saturate((dot(R, normalize(world - frame.cameraPosition.xyz)) + 0.6) / 0.4);  // toward camera
    if (any(isnan(color))) return;
    color = min(color, 64.0);  // fireflies from the sun's highlights
    output[id.xy] = float4(color * confidence, confidence);
}
