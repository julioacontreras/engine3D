// Light probes (Phase 10a; README "Light probes"): the probe volume's irradiance at every pixel,
// at a quarter of the resolution (every other texel of the SSAO's half-resolution linear depth,
// which the lit passes read back for the depth-aware upsample), before the forward pass. Sampling the 8
// probes around a point with visibility is ~24 texture reads; done per full-resolution pixel
// inside the forward shader it cost ~3 ms at 1440p on the M3 Pro (occupancy of an already large
// shader), here a sixteenth of the pixels in a small compute shader (0.8 ms at half resolution). The normal is the depth's
// (the probes' irradiance is smooth; SSAO adds the small-scale detail). The lit passes
// upsample it with the depth-aware filter of the SSAO (sampleProbeGather).
//
// Output (RGBA16F): rgb = irradiance (E / pi) x weight, a = weight (the volume's edge fade, 0
// where no probe around the point is usable or for the sky), premultiplied so the upsample
// blends the sky in where the weight drops.
//
// Bindings: b0 FrameData, b1 SsaoParams, b2 ProbeLightingData; t0 SSAO linear depth, t1 probe
// atlas; s0 linear clamp; u2 output.

#include "include/common.slang"
#include "include/probe_common.slang"
#include "include/ssao_common.slang"

[[vk::binding(0)]] ConstantBuffer<FrameData> frame : register(b0);
[[vk::binding(1)]] ConstantBuffer<SsaoParams> ssao : register(b1);
[[vk::binding(2)]] ConstantBuffer<ProbeLightingData> lighting : register(b2);
[[vk::binding(16)]] Texture2D<float> linearDepth : register(t0);
[[vk::binding(17)]] Texture2D<float4> probeAtlas : register(t1);
[[vk::binding(32)]] SamplerState linearClamp : register(s0);
[[vk::binding(50)]] RWTexture2D<float4> gather : register(u2);

float3 worldPosition(float2 pixel, float z)
{
    float3 v = ssaoViewPosition(ssao, pixel, z);
    float3 right = float3(frame.view[0][0], frame.view[0][1], frame.view[0][2]);
    float3 up = float3(frame.view[1][0], frame.view[1][1], frame.view[1][2]);
    float3 back = float3(frame.view[2][0], frame.view[2][1], frame.view[2][2]);
    return frame.cameraPosition.xyz + right * v.x + up * v.y - back * v.z;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void gatherProbes(uint3 id : SV_DispatchThreadID)
{
    uint2 size = (uint2(ssao.size.xy) + 1u) / 2u;
    if (any(id.xy >= size)) return;
    int2 p = int2(id.xy) * 2;
    int2 last = int2(ssao.size.xy) - 1;
    float z = linearDepth.Load(int3(p, 0));
    if (z >= kSkyDepth * 0.5)
    {
        gather[id.xy] = 0.0;
        return;
    }
    float2 pixel = float2(p) + 0.5;
    float3 c = worldPosition(pixel, z);
    // Normal from the neighbours on the side with the smaller depth step (no smearing across
    // silhouettes).
    float zl = linearDepth.Load(int3(max(p - int2(1, 0), 0), 0));
    float zr = linearDepth.Load(int3(min(p + int2(1, 0), last), 0));
    float zu = linearDepth.Load(int3(max(p - int2(0, 1), 0), 0));
    float zd = linearDepth.Load(int3(min(p + int2(0, 1), last), 0));
    float3 dx = abs(zr - z) < abs(z - zl) ? worldPosition(pixel + float2(1.0, 0.0), zr) - c
                                          : c - worldPosition(pixel - float2(1.0, 0.0), zl);
    float3 dy = abs(zd - z) < abs(z - zu) ? worldPosition(pixel + float2(0.0, 1.0), zd) - c
                                          : c - worldPosition(pixel - float2(0.0, 1.0), zu);
    float3 V = normalize(frame.cameraPosition.xyz - c);
    float3 N = normalize(cross(dy, dx));
    if (any(isnan(N))) N = V;
    if (dot(N, V) < 0.0) N = -N;

    ProbeVolume v = lighting.volume;
    float volume = probeVolumeWeight(v, c);
    float4 result = 0.0;
    if (volume > 0.0)
    {
        float weightSum;
        float visibility;
        float3 e = sampleProbeIrradiance(v, probeAtlas, linearClamp, c, N, V, weightSum, visibility);
        if (weightSum > 0.0) result = float4(e * v.atlasSize.z * volume, volume);
    }
    gather[id.xy] = result;
}
