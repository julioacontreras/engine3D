// Light probes (Phase 10a; README "Light probes", debug): every probe of the volume as a small
// sphere in the HDR image, depth-tested against the scene. Colors: the probe's irradiance seen
// by a white sphere (mode 0), its mean distance in each direction (1: black near, white at the
// maximum distance), or its state (2: green active, red inactive inside geometry, yellow not yet
// updated); relocated probes sit at their moved position. One instance per probe, a camera-
// facing quad expanded in the vertex shader, the sphere traced per pixel.
//
// Bindings: b0 FrameData, b2 ProbeLightingData, b1 DebugParams; t0 probe atlas; s0 linear clamp.

#include "include/common.slang"
#include "include/probe_common.slang"

struct DebugParams
{
    float4 params;  // x sphere radius (m), y mode
};

[[vk::binding(0)]] ConstantBuffer<FrameData> frame : register(b0);
[[vk::binding(1)]] ConstantBuffer<DebugParams> debugParams : register(b1);
[[vk::binding(2)]] ConstantBuffer<ProbeLightingData> lighting : register(b2);
[[vk::binding(16)]] Texture2D<float4> probeAtlas : register(t0);
[[vk::binding(32)]] SamplerState linearClamp : register(s0);

struct VSOutput
{
    float4 position : SV_Position;
    float2 corner : TEXCOORD0;
    nointerpolation uint probe : TEXCOORD1;
    nointerpolation float4 data : TEXCOORD2;
};

[shader("vertex")]
VSOutput vertexMain(uint vertexId : SV_VertexID, uint instanceId : SV_InstanceID)
{
    static const float2 kCorners[6] = { float2(-1, -1), float2(1, -1), float2(1, 1),
                                        float2(-1, -1), float2(1, 1), float2(-1, 1) };
    ProbeVolume v = lighting.volume;
    VSOutput o;
    float4 data = probeData(probeAtlas, v, instanceId);
    float3 centre = probeGridPosition(v, probeCoord(v, instanceId)) + data.xyz;
    float2 c = kCorners[vertexId];
    float3 right = float3(frame.view[0][0], frame.view[0][1], frame.view[0][2]);
    float3 up = float3(frame.view[1][0], frame.view[1][1], frame.view[1][2]);
    float r = debugParams.params.x;
    float3 world = centre + (right * c.x + up * c.y) * r;
    o.position = mul(frame.viewProj, float4(world, 1.0));
    o.corner = c;
    o.probe = instanceId;
    o.data = data;
    return o;
}

[shader("fragment")]
float4 fragmentMain(VSOutput input) : SV_Target0
{
    float d2 = dot(input.corner, input.corner);
    if (d2 > 1.0) discard;
    // Sphere normal in view space -> world.
    float3 nv = float3(input.corner, sqrt(1.0 - d2));
    float3 right = float3(frame.view[0][0], frame.view[0][1], frame.view[0][2]);
    float3 up = float3(frame.view[1][0], frame.view[1][1], frame.view[1][2]);
    float3 back = float3(frame.view[2][0], frame.view[2][1], frame.view[2][2]);
    float3 n = normalize(right * nv.x + up * nv.y + back * nv.z);
    ProbeVolume v = lighting.volume;
    uint mode = uint(debugParams.params.y);
    float3 color;
    if (mode == 2u)
    {
        color = input.data.w == kProbeActive ? float3(0.1, 0.8, 0.1)
                : input.data.w == kProbeInactive ? float3(0.9, 0.1, 0.1) : float3(0.9, 0.8, 0.1);
        color *= 0.4 + 0.6 * nv.z;
    }
    else if (mode == 1u)
    {
        float2 m = probeAtlas.SampleLevel(linearClamp, probeAtlasUv(v, depthTile(v, input.probe), kDepthTexels, n), 0).xy;
        color = saturate(m.x / max(v.params.y, 1e-3)).xxx;
    }
    else
    {
        color = probeAtlas.SampleLevel(linearClamp, probeAtlasUv(v, irradianceTile(v, input.probe), kIrradianceTexels, n), 0).rgb
                * v.atlasSize.z;
    }
    return float4(color, 1.0);
}
