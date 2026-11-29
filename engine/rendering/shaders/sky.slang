// Environment background: a fullscreen triangle at the far plane (reverse Z: depth 0)
// drawn after opaque geometry with depth test GreaterEqual and no depth write, so it
// only covers pixels that no geometry wrote. Samples mip 0 of the environment cube.
// Motion vectors: the background is at infinity, so only camera rotation moves it
// (directions transformed with w = 0).
//
// Volumetric fog in front of the background: include/fog_apply.slang.
// Bindings: b0 FrameData, t0 environment cube, t1 integrated fog volume, s0 linear clamp.

#include "include/common.slang"
#include "include/fog_apply.slang"

[[vk::binding(0)]] ConstantBuffer<FrameData> frame : register(b0);
[[vk::binding(16)]] TextureCube environment : register(t0);
[[vk::binding(17)]] Texture3D<float4> fogVolume : register(t1);
[[vk::binding(32)]] SamplerState linearClamp : register(s0);

struct VSOutput
{
    float4 position : SV_Position;
    float2 ndc      : TEXCOORD0;
};

[shader("vertex")]
VSOutput vertexMain(uint id : SV_VertexID)
{
    VSOutput output;
    float2 uv;
    fullscreenTriangle(id, 0.0, output.position, uv);
    output.ndc = output.position.xy;
    return output;
}

struct SkyOutput
{
    float4 color  : SV_Target0;
    float2 motion : SV_Target1;
};

SkyOutput shadeSky(VSOutput input)
{
    // Unproject a point on the near plane (depth 1 in reverse Z) to get the view ray.
    float4 world = mul(frame.invViewProj, float4(input.ndc, 1.0, 1.0));
    float3 dir = normalize(world.xyz / world.w - frame.cameraPosition.xyz);
    SkyOutput output;
    float3 color = environment.SampleLevel(linearClamp, dir, 0).rgb * frame.iblParams.z;
    output.color = float4(applyFogAtInfinity(frame, fogVolume, linearClamp, input.position.xy, color), 1.0);
    output.motion = motionVector(mul(frame.unjitteredViewProj, float4(dir, 0.0)),
                                 mul(frame.prevUnjitteredViewProj, float4(dir, 0.0)));
    return output;
}

// With screen-space reflections on, the forward pass has two more targets: nothing to
// reflect on the sky (specular weight 0).
[shader("fragment")]
SkyOutput fragmentMain(VSOutput input)
{
    return shadeSky(input);
}

struct SkySsrOutput
{
    float4 color      : SV_Target0;
    float2 motion     : SV_Target1;
    float2 normal     : SV_Target2;
    float4 reflection : SV_Target3;
};

[shader("fragment")]
SkySsrOutput fragmentMainSsr(VSOutput input)
{
    SkyOutput s = shadeSky(input);
    SkySsrOutput output;
    output.color = s.color;
    output.motion = s.motion;
    output.normal = float2(0.5, 0.5);
    output.reflection = float4(0.0, 0.0, 0.0, 1.0);
    return output;
}
