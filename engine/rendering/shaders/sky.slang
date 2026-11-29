// Environment background: a fullscreen triangle at the far plane (reverse Z: depth 0)
// drawn after opaque geometry with depth test GreaterEqual and no depth write, so it
// only covers pixels that no geometry wrote. Samples mip 0 of the environment cube.
// Motion vectors: the background is at infinity, so only camera rotation moves it
// (directions transformed with w = 0).
//
// Bindings: b0 FrameData, t0 environment cube, s0 linear clamp.

#include "include/common.slang"

[[vk::binding(0)]] ConstantBuffer<FrameData> frame : register(b0);
[[vk::binding(16)]] TextureCube environment : register(t0);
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

[shader("fragment")]
SkyOutput fragmentMain(VSOutput input)
{
    // Unproject a point on the near plane (depth 1 in reverse Z) to get the view ray.
    float4 world = mul(frame.invViewProj, float4(input.ndc, 1.0, 1.0));
    float3 dir = normalize(world.xyz / world.w - frame.cameraPosition.xyz);
    SkyOutput output;
    output.color = float4(environment.SampleLevel(linearClamp, dir, 0).rgb * frame.iblParams.z, 1.0);
    output.motion = motionVector(mul(frame.unjitteredViewProj, float4(dir, 0.0)),
                                 mul(frame.prevUnjitteredViewProj, float4(dir, 0.0)));
    return output;
}
