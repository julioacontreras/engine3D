// Environment background: a fullscreen triangle at the far plane (reverse Z: depth 0)
// drawn after opaque geometry with depth test GreaterEqual and no depth write, so it
// only covers pixels that no geometry wrote. Samples mip 0 of the environment cube.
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

[shader("fragment")]
float4 fragmentMain(VSOutput input) : SV_Target
{
    // Unproject a point on the near plane (depth 1 in reverse Z) to get the view ray.
    float4 world = mul(frame.invViewProj, float4(input.ndc, 1.0, 1.0));
    float3 dir = normalize(world.xyz / world.w - frame.cameraPosition.xyz);
    float3 color = environment.SampleLevel(linearClamp, dir, 0).rgb * frame.iblParams.z;
    return float4(color, 1.0);
}
