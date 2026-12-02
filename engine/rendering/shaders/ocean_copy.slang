// Ocean refraction source (README "Ocean"): after the opaque forward pass, a half-resolution
// copy of the HDR scene color (each output texel the average of its 2 x 2 block) and of the
// view depth (the closest of the block; 1e6 where only the sky was drawn). The water reads
// them to see what is behind it while it draws over the full-resolution color.
// Bindings: b0 FrameData, t0 HDR scene color, t1 scene depth (reverse Z), s0 linear clamp.

#include "include/common.slang"

[[vk::binding(0)]] ConstantBuffer<FrameData> frame : register(b0);
[[vk::binding(16)]] Texture2D<float4> sceneColor : register(t0);
[[vk::binding(17)]] Texture2D<float> sceneDepth : register(t1);
[[vk::binding(32)]] SamplerState linearClamp : register(s0);

struct VSOutput
{
    float4 position : SV_Position;
    float2 uv       : TEXCOORD0;
};

[shader("vertex")]
VSOutput vertexMain(uint id : SV_VertexID)
{
    VSOutput o;
    fullscreenTriangle(id, 0.0, o.position, o.uv);
    return o;
}

struct CopyOutput
{
    float4 color : SV_Target0;
    float depth  : SV_Target1;
};

[shader("fragment")]
CopyOutput fragmentMain(VSOutput input)
{
    CopyOutput o;
    o.color = float4(sceneColor.SampleLevel(linearClamp, input.uv, 0).rgb, 1.0);
    int2 p = int2(input.position.xy) * 2;
    int2 last = int2(frame.renderSize.xy) - 1;
    float d = max(max(sceneDepth.Load(int3(min(p, last), 0)), sceneDepth.Load(int3(min(p + int2(1, 0), last), 0))),
                  max(sceneDepth.Load(int3(min(p + int2(0, 1), last), 0)), sceneDepth.Load(int3(min(p + int2(1, 1), last), 0))));
    if (d <= 0.0)
    {
        o.depth = 1e6;
        return o;
    }
    float2 ndc = float2(input.uv.x * 2.0 - 1.0, 1.0 - input.uv.y * 2.0);
    float4 w = mul(frame.invViewProj, float4(ndc, d, 1.0));
    float3 world = w.xyz / w.w;
    o.depth = -mul(frame.view, float4(world, 1.0)).z;
    return o;
}
