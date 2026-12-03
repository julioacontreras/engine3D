// Screen-space fluid: copies of the opaque scene's color and depth (Phase 9d; README "Fluid"),
// made before the fluid surface draws over them: the surface refracts the color copy and tests
// the depth copy (what is in front of the water) while it writes the real ones.
// Bindings: t0 HDR scene color, t1 scene depth (reverse Z).

#include "include/common.slang"

[[vk::binding(16)]] Texture2D<float4> sceneColor : register(t0);
[[vk::binding(17)]] Texture2D<float> sceneDepth : register(t1);

struct VSOutput
{
    float4 position : SV_Position;
    float2 uv       : TEXCOORD0;
};

[shader("vertex")]
VSOutput fluidCopyVertex(uint id : SV_VertexID)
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
CopyOutput fluidCopyFragment(VSOutput input)
{
    int3 p = int3(int2(input.position.xy), 0);
    CopyOutput o;
    o.color = float4(sceneColor.Load(p).rgb, 1.0);
    o.depth = sceneDepth.Load(p);
    return o;
}
