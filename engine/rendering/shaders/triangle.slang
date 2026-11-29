// Trivial test shader: a colored triangle. Vertex positions are in clip space.
struct VSInput
{
    float2 position : POSITION;
    float3 color    : COLOR;
};

struct VSOutput
{
    float4 position : SV_Position;
    float3 color    : COLOR;
};

[shader("vertex")]
VSOutput vertexMain(VSInput input)
{
    VSOutput output;
    output.position = float4(input.position, 0.0, 1.0);
    output.color = input.color;
    return output;
}

struct FragmentOutput
{
    float4 color  : SV_Target0;
    float2 motion : SV_Target1;  // the forward pass's motion target: static
};

[shader("fragment")]
FragmentOutput fragmentMain(VSOutput input)
{
    FragmentOutput output;
    output.color = float4(input.color, 1.0);
    output.motion = float2(0.0, 0.0);
    return output;
}
