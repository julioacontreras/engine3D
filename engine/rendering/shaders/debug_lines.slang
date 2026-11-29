// World-space debug lines (physics view, F3), drawn in the output pass after tone mapping
// into the sRGB swapchain. One instance per line (per-instance vertex data: from, to,
// color); each instance is a screen-space quad of 6 vertices, `params.x` pixels wide with
// a one-pixel anti-aliased edge, clipped against the near plane.
//
// Colors are display sRGB (0xAABBGGRR, read as RGBA8 unorm); the target encodes linear to
// sRGB in hardware, so the shader decodes them first and the stored pixel equals the color.
//
// Depth-tested mode (params.z = 1): the line's reverse-Z depth is compared with the scene
// depth (internal resolution, sampled at the same screen position); hidden parts are
// drawn faintly (params.w = their opacity) instead of not at all, which keeps the
// wireframe readable behind walls.
//
// Bindings: b0 DebugLineParams, t0 scene depth.

#include "include/common.slang"

struct DebugLineParams
{
    float4x4 viewProj;  // unjittered: the resolved image is unjittered
    float4 size;        // xy output size in pixels, zw 1 / output size
    float4 params;      // x line width (pixels), y unused, z depth-tested, w opacity of hidden parts
    float4 depthSize;   // xy scene depth size in pixels
};

[[vk::binding(0)]] ConstantBuffer<DebugLineParams> lineParams : register(b0);
[[vk::binding(16)]] Texture2D<float> sceneDepth : register(t0);

struct VSInput
{
    float3 from  : POSITION0;
    float3 to    : POSITION1;
    float4 color : COLOR0;
};

struct VSOutput
{
    float4 position : SV_Position;
    float4 color    : COLOR0;
    float  across   : TEXCOORD0;  // signed distance from the line's centre, in pixels
};

float3 srgbToLinear(float3 c)
{
    return select(c <= 0.04045, c / 12.92, pow((c + 0.055) / 1.055, 2.4));
}

[shader("vertex")]
VSOutput vertexMain(VSInput input, uint id : SV_VertexID)
{
    VSOutput output;
    float4 a = mul(lineParams.viewProj, float4(input.from, 1.0));
    float4 b = mul(lineParams.viewProj, float4(input.to, 1.0));
    // Clip against the near plane (reverse Z: z <= w in front; w > 0 in front of the eye).
    const float kNearW = 1e-3;
    if (a.w < kNearW && b.w < kNearW)
    {
        output.position = float4(0.0, 0.0, -1.0, 1.0);  // behind the camera: degenerate
        output.color = 0.0;
        output.across = 0.0;
        return output;
    }
    if (a.w < kNearW) a = lerp(a, b, (kNearW - a.w) / (b.w - a.w));
    if (b.w < kNearW) b = lerp(b, a, (kNearW - b.w) / (a.w - b.w));

    float2 sa = (a.xy / a.w * float2(0.5, -0.5) + 0.5) * lineParams.size.xy;
    float2 sb = (b.xy / b.w * float2(0.5, -0.5) + 0.5) * lineParams.size.xy;
    float2 d = sb - sa;
    float len = length(d);
    float2 dir = len > 1e-4 ? d / len : float2(1.0, 0.0);
    float2 normal = float2(-dir.y, dir.x);

    // Quad: two triangles (0, 1, 2) (2, 1, 3) over corners (end, side).
    const uint kCorners[6] = { 0, 1, 2, 2, 1, 3 };
    uint corner = kCorners[id % 6];
    bool atB = (corner & 2) != 0;
    float side = (corner & 1) != 0 ? 1.0 : -1.0;
    float halfWidth = lineParams.params.x * 0.5 + 1.0;  // +1 px for the anti-aliased edge
    float4 p = atB ? b : a;
    float2 screen = (atB ? sb : sa) + normal * side * halfWidth + dir * (atB ? 1.0 : -1.0);
    float2 ndc = (screen * lineParams.size.zw - 0.5) * float2(2.0, -2.0);
    // Closer than the near plane (clipped endpoint): keep z/w <= 1 so it is not depth-clipped.
    output.position = float4(ndc * p.w, min(p.z, p.w), p.w);
    output.color = float4(srgbToLinear(input.color.rgb), input.color.a);
    output.across = side * halfWidth;
    return output;
}

[shader("fragment")]
float4 fragmentMain(VSOutput input) : SV_Target0
{
    float halfWidth = lineParams.params.x * 0.5;
    float coverage = saturate(halfWidth + 0.5 - abs(input.across));
    float alpha = input.color.a * coverage;
    if (lineParams.params.z != 0.0)
    {
        int2 pixel = int2(input.position.xy * lineParams.size.zw * lineParams.depthSize.xy);
        pixel = clamp(pixel, int2(0, 0), int2(lineParams.depthSize.xy) - 1);
        float scene = sceneDepth.Load(int3(pixel, 0));
        // Reverse Z: smaller is farther. A small tolerance keeps lines on surfaces visible.
        if (input.position.z < scene * 0.999 - 1e-6) alpha *= lineParams.params.w;
    }
    return float4(input.color.rgb, alpha);
}
