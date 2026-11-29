// Shared by the SSAO passes (ssao_depth, ssao_gtao, ssao_blur). Must match
// gpu::SsaoParams in rendering/ShaderTypes.h.
#pragma once

struct SsaoParams
{
    float4 proj;    // x 1 / proj[0][0], y 1 / proj[1][1], z near plane, w radius (world units)
    float4 size;    // xy AO resolution (half the internal resolution), zw reciprocal
    float4 params;  // x falloff fraction of the radius, y max radius (AO texels), z slice count, w steps per side
    uint4 frame;    // x frame index, y unused
    float4 depth;   // x near / far (0 = infinite far plane)
};

// Linear view depth written for sky pixels (nothing within any AO radius).
static const float kSkyDepth = 65000.0;

// View-space position (x right, y up, z = positive distance along the view direction) of
// AO texel `pixel` (top-left origin, texel centers at +0.5) at linear depth z.
float3 ssaoViewPosition(SsaoParams p, float2 pixel, float z)
{
    float2 ndc = (pixel * p.size.zw) * float2(2.0, -2.0) + float2(-1.0, 1.0);
    return float3(ndc.x * z * p.proj.x, ndc.y * z * p.proj.y, z);
}
