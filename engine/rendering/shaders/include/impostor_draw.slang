// The impostor billboard (Phase 9c; README "Impostors"), shared by the main-view draws
// (impostor.slang) and the shadow cascades (vegetation_shadow.slang). A camera-facing quad
// around the instance's bounding sphere; the three baked frames around the view direction
// (include/impostor_common.slang) are blended with barycentric weights. Each frame's texture
// coordinates come from intersecting the view ray through the quad corner with that frame's
// plane, so neighbouring frames line up (no ghosting as the view turns).
// Needs include/vegetation_common.slang and a VegetationLayerData named `layer`.
#pragma once

#include "impostor_common.slang"

struct ImpostorBillboard
{
    float3 world;        // the quad corner (world)
    float2 local[3];     // frame-local coordinates of the corner in each of the three frames
    uint2 frames[3];
    float3 weights;
    float3 viewDir;      // world, from the centre toward the viewer
    float radius;        // world
};

// `toViewer`: world direction from the instance toward the viewer (or the light).
ImpostorBillboard impostorBillboard(VegetationInstance inst, uint vertexId, float3 toViewer)
{
    ImpostorBillboard b;
    float scale = inst.positionScale.w;
    float3 center = vegCenter(inst, layer);
    b.radius = layer.shape.w * scale;
    float3 dirW = normalize(toViewer);
    float3 dirO = vegRotateInverse(inst.extra, dirW);
    bool hemisphere = (layer.info.z & kVegFlagHemisphere) != 0u;
    uint frames = layer.info.y;
    impostorBlendFrames(dirO, frames, hemisphere, b.frames[0], b.frames[1], b.frames[2], b.weights);
    float3 rO, uO;
    impostorFrameBasis(dirO, rO, uO);
    float2 c = float2((vertexId & 1u) != 0u ? 1.0 : -1.0, (vertexId & 2u) != 0u ? 1.0 : -1.0);
    float3 q = c.x * rO + c.y * uO;  // object space, units of the radius
    [unroll]
    for (uint k = 0u; k < 3u; ++k)
    {
        float3 dk = impostorFrameDirection(b.frames[k], frames, hemisphere);
        float s = dot(q, dk) / max(dot(dirO, dk), 0.1);
        float3 p = q - dirO * s;
        float3 rk, uk;
        impostorFrameBasis(dk, rk, uk);
        b.local[k] = float2(dot(p, rk), dot(p, uk));
    }
    b.world = center + vegRotate(inst.extra, q) * b.radius;
    b.viewDir = dirW;
    return b;
}

// One frame's texel (alpha 0 outside the frame).
float4 impostorFrameSample(Texture2D<float4> atlas, SamplerState s, uint2 frame, float2 local, float bias)
{
    if (any(abs(local) > 1.0)) return 0.0;
    return atlas.SampleBias(s, impostorAtlasUv(frame, local, layer.info.y), bias);
}
