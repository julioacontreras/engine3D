// Per-instance data of the scene draws (ShaderTypes.h gpu::InstanceData; include/instancing.slang
// binds the array). Kept apart so compute passes (virtual geometry culling) can read instances
// without the draw bindings.

#pragma once

struct InstanceData
{
    float4x4 model;        // model to world
    float4x4 prevModel;    // previous frame's model to world (motion vectors)
    float4x4 normalModel;  // inverse transpose of model's upper 3x3
    uint4 skin;            // x skinned buffer base - y, y..z skinned vertex range, w 1 = skinned
    float4 lightmap;       // baked lightmap (README "Baked lightmaps"): uv = uv2 * xy + zw
    uint4 lightmapInfo;    // x page + 1 (0 = not lightmapped), y flags (1 full, 2 directional), z intensity bits, w page size
};
