// Instanced draws (engine/rendering/DrawBatching.h, README "GPU-driven rendering").
//
// Every scene draw is one instanced draw of a batch (model, draw item, LOD). Its instances
// are entries of a visible list, written by the GPU culling passes (gpu_cull.slang) or by
// the CPU fallback; the draw's first instance is where the batch's entries start. An entry
// packs the instance index (low 24 bits, into instanceData), the LOD (bits 24..25) and the
// LOD cross-fade (bits 26..30, include/lod_dither.slang).
//
// Bindings (storage buffer slots, engine/rendering/rhi/Types.h):
//   slot 8  instanceData    (this frame's InstanceData array)
//   slot 9  drawEntries     (this frame's visible lists)
//   slot 10 skinnedVertices (this frame's region of the skinned vertex buffer; README "Skinning")
//
// Skinned instances (Phase 8): the skinning pass (gpu_cull.slang, skinVertices) wrote each
// skinned instance's posed vertices (model space, this frame's and last frame's position,
// normal, tangent) before any draw. A draw of a skinned instance reads them by vertex index
// instead of the vertex attributes, so skinned instances of one model still share one
// instanced draw, and every pass (shadows, prepass, forward, occlusion map) sees the same pose.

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

[[vk::binding(72)]] StructuredBuffer<InstanceData> instanceData : register(t8, space1);
[[vk::binding(73)]] StructuredBuffer<uint> drawEntries : register(t9, space1);
[[vk::binding(74)]] StructuredBuffer<float4> skinnedVertices : register(t10, space1);

static const uint kEntryInstanceMask = 0xFFFFFFu;

// The entry of this vertex's instance. SV_InstanceID does not include the draw's first
// instance (Slang follows D3D: Metal instance_id - base_instance, Vulkan InstanceIndex -
// BaseInstance), so it is added back from SV_StartInstanceLocation.
uint drawEntry(uint instanceId, uint baseInstance)
{
    return drawEntries[instanceId + baseInstance];
}

InstanceData entryInstance(uint entry)
{
    return instanceData[entry & kEntryInstanceMask];
}

uint entryLod(uint entry)
{
    return (entry >> 24) & 0x3u;  // bits 26..30: LOD cross-fade (include/lod_dither.slang)
}

// ---- Skinning ----------------------------------------------------------------------------------

struct SkinnedVertex
{
    float3 position;          // model space, this frame
    float3 previousPosition;  // model space, last frame's pose (motion vectors)
    float3 normal;
    float3 tangent;
};

// True when this vertex of this instance comes from the skinning pass. SV_VertexID of an
// indexed draw is the index value (every scene draw has vertex offset 0).
bool isSkinnedVertex(InstanceData instance, uint vertexId)
{
    return instance.skin.w != 0u && vertexId >= instance.skin.y && vertexId < instance.skin.z;
}

SkinnedVertex loadSkinnedVertex(InstanceData instance, uint vertexId)
{
    uint i = (instance.skin.x + vertexId) * 3u;  // unsigned wrap: x = base - first vertex
    float4 a = skinnedVertices[i];
    float4 b = skinnedVertices[i + 1u];
    float4 c = skinnedVertices[i + 2u];
    SkinnedVertex v;
    v.position = a.xyz;
    v.previousPosition = float3(a.w, b.x, b.y);
    v.normal = float3(b.z, b.w, c.x);
    v.tangent = c.yzw;
    return v;
}

// Position only (shadow and occlusion map passes).
float3 instancePosition(InstanceData instance, uint vertexId, float3 position)
{
    if (isSkinnedVertex(instance, vertexId)) return skinnedVertices[(instance.skin.x + vertexId) * 3u].xyz;
    return position;
}
