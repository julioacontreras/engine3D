// Instanced draws (engine/rendering/DrawBatching.h, README "GPU-driven rendering").
//
// Every scene draw is one instanced draw of a batch (model, draw item, LOD). Its instances
// are entries of a visible list, written by the GPU culling passes (gpu_cull.slang) or by
// the CPU fallback; the draw's first instance is where the batch's entries start. An entry
// packs the instance index (low 24 bits, into instanceData) and the LOD (bits 24..27).
//
// Bindings (storage buffer slots, engine/rendering/rhi/Types.h):
//   slot 8 instanceData (this frame's InstanceData array)
//   slot 9 drawEntries  (this frame's visible lists)

#pragma once

struct InstanceData
{
    float4x4 model;        // model to world
    float4x4 prevModel;    // previous frame's model to world (motion vectors)
    float4x4 normalModel;  // inverse transpose of model's upper 3x3
};

[[vk::binding(72)]] StructuredBuffer<InstanceData> instanceData : register(t8, space1);
[[vk::binding(73)]] StructuredBuffer<uint> drawEntries : register(t9, space1);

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
    return (entry >> 24) & 0xFu;
}
