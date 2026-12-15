// Virtual geometry (README "Virtual geometry"; engine/assets/ClusterLod.h): the cluster and
// hierarchy records, the per-frame objects, and the level-of-detail test shared by the culling
// passes (vgeo_cull.slang) and the cluster draws (pbr.slang, shadow.slang).

#pragma once

// ClusterLod.h VirtualCluster (64 bytes).
struct VgCluster
{
    float4 cullSphere;    // model space: centre, radius
    float4 lodSphere;     // the group this cluster was simplified from
    float4 parentSphere;  // the group this cluster belongs to
    float lodError;       // model units; 0 = full detail
    float parentError;    // model units; 1e30 = never coarsened
    uint firstIndex;      // into the model's cluster index buffer
    uint packed;          // triangles (bits 0..7) | DAG depth << 8 | primitive << 16
};

uint vgTriangles(VgCluster c) { return c.packed & 0xFFu; }
uint vgDepth(VgCluster c) { return (c.packed >> 8) & 0xFFu; }

// ClusterLod.h VirtualNode (32 bytes).
struct VgNode
{
    float4 sphere;  // encloses every group below
    float error;    // largest group error below
    uint first;     // leaf: first cluster of its group; inner: first child node (model-wide)
    uint count;
    uint flags;     // bit 0 leaf
};

// One (instance, virtual draw item) this frame (ShaderTypes.h gpu::VgObject, 32 bytes).
struct VgObject
{
    uint instance;     // into instanceData
    uint clusterBase;  // the model's first cluster in the scene's cluster buffer
    uint nodeBase;     // the model's first node in the scene's node buffer
    uint rootFirst;    // the item's first level root (model-wide node index)
    uint rootCount;    // DAG levels (one root each)
    uint batch;        // its draw batch (one per model and virtual item)
    uint flags;        // bit 0 casts shadows
    float scale;       // largest axis scale of the instance's world matrix
};

static const uint kVgObjectCastsShadows = 1u;
static const uint kVgObjectMasked = 2u;       // alpha-tested: never software rasterized
static const uint kVgObjectDoubleSided = 4u;
// A draw entry: instance (into instanceData), scene cluster index, batch.
static const uint kVgEntryUints = 3u;
// The culling constants (ShaderTypes.h gpu::VgCullData), shared by vgeo_cull.slang and the visibility
// buffer passes (vgeo_raster.slang).
struct VgCullData
{
    float4x4 viewProj;         // main view, unjittered, this frame
    float4x4 historyViewProj;  // last frame's (the history Hi-Z was drawn with it)
    float4 planes[6];          // main view frustum, normalized (inside: dot >= -radius)
    float4x4 cascadeViewProj[4];
    float4 camera;             // xyz world position, w lodScale (pixels per unit error at distance 1 / threshold)
    float4 hiz;                // xy depth size (pixels), z this frame's Hi-Z levels, w history levels
    uint4 counts;              // x objects, y batches, z flags, w cascades rendered this frame (mask)
    uint4 layout0;             // x bin counts, y cursors, z queue (offsets in uints), w queue capacity (entries per half)
    uint4 layout1;             // x leaves, y leaf capacity, z visible list, w visible capacity
    uint4 layout2;             // x retry list, y retry capacity, z first local set, w local views
    float4 cascadeLod;         // per cascade: 1 / (texel fraction * texel world size)
    float4x4 rasterViewProj;   // jittered (the rasterizers': vgeo_raster.slang)
    float4 raster;             // x pixels per unit at distance 1, y software raster diameter (px), z 1 = on
};

static const uint kVgClusterVertices = 384u;  // 128 triangles: every cluster draw is this many vertices

// Visibility buffer (README "Virtual geometry", "Visibility buffer"): a pixel holds
// ((draw entry << 7) | triangle in its cluster) + 1, or 0 where no virtual geometry is visible.
uint vgVisibilityId(uint entry, uint triangle) { return ((entry << 7u) | triangle) + 1u; }
uint vgVisibilityEntry(uint id) { return (id - 1u) >> 7u; }
uint vgVisibilityTriangle(uint id) { return (id - 1u) & 127u; }

// A resolve tile (vgeo_tiles.slang): 8 x 8 pixels of one batch, x | y << 10 | batch << 20.
static const uint kVgTileSize = 8u;
static const uint kVgMaxResolveBatches = 4096u;
uint vgPackTile(uint2 tile, uint batch) { return tile.x | (tile.y << 10u) | (batch << 20u); }

// Projected error of a model-space sphere and error, in units of the threshold: the error in
// pixels divided by the pixel threshold (`lodScale` = pixels per unit of error at distance 1,
// divided by the threshold). Larger than 1: too coarse to draw.
float vgProjectedError(float3 worldCentre, float worldRadius, float worldError, float3 camera, float lodScale)
{
    float d = max(length(worldCentre - camera) - worldRadius, 1e-3);
    return worldError / d * lodScale;
}

// ---- Cluster draws (pbr.slang, shadow.slang) ---------------------------------------------------
// Every cluster draw is one instanced non-indexed draw of kVgClusterVertices vertices per visible
// cluster: the instance's entry in drawEntries (slot 9, VirtualGeometry's draw entries) is the pair
// (instance, scene cluster index); the vertex fetches its index from the model's cluster index
// buffer and its attributes from the model's vertex buffer (MeshVertex, 48 bytes = 3 float4).
// Corners past the cluster's triangle count collapse to one point (zero area: nothing drawn).
#ifdef VGEO_DRAW
[[vk::binding(76)]] StructuredBuffer<float4> vgVertices : register(t12, space1);
[[vk::binding(77)]] StructuredBuffer<VgCluster> vgClusters : register(t13, space1);
[[vk::binding(78)]] StructuredBuffer<uint> vgIndices : register(t14, space1);

struct VgVertex
{
    float3 position;
    float3 normal;
    float4 tangent;
    float2 uv;
    uint index;    // model vertex index (lightmap UVs)
    uint cluster;  // scene cluster index
    uint depth;    // DAG depth (debug views)
    uint instance;
    bool valid;    // false: a corner past the cluster's triangles
};

VgVertex vgFetch(uint vertexId, uint instanceId, uint baseInstance)
{
    VgVertex v;
    uint e = (instanceId + baseInstance) * kVgEntryUints;
    v.instance = drawEntries[e];
    v.cluster = drawEntries[e + 1u];
    VgCluster c = vgClusters[v.cluster];
    v.depth = vgDepth(c);
    v.valid = vertexId < vgTriangles(c) * 3u;
    v.index = v.valid ? vgIndices[c.firstIndex + vertexId] : vgIndices[c.firstIndex];
    float4 a = vgVertices[v.index * 3u];
    float4 b = vgVertices[v.index * 3u + 1u];
    float4 d = vgVertices[v.index * 3u + 2u];
    v.position = a.xyz;
    v.normal = float3(a.w, b.x, b.y);
    v.tangent = float4(b.z, b.w, d.x, d.y);
    v.uv = d.zw;
    return v;
}
#endif
