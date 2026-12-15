// Virtual geometry software rasterizer (README "Virtual geometry", "Visibility buffer"): the main
// view's small clusters (vgeo_cull.slang sets 18 and 19) into a screen-sized buffer of 32-bit
// values, in two deterministic passes with no 64-bit atomics:
//
//   vgSwClear  zero both halves (depth, then visibility ids)
//   vgSwDepth  every covered pixel: InterlockedMax of the depth's bits (reverse Z: larger = nearer;
//              a non-negative float orders like its bits)
//   vgSwIds    the same triangles again: where the depth equals the stored one, InterlockedMax of
//              the visibility id (ties between coplanar triangles resolve the same way every frame)
//
// vgeo_merge.slang then writes the result into the scene depth and the visibility buffer.
//
// One group of 128 threads per cluster (a thread per triangle); the groups of a dispatch loop over
// their bin's entries (at most kSoftGroups groups: vgeo_cull.slang vgScan). One dispatch per
// virtual batch (its model's vertex and cluster index buffers) and software set.
//
// Coverage: pixel centres inside or on the edges (no gaps between the triangles of a cluster or
// against neighbouring clusters, either rasterizer); depth interpolated linearly in screen space,
// as the hardware does. Back faces are culled unless the batch is double-sided (VgStep.y).
//
// Bindings: b0 VgCullData, b1 VgStep (x bin, y 1 = double-sided); storage slots 8 instanceData,
// 9 draw entries, 10 arguments (vgScan: groups, 1, 1, first entry), 11 work (the bins' scatter
// cursors: their ends), 12 the model's vertices, 13 the scene's clusters, 14 the model's cluster
// indices, 15 the software buffer (RW: depth at [0, n), ids at [n, 2n), n = width x height).

#include "include/instance_data.slang"
#include "include/vgeo_common.slang"

struct VgStep
{
    uint4 step;
};

[[vk::binding(0)]] ConstantBuffer<VgCullData> cull : register(b0);
[[vk::binding(1)]] ConstantBuffer<VgStep> stepData : register(b1);
[[vk::binding(72)]] StructuredBuffer<InstanceData> instances : register(t8, space1);
[[vk::binding(73)]] StructuredBuffer<uint> entries : register(t9, space1);
[[vk::binding(74)]] StructuredBuffer<uint> args : register(t10, space1);
[[vk::binding(75)]] StructuredBuffer<uint> work : register(t11, space1);
[[vk::binding(76)]] StructuredBuffer<float4> vertices : register(t12, space1);
[[vk::binding(77)]] StructuredBuffer<VgCluster> clusters : register(t13, space1);
[[vk::binding(78)]] StructuredBuffer<uint> indices : register(t14, space1);
[[vk::binding(79)]] RWStructuredBuffer<uint> software : register(u15, space1);

static const uint kClearThreads = 1024u * 64u;
// A triangle whose bounds exceed this many pixels is not drawn (the culling only sends clusters
// that project to at most a few tens of pixels; this bounds a thread's loop).
static const float kMaxExtent = 256.0;

uint pixelCount() { return uint(cull.hiz.x) * uint(cull.hiz.y); }

[shader("compute")]
[numthreads(64, 1, 1)]
void vgSwClear(uint3 id : SV_DispatchThreadID)
{
    uint n = pixelCount() * 2u;
    for (uint i = id.x; i < n; i += kClearThreads) software[i] = 0u;
}

float edgeFunction(float2 a, float2 b, float2 p) { return (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x); }

// Screen position (pixels, y down) and depth of a clip-space position.
float3 toScreen(float4 clip, float2 size)
{
    float3 ndc = clip.xyz / clip.w;
    return float3((ndc.x * 0.5 + 0.5) * size.x, (0.5 - ndc.y * 0.5) * size.y, ndc.z);
}

void rasterTriangle(float4 c0, float4 c1, float4 c2, uint visibilityId, bool ids, bool doubleSided)
{
    if (c0.w <= 1e-5 || c1.w <= 1e-5 || c2.w <= 1e-5) return;
    float2 size = cull.hiz.xy;
    float3 s0 = toScreen(c0, size);
    float3 s1 = toScreen(c1, size);
    float3 s2 = toScreen(c2, size);
    // Counter-clockwise front faces (glTF) turn clockwise with y down: negative area.
    float area = edgeFunction(s0.xy, s1.xy, s2.xy);
    if (area > 0.0)
    {
        if (!doubleSided) return;
        float3 t = s1;
        s1 = s2;
        s2 = t;
        area = -area;
    }
    if (area > -1e-8) return;
    float2 lo = floor(min(min(s0.xy, s1.xy), s2.xy) - 0.5);
    float2 hi = ceil(max(max(s0.xy, s1.xy), s2.xy) - 0.5);
    lo = max(lo, float2(0.0, 0.0));
    hi = min(hi, size - 1.0);
    if (any(hi < lo) || any(hi - lo > kMaxExtent)) return;
    uint width = uint(size.x);
    uint n = pixelCount();
    float inv = 1.0 / area;
    for (float y = lo.y; y <= hi.y; y += 1.0)
    {
        for (float x = lo.x; x <= hi.x; x += 1.0)
        {
            float2 p = float2(x + 0.5, y + 0.5);
            float w0 = edgeFunction(s1.xy, s2.xy, p);
            float w1 = edgeFunction(s2.xy, s0.xy, p);
            float w2 = edgeFunction(s0.xy, s1.xy, p);
            if (w0 > 0.0 || w1 > 0.0 || w2 > 0.0) continue;  // outside (edges included)
            float z = (w0 * s0.z + w1 * s1.z + w2 * s2.z) * inv;
            if (z <= 0.0 || z > 1.0) continue;
            uint pixel = uint(y) * width + uint(x);
            uint bits = asuint(z);
            if (!ids)
            {
                InterlockedMax(software[pixel], bits);
            }
            else if (software[pixel] == bits)
            {
                InterlockedMax(software[n + pixel], visibilityId);
            }
        }
    }
}

void rasterClusters(uint group, uint thread, bool ids)
{
    uint bin = stepData.step.x;
    bool doubleSided = stepData.step.y != 0u;
    uint groups = max(args[bin * 4u], 1u);
    uint begin = args[bin * 4u + 3u];
    uint end = work[cull.layout0.y + bin];
    for (uint e = begin + group; e < end; e += groups)
    {
        uint instance = entries[e * kVgEntryUints];
        VgCluster c = clusters[entries[e * kVgEntryUints + 1u]];
        if (thread >= vgTriangles(c)) continue;
        float4x4 m = mul(cull.rasterViewProj, instances[instance].model);
        uint at = c.firstIndex + thread * 3u;
        float4 c0 = mul(m, float4(vertices[indices[at] * 3u].xyz, 1.0));
        float4 c1 = mul(m, float4(vertices[indices[at + 1u] * 3u].xyz, 1.0));
        float4 c2 = mul(m, float4(vertices[indices[at + 2u] * 3u].xyz, 1.0));
        rasterTriangle(c0, c1, c2, vgVisibilityId(e, thread), ids, doubleSided);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void vgSwDepth(uint3 group : SV_GroupID, uint3 thread : SV_GroupThreadID)
{
    rasterClusters(group.x, thread.x, false);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void vgSwIds(uint3 group : SV_GroupID, uint3 thread : SV_GroupThreadID)
{
    rasterClusters(group.x, thread.x, true);
}
