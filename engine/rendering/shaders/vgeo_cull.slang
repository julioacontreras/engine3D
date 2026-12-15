// Virtual geometry culling (README "Virtual geometry"; engine/rendering/VirtualGeometry.h): per frame,
// the GPU picks the cut through every visible object's cluster DAG and fills the draw lists.
//
//   vgClear     zero the counters and the per-batch counts
//   vgSeed      one thread per object: every level root of its DAG into the node queue
//   vgNodes     one dispatch per hierarchy level: nodes outside every view, or whose largest error
//               already projects under the threshold, are dropped; inner nodes queue their
//               children (ping-pong halves of the queue), leaves (groups) go to the leaf list
//   vgClusters  per leaf, per cluster: the level-of-detail test (drawn when the group it was
//               simplified from projects under the threshold: its own group projects over it, the
//               leaf test), then each view: the main view (frustum, and in phase 1 occlusion
//               against last frame's Hi-Z: hidden clusters wait in the retry list), the shadow
//               cascades rendered this frame, the point and spot light views
//   vgRetry     phase 2: the retry list against this frame's Hi-Z (after the phase 1 prepass)
//   vgScan      one group: per-batch prefix sums -> draw arguments and the scatter cursors
//   vgScatter   every visible cluster into its batch's list: (instance, cluster) pairs
//
// The level of detail is chosen once from the main camera for every view (a shadow cascade draws
// the clusters the camera would see at that distance), so the cut is shared and the traversal runs
// once. Error is in units of the pixel threshold: vgProjectedError > 1 means too coarse.
//
// Draw sets (the batch's lists): 0 main view phase 1, 1 main view phase 2, 2 + c cascade c,
// first local set + v: point/spot light view v, 18 and 19 the main view's small clusters of phase
// 1 and 2 for the software rasterizer (visibility buffer only).
//
// Work buffer (one RWStructuredBuffer<uint>, offsets in VgCullData.layout*): the state counters,
// per-bin counts and cursors, the node queue (two halves of uint2), the leaf list (uint2), the
// visible list (uint4: object, cluster, bin, 0) and the retry list (uint2).
//
// Bindings: b0 VgCullData, b1 VgStep, b2 LocalShadowCull (gpu_cull.slang); t0 this frame's Hi-Z
// (phase 2), t1 last frame's (phase 1); storage slots 8 instanceData, 9 objects, 10 nodes,
// 11 clusters, 12 work (RW), 13 draw arguments (RW, DrawIndirectArgs per bin), 14 draw entries (RW).

#include "include/instance_data.slang"
#include "include/vgeo_common.slang"

// VgCullData: include/vgeo_common.slang.

struct VgStep
{
    // x node level (vgNodes; vgClear: 1 = only the traversal counters), y phase (1, 2),
    // z first bin (vgScan), w bin count (vgScan) or traversal (vgSeed, vgNodes, vgClusters:
    // 0 the camera's, 1 + c shadow cascade c)
    uint4 step;
};

static const uint kMaxLocalShadowViews = 12;
struct LocalShadowCull
{
    float4 planes[kMaxLocalShadowViews * 6];
    float4 spheres[kMaxLocalShadowViews];
    uint4 counts;
};

static const uint kFlagFrustum = 1u;
static const uint kFlagOcclusion = 2u;  // two phases: hidden clusters are retried after the prepass
static const uint kFlagHistory = 4u;    // last frame's Hi-Z is valid (phase 1 occlusion)
static const uint kFlagShadows = 8u;

// State counters (VirtualGeometry.h kState*).
static const uint kStQueue = 0u;  // + node level: entries queued for that level
static const uint kStLeaves = 32u;
static const uint kStVisible = 33u;
static const uint kStRetry = 34u;
static const uint kStDropped = 35u;
static const uint kStVisibleP1 = 36u;  // visible entries after phase 1
static const uint kStTotalP1 = 37u;    // draw entries after phase 1's scan
static const uint kStTotal = 38u;      // all draw entries
static const uint kStTested = 39u;     // clusters tested
static const uint kStNodes = 40u;      // nodes visited
static const uint kStMainTriangles = 41u;
static const uint kStShadowTriangles = 42u;
static const uint kStMainClusters = 43u;
static const uint kStSoftClusters = 44u;   // main view clusters for the software rasterizer
static const uint kStSoftTriangles = 45u;

static const uint kSetMainPhase1 = 0u;
static const uint kSetMainPhase2 = 1u;
static const uint kSetCascade0 = 2u;
// Visibility buffer with the software rasterizer (vgeo_raster.slang): the main view's small
// clusters, per phase. Their bins hold dispatch arguments (clusters, 1, 1, first entry).
static const uint kSetSoft1 = 18u;
static const uint kSetSoft2 = 19u;
static const uint kSets = 20u;  // VirtualGeometry.h kSets
static const uint kSoftGroups = 4096u;  // vgeo_raster.slang loops past this many clusters

static const uint kLoopThreads = 256u * 64u;  // VirtualGeometry.h kLoopGroups * 64

[[vk::binding(0)]] ConstantBuffer<VgCullData> cull : register(b0);
[[vk::binding(1)]] ConstantBuffer<VgStep> stepData : register(b1);
[[vk::binding(2)]] ConstantBuffer<LocalShadowCull> localCull : register(b2);
[[vk::binding(16)]] Texture2D<float> hizCurrent : register(t0);
[[vk::binding(17)]] Texture2D<float> hizHistory : register(t1);
[[vk::binding(72)]] StructuredBuffer<InstanceData> instances : register(t8, space1);
[[vk::binding(73)]] StructuredBuffer<VgObject> objects : register(t9, space1);
[[vk::binding(74)]] StructuredBuffer<VgNode> nodes : register(t10, space1);
[[vk::binding(75)]] StructuredBuffer<VgCluster> clusters : register(t11, space1);
[[vk::binding(76)]] RWStructuredBuffer<uint> work : register(u12, space1);
[[vk::binding(77)]] RWStructuredBuffer<uint> args : register(u13, space1);
[[vk::binding(78)]] RWStructuredBuffer<uint> entries : register(u14, space1);

uint binCount() { return kSets * cull.counts.y; }

// The main view's set for a cluster: the software rasterizer's when it is on, the material is not
// alpha-tested and the cluster projects small (and lies wholly in front of the camera), else the
// hardware draw's.
uint mainSet(uint hardwareSet, VgObject o, float3 c, float r)
{
    if (cull.raster.z == 0.0 || (o.flags & kVgObjectMasked) != 0u) return hardwareSet;
    float d = length(c - cull.camera.xyz) - r;
    if (d <= r) return hardwareSet;
    float diameter = 2.0 * r / d * cull.raster.x;
    if (diameter > cull.raster.y) return hardwareSet;
    return hardwareSet == kSetMainPhase1 ? kSetSoft1 : kSetSoft2;
}

// ---- Views -------------------------------------------------------------------------------------

bool sphereInPlanes(float3 c, float r, float4 planes[6])
{
    [unroll]
    for (int i = 0; i < 6; ++i)
    {
        if (dot(planes[i].xyz, c) + planes[i].w < -r) return false;
    }
    return true;
}

bool inMainView(float3 c, float r)
{
    if ((cull.counts.z & kFlagFrustum) == 0u) return true;
    return sphereInPlanes(c, r, cull.planes);
}

// Light-space xy overlap with cascade c (orthographic; the depth range covers the scene).
bool inCascade(float3 c, float r, uint cascade)
{
    float4x4 m = cull.cascadeViewProj[cascade];
    float2 p = mul(m, float4(c, 1.0)).xy;
    float2 extent = r * float2(length(m[0].xyz), length(m[1].xyz));
    return all(abs(p) <= 1.0 + extent);
}

bool inLocalView(float3 c, float r, uint v)
{
    float4 s = localCull.spheres[v];
    if (length(c - s.xyz) > s.w + r) return false;
    [unroll]
    for (uint i = 0u; i < 6u; ++i)
    {
        float4 p = localCull.planes[v * 6u + i];
        if (dot(p.xyz, c) + p.w < -r) return false;
    }
    return true;
}

bool castsShadows(VgObject o) { return (o.flags & kVgObjectCastsShadows) != 0u && (cull.counts.z & kFlagShadows) != 0u; }

// Traversals: the camera's (step.w 0) picks the cut for the main view and the point/spot light
// views; each shadow cascade rendered this frame has its own (step.w 1 + c), coarser where the
// shadow map cannot resolve the detail (classic draws: DrawBatching.h shadow_lod).
uint traversal() { return stepData.step.w; }

// In a view of this traversal (a node outside all of them is dropped).
bool inTraversalViews(VgObject o, float3 c, float r)
{
    uint t = traversal();
    if (t > 0u) return castsShadows(o) && inCascade(c, r, t - 1u);
    if (inMainView(c, r)) return true;
    if (!castsShadows(o)) return false;
    for (uint v = 0u; v < cull.layout2.w; ++v)
    {
        if (inLocalView(c, r, v)) return true;
    }
    return false;
}

// Projected error in units of the threshold. A cascade's: the camera's, or the error in shadow
// texels when smaller (never finer in the shadow than on screen). Both grow from a cluster to the
// group it was simplified into (larger error, enclosing sphere), so every cut stays watertight.
float projectedError(float3 c, float r, float worldError)
{
    float p = vgProjectedError(c, r, worldError, cull.camera.xyz, cull.camera.w);
    uint t = traversal();
    if (t == 0u) return p;
    return min(p, worldError * cull.cascadeLod[t - 1u]);
}

// True when the sphere is certainly hidden behind the Hi-Z (reverse Z: larger = nearer). Level m
// texel j covers depth pixels [j * 2^(m+1), (j+1) * 2^(m+1)) and holds their farthest depth (the
// same pyramid and test as gpu_cull.slang occluded()).
bool occluded(float3 c, float r, float4x4 viewProj, Texture2D<float> hiz, float2 size, uint levels)
{
    float2 uvMin = float2(1e30, 1e30);
    float2 uvMax = float2(-1e30, -1e30);
    float nearest = 0.0;
    [unroll]
    for (uint i = 0u; i < 8u; ++i)
    {
        float3 corner = c + r * float3((i & 1u) != 0u ? 1.0 : -1.0, (i & 2u) != 0u ? 1.0 : -1.0, (i & 4u) != 0u ? 1.0 : -1.0);
        float4 clip = mul(viewProj, float4(corner, 1.0));
        if (clip.w <= 1e-4) return false;  // crosses the camera plane: assume visible
        float3 ndc = clip.xyz / clip.w;
        float2 uv = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        uvMin = min(uvMin, uv);
        uvMax = max(uvMax, uv);
        nearest = max(nearest, ndc.z);
    }
    if (any(uvMax < 0.0) || any(uvMin > 1.0)) return false;  // off screen in that view: not testable here
    int2 p0 = clamp(int2(floor(uvMin * size)) - 1, int2(0, 0), int2(size) - 1);
    int2 p1 = clamp(int2(floor(uvMax * size)) + 1, int2(0, 0), int2(size) - 1);
    uint2 q0 = uint2(p0);
    uint2 q1 = uint2(p1);
    uint level = 0u;
    while (((q1.x >> (level + 1u)) - (q0.x >> (level + 1u))) > 1u || ((q1.y >> (level + 1u)) - (q0.y >> (level + 1u))) > 1u)
        ++level;
    if (level >= levels) return false;
    uint2 levelSize = max(uint2(size) >> (level + 1u), uint2(1u, 1u));
    uint2 t0 = min(q0 >> (level + 1u), levelSize - 1u);
    uint2 t1 = min(q1 >> (level + 1u), levelSize - 1u);
    float farthest = hiz.Load(int3(int2(t0), int(level)));
    farthest = min(farthest, hiz.Load(int3(int2(t1.x, t0.y), int(level))));
    farthest = min(farthest, hiz.Load(int3(int2(t0.x, t1.y), int(level))));
    farthest = min(farthest, hiz.Load(int3(int2(t1), int(level))));
    return nearest < farthest;
}

// ---- Lists -------------------------------------------------------------------------------------
// Every list slot is allocated with one atomic per wave (the active lanes' counts summed): one
// atomic per lane on the same counter serializes on the GPU (measured on the M4 Pro: 18 ms per
// frame for about 40k appends, against well under a millisecond aggregated). The statistics are
// summed per thread and added once per wave at the end of a pass.

uint waveAllocate(uint counter, uint count)
{
    uint total = WaveActiveSum(count);
    uint base = 0u;
    if (WaveIsFirstLane() && total > 0u) InterlockedAdd(work[counter], total, base);
    return WaveReadLaneFirst(base) + WavePrefixSum(count);
}

void waveAdd(uint counter, uint value)
{
    uint total = WaveActiveSum(value);
    if (WaveIsFirstLane() && total > 0u) InterlockedAdd(work[counter], total);
}

struct Tally
{
    uint mainTriangles;
    uint shadowTriangles;
    uint mainClusters;
    uint dropped;
    uint softClusters;
    uint softTriangles;
};

Tally tallyZero()
{
    Tally t;
    t.mainTriangles = 0u;
    t.shadowTriangles = 0u;
    t.mainClusters = 0u;
    t.dropped = 0u;
    t.softClusters = 0u;
    t.softTriangles = 0u;
    return t;
}

void tallyFlush(Tally t)
{
    waveAdd(kStMainTriangles, t.mainTriangles);
    waveAdd(kStShadowTriangles, t.shadowTriangles);
    waveAdd(kStMainClusters, t.mainClusters);
    waveAdd(kStDropped, t.dropped);
    waveAdd(kStSoftClusters, t.softClusters);
    waveAdd(kStSoftTriangles, t.softTriangles);
}

// `slot`: from waveAllocate(kStVisible, ...).
void writeVisible(uint slot, uint object, uint cluster, uint set, uint triangles, inout Tally t)
{
    if (slot >= cull.layout1.w)
    {
        t.dropped += 1u;
        return;
    }
    uint bin = set * cull.counts.y + objects[object].batch;
    uint at = cull.layout1.z + slot * 4u;
    work[at] = object;
    work[at + 1u] = cluster;
    work[at + 2u] = bin;
    InterlockedAdd(work[cull.layout0.x + bin], 1u);  // spread over the bins
    if (set <= kSetMainPhase2 || set >= kSetSoft1)
    {
        t.mainTriangles += triangles;
        t.mainClusters += 1u;
        if (set >= kSetSoft1)
        {
            t.softClusters += 1u;
            t.softTriangles += triangles;
        }
    }
    else
    {
        t.shadowTriangles += triangles;
    }
}

void pushNodes(uint level, uint object, uint first, uint count, inout uint dropped)
{
    uint slot = waveAllocate(kStQueue + level, count);
    for (uint k = 0u; k < count; ++k)
    {
        if (slot + k >= cull.layout0.w)
        {
            dropped += 1u;
            continue;
        }
        uint at = cull.layout0.z + ((level & 1u) * cull.layout0.w + slot + k) * 2u;
        work[at] = object;
        work[at + 1u] = first + k;
    }
}

// ---- Passes ------------------------------------------------------------------------------------

[shader("compute")]
[numthreads(64, 1, 1)]
void vgClear(uint3 id : SV_DispatchThreadID)
{
    // The state block and the bin counts, or only the traversal's counters (the next traversal).
    uint n = stepData.step.x == 1u ? kStLeaves + 1u : cull.layout0.x + binCount();
    for (uint i = id.x; i < n; i += kLoopThreads) work[i] = 0u;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void vgSeed(uint3 id : SV_DispatchThreadID)
{
    uint dropped = 0u;
    uint count = 0u, first = 0u;
    if (id.x < cull.counts.x)
    {
        VgObject o = objects[id.x];
        count = traversal() == 0u || castsShadows(o) ? o.rootCount : 0u;
        first = o.nodeBase + o.rootFirst;
    }
    pushNodes(0u, id.x, first, count, dropped);
    waveAdd(kStDropped, dropped);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void vgNodes(uint3 id : SV_DispatchThreadID)
{
    uint level = stepData.step.x;
    uint count = min(work[kStQueue + level], cull.layout0.w);
    uint visited = 0u, dropped = 0u;
    // Every lane runs the same number of iterations (a multiple of the loop stride), so the wave
    // operations in them see whole waves.
    uint rounds = (count + kLoopThreads - 1u) / kLoopThreads;
    for (uint round = 0u; round < rounds; ++round)
    {
        uint i = id.x + round * kLoopThreads;
        uint object = 0u, nodeIndex = 0u;
        uint children = 0u, leaf = 0u, firstChild = 0u;
        if (i < count)
        {
            uint at = cull.layout0.z + ((level & 1u) * cull.layout0.w + i) * 2u;
            object = work[at];
            nodeIndex = work[at + 1u];
            VgObject o = objects[object];
            VgNode node = nodes[nodeIndex];
            visited += 1u;
            float4x4 model = instances[o.instance].model;
            float3 c = mul(model, float4(node.sphere.xyz, 1.0)).xyz;
            float r = node.sphere.w * o.scale;
            // Nothing below can need drawing when even its largest error is fine enough.
            if (inTraversalViews(o, c, r) && projectedError(c, r, node.error * o.scale) > 1.0)
            {
                if ((node.flags & 1u) != 0u)
                {
                    leaf = 1u;
                }
                else
                {
                    children = node.count;
                    firstChild = o.nodeBase + node.first;
                }
            }
        }
        uint leafSlot = waveAllocate(kStLeaves, leaf);
        if (leaf != 0u)
        {
            if (leafSlot < cull.layout1.y)
            {
                uint at = cull.layout1.x + leafSlot * 2u;
                work[at] = object;
                work[at + 1u] = nodeIndex;
            }
            else
            {
                dropped += 1u;
            }
        }
        pushNodes(level + 1u, object, firstChild, children, dropped);
    }
    waveAdd(kStNodes, visited);
    waveAdd(kStDropped, dropped);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void vgClusters(uint3 id : SV_DispatchThreadID)
{
    uint count = min(work[kStLeaves], cull.layout1.y);
    bool occlusion = (cull.counts.z & (kFlagOcclusion | kFlagHistory)) == (kFlagOcclusion | kFlagHistory);
    Tally t = tallyZero();
    uint tested = 0u;
    // Lanes step through their groups' clusters together (as many steps as the wave's largest
    // group), so the wave operations below see whole waves.
    uint rounds = (count + kLoopThreads - 1u) / kLoopThreads;
    for (uint round = 0u; round < rounds; ++round)
    {
        uint i = id.x + round * kLoopThreads;
        uint object = 0u, first = 0u, groupSize = 0u;
        VgObject o = objects[0];
        float4x4 model = float4x4(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1);
        if (i < count)
        {
            uint at = cull.layout1.x + i * 2u;
            object = work[at];
            o = objects[object];
            VgNode node = nodes[work[at + 1u]];
            model = instances[o.instance].model;
            first = o.clusterBase + node.first;
            groupSize = node.count;
        }
        bool shadows = i < count && castsShadows(o);
        uint steps = WaveActiveMax(groupSize);
        for (uint k = 0u; k < steps; ++k)
        {
            uint ci = first + k;
            bool selected = false;
            float3 c = float3(0.0, 0.0, 0.0);
            float r = 0.0;
            uint triangles = 0u;
            if (k < groupSize)
            {
                VgCluster cl = clusters[ci];
                tested += 1u;
                // Its group projects over the threshold (the leaf test); drawn when the finer group it
                // was simplified from projects under it (or it is full detail).
                selected = true;
                if (cl.lodError > 0.0)
                {
                    float3 lc = mul(model, float4(cl.lodSphere.xyz, 1.0)).xyz;
                    selected = projectedError(lc, cl.lodSphere.w * o.scale, cl.lodError * o.scale) <= 1.0;
                }
                c = mul(model, float4(cl.cullSphere.xyz, 1.0)).xyz;
                r = cl.cullSphere.w * o.scale;
                triangles = vgTriangles(cl);
            }
            // Views: bit 0 main, 1 retry, 2..5 cascades, 6.. local views.
            uint views = 0u;
            uint tv = traversal();
            if (selected && tv > 0u)
            {
                if (shadows && inCascade(c, r, tv - 1u)) views |= 4u << (tv - 1u);
            }
            else if (selected)
            {
                if (inMainView(c, r))
                {
                    bool hidden = occlusion && occluded(c, r, cull.historyViewProj, hizHistory, cull.hiz.xy, uint(cull.hiz.w));
                    views |= hidden ? 2u : 1u;
                }
                if (shadows)
                {
                    for (uint v = 0u; v < cull.layout2.w; ++v)
                    {
                        if (inLocalView(c, r, v)) views |= 64u << v;
                    }
                }
            }
            uint retrySlot = waveAllocate(kStRetry, (views >> 1) & 1u);
            if ((views & 2u) != 0u)
            {
                if (retrySlot < cull.layout2.y)
                {
                    uint at = cull.layout2.x + retrySlot * 2u;
                    work[at] = object;
                    work[at + 1u] = ci;
                }
                else
                {
                    views |= 1u;  // no room to wait for phase 2: drawn now (never a hole)
                    t.dropped += 1u;
                }
            }
            uint drawViews = views & ~2u;
            uint slot = waveAllocate(kStVisible, countbits(drawViews));
            if ((drawViews & 1u) != 0u) writeVisible(slot++, object, ci, mainSet(kSetMainPhase1, o, c, r), triangles, t);
            for (uint b = 2u; b < 6u + cull.layout2.w; ++b)
            {
                if ((drawViews & (1u << b)) == 0u) continue;
                uint set = b < 6u ? kSetCascade0 + (b - 2u) : cull.layout2.z + (b - 6u);
                writeVisible(slot++, object, ci, set, triangles, t);
            }
        }
    }
    waveAdd(kStTested, tested);
    tallyFlush(t);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void vgRetry(uint3 id : SV_DispatchThreadID)
{
    uint count = min(work[kStRetry], cull.layout2.y);
    Tally t = tallyZero();
    uint rounds = (count + kLoopThreads - 1u) / kLoopThreads;
    for (uint round = 0u; round < rounds; ++round)
    {
        uint i = id.x + round * kLoopThreads;
        uint object = 0u, ci = 0u, triangles = 0u, set = kSetMainPhase2;
        bool visible = false;
        if (i < count)
        {
            uint at = cull.layout2.x + i * 2u;
            object = work[at];
            ci = work[at + 1u];
            VgObject o = objects[object];
            VgCluster cl = clusters[ci];
            float4x4 model = instances[o.instance].model;
            float3 c = mul(model, float4(cl.cullSphere.xyz, 1.0)).xyz;
            float r = cl.cullSphere.w * o.scale;
            visible = !occluded(c, r, cull.viewProj, hizCurrent, cull.hiz.xy, uint(cull.hiz.z));
            triangles = vgTriangles(cl);
            set = mainSet(kSetMainPhase2, o, c, r);
        }
        uint slot = waveAllocate(kStVisible, visible ? 1u : 0u);
        if (visible) writeVisible(slot, object, ci, set, triangles, t);
    }
    tallyFlush(t);
}

groupshared uint gsSums[256];

// One group of 256 threads: bins [first, first + count) get consecutive ranges of the draw entries,
// starting at 0 (phase 1: every set) or after the entries so far (phase 2: one call per set it
// adds to). Draw bins get DrawIndirectArgs (384 vertices per cluster); the software rasterizer's
// bins get dispatch arguments (one group per cluster), their first entry in the fourth uint.
[shader("compute")]
[numthreads(256, 1, 1)]
void vgScan(uint3 tid : SV_GroupThreadID)
{
    uint first = stepData.step.z;
    uint n = stepData.step.w;
    bool phase2 = stepData.step.y == 2u;
    uint base = phase2 ? work[kStTotal] : 0u;
    uint per = (n + 255u) / 256u;
    uint begin = min(tid.x * per, n);
    uint end = min(begin + per, n);
    uint sum = 0u;
    for (uint b = begin; b < end; ++b) sum += work[cull.layout0.x + first + b];
    gsSums[tid.x] = sum;
    GroupMemoryBarrierWithGroupSync();
    // Exclusive prefix over the 256 partial sums (Hillis-Steele on an inclusive copy).
    for (uint offset = 1u; offset < 256u; offset <<= 1u)
    {
        uint v = tid.x >= offset ? gsSums[tid.x - offset] : 0u;
        GroupMemoryBarrierWithGroupSync();
        gsSums[tid.x] += v;
        GroupMemoryBarrierWithGroupSync();
    }
    uint running = base + gsSums[tid.x] - sum;
    for (uint b = begin; b < end; ++b)
    {
        uint bin = first + b;
        uint c = work[cull.layout0.x + bin];
        bool soft = bin / cull.counts.y >= kSetSoft1;
        // Software bins: at most kSoftGroups groups, which loop up to the bin's scatter cursor (its end).
        args[bin * 4u] = soft ? min(c, kSoftGroups) : kVgClusterVertices;
        args[bin * 4u + 1u] = soft ? 1u : c;
        args[bin * 4u + 2u] = soft ? 1u : 0u;
        args[bin * 4u + 3u] = running;
        work[cull.layout0.y + bin] = running;
        running += c;
    }
    if (tid.x == 255u)
    {
        if (phase2)
        {
            work[kStTotal] = running;
        }
        else
        {
            work[kStTotalP1] = running;
            work[kStTotal] = running;
            work[kStVisibleP1] = min(work[kStVisible], cull.layout1.w);
        }
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void vgScatter(uint3 id : SV_DispatchThreadID)
{
    bool phase2 = stepData.step.y == 2u;
    uint begin = phase2 ? work[kStVisibleP1] : 0u;
    uint end = phase2 ? min(work[kStVisible], cull.layout1.w) : work[kStVisibleP1];
    for (uint i = begin + id.x; i < end; i += kLoopThreads)
    {
        uint at = cull.layout1.z + i * 4u;
        uint object = work[at];
        uint cluster = work[at + 1u];
        uint bin = work[at + 2u];
        uint slot;
        InterlockedAdd(work[cull.layout0.y + bin], 1u, slot);
        entries[slot * kVgEntryUints] = objects[object].instance;
        entries[slot * kVgEntryUints + 1u] = cluster;
        entries[slot * kVgEntryUints + 2u] = objects[object].batch;
    }
}
