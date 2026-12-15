// Virtual geometry material resolve, tile classification (README "Virtual geometry", "Visibility
// buffer"): which 8 x 8 tiles of the visibility buffer hold pixels of each batch (one material), as
// one instanced draw of tile quads per batch in the forward pass (pbr.slang vertexResolveTile,
// fragmentResolve):
//
//   vgTileClear     zero the per-batch counts and the pair counter
//   vgTileClassify  one group of 32 threads per tile (two pixels each): the distinct batches of its
//                   pixels, found with wave operations (one wave per group on Apple GPUs and
//                   wider; narrower waves only repeat a pair, drawing a tile twice), each appended
//                   as a (tile, batch) pair and counted for its batch
//   vgTileScan      one group: per-batch prefix sums -> DrawIndirectArgs (6 vertices x tiles,
//                   first instance = the batch's first list slot) and the scatter cursors
//   vgTileScatter   every pair into its batch's range of the tile list
//
// Work buffer (RW uint): [0, b) counts, [b, 2b) cursors, 2b pairs, 2b + 1 dropped pairs, then the
// pairs (uint2) and the tile list (uint, vgPackTile), both of VgTileData.layout.z entries.
//
// Bindings: b0 VgTileData; t0 the visibility buffer (R32Uint); storage slots 8 work (RW), 9 draw
// entries, 10 draw arguments (RW, DrawIndirectArgs per batch).

#include "include/vgeo_common.slang"

struct VgTileData
{
    uint4 size;    // x width, y height, z tiles across, w batches
    uint4 layout;  // x pairs (uint offset), y tile list, z capacity (pairs = list entries), w 0
};

[[vk::binding(0)]] ConstantBuffer<VgTileData> tiles : register(b0);
[[vk::binding(16)]] Texture2D<uint> visibility : register(t0);
[[vk::binding(72)]] RWStructuredBuffer<uint> work : register(u8, space1);
[[vk::binding(73)]] StructuredBuffer<uint> entries : register(t9, space1);
[[vk::binding(74)]] RWStructuredBuffer<uint> args : register(u10, space1);

static const uint kNone = 0xFFFFFFFFu;
static const uint kLoopThreads = 256u * 64u;

uint batchCount() { return tiles.size.w; }
uint pairCounter() { return 2u * batchCount(); }

[shader("compute")]
[numthreads(64, 1, 1)]
void vgTileClear(uint3 id : SV_DispatchThreadID)
{
    uint n = 2u * batchCount() + 2u;
    for (uint i = id.x; i < n; i += kLoopThreads) work[i] = 0u;
}

uint pixelBatch(uint2 p)
{
    if (p.x >= tiles.size.x || p.y >= tiles.size.y) return kNone;
    uint id = visibility.Load(int3(int2(p), 0));
    if (id == 0u) return kNone;
    return entries[vgVisibilityEntry(id) * kVgEntryUints + 2u];
}

[shader("compute")]
[numthreads(32, 1, 1)]
void vgTileClassify(uint3 group : SV_GroupID, uint3 thread : SV_GroupThreadID)
{
    uint2 tile = group.xy;
    uint2 origin = tile * kVgTileSize;
    uint2 p = origin + uint2(thread.x & 7u, thread.x >> 3u);
    uint a = pixelBatch(p);
    uint b = pixelBatch(p + uint2(0u, 4u));
    // The smallest batch still pending in the wave, until none is left (uniform loop).
    for (;;)
    {
        uint m = WaveActiveMin(min(a, b));
        if (m == kNone) break;
        if (a == m) a = kNone;
        if (b == m) b = kNone;
        if (WaveIsFirstLane())
        {
            uint slot;
            InterlockedAdd(work[pairCounter()], 1u, slot);
            if (slot < tiles.layout.z)
            {
                work[tiles.layout.x + slot * 2u] = vgPackTile(tile, m);
                work[tiles.layout.x + slot * 2u + 1u] = m;
                InterlockedAdd(work[m], 1u);
            }
            else
            {
                InterlockedAdd(work[pairCounter() + 1u], 1u);
            }
        }
    }
}

groupshared uint gsSums[256];

[shader("compute")]
[numthreads(256, 1, 1)]
void vgTileScan(uint3 tid : SV_GroupThreadID)
{
    uint n = batchCount();
    uint per = (n + 255u) / 256u;
    uint begin = min(tid.x * per, n);
    uint end = min(begin + per, n);
    uint sum = 0u;
    for (uint b = begin; b < end; ++b) sum += work[b];
    gsSums[tid.x] = sum;
    GroupMemoryBarrierWithGroupSync();
    for (uint offset = 1u; offset < 256u; offset <<= 1u)
    {
        uint v = tid.x >= offset ? gsSums[tid.x - offset] : 0u;
        GroupMemoryBarrierWithGroupSync();
        gsSums[tid.x] += v;
        GroupMemoryBarrierWithGroupSync();
    }
    uint running = gsSums[tid.x] - sum;
    for (uint b = begin; b < end; ++b)
    {
        uint c = work[b];
        args[b * 4u] = 6u;
        args[b * 4u + 1u] = c;
        args[b * 4u + 2u] = 0u;
        args[b * 4u + 3u] = running;
        work[n + b] = running;
        running += c;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void vgTileScatter(uint3 id : SV_DispatchThreadID)
{
    uint count = min(work[pairCounter()], tiles.layout.z);
    for (uint i = id.x; i < count; i += kLoopThreads)
    {
        uint packed = work[tiles.layout.x + i * 2u];
        uint batch = work[tiles.layout.x + i * 2u + 1u];
        uint slot;
        InterlockedAdd(work[batchCount() + batch], 1u, slot);
        work[tiles.layout.y + slot] = packed;
    }
}
