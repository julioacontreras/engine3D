// Particle fluid simulation (Phase 9d; README "Fluid"): position-based fluids on the GPU, the
// same steps as the CPU reference (simulation/FluidSolver.cpp). Every kernel is its own compute
// pass (dependent dispatches); the per-particle kernels are dispatched indirectly with the live
// count, so the CPU never reads it.
//
// Per frame: fluidBegin. Per fixed step: fluidSpawnArgs, fluidSpawn. Per substep:
//   fluidPredict      gravity, impulses, predicted position, collisions, drains; the counting
//                     sort's per-cell counts (removed particles go to the extra last cell)
//   fluidScanBlocks / fluidScanSums / fluidScanAdd   exclusive prefix sum of the counts: starts
//   fluidReorder      particles and predictions into cell order (the other array)
//   fluidCount        live count = start of the removed cell; dispatch and draw arguments
//   fluidNeighbours   each particle's neighbour list, and the first iteration's lambda
//   fluidDelta, fluidLambda (x iterations)   density constraint (Jacobi), collisions
//   fluidVorticity    velocity from the positions (kept for fluidFinish), its curl
//   fluidFinish       vorticity confinement, XSPH viscosity, foam, positions committed; in the
//                     frame's last substep also the surface's ellipsoids (writeAnisotropy)
// After the last step: fluidStats, fluidColumns, fluidOccupancy (the frame's readback slot).
//
// Bindings: b0 FluidSimParams; t0 ground heights (R32F); storage 8 work (float4, RW),
// 9 grid (uint, RW), 10 input (float4), 11 statistics (uint, RW, CPU-readable).

#include "include/fluid_common.slang"

[[vk::binding(0)]] ConstantBuffer<FluidSimParams> sim : register(b0);
[[vk::binding(16)]] Texture2D<float> groundHeights : register(t0);
[[vk::binding(72)]] RWStructuredBuffer<float4> work : register(u8, space1);
[[vk::binding(73)]] RWStructuredBuffer<uint> grid : register(u9, space1);
[[vk::binding(74)]] StructuredBuffer<float4> input : register(t10, space1);
[[vk::binding(75)]] RWStructuredBuffer<uint> stats : register(u11, space1);

uint alive() { return grid[kStateAlive]; }
float radius() { return sim.domainMin.w; }

// Particle array a (structure of arrays: capacity float4 each): x at a + i, v at a + capacity + i,
// p at a + 2 capacity + i.
uint capacity() { return sim.counts.x; }
float4 particleX(uint array, uint i) { return work[array + i]; }
float4 particleV(uint array, uint i) { return work[array + capacity() + i]; }
float4 particleP(uint array, uint i) { return work[array + 2u * capacity() + i]; }

int3 cellCoord(float3 p)
{
    int3 c = int3(floor((p - sim.gridOrigin.xyz) / sim.gridOrigin.w));
    return clamp(c, int3(0, 0, 0), int3(sim.gridDims.xyz) - 1);
}

uint cellIndex(int3 c) { return (uint(c.z) * sim.gridDims.y + uint(c.y)) * sim.gridDims.x + uint(c.x); }
uint cellStart(uint c) { return grid[sim.grid.y + c]; }

float groundHeight(float2 xz)
{
    float n = sim.ground.w;
    float2 f = clamp((xz - sim.ground.xy) / sim.ground.z, 0.0, n - 1.0);
    int2 i = min(int2(f), int2(int(n) - 2, int(n) - 2));
    float2 t = f - float2(i);
    float h00 = groundHeights.Load(int3(i, 0));
    float h10 = groundHeights.Load(int3(i + int2(1, 0), 0));
    float h01 = groundHeights.Load(int3(i + int2(0, 1), 0));
    float h11 = groundHeights.Load(int3(i + int2(1, 1), 0));
    return lerp(lerp(h00, h10, t.x), lerp(h01, h11, t.x), t.y);
}

void addBodyImpulse(uint shape, float3 push)
{
    // The particle gains push / dt of velocity; the body receives the opposite momentum.
    float3 j = -push * (sim.step.z * sim.step.w / sim.step.x) * kImpulseScale;
    int3 q = int3(clamp(j, -1e6, 1e6));
    uint base = kStateBodies + shape * 4u;
    InterlockedAdd(grid[base + 0u], asuint(q.x));
    InterlockedAdd(grid[base + 1u], asuint(q.y));
    InterlockedAdd(grid[base + 2u], asuint(q.z));
}

// Collisions of a predicted position (FluidSolver::collide). False: the particle is removed.
bool collide(inout float3 x, float3 previous, bool coupling)
{
    float r = radius();
    float mu = sim.step.y;
    float dt = sim.step.x;
    if (sim.domainMax.w != 0.0)
    {
        if (any(x < sim.domainMin.xyz) || any(x > sim.domainMax.xyz)) return false;
    }
    else
    {
        [unroll]
        for (uint a = 0u; a < 3u; ++a)
        {
            float c = clamp(x[a], sim.domainMin[a] + r, sim.domainMax[a] - r);
            if (c != x[a])
            {
                x[a] = c;
                [unroll]
                for (uint b = 0u; b < 3u; ++b)
                {
                    if (b != a) x[b] = previous[b] + (x[b] - previous[b]) * (1.0 - mu);
                }
            }
        }
    }
    if (sim.ground.w > 0.0)
    {
        float g = groundHeight(x.xz) + r;
        if (x.y < g)
        {
            x.y = g;
            x.xz = previous.xz + (x.xz - previous.xz) * (1.0 - mu);
        }
    }
    for (uint s = 0u; s < sim.counts.y; ++s)
    {
        uint o = sim.input.x + s * 5u;
        // s4.w: the shape's bounding radius (FluidRenderer::prepare); far particles skip it.
        float4 s0 = input[o], s4 = input[o + 4u];
        float3 dp = x - s0.xyz;
        float reach = s4.w + r;
        if (dot(dp, dp) >= reach * reach) continue;
        float4 s1 = input[o + 1u], s2 = input[o + 2u];
        float3 n;
        float d = shapeDistance(s0, s1, s2, x, n) - r;
        if (d >= 0.0) continue;
        float3 push = -n * d;
        x += push;
        float4 s3 = input[o + 3u];
        float3 surfaceV = s3.xyz + cross(s4.xyz, x - s0.xyz);
        float3 rel = (x - previous) - surfaceV * dt;
        float3 t = rel - n * dot(n, rel);
        x -= t * mu;
        if (coupling && asuint(s2.w) != 0u) addBodyImpulse(s, push);
    }
    for (uint k = 0u; k < sim.spawn.z; ++k)
    {
        float4 lo = input[sim.input.w + 2u * k], hi = input[sim.input.w + 2u * k + 1u];
        if (lo.w != 0.0 && all(x >= lo.xyz) && all(x <= hi.xyz)) return false;
    }
    return true;
}

// ---- Frame and step -------------------------------------------------------------------------

[shader("compute")]
[numthreads(64, 1, 1)]
void fluidBegin(uint3 id : SV_DispatchThreadID)
{
    uint i = id.x;
    if (i == 0u)
    {
        if (sim.spawn.w != 0u) grid[kStateAlive] = 0u;
        grid[kStateSpray] = 0u;
        grid[kStateTop] = 0u;
    }
    if (i < 64u)
    {
        uint base = kStateBodies + i * 4u;
        grid[base] = 0u;
        grid[base + 1u] = 0u;
        grid[base + 2u] = 0u;
        grid[base + 3u] = 0u;
    }
}

void writeArguments(uint n)
{
    grid[kStateDispatch] = max((n + kFluidGroup - 1u) / kFluidGroup, 1u);
    grid[kStateDispatch + 1u] = 1u;
    grid[kStateDispatch + 2u] = 1u;
    grid[kStateDraw] = 6u;
    grid[kStateDraw + 1u] = n;
    grid[kStateDraw + 2u] = 0u;
    grid[kStateDraw + 3u] = 0u;
    grid[kStateDraw + 4u] = 0u;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void fluidSpawnArgs(uint3 id : SV_DispatchThreadID)
{
    uint n = alive();
    uint wanted = sim.spawn.y;
    uint added = min(wanted, sim.counts.x - min(n, sim.counts.x));
    grid[kStateSpawnBase] = n;
    grid[kStateDropped] += wanted - added;
    grid[kStateAlive] = n + added;
    writeArguments(n + added);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void fluidSpawn(uint3 id : SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= sim.spawn.y) return;
    uint slot = grid[kStateSpawnBase] + i;
    if (slot >= alive()) return;
    // The batch holding particle i (this step's batches, in order of their first particle, which
    // the renderer made relative to the step).
    uint b = 0u;
    for (uint k = 0u; k < sim.spawn.x; ++k)
    {
        uint4 c = asuint(input[sim.input.y + 4u * k + 2u]);
        if (c.w <= i) b = k;
    }
    float4 a = input[sim.input.y + 4u * b];
    float4 bv = input[sim.input.y + 4u * b + 1u];
    uint4 c = asuint(input[sim.input.y + 4u * b + 2u]);
    uint j = i - c.w;
    float3 x;
    uint h = fluidHash(slot * 9781u + j * 6271u + c.w);
    float3 jitter = (float3(h & 1023u, (h >> 10) & 1023u, (h >> 20) & 1023u) / 1023.0 - 0.5) * (radius() * 0.02);
    if (bv.w < 0.5)
    {
        uint3 l = uint3(j % c.x, (j / c.x) % c.y, j / (c.x * c.y));
        x = a.xyz + float3(l) * a.w + jitter;
    }
    else
    {
        float3 dir = normalize(bv.xyz);
        float3 up = abs(dir.y) < 0.9 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
        float3 u = normalize(cross(up, dir));
        float3 v = cross(dir, u);
        float2 q = discPoint(j, c.x) * a.w;
        x = a.xyz + u * q.x + v * q.y + jitter;
    }
    uint o = sim.work.x + slot;
    work[o] = float4(x, 0.0);
    work[o + capacity()] = float4(bv.xyz, 1.0);
    work[o + 2u * capacity()] = float4(x, 0.0);
}

// ---- Substep ----------------------------------------------------------------------------------

[shader("compute")]
[numthreads(128, 1, 1)]
void fluidPredict(uint3 id : SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= alive()) return;
    float4 xi = particleX(sim.work.x, i);
    float4 vi = particleV(sim.work.x, i);
    float dt = sim.step.x;
    float3 v = vi.xyz + sim.gravity.xyz * dt;
    for (uint k = 0u; k < sim.counts.z; ++k)
    {
        float4 cr = input[sim.input.z + 2u * k];
        float4 dv = input[sim.input.z + 2u * k + 1u];
        float d = length(xi.xyz - cr.xyz);
        if (d < cr.w) v += dv.xyz * (1.0 - d / cr.w);
    }
    float speed = length(v);
    if (speed > sim.gravity.w) v *= sim.gravity.w / speed;
    if ((sim.counts.w & 1u) != 0u) work[sim.work.x + 2u * capacity() + i] = float4(xi.xyz, 0.0);
    work[sim.work.x + capacity() + i] = float4(v, vi.w);
    float3 x = xi.xyz + v * dt;
    bool keep = all(isfinite(x)) && collide(x, xi.xyz, true);
    work[sim.work.z + i] = float4(x, 0.0);
    uint cell = keep ? cellIndex(cellCoord(x)) : sim.gridDims.w;
    uint rank;
    InterlockedAdd(grid[sim.grid.x + cell], 1u, rank);
    grid[sim.grid.w + 2u * i] = cell;
    grid[sim.grid.w + 2u * i + 1u] = rank;
}

// Exclusive prefix sum of the cell counts (cells + 1 entries: the last holds removed particles)
// in blocks of 1024 (512 threads, two elements each), the block sums in one group, then the add.
groupshared uint scanShared[1024];

void scanGroup(uint t)
{
    // Blelloch scan of scanShared (1024 elements) by 512 threads.
    uint offset = 1u;
    for (uint d = 512u; d > 0u; d >>= 1)
    {
        GroupMemoryBarrierWithGroupSync();
        if (t < d)
        {
            uint ai = offset * (2u * t + 1u) - 1u;
            uint bi = offset * (2u * t + 2u) - 1u;
            scanShared[bi] += scanShared[ai];
        }
        offset <<= 1;
    }
    GroupMemoryBarrierWithGroupSync();
    if (t == 0u) scanShared[1023] = 0u;
    for (uint d = 1u; d < 1024u; d <<= 1)
    {
        offset >>= 1;
        GroupMemoryBarrierWithGroupSync();
        if (t < d)
        {
            uint ai = offset * (2u * t + 1u) - 1u;
            uint bi = offset * (2u * t + 2u) - 1u;
            uint tmp = scanShared[ai];
            scanShared[ai] = scanShared[bi];
            scanShared[bi] += tmp;
        }
    }
    GroupMemoryBarrierWithGroupSync();
}

[shader("compute")]
[numthreads(512, 1, 1)]
void fluidScanBlocks(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    uint t = tid.x;
    uint base = gid.x * 1024u;
    uint n = sim.scan.x;
    uint i0 = base + 2u * t, i1 = i0 + 1u;
    uint v0 = i0 < n ? grid[sim.grid.x + i0] : 0u;
    uint v1 = i1 < n ? grid[sim.grid.x + i1] : 0u;
    scanShared[2u * t] = v0;
    scanShared[2u * t + 1u] = v1;
    scanGroup(t);
    if (i0 < n)
    {
        grid[sim.grid.y + i0] = scanShared[2u * t];
        grid[sim.grid.x + i0] = 0u;  // ready for the next substep's counts
    }
    if (i1 < n)
    {
        grid[sim.grid.y + i1] = scanShared[2u * t + 1u];
        grid[sim.grid.x + i1] = 0u;
    }
    if (t == 511u) grid[sim.grid.z + gid.x] = scanShared[1023] + v1;
}

[shader("compute")]
[numthreads(512, 1, 1)]
void fluidScanSums(uint3 tid : SV_GroupThreadID)
{
    uint t = tid.x;
    uint n = sim.scan.y;
    uint v0 = 2u * t < n ? grid[sim.grid.z + 2u * t] : 0u;
    uint v1 = 2u * t + 1u < n ? grid[sim.grid.z + 2u * t + 1u] : 0u;
    // Up to 2048 blocks: two passes of 1024 would be needed past 1024; kMaxCells keeps it below.
    scanShared[2u * t] = v0;
    scanShared[2u * t + 1u] = v1;
    scanGroup(t);
    if (2u * t < n) grid[sim.grid.z + 2u * t] = scanShared[2u * t];
    if (2u * t + 1u < n) grid[sim.grid.z + 2u * t + 1u] = scanShared[2u * t + 1u];
    // The total (cell_start[elements]): every particle, removed ones included.
    if (t == 511u) grid[sim.grid.y + sim.scan.x] = scanShared[1023] + v1;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void fluidScanAdd(uint3 id : SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= sim.scan.x) return;
    grid[sim.grid.y + i] += grid[sim.grid.z + i / 1024u];
}

[shader("compute")]
[numthreads(128, 1, 1)]
void fluidReorder(uint3 id : SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= alive()) return;
    uint cell = grid[sim.grid.w + 2u * i];
    if (cell >= sim.gridDims.w) return;
    uint dst = cellStart(cell) + grid[sim.grid.w + 2u * i + 1u];
    uint s = sim.work.x + i, d = sim.work.y + dst, n = capacity();
    work[d] = work[s];
    work[d + n] = work[s + n];
    work[d + 2u * n] = work[s + 2u * n];
    work[sim.work.w + dst] = work[sim.work.z + i];
}

[shader("compute")]
[numthreads(1, 1, 1)]
void fluidCount(uint3 id : SV_DispatchThreadID)
{
    uint n = cellStart(sim.gridDims.w);
    grid[kStateAlive] = n;
    writeArguments(n);
}

// Each particle's neighbours within h, once per substep after the sort (Macklin and Mueller keep
// them for the substep): the density solve and the velocity passes read the list instead of
// scanning the 27 cells' ~200 candidates again.
// Lists in blocks of 32 particles (one SIMD group): entry k of particle i at
// (i / 32) x 32 x 48 + k x 32 + i % 32. The solve's reads stay coalesced (the 32 threads read 32
// consecutive words for each k, as with a fully transposed layout), and the search's writes of one
// SIMD group land in its own 6 KB block, which stays in cache until it is complete; fully
// transposed (k x capacity + i), every write went to a different cache line of a 24 MB array and
// the search cost about 5 ms at 126k particles instead of about 1.
uint neighbourBase(uint i) { return sim.scan.z + (i & ~31u) * kMaxNeighbours + (i & 31u); }

#define NEIGHBOURS(I, J)                                                                            \
    uint nn_ = grid[sim.scan.w + (I)];                                                             \
    uint nb_ = neighbourBase(I);                                                                   \
    for (uint k_ = 0u; k_ < nn_; ++k_)                                                             \
    {                                                                                              \
        uint J = grid[nb_ + k_ * 32u];

// Neighbour rows: the 3 x 3 rows of cells around p, each a contiguous range of sorted particles.
#define FOR_NEIGHBOURS(P, J)                                                                       \
    int3 nc_ = cellCoord(P);                                                                       \
    int x0_ = max(nc_.x - 1, 0), x1_ = min(nc_.x + 1, int(sim.gridDims.x) - 1);                    \
    for (int dz_ = -1; dz_ <= 1; ++dz_)                                                            \
    for (int dy_ = -1; dy_ <= 1; ++dy_)                                                            \
    {                                                                                              \
        int y_ = nc_.y + dy_, z_ = nc_.z + dz_;                                                     \
        if (y_ < 0 || z_ < 0 || y_ >= int(sim.gridDims.y) || z_ >= int(sim.gridDims.z)) continue;  \
        uint row_ = (uint(z_) * sim.gridDims.y + uint(y_)) * sim.gridDims.x;                       \
        uint end_ = cellStart(row_ + uint(x1_) + 1u);                                              \
        for (uint J = cellStart(row_ + uint(x0_)); J < end_; ++J)

#define END_NEIGHBOURS }

// Lambda of particle i: in the w of its prediction (the position correction reads both in one
// load per neighbour) and, with the density, in the lambda / density array.
void writeLambda(uint i, float rho, float3 gi, float g2)
{
    float c = max(rho - 1.0, sim.solver2.y);
    float lambda = -c / (dot(gi, gi) + g2 + sim.solver.z);
    work[sim.work.z + i].w = lambda;
    work[sim.work2.y + i] = float4(lambda, rho, 0.0, 0.0);
}

// The search keeps each thread's list in group memory and writes it out after the loop: a store to
// the grid buffer inside the loop (which also holds the cell starts the loop reads) kept the
// compiler from overlapping the candidates' loads with it, and the pass cost about 5 ms at 126k
// particles instead of under 1.

[shader("compute")]
[numthreads(128, 1, 1)]
void fluidNeighbours(uint3 id : SV_DispatchThreadID, uint3 tid : SV_GroupThreadID)
{
    uint i = id.x;
    uint t = tid.x;
    if (i >= alive()) return;
    float h2 = sim.solver.x * sim.solver.x;
    float3 xi = work[sim.work.z + i].xyz;
    // Blocks of 32 particles (neighbourBase): the threads of a SIMD group read consecutive words
    // (the list per particle, i x 48 + k, made every read of the solve a scattered one).
    uint base = neighbourBase(i);
    uint stride = 32u;
    uint c = 0u;
    // The first iteration's density and lambda come with the search (fluidLambda's sums over
    // the same neighbours): one pass over the particles less per substep.
    float h = sim.solver.x, invW0 = sim.solver.y;
    float rho = poly6(0.0, h);
    float3 gi = 0.0;
    float g2 = 0.0;
    FOR_NEIGHBOURS(xi, j)
    {
        if (j == i || c == kMaxNeighbours) continue;
        float3 r = xi - work[sim.work.z + j].xyz;
        float r2 = dot(r, r);
        if (r2 < h2)
        {
            grid[base + stride * c++] = j;
            rho += poly6(r2, h);
            float3 g = pairGradient(r, r2, i, j, h) * invW0;
            gi += g;
            g2 += dot(g, g);
        }
    }
    END_NEIGHBOURS
    grid[sim.scan.w + i] = c;
    writeLambda(i, rho * invW0, gi, g2);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void fluidLambda(uint3 id : SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= alive()) return;
    float h = sim.solver.x, h2 = h * h, invW0 = sim.solver.y;
    float3 xi = work[sim.work.z + i].xyz;
    float rho = poly6(0.0, h);
    float3 gi = 0.0;
    float g2 = 0.0;
    NEIGHBOURS(i, j)
        float3 r = xi - work[sim.work.z + j].xyz;
        float r2 = dot(r, r);
        if (r2 >= h2) continue;
        rho += poly6(r2, h);
        float3 g = pairGradient(r, r2, i, j, h) * invW0;
        gi += g;
        g2 += dot(g, g);
    }
    writeLambda(i, rho * invW0, gi, g2);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void fluidDelta(uint3 id : SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= alive()) return;
    float h = sim.solver.x, h2 = h * h;
    float4 pi = work[sim.work.z + i];
    float3 xi = pi.xyz;
    float li = pi.w;
    float3 d = 0.0;
    NEIGHBOURS(i, j)
        float4 pj = work[sim.work.z + j];
        float3 r = xi - pj.xyz;
        float r2 = dot(r, r);
        if (r2 >= h2) continue;
        float w = poly6(r2, h) / sim.solver2.x;
        float scorr = -sim.solver.w * (w * w) * (w * w);
        d += (li + pj.w + scorr) * pairGradient(r, r2, i, j, h);
    }
    float3 x = xi + d * sim.solver.y;
    // No body impulses here: the density solve pushes the same particles back against a body
    // every iteration; the momentum they give it is counted once, at the prediction.
    collide(x, particleX(sim.work.x, i).xyz, false);
    work[sim.work.w + i] = float4(x, 0.0);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void fluidVorticity(uint3 id : SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= alive()) return;
    float h = sim.solver.x;
    float invDt = 1.0 / sim.step.x;
    float3 xi = work[sim.work.z + i].xyz;
    float3 vi = (xi - particleX(sim.work.x, i).xyz) * invDt;
    float3 w = 0.0;
    NEIGHBOURS(i, j)
        float3 xj = work[sim.work.z + j].xyz;
        float3 r = xi - xj;
        float len = length(r);
        if (len >= h) continue;
        float3 vj = (xj - particleX(sim.work.x, j).xyz) * invDt;
        w += cross(vj - vi, -spikyGradient(r, len, h));
    }
    w *= sim.solver.y;
    work[sim.work2.x + i] = float4(w, length(w));
    // The velocity for fluidFinish, in the solve's spare prediction array (the finish pass
    // overwrites the particle array the velocities are computed from, so it must not read it).
    work[sim.work.w + i] = float4(vi, 0.0);
}

// ---- Anisotropic splats (once per frame, in the last substep's fluidFinish) -------------------
// simulation/FluidAnisotropy.cpp, the CPU reference: the weighted mean and covariance of each
// particle's neighbourhood (the last substep's lists, over the final positions), its eigen
// decomposition (cyclic Jacobi) and the drawn ellipsoid. Writes three float4 per particle at
// sim.work2.z: (axis 0, scale 0), (axis 1, scale 1), (offset of the drawn centre, scale 2);
// scale 0 = 0: a sphere (too few neighbours); scale 2 negative: inside the water (not drawn
// into the depth or the shadow).

void jacobiRotate(inout float3x3 a, inout float3x3 v, int p, int q)
{
    float apq = a[p][q];
    if (abs(apq) <= 1e-30) return;
    float theta = (a[q][q] - a[p][p]) / (2.0 * apq);
    float t = (theta >= 0.0 ? 1.0 : -1.0) / (abs(theta) + sqrt(theta * theta + 1.0));
    float c = 1.0 / sqrt(t * t + 1.0);
    float s = t * c;
    [unroll]
    for (int k = 0; k < 3; ++k)
    {
        float akp = a[k][p], akq = a[k][q];
        a[k][p] = c * akp - s * akq;
        a[k][q] = s * akp + c * akq;
    }
    [unroll]
    for (int k = 0; k < 3; ++k)
    {
        float apk = a[p][k], aqk = a[q][k];
        a[p][k] = c * apk - s * aqk;
        a[q][k] = s * apk + c * aqk;
    }
    [unroll]
    for (int k = 0; k < 3; ++k)
    {
        float vkp = v[k][p], vkq = v[k][q];
        v[k][p] = c * vkp - s * vkq;
        v[k][q] = s * vkp + c * vkq;
    }
}

float anisoWeight(float r, float h)
{
    float q = min(r / h, 1.0);
    return 1.0 - q * q * q;
}

// The ellipsoid of particle i from its neighbourhood's weighted sums (fluidFinish of the frame's
// last substep, which walks the same neighbours): with d = x_j - x_i and weights w_j (the particle
// itself: weight 1, d = 0), wsum = sum w, s1 = sum w d, s2 = sum w d d^T; the weighted mean is
// x_i + s1 / wsum and the covariance s2 / wsum - m m^T with m = s1 / wsum (FluidAnisotropy.cpp
// computes the same about the mean in two passes).
void writeAnisotropy(uint i, uint n, float wsum, float3 s1, float3x3 s2)
{
    float spacing = 2.0 * radius();
    float3 m = s1 / wsum;
    float3x3 c = s2 / wsum - float3x3(m.x * m, m.y * m, m.z * m);
    bool interior = n >= kInteriorNeighbours && length(m) < kInteriorOffset * spacing;
    float3 offset = kAnisoSmoothing * m;
    uint o = sim.work2.z + i, cap = capacity();
    if (n < kAnisoMinNeighbours)
    {
        work[o] = float4(1.0, 0.0, 0.0, 0.0);
        work[o + cap] = float4(0.0, 1.0, 0.0, 1.0);
        work[o + 2u * cap] = float4(offset, interior ? -1.0 : 1.0);
        return;
    }
    float3x3 v = float3x3(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
    for (uint sweep = 0u; sweep < kJacobiSweeps; ++sweep)
    {
        jacobiRotate(c, v, 0, 1);
        jacobiRotate(c, v, 0, 2);
        jacobiRotate(c, v, 1, 2);
    }
    // Descending eigenvalues with their vectors (v's columns).
    float3 e = float3(c[0][0], c[1][1], c[2][2]);
    float3 a0 = float3(v[0][0], v[1][0], v[2][0]);
    float3 a1 = float3(v[0][1], v[1][1], v[2][1]);
    float3 a2 = float3(v[0][2], v[1][2], v[2][2]);
    if (e.x < e.y) { e.xy = e.yx; float3 t = a0; a0 = a1; a1 = t; }
    if (e.y < e.z) { e.yz = e.zy; float3 t = a1; a1 = a2; a2 = t; }
    if (e.x < e.y) { e.xy = e.yx; float3 t = a0; a0 = a1; a1 = t; }
    float sv1 = max(e.x, 1e-12);
    float3 sv = float3(sv1, max(e.y, sv1 / kAnisoMaxRatio), max(e.z, sv1 / kAnisoMaxRatio));
    float3 scale = clamp(sv / pow(sv.x * sv.y * sv.z, 1.0 / 3.0), kAnisoMinScale, kAnisoMaxScale);
    work[o] = float4(a0, scale.x);
    work[o + cap] = float4(a1, scale.y);
    work[o + 2u * cap] = float4(offset, interior ? -scale.z : scale.z);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void fluidFinish(uint3 id : SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= alive()) return;
    float h = sim.solver.x, h2 = h * h, invW0 = sim.solver.y;
    float dt = sim.step.x, invDt = 1.0 / dt;
    float3 xi = work[sim.work.z + i].xyz;
    float4 x0 = particleX(sim.work.x, i);
    float3 vi = work[sim.work.w + i].xyz;
    float3 eta = 0.0, visc = 0.0;
    float trapped = 0.0;
    // The frame's last substep also gathers the anisotropy's sums (writeAnisotropy).
    bool aniso = (sim.counts.w & 4u) != 0u;
    float wsum = 1.0;
    float3 s1 = 0.0;
    float3x3 s2 = float3x3(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    NEIGHBOURS(i, j)
        float3 xj = work[sim.work.z + j].xyz;
        float3 r = xi - xj;
        float r2 = dot(r, r);
        if (r2 >= h2) continue;
        float len = sqrt(r2);
        eta += work[sim.work2.x + j].w * spikyGradient(r, len, h);
        float3 vij = work[sim.work.w + j].xyz - vi;
        visc += vij * poly6(r2, h);
        float vlen = length(vij);
        if (vlen > 1e-4 && len > 1e-6) trapped += vlen * (1.0 - dot(vij / vlen, -r / len)) * (1.0 - len / h);
        if (aniso)
        {
            float q = len / h;
            float w = 1.0 - q * q * q;
            float3 d = -r;
            wsum += w;
            s1 += w * d;
            s2 += w * float3x3(d.x * d, d.y * d, d.z * d);
        }
    }
    if (aniso) writeAnisotropy(i, nn_, wsum, s1, s2);
    float3 v = vi + visc * (sim.solver2.z * invW0);
    float etaLen = length(eta);
    float3 omega = work[sim.work2.x + i].xyz;
    float density = work[sim.work2.y + i].y;
    if (sim.solver2.w > 0.0 && etaLen > 1e-6)
    {
        float fade = saturate(density);
        float3 dv = cross(eta / etaLen, omega) * (sim.solver2.w * kVorticityScale * h * fade * fade * dt);
        float cap = 0.25 * length(v) + 1e-3;
        float dl = length(dv);
        if (dl > cap) dv *= cap / dl;
        v += dv;
    }
    float speed = length(v);
    if (speed > sim.gravity.w) v *= sim.gravity.w / speed;
    float gen = saturate((trapped - 2.0) / 6.0) * saturate((speed - 0.8) / 2.0);
    float foam = min(1.0, x0.w * sim.foam.x + gen * dt * sim.foam.y);
    uint o = sim.work.x + i;
    work[o] = float4(xi, foam);
    work[o + capacity()] = float4(v, density);
    if (density < sim.foam.z) InterlockedAdd(grid[kStateSpray], 1u);
    InterlockedMax(grid[kStateTop], asuint(max(xi.y - sim.domainMin.y, 0.0)));
    // Water columns, once per frame (the last substep of the last step): the settled water's
    // surface height and mean velocity under each x / z cell, for the bodies that float.
    if ((sim.counts.w & 2u) != 0u && density >= kColumnDensity)
    {
        int3 c = cellCoord(xi);
        uint col = sim.columns.x + (uint(c.z) * sim.gridDims.x + uint(c.x)) * kColumnStride;
        InterlockedMax(grid[col], asuint(max(xi.y - sim.domainMin.y, 0.0)));
        InterlockedAdd(grid[col + 1u], 1u);
        int3 q = int3(clamp(v * kColumnVelScale, -1.0e5, 1.0e5));
        InterlockedAdd(grid[col + 2u], asuint(q.x));
        InterlockedAdd(grid[col + 3u], asuint(q.y));
        InterlockedAdd(grid[col + 4u], asuint(q.z));
    }
}

// The water per coarse cell into the readback slot (FluidFeedback::occupancy, for the buoyancy of
// floating bodies): particles per block of spawn.x^3 grid cells, from the last substep's counting
// sort (cell starts). This pass only: spawn.x = cells per block side, spawn.y = first uint of
// the occupancy in the statistics slot, spawn.z = blocks.
[shader("compute")]
[numthreads(64, 1, 1)]
void fluidOccupancy(uint3 id : SV_DispatchThreadID)
{
    uint b = id.x;
    if (b >= sim.spawn.z) return;
    uint k = sim.spawn.x;
    uint3 dims = (sim.gridDims.xyz + k - 1u) / k;
    uint3 bc = uint3(b % dims.x, (b / dims.x) % dims.y, b / (dims.x * dims.y));
    uint3 lo = bc * k;
    uint3 hi = min(lo + k, sim.gridDims.xyz);
    uint count = 0u;
    for (uint z = lo.z; z < hi.z; ++z)
    {
        for (uint y = lo.y; y < hi.y; ++y)
        {
            // A row of cells is a contiguous range of the sorted particles.
            uint row = (z * sim.gridDims.y + y) * sim.gridDims.x;
            count += cellStart(row + hi.x) - cellStart(row + lo.x);
        }
    }
    stats[sim.spawn.y + b] = count;
}

// The frame's water columns into the readback slot (after the statistics), and cleared for the
// next frame.
[shader("compute")]
[numthreads(64, 1, 1)]
void fluidColumns(uint3 id : SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= sim.columns.z * kColumnStride) return;
    stats[sim.columns.y + i] = grid[sim.columns.x + i];
    grid[sim.columns.x + i] = 0u;
}

// Counts and body impulses of this frame into the readback slot (fluid_render reads the
// particles; the CPU reads this 2-3 frames later).
[shader("compute")]
[numthreads(64, 1, 1)]
void fluidStats(uint3 id : SV_DispatchThreadID)
{
    uint i = id.x;
    if (i < 8u) stats[i] = grid[i];
    if (i < 64u)
    {
        uint b = kStateBodies + i * 4u;
        stats[b] = grid[b];
        stats[b + 1u] = grid[b + 1u];
        stats[b + 2u] = grid[b + 2u];
    }
}

// Tests and debugging (FluidRenderer::record_export): the live count, then per particle its
// position, foam, velocity and density, into the statistics binding (a Readback buffer).
[shader("compute")]
[numthreads(128, 1, 1)]
void fluidExport(uint3 id : SV_DispatchThreadID)
{
    uint i = id.x;
    uint n = alive();
    if (i == 0u) stats[0] = n;
    if (i >= n || i >= sim.counts.x) return;
    float4 x = particleX(sim.work.x, i);
    float4 v = particleV(sim.work.x, i);
    uint o = 4u + 8u * i;
    stats[o] = asuint(x.x);
    stats[o + 1u] = asuint(x.y);
    stats[o + 2u] = asuint(x.z);
    stats[o + 3u] = asuint(x.w);
    stats[o + 4u] = asuint(v.x);
    stats[o + 5u] = asuint(v.y);
    stats[o + 6u] = asuint(v.z);
    stats[o + 7u] = asuint(v.w);
}
