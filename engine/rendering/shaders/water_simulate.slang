// Terrain water: the GPU copy of the shallow-water grid (README "Terrain water"), run by the
// WaterRenderer before the shadows each frame the simulation stepped.
//
//   waterUpload       unpacks the texels the CPU packed this frame (a window around the camera and
//                     a band of rows that sweeps the rest of the grid) into the raw grid (RG32F:
//                     bed, depth), the flow (RGBA16F: velocity x, z, depth, wetness) and the
//                     wetness buffer the terrain darkens its ground with.
//   waterSurface      the surface the mesh follows (RGBA32F, premultiplied by coverage: x surface
//                     height x coverage, y coverage, z bed, w depth x coverage). Wet texels: their
//                     own surface. Dry texels next to wet ones take their neighbours' mean level
//                     (coverage 1), so the surface runs on flat under the ground and the shoreline
//                     is where the terrain cuts it (no staircase of cells, no z-fighting). The rest
//                     is dry (coverage 0).
//   waterSurfaceMip   one coarser level of that texture: the average of four texels (the coverage-
//                     weighted surface: a level stays a level where only part of the block is wet).
//                     Far vertices, spread wider than a texel, sample the level that matches their
//                     spacing, so the water reaches the shore at every distance.
//   waterFoam         foam carried by the flow (semi-Lagrangian advection, decaying), fed by fast
//                     and converging flow, steep rapids and the whirlpools' cores. A float per
//                     texel, two buffers in turn.
//
// Bindings, one layout for every kernel (the storage-texture rule: sampled textures t0..t2, then
// the storage textures u3..u5 in declaration order): b0 WaterGridParams; t0 raw, t1 flow, t2
// surface (waterSurfaceMip: the finer level); u3 raw, u4 flow, u5 surface (waterSurfaceMip: the
// level written); storage 8 the packed texels (uint4: bed bits, depth bits, half2 velocity,
// wetness bits), 10 the wetness (RW float), 11 last frame's foam, 12 the foam written (one float
// per texel, row-major: the surface shader's texture slots are all taken); s0 linear clamp.

#include "include/common.slang"

struct WaterGridParams
{
    uint4 rect;        // x0, y0, width, height (texels) of the region this dispatch covers
    uint4 size;        // texture width, height (this level), row pitch, w (waterSurface) bed cap bits / (mips) finer height
    float4 grid;       // x min depth (m), y texel size (m), z dt (s), w foam decay per second
    float4 origin;     // xy world xz of texel (0, 0)'s corner, z flow foam, w reset (1)
    float4 vortex[16]; // xy centre (world xz), z circulation (m^2/s), w core radius (m)
    uint4 counts;      // x vortex count
};

[[vk::binding(0)]] ConstantBuffer<WaterGridParams> params : register(b0);
[[vk::binding(16)]] Texture2D<float2> rawIn : register(t0);
[[vk::binding(17)]] Texture2D<float4> flowIn : register(t1);
[[vk::binding(18)]] Texture2D<float4> surfaceIn : register(t2);
[[vk::binding(51)]] RWTexture2D<float2> rawOut : register(u3);
[[vk::binding(52)]] RWTexture2D<float4> flowOut : register(u4);
[[vk::binding(53)]] RWTexture2D<float4> surfaceOut : register(u5);
[[vk::binding(75)]] StructuredBuffer<float> foamIn : register(t11, space1);
[[vk::binding(76)]] RWStructuredBuffer<float> foamOut : register(u12, space1);
[[vk::binding(72)]] StructuredBuffer<uint4> uploadData : register(t8, space1);
[[vk::binding(74)]] RWStructuredBuffer<float> wetnessOut : register(u10, space1);
[[vk::binding(32)]] SamplerState gridClamp : register(s0);

// ---- waterUpload --------------------------------------------------------------------------------


[shader("compute")]
[numthreads(8, 8, 1)]
void waterUpload(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= params.rect.z || id.y >= params.rect.w) return;
    uint2 t = params.rect.xy + id.xy;
    uint4 p = uploadData[id.y * params.rect.z + id.x];
    float bed = asfloat(p.x);
    float depth = asfloat(p.y);
    float2 velocity = float2(f16tof32(p.z & 0xFFFFu), f16tof32(p.z >> 16));
    float wetness = asfloat(p.w);
    rawOut[t] = float2(bed, depth);
    flowOut[t] = float4(velocity, depth, wetness);
    wetnessOut[t.y * params.size.z + t.x] = wetness;
}

// ---- waterSurface -------------------------------------------------------------------------------


float2 rawAt(int2 t)
{
    return rawIn.Load(int3(clamp(t, int2(0, 0), int2(params.size.xy) - 1), 0));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void waterSurface(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= params.rect.z || id.y >= params.rect.w) return;
    int2 t = int2(params.rect.xy + id.xy);
    if (any(t >= int2(params.size.xy))) return;
    float minDepth = params.grid.x;
    float2 c = rawAt(t);
    float surface = 0.0, coverage = 0.0, depth = 0.0;
    if (c.y > minDepth)
    {
        surface = c.x + c.y;
        coverage = 1.0;
        depth = c.y;
    }
    else
    {
        float sum = 0.0, n = 0.0;
        [unroll]
        for (int j = -1; j <= 1; ++j)
        {
            [unroll]
            for (int i = -1; i <= 1; ++i)
            {
                float2 o = rawAt(t + int2(i, j));
                if (o.y > minDepth)
                {
                    sum += o.x + o.y;
                    n += 1.0;
                }
            }
        }
        if (n > 0.0)
        {
            surface = sum / n;
            coverage = 1.0;
        }
    }
    // The bed, capped a little above the highest water (cells outside every terrain carry a
    // 30 km bed: dry vertices sink below min(bed, level) and must not reach it).
    surfaceOut[t] = float4(surface * coverage, coverage, min(c.x, asfloat(params.size.w)), depth * coverage);
}

// ---- waterSurfaceMip ----------------------------------------------------------------------------


[shader("compute")]
[numthreads(8, 8, 1)]
void waterSurfaceMip(uint3 id : SV_DispatchThreadID)
{
    int2 t = int2(id.xy);
    if (any(t >= int2(params.size.xy))) return;
    int2 last = int2(params.size.zw) - 1;  // the finer level's last texel
    float4 sum = 0.0;
    [unroll]
    for (int j = 0; j < 2; ++j)
    {
        [unroll]
        for (int i = 0; i < 2; ++i) sum += surfaceIn.Load(int3(min(t * 2 + int2(i, j), last), 0));
    }
    surfaceOut[t] = sum * 0.25;
}

// ---- waterFoam ----------------------------------------------------------------------------------


// The whirlpools' swirl at world xz (as ShallowWater::vortex_velocity, without the clamp).
float2 vortexVelocity(float2 xz, out float core)
{
    float2 v = 0.0;
    core = 0.0;
    uint n = min(params.counts.x, 16u);
    for (uint k = 0u; k < n; ++k)
    {
        float4 w = params.vortex[k];
        float2 rel = xz - w.xy;
        float r = length(rel);
        if (r < 1e-3) continue;
        float rc = max(w.w, 0.1);
        float speed = r < rc ? w.z * r / (2.0 * PI * rc * rc) : w.z / (2.0 * PI * r);
        v += float2(rel.y, -rel.x) / r * min(speed, 25.0);
        core = max(core, (1.0 - smoothstep(rc * 3.0, rc * 8.0, r)) * saturate(abs(w.z) / 20.0));
    }
    return v;
}

// Last frame's foam at texel position p (bilinear between texel centres).
float foamAt(float2 p)
{
    int2 last = int2(params.size.xy) - 1;
    int2 i0 = clamp(int2(floor(p)), int2(0, 0), last);
    int2 i1 = min(i0 + 1, last);
    float2 f = saturate(p - floor(p));
    uint w = params.size.x;
    float a = foamIn[uint(i0.y) * w + uint(i0.x)], b = foamIn[uint(i0.y) * w + uint(i1.x)];
    float c = foamIn[uint(i1.y) * w + uint(i0.x)], d = foamIn[uint(i1.y) * w + uint(i1.x)];
    return lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y);
}

float surfaceHeight(int2 t)
{
    float4 s = surfaceIn.Load(int3(clamp(t, int2(0, 0), int2(params.size.xy) - 1), 0));
    return s.y > 1e-3 ? s.x / s.y : 0.0;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void waterFoam(uint3 id : SV_DispatchThreadID)
{
    int2 t = int2(id.xy);
    if (any(t >= int2(params.size.xy))) return;
    uint index = uint(t.y) * params.size.x + uint(t.x);
    if (params.origin.w != 0.0)
    {
        foamOut[index] = 0.0;
        return;
    }
    float2 texel = 1.0 / float2(params.size.xy);
    float2 uv = (float2(t) + 0.5) * texel;
    float cell = params.grid.y;
    float dt = params.grid.z;
    float2 xz = params.origin.xy + (float2(t) + 0.5) * cell;
    float4 f = flowIn.Load(int3(t, 0));
    if (f.z <= params.grid.x)
    {
        foamOut[index] = 0.0;
        return;
    }
    float core;
    float2 velocity = f.xy + vortexVelocity(xz, core);
    // Back along the flow (semi-Lagrangian): where this texel's water was dt ago.
    float2 back = uv - velocity * (dt / cell) * texel;
    float foam = foamAt(back * float2(params.size.xy) - 0.5) * exp(-params.grid.w * dt);
    // Sources: fast water, converging flow (foam lines gather), steep rapids. None around the
    // whirlpools' cores (the drain's inflow converges everywhere there and would fill the funnel
    // with white): the surface shader draws their spiral streaks.
    float speed = length(f.xy);
    float4 l = flowIn.Load(int3(max(t - int2(1, 0), 0), 0)), r = flowIn.Load(int3(min(t + int2(1, 0), int2(params.size.xy) - 1), 0));
    float4 d = flowIn.Load(int3(max(t - int2(0, 1), 0), 0)), u = flowIn.Load(int3(min(t + int2(0, 1), int2(params.size.xy) - 1), 0));
    float divergence = (r.x - l.x + u.y - d.y) / (2.0 * cell);
    float2 slope = float2(surfaceHeight(t + int2(1, 0)) - surfaceHeight(t - int2(1, 0)),
                          surfaceHeight(t + int2(0, 1)) - surfaceHeight(t - int2(0, 1))) / (2.0 * cell);
    float steep = saturate((length(slope) - 0.04) * 6.0);
    float fast = saturate((speed - 1.2) / 3.5);
    float converge = saturate(-divergence * 1.5);
    float shallowFast = saturate(speed / max(sqrt(9.81 * max(f.z, 0.01)), 0.1) - 0.8);  // supercritical flow breaks
    float source = params.origin.z * saturate(fast * 0.6 + converge * 0.5 + steep + shallowFast * 0.5) * (1.0 - core);
    foam = saturate(max(foam, source * min(dt * 6.0, 1.0)) + source * dt * 0.5);
    foamOut[index] = foam;
}
