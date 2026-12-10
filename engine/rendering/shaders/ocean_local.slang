// The ocean's local detail (README "Ocean", "Wakes, shores, caustics and light shafts"):
// three compute kernels the OceanRenderer runs before the waves each frame.
//
//   oceanWake      a wave-equation heightfield of 256 x 256 texels over 64 m around the camera
//                  (25 cm texels): the bodies and characters that move through the surface push
//                  it down (wakes behind boats, ripples around a wading character); the waves
//                  spread at a fixed speed, lose energy, and fade out at the border. The grid is
//                  world-aligned and scrolls with the camera by whole texels. Out: r height (m),
//                  g last frame's height, b foam (0..1).
//   oceanShore     the water depth over 1 km around the camera (4 m texels) from the terrain's
//                  heights: r smoothed depth (m, below the sea level), gb its gradient (the
//                  direction toward deeper water), a the depth at the texel's centre. Shore
//                  waves, breaking and the attenuation of the open-sea waves read it.
//   oceanCaustics  the light pattern the finest wave cascade focuses on a floor, over that
//                  cascade's tile (it repeats like the waves): the inverse of the Jacobian of
//                  the refracted-ray map p -> p - k D slope(p) at two depths (r 1.5 m, g 4 m),
//                  from last frame's derivatives (the finite differences of the slopes give the
//                  Hessian). Mipmapped by the renderer: deeper floors sample blurrier mips.
//
// Bindings: b0 OceanLocalParams; t0 the wake state of last frame, t1 terrain heights, t2 the
// wave derivatives array; u3 the output (RGBA16F); s0 linear clamp.

#include "include/common.slang"

struct OceanLocalParams
{
    float4 wakeOrigin;   // xy world xz of texel (0, 0)'s corner, z texel size (m), w dt (s)
    int4 wakeShift;      // xy texels the grid moved since last frame, z source count, w reset (1)
    float4 wakeParams;   // x Courant number (c dt / dx)^2, y damping per frame, z foam decay per frame, w push strength
    float4 shoreOrigin;  // xy world xz of texel (0, 0)'s corner, z texel size (m), w sea level (m)
    float4 terrain;      // xy terrain origin (world xz), z origin y, w spacing (m); 0 = no terrain
    float4 terrainSize;  // x samples per side, y size (m), zw unused
    float4 caustics;     // x tile size (m), y texel (m), z first depth (m), w second depth (m)
    float4 sources[64];  // 32 x { xyz position, w radius; xyz velocity, w strength }
};

[[vk::binding(0)]] ConstantBuffer<OceanLocalParams> params : register(b0);
[[vk::binding(16)]] Texture2D<float4> wakeIn : register(t0);
[[vk::binding(17)]] Texture2D<float> terrainHeights : register(t1);
[[vk::binding(18)]] Texture2DArray<float4> waveDerivatives : register(t2);
[[vk::binding(32)]] SamplerState localClamp : register(s0);
[[vk::binding(51)]] RWTexture2D<float4> localOut : register(u3);

static const int kLocalSize = 256;

float4 wakeLoad(int2 p)
{
    if (any(p < 0) || any(p >= kLocalSize)) return 0.0;
    return wakeIn.Load(int3(p, 0));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void oceanWake(uint3 id : SV_DispatchThreadID)
{
    int2 t = int2(id.xy);
    if (any(t >= kLocalSize)) return;
    if (params.wakeShift.w != 0)
    {
        localOut[t] = 0.0;
        return;
    }
    // Last frame's state at this world texel (the grid scrolled by whole texels).
    int2 p = t + params.wakeShift.xy;
    float4 c = wakeLoad(p);
    float h = c.r, hp = c.g;
    float hl = wakeLoad(p - int2(1, 0)).r, hr = wakeLoad(p + int2(1, 0)).r;
    float hd = wakeLoad(p - int2(0, 1)).r, hu = wakeLoad(p + int2(0, 1)).r;
    float laplacian = hl + hr + hd + hu - 4.0 * h;
    float hn = (2.0 * h - hp + params.wakeParams.x * laplacian) * params.wakeParams.y;
    float texel = params.wakeOrigin.z;
    float2 world = params.wakeOrigin.xy + (float2(t) + 0.5) * texel;
    float dt = params.wakeOrigin.w;
    float foam = c.b * params.wakeParams.z;
    uint count = min(uint(params.wakeShift.z), 32u);
    for (uint i = 0u; i < count; ++i)
    {
        float4 a = params.sources[i * 2u];
        float4 b = params.sources[i * 2u + 1u];
        float2 d = world - a.xz;
        float r = max(a.w, texel);
        float q = saturate(1.0 - dot(d, d) / (r * r));
        if (q <= 0.0) continue;
        q *= q;
        float speed = min(length(b.xz) + abs(b.y) * 0.5, 6.0);
        // The body pushes the water aside where it moves: a dip that travels with it, whose
        // edges spread as rings and, behind a fast body, as a V.
        hn -= q * b.w * speed * dt * params.wakeParams.w;
        foam = max(foam, q * saturate(speed * 0.2 - 0.1) * b.w * 0.6);
    }
    // Steep wake crests whiten.
    float2 slope = float2(hr - hl, hu - hd) / (2.0 * texel);
    foam = saturate(foam + saturate(length(slope) * 2.0 - 0.3) * dt * 2.0);
    // Open border: the last texels absorb what reaches them.
    int edge = min(min(t.x, t.y), min(kLocalSize - 1 - t.x, kLocalSize - 1 - t.y));
    float border = saturate(float(edge) / 10.0);
    hn = clamp(hn * border, -0.6, 0.6);
    localOut[t] = float4(hn, h * border, foam * border, 0.0);
}

float terrainHeightAt(float2 world)
{
    float spacing = params.terrain.w;
    float samples = params.terrainSize.x;
    float2 grid = (world - params.terrain.xy) / spacing;  // sample coordinates
    float2 uv = (grid + 0.5) / samples;
    return params.terrain.z + terrainHeights.SampleLevel(localClamp, uv, 0.0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void oceanShore(uint3 id : SV_DispatchThreadID)
{
    int2 t = int2(id.xy);
    if (any(t >= kLocalSize)) return;
    float texel = params.shoreOrigin.z;
    float2 world = params.shoreOrigin.xy + (float2(t) + 0.5) * texel;
    float sea = params.shoreOrigin.w;
    if (params.terrain.w <= 0.0)
    {
        localOut[t] = float4(1000.0, 0.0, 0.0, 1000.0);
        return;
    }
    // Outside the terrain's square: open sea.
    float2 local = world - params.terrain.xy;
    float size = params.terrainSize.y;
    float outside = max(max(-local.x, local.x - size), max(-local.y, local.y - size));
    if (outside > 0.0)
    {
        localOut[t] = float4(1000.0, 0.0, 0.0, 1000.0);
        return;
    }
    // A 5 x 5 least-squares fit over 1.5 texels: smooth depth and gradient (the shore waves'
    // direction and the slope that sets their travel time).
    float step = texel * 0.75;
    float sum = 0.0;
    float2 gradient = 0.0;
    float weight = 0.0;
    [unroll]
    for (int j = -2; j <= 2; ++j)
    {
        [unroll]
        for (int i = -2; i <= 2; ++i)
        {
            float2 o = float2(float(i), float(j)) * step;
            float depth = sea - terrainHeightAt(world + o);
            sum += depth;
            gradient += depth * o;
            weight += 1.0;
        }
    }
    float moment = 10.0 * step * step * 5.0;  // sum of o.x^2 over the 5 x 5 taps
    float centre = sea - terrainHeightAt(world);
    localOut[t] = float4(sum / weight, gradient / moment, centre);
}

float2 slopeAt(int2 p)
{
    int2 q = (p % kLocalSize + kLocalSize) % kLocalSize;
    float4 d = waveDerivatives.Load(int4(q, 2, 0));
    return d.xy / max(1.0 + d.zw, 0.25);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void oceanCaustics(uint3 id : SV_DispatchThreadID)
{
    int2 t = int2(id.xy);
    if (any(t >= kLocalSize)) return;
    float texel = params.caustics.y;
    float2 sx = (slopeAt(t + int2(1, 0)) - slopeAt(t - int2(1, 0))) / (2.0 * texel);
    float2 sz = (slopeAt(t + int2(0, 1)) - slopeAt(t - int2(0, 1))) / (2.0 * texel);
    // Refraction bends a vertical ray by about (1 - 1 / 1.33) x the slope.
    const float bend = 0.25;
    float2 result;
    [unroll]
    for (int k = 0; k < 2; ++k)
    {
        float depth = k == 0 ? params.caustics.z : params.caustics.w;
        float a = 1.0 - bend * depth * sx.x;
        float b = -bend * depth * 0.5 * (sx.y + sz.x);
        float d = 1.0 - bend * depth * sz.y;
        float jacobian = abs(a * d - b * b);
        result[k] = min(1.0 / max(jacobian, 0.1), 6.0);
    }
    localOut[t] = float4(result, 0.0, 1.0);
}
