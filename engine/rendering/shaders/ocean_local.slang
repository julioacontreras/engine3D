// The ocean's local detail (README "Ocean", "Wakes, shores, caustics and light shafts"):
// three compute kernels the OceanRenderer runs before the waves each frame.
//
//   oceanWake      a wave-equation heightfield of 256 x 256 texels over 64 m around the camera
//                  (25 cm texels): the bodies and characters that move through the surface push
//                  it down (wakes behind boats, ripples around a wading character); the waves
//                  spread at a fixed speed, lose energy, and fade out at the border (up to 64
//                  sources: the renderer passes the nearest). The grid is
//                  world-aligned and scrolls with the camera by whole texels. On terrain water
//                  the current (the flow texture plus the whirlpools) carries the waves and the
//                  foam (semi-Lagrangian advection); the ocean has none. Foam comes from the
//                  hull's lane aft, the bow, the propeller and steep wake crests, from the speed
//                  through the water. Out: r height (m), g last frame's height, b foam (0..1,
//                  slow decay), a the propeller's churn (0..1, fast decay).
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
// wave derivatives array, t4 the terrain water's flow (xy velocity, m/s; unread by the ocean);
// u3 the output (RGBA16F); s0 linear clamp.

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
    float4 sources[128];  // 64 x { xyz position, w radius; xyz velocity relative to the water, w strength }
    float4 flowField;     // terrain water: xy world xz of the flow texture's corner, z 1 / texel (m), w 1 = has a current
    float4 flowSize;      // x max speed (m/s), y vortex count, zw 1 / texture size
    float4 vortexTime;    // x time (s), y the churn's decay per frame, zw unused
    float4 vortex[16];    // x z centre, circulation (m2/s), core radius (m)
};

[[vk::binding(0)]] ConstantBuffer<OceanLocalParams> params : register(b0);
[[vk::binding(16)]] Texture2D<float4> wakeIn : register(t0);
[[vk::binding(17)]] Texture2D<float> terrainHeights : register(t1);
[[vk::binding(18)]] Texture2DArray<float4> waveDerivatives : register(t2);
[[vk::binding(20)]] Texture2D<float4> flowVelocity : register(t4);  // t4: on Metal t3 would share u3's index
[[vk::binding(32)]] SamplerState localClamp : register(s0);
[[vk::binding(51)]] RWTexture2D<float4> localOut : register(u3);

static const int kLocalSize = 256;

float4 wakeLoad(int2 p)
{
    if (any(p < 0) || any(p >= kLocalSize)) return 0.0;
    return wakeIn.Load(int3(p, 0));
}

// Last frame's state at a texel position (texel centres at +0.5), bilinear; zero outside.
float4 wakeSample(float2 p, float inv)
{
    if (any(p < 0.5) || any(p > float(kLocalSize) - 0.5)) return 0.0;
    return wakeIn.SampleLevel(localClamp, p * inv, 0.0);
}

// Hash in 0..1 (the propeller's churn).
float wakeHash(float2 p)
{
    uint2 q = uint2(int2(floor(p)) + 32768);
    uint h = q.x * 0x8da6b343u ^ q.y * 0xd8163841u;
    h ^= h >> 13;
    h *= 0x9e3779b1u;
    h ^= h >> 16;
    return float(h & 0xffffu) / 65535.0;
}

// The water's velocity at world xz (m/s): the shallow-water flow texture plus the whirlpools.
// Zero for the ocean (no current).
float2 wakeCurrent(float2 xz)
{
    if (params.flowField.w <= 0.0) return 0.0;
    float2 uv = (xz - params.flowField.xy) * params.flowField.z * params.flowSize.zw;
    float2 u = 0.0;
    if (all(uv >= 0.0) && all(uv <= 1.0)) u = flowVelocity.SampleLevel(localClamp, uv, 0.0).xy;
    uint n = min(uint(params.flowSize.y), 16u);
    for (uint k = 0u; k < n; ++k)
    {
        float4 v = params.vortex[k];
        float2 rel = xz - v.xy;
        float r = length(rel);
        float rc = max(v.w, 0.1);
        if (r < 1e-3 || r > rc * 60.0) continue;  // far away: under a few cm/s
        float speed = r < rc ? v.z * r / (2.0 * PI * rc * rc) : v.z / (2.0 * PI * r);
        u += float2(rel.y, -rel.x) / r * clamp(speed, -25.0, 25.0);
    }
    float s = length(u);
    float maxSpeed = params.flowSize.x;
    return s > maxSpeed ? u * (maxSpeed / s) : u;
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
    float texel = params.wakeOrigin.z;
    float2 world = params.wakeOrigin.xy + (float2(t) + 0.5) * texel;
    float dt = params.wakeOrigin.w;
    // Last frame's state where this texel's water came from: the grid scrolled by whole texels,
    // and the current carries the wakes and their foam (semi-Lagrangian: trace back along the
    // velocity, sample bilinearly; with no current this is exactly the texel itself).
    float2 u = wakeCurrent(world);
    float2 from = float2(t + params.wakeShift.xy) + 0.5 - u * (dt / texel);
    float inv = 1.0 / float(kLocalSize);
    float4 c = wakeSample(from, inv);
    float4 l = wakeSample(from - float2(1.0, 0.0), inv), r4 = wakeSample(from + float2(1.0, 0.0), inv);
    float4 dn = wakeSample(from - float2(0.0, 1.0), inv), up = wakeSample(from + float2(0.0, 1.0), inv);
    float h = c.r, hp = c.g;
    float laplacian = l.r + r4.r + dn.r + up.r - 4.0 * h;
    float hn = (2.0 * h - hp + params.wakeParams.x * laplacian) * params.wakeParams.y;
    // Foam spreads a little into its neighbours as it ages (a trail widens and its edges soften)
    // and decays: b the hull's
    // foam (slow), a the propeller's churn (fast).
    float4 around = (l + r4 + dn + up) * 0.25;
    // Bilinear sampling between texels blurs by about f (1 - f) texels^2 per axis (f the
    // fractional offset); the explicit spread only tops that up to its own rate.
    float2 fo = frac(abs(u) * (dt / texel));
    float mix = max(min(dt * 6.0, 0.5) - 2.0 * dot(fo * (1.0 - fo), 1.0), 0.0);
    float foam = lerp(c.b, around.b, mix) * params.wakeParams.z;
    float churn = lerp(c.a, around.a, mix) * params.vortexTime.y;
    uint count = min(uint(params.wakeShift.z), 64u);
    for (uint i = 0u; i < count; ++i)
    {
        float4 a = params.sources[i * 2u];
        float4 b = params.sources[i * 2u + 1u];  // xyz velocity relative to the water
        float2 d = world - a.xz;
        float r = max(a.w, texel);
        float dd = dot(d, d);
        if (dd > r * r * 9.0) continue;  // the lanes reach about 2.5 radii behind
        float q = saturate(1.0 - dd / (r * r));
        q *= q;
        float speed = min(length(b.xz) + abs(b.y) * 0.5, 6.0);
        // The body pushes the water aside where it moves: a dip that travels with it, whose
        // edges spread as rings and, behind a fast body, as a V (their steep crests whiten
        // below: the side trails).
        hn -= q * b.w * speed * (1.0 / 60.0) * params.wakeParams.w;  // per wave step (fixed)
        // Foam, from the speed through the water (a boat drifting with the current makes none),
        // growing with its square: emission builds coverage over a fraction of a second rather
        // than jumping to full, and the current then carries it.
        float vs = length(b.xz);
        float emit = min(0.12 * pow(max(vs - 0.5, 0.0), 2.0), 1.5) * b.w * dt;
        if (vs > 0.3)
        {
            float2 dir = b.xz / vs;
            float along = dot(d, dir);
            float across = dot(d, float2(-dir.y, dir.x));
            float a2 = across * across / (r * r);
            // The hull's lane: an ellipse aft of the centre, narrower than the hull, longer the
            // faster the body goes.
            float aft = along + r * 0.55;
            float len = r * (0.9 + saturate(vs * 0.15));
            float lane = saturate(1.0 - aft * aft / (len * len) - a2 / 0.16);
            // The bow: a thin crescent hugging the front.
            float fore = along - r * 0.75;
            float bow = saturate(1.0 - fore * fore / (r * r * 0.05) - a2 / 0.3) * 0.5;
            foam += (lane * lane + bow * bow) * emit * 1.6;
            // The propeller: a narrow, broken lane from the stern back, churned by a hash that
            // changes every few frames.
            float stern = along + r * (1.2 + saturate(vs * 0.1) * 0.6);
            float plen = r * (0.6 + saturate(vs * 0.12));
            float prop = saturate(1.0 - stern * stern / (plen * plen) - a2 / 0.04);
            float n = wakeHash(world * 2.5 + float(i) * 17.0 + floor(params.vortexTime.x * 12.0) * 3.1);
            churn += prop * prop * emit * (0.4 + 1.6 * n);
        }
        else
        {
            foam += q * 0.5 * emit * 2.5;
        }
    }
    // Steep wake crests whiten.
    float2 slope = float2(r4.r - l.r, up.r - dn.r) / (2.0 * texel);
    foam = saturate(foam + saturate(length(slope) * 2.0 - 0.3) * dt * 0.8);
    churn = saturate(churn);
    // Open border: the last texels absorb what reaches them.
    int edge = min(min(t.x, t.y), min(kLocalSize - 1 - t.x, kLocalSize - 1 - t.y));
    float border = saturate(float(edge) / 10.0);
    hn = clamp(hn * border, -0.6, 0.6);
    localOut[t] = float4(hn, h * border, foam * border, churn * border);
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
