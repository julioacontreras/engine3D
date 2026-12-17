// Terrain water: the surface of the shallow-water simulation (README "Terrain water"): lakes,
// reservoirs and rivers on a terrain. Drawn after the opaque forward pass (and the ocean) into
// the HDR color with premultiplied blending, depth writes, motion vectors and the SSR inputs,
// as the ocean, and lit by the same code (include/water_lighting.slang).
//
// Mesh: a camera-centred CDLOD grid over the water's rectangle (WaterRenderer::select_nodes; the
// same 32 x 32 instanced node grid as the ocean, dry nodes culled on the CPU). Each vertex takes
// the surface of the grid (water_simulate.slang waterSurface: coverage-premultiplied, so dry
// texels next to the water continue its level and the terrain cuts the shoreline) at the mip that
// matches its spacing, the whirlpools' funnels (Rankine vortices, as ShallowWater::vortex_height),
// small wind waves (the ocean's FFT cascades with the water's own short fetch, vertical only,
// fading in shallow and fast water) and the local wakes. Vertices with no water near them sink
// below the ground and their triangles are discarded.
//
// Shading, per pixel:
//   - normal: the grid surface's slope (from the vertices), the funnel's analytic slope, and the
//     wind waves' derivatives carried along the flow with a two-phase flow map (each phase
//     advects the detail for half a period and fades out as the other comes in), so rivers
//     visibly flow and the whirlpool turns; rapids add rougher, faster ripples;
//   - roughness from the variance the mips filtered away and the normal's screen variation;
//   - reflection, refraction, absorption, scattering, subsurface, caustics: water_lighting.slang;
//   - foam: whitecaps (Jacobian), the foam the flow carries (water_simulate.slang waterFoam), the
//     shore, the whirlpools' spiral arms and core, and the wakes, all breaking up a procedural foam
//     texture advected with the same flow map;
//   - soft shoreline: fades in over the first centimetres of depth (refraction depth).
//
// Bindings: b0 FrameData, b1 WaterUniforms, b5 probe volume; t0 surface (RGBA32F with mips), t1
// flow (RGBA16F: velocity x z, depth, wetness), t2 foam texture, t3 refraction color, t4 refraction
// depth, t5..t12 lighting (pbr_lighting.slang), t13 wave displacement array, t14 cloud shadow, t15
// wakes, t16 wave derivatives array, t17 caustics, t19 probe atlas; s0 water sampler (repeat,
// anisotropic), s1 linear clamp, s2 shadow, s3 data sampler; storage slots 8 nodes, 9 carried foam.

#include "include/common.slang"
#include "include/fog_apply.slang"
#define NO_PROBE_LIGHTING  // t13 and t15 are the water's own here
#include "include/pbr_lighting.slang"
#include "include/water_lighting.slang"

static const uint kWaterCascades = 3u;
static const float kWaveResolution = 256.0;
static const uint kWaterVortices = 16u;

struct WaterUniforms
{
    float4 camera;        // xyz camera (world), w vertical term of the morph distance (m)
    float4 prevCamera;    // the same last frame
    float4 grid;          // x cells per node side, y 1 / cells, z vertex footprint per metre of distance, w max surface mip
    float4 field;         // xy world xz of texel (0, 0)'s corner, z texel size (m), w 1 / texel size
    float4 fieldSize;     // xy texels, zw 1 / texels
    float4 sizes;         // xyz cascade tile sizes (m), w min depth (m)
    float4 offsets[2];    // anchor offset within each tile (m): [0].xy cascade 0, [0].zw 1, [1].xy 2
    float4 anchor;        // xy anchor (world xz), z wave time (s), w game time (s, wrapped)
    float4 deepColor;     // rgb, a subsurface strength
    float4 absorption;    // rgb absorption per metre, a refraction strength
    float4 foamColor;     // rgb, a whitecap amount
    float4 shallowColor;  // rgb, a shore foam
    float4 foam;          // x Jacobian threshold of the summed cascades, y gain, z flow foam, w significant wave height (m)
    float4 refraction;    // xy refraction texture size, zw 1 / size
    float4 wind;          // xy wind direction (x, z), z detail layer scale, w unused
    float4 flow;          // x flow-map period (s), y phase (0..1), z phase index (whole periods), w max advected speed (m/s)
    float4 quality;       // x cascades in the detail (1..3), y flow map on, z carried foam on, w caustics on
    float4 wake;          // xy world xz of the wake grid's corner, z texel (m), w 1 / extent; w 0 = no wakes
    float4 caustics;      // x 1 / tile (m), y strength (0 = off), z first depth, w second depth (m)
    float4 shafts;        // x strength, y steps, z max distance (m), w surface height above the camera (m)
    float4 variance[12];  // lost slope variance (as OceanUniforms)
    float4 vortex[16];    // xy centre (world xz), z circulation (m^2/s), w core radius (m)
    float4 funnel[4];     // max funnel depth (m) of vortex k at [k / 4][k % 4]
    uint4 counts;         // x vortices, yzw unused
};

struct WaterNode
{
    float4 rect;   // xz of the node's corner (world), size (m), level
    float4 morph;  // x morph start, y morph end (m; start >= end = no morph), z surface mip, w unused
};

[[vk::binding(1)]] ConstantBuffer<WaterUniforms> water : register(b1);
[[vk::binding(16)]] Texture2D<float4> waterSurface : register(t0);
[[vk::binding(17)]] Texture2D<float4> waterFlow : register(t1);
[[vk::binding(18)]] Texture2D<float4> foamTexture : register(t2);
[[vk::binding(19)]] Texture2D<float4> refractionColor : register(t3);
[[vk::binding(20)]] Texture2D<float> refractionDepth : register(t4);
[[vk::binding(29)]] Texture2DArray<float4> waveDisplacement : register(t13);
[[vk::binding(31)]] Texture2D<float4> waterWake : register(t15);
[[vk::binding(80)]] Texture2DArray<float4> waveDerivatives : register(t16);
[[vk::binding(81)]] Texture2D<float4> waterCaustics : register(t17);
[[vk::binding(32)]] SamplerState waterSampler : register(s0);
[[vk::binding(72)]] StructuredBuffer<WaterNode> waterNodes : register(t8, space1);
// The foam the flow carries (water_simulate.slang waterFoam): a float per texel, row-major (every
// texture slot is taken).
[[vk::binding(73)]] StructuredBuffer<float> waterFoamCarried : register(t9, space1);

// ---- Grid fields ------------------------------------------------------------------------------

// The surface texture at world xz, level `mip`, bilinear between texel centres (manual: 32-bit
// float). Premultiplied by coverage: x surface x coverage, y coverage, z bed, w depth x coverage.
float4 sampleSurface(float2 xz, uint mip)
{
    float scale = float(1u << mip);
    float2 size = max(floor(water.fieldSize.xy / scale), 1.0);
    float2 p = (xz - water.field.xy) * water.field.w / scale - 0.5;
    float2 f = p - floor(p);
    int2 i0 = int2(floor(p));
    int2 last = int2(size) - 1;
    float4 a = waterSurface.Load(int3(clamp(i0, int2(0, 0), last), int(mip)));
    float4 b = waterSurface.Load(int3(clamp(i0 + int2(1, 0), int2(0, 0), last), int(mip)));
    float4 c = waterSurface.Load(int3(clamp(i0 + int2(0, 1), int2(0, 0), last), int(mip)));
    float4 d = waterSurface.Load(int3(clamp(i0 + int2(1, 1), int2(0, 0), last), int(mip)));
    return lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y);
}

// The carried foam at world xz (bilinear between texel centres).
float carriedFoam(float2 xz)
{
    float2 p = (xz - water.field.xy) * water.field.w - 0.5;
    int2 last = int2(water.fieldSize.xy) - 1;
    int2 i0 = clamp(int2(floor(p)), int2(0, 0), last);
    int2 i1 = min(i0 + 1, last);
    float2 f = saturate(p - floor(p));
    uint w = uint(water.fieldSize.x);
    float a = waterFoamCarried[uint(i0.y) * w + uint(i0.x)], b = waterFoamCarried[uint(i0.y) * w + uint(i1.x)];
    float c = waterFoamCarried[uint(i1.y) * w + uint(i0.x)], d = waterFoamCarried[uint(i1.y) * w + uint(i1.x)];
    return lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y);
}

float2 fieldUv(float2 xz)
{
    return (xz - water.field.xy) * water.field.w * water.fieldSize.zw;
}

// Outside the rectangle there is no water.
bool insideField(float2 xz)
{
    float2 uv = fieldUv(xz);
    return all(uv >= 0.0) && all(uv <= 1.0);
}

// ---- Whirlpools (ShallowWater::vortex_height / vortex_velocity) --------------------------------

float vortexMaxFunnel(uint k)
{
    return water.funnel[k / 4u][k % 4u];
}

// Surface offset (<= 0) and its slope (d/dx, d/dz) at xz; `depth` limits the funnel to the water.
float vortexFunnel(float2 xz, float depth, out float2 slope)
{
    float total = 0.0;
    slope = 0.0;
    uint n = min(water.counts.x, kWaterVortices);
    for (uint k = 0u; k < n; ++k)
    {
        float4 v = water.vortex[k];
        float rc = max(v.w, 0.1);
        float2 rel = xz - v.xy;
        float r2 = dot(rel, rel);
        float kk = v.z * v.z / (8.0 * PI * PI * 9.81);
        float drop, dDrop;  // drop and d(drop)/d(r^2)
        if (r2 < rc * rc)
        {
            drop = kk / (rc * rc) * (2.0 - r2 / (rc * rc));
            dDrop = -kk / (rc * rc * rc * rc);
        }
        else
        {
            drop = kk / r2;
            dDrop = -kk / (r2 * r2);
        }
        float maxDrop = vortexMaxFunnel(k);
        if (drop < maxDrop)
            slope -= dDrop * 2.0 * rel;  // d(-drop)/dx = -dDrop * 2 x
        total -= min(drop, maxDrop);
    }
    float limit = 0.95 * max(depth, 0.0);
    if (-total > limit)
    {
        slope *= limit / max(-total, 1e-4);
        total = -limit;
    }
    return total;
}

// The swirl's velocity at xz, and how close xz is to a core (0..1, scaled by the strength).
float2 vortexVelocity(float2 xz, out float core, out float2 nearest, out float nearestCirculation, out float nearestCore)
{
    float2 total = 0.0;
    core = 0.0;
    nearest = 0.0;
    nearestCirculation = 0.0;
    nearestCore = 1.0;
    float best = 1e9;
    uint n = min(water.counts.x, kWaterVortices);
    for (uint k = 0u; k < n; ++k)
    {
        float4 v = water.vortex[k];
        float2 rel = xz - v.xy;
        float r = length(rel);
        float rc = max(v.w, 0.1);
        if (r < best)
        {
            best = r;
            nearest = rel;
            nearestCirculation = v.z;
            nearestCore = rc;
        }
        if (r < 1e-3) continue;
        float speed = r < rc ? v.z * r / (2.0 * PI * rc * rc) : v.z / (2.0 * PI * r);
        total += float2(rel.y, -rel.x) / r * clamp(speed, -25.0, 25.0);
        core = max(core, saturate(1.0 - r / (rc * 4.0)) * saturate(abs(v.z) / 30.0));
    }
    return total;
}

// ---- Wind waves --------------------------------------------------------------------------------

float2 cascadeOffset(uint c)
{
    return c == 0u ? water.offsets[0].xy : (c == 1u ? water.offsets[0].zw : water.offsets[1].xy);
}

float2 waveUv(float2 local, uint c)
{
    return (local + cascadeOffset(c)) / water.sizes[c] + 0.5 / kWaveResolution;
}

// How much of the wind waves a water `depth` metres deep, flowing at `speed`, carries: none at the
// shore, all from a metre and a half; fast flow tears them into the rapids' own ripples.
float waveScale(float depth, float speed)
{
    return saturate(depth / 1.5) * lerp(1.0, 0.35, saturate((speed - 0.5) / 3.0));
}

float waveHeight(float2 local, float footprint)
{
    float h = 0.0;
    [unroll]
    for (uint c = 0u; c < kWaterCascades; ++c)
    {
        float texel = water.sizes[c] / kWaveResolution;
        float lod = log2(max(footprint / texel, 1.0));
        h += waveDisplacement.SampleLevel(waterSampler, float3(waveUv(local, c), float(c)), lod).y;
    }
    return h;
}

// Wake height (m) at world xz, faded out toward the grid's border.
float wakeHeight(float2 xz, out float foam)
{
    foam = 0.0;
    if (water.wake.w <= 0.0) return 0.0;
    float2 uv = (xz - water.wake.xy) * water.wake.w;
    if (any(uv <= 0.0) || any(uv >= 1.0)) return 0.0;
    float4 w = waterWake.SampleLevel(linearClamp, uv, 0.0);
    float2 e = min(uv, 1.0 - uv);
    float fade = saturate(min(e.x, e.y) * 12.0);
    foam = saturate(w.b + w.a) * fade;  // the hull's foam and the propeller's churn
    return w.r * fade;
}

// ---- Vertex --------------------------------------------------------------------------------------

struct WaterVSInput
{
    uint vertexId   : SV_VertexID;
    uint instanceId : SV_InstanceID;
};

struct WaterVSOutput
{
    float4 position      : SV_Position;
    float3 worldPosition : POSITION1;
    float2 local         : TEXCOORD0;   // undisplaced xz - anchor
    float  viewDepth     : TEXCOORD1;
    float4 currentClip   : TEXCOORD2;
    float4 previousClip  : TEXCOORD3;
    float4 surface       : TEXCOORD4;   // xy slope of the grid surface, z valid (1 = water near), w height of the waves (m)
    float2 grid          : TEXCOORD5;   // undisplaced world xz
};

float morphDistance(float2 xz, float4 camera)
{
    float2 d = xz - camera.xz;
    return sqrt(dot(d, d) + camera.w * camera.w);
}

float2 morphedPosition(WaterNode node, float2 grid, float4 camera, out float distance)
{
    float cell = node.rect.z * water.grid.y;
    float2 xz = node.rect.xy + grid * cell;
    distance = morphDistance(xz, camera);
    float morph = 0.0;
    if (node.morph.y > node.morph.x) morph = saturate((distance - node.morph.x) / (node.morph.y - node.morph.x));
    float2 odd = grid - 2.0 * floor(grid * 0.5);
    return node.rect.xy + (grid - odd * morph) * cell;
}

// The water's surface height at xz from level `mip` (valid = there is water within a texel of
// that level); dry places sink below the bed and the nearby level.
float surfaceAt(float2 xz, uint mip, out float valid, out float depth)
{
    float4 s = sampleSurface(xz, mip);
    if (s.y > 1e-3 && insideField(xz))
    {
        valid = 1.0;
        depth = s.w / s.y;
        return s.x / s.y;
    }
    valid = 0.0;
    depth = 0.0;
    float4 coarse = sampleSurface(xz, min(mip + 2u, uint(water.grid.w)));
    float level = coarse.y > 1e-3 ? coarse.x / coarse.y : s.z;
    return min(s.z, level) - 0.5;
}

[shader("vertex")]
WaterVSOutput waterVertexMain(WaterVSInput input)
{
    WaterNode node = waterNodes[input.instanceId];
    uint side = uint(water.grid.x) + 1u;
    float2 grid = float2(float(input.vertexId % side), float(input.vertexId / side));
    float distance, previousDistance;
    float2 xz = morphedPosition(node, grid, water.camera, distance);
    float2 previousXz = morphedPosition(node, grid, water.prevCamera, previousDistance);
    uint mip = uint(node.morph.z);
    float valid, depth;
    float surface = surfaceAt(xz, mip, valid, depth);
    // The grid surface's slope over about a vertex spacing (smooth across the triangles).
    float e = max(node.rect.z * water.grid.y, water.field.z * 0.5);
    float v1, v2, d1, d2;
    float sx = surfaceAt(xz + float2(e, 0.0), mip, v1, d1);
    float sz = surfaceAt(xz + float2(0.0, e), mip, v2, d2);
    float2 slope = valid * v1 * v2 > 0.0 ? float2(sx - surface, sz - surface) / e : 0.0;
    float2 funnelSlope;
    float funnel = vortexFunnel(xz, depth, funnelSlope);
    float speed = length(waterFlow.SampleLevel(linearClamp, fieldUv(xz), 0.0).xy);
    float2 local = xz - water.anchor.xy;
    float footprint = max(distance * water.grid.z, 0.05);
    float waves = waveHeight(local, footprint) * waveScale(depth, speed) * valid;
    float wakeFoam;
    float wake = wakeHeight(xz, wakeFoam) * valid;
    float y = surface + funnel + waves + wake;
    float3 world = float3(xz.x, y, xz.y);
    float3 previousWorld = float3(previousXz.x, y, previousXz.y);
    WaterVSOutput o;
    o.position = mul(frame.viewProj, float4(world, 1.0));
    o.worldPosition = world;
    o.local = local;
    o.viewDepth = -mul(frame.view, float4(world, 1.0)).z;
    o.currentClip = mul(frame.unjitteredViewProj, float4(world, 1.0));
    o.previousClip = mul(frame.prevUnjitteredViewProj, float4(previousWorld, 1.0));
    o.surface = float4(slope, valid, waves + wake);
    o.grid = xz;
    return o;
}

// ---- Fragment ------------------------------------------------------------------------------------

float lostVariance(uint c, float lod)
{
    float m = clamp(lod, 0.0, 8.0);
    uint m0 = uint(floor(m));
    uint m1 = min(m0 + 1u, 8u);
    float a = water.variance[c * 3u + m0 / 4u][m0 % 4u];
    float b = water.variance[c * 3u + m1 / 4u][m1 % 4u];
    return lerp(a, b, m - float(m0));
}

struct WaterCaustics : IWaterCaustics
{
    float focus(float2 entry, float depth, float lodBias)
    {
        float2 uv = waveUv(entry - water.anchor.xy, 2u);
        return waterCausticsFocus(waterCaustics, waterSampler, uv, depth, water.caustics, lodBias);
    }
};

WaterOptics waterOptics()
{
    WaterOptics o;
    o.deepColor = water.deepColor.rgb;
    o.subsurface = water.deepColor.a;
    o.absorption = water.absorption.rgb;
    o.refraction = water.absorption.a;
    o.shallowColor = water.shallowColor.rgb;
    o.foamColor = water.foamColor.rgb;
    return o;
}

// The detail of the wind waves carried along `velocity`: two phases of the flow map, each moving
// the pattern for one period and fading out while the other (half a period apart) fades in.
// Returns the summed derivatives (xy slope, zw horizontal Jacobian terms) and the foam pattern.
struct FlowDetail
{
    float4 deriv;
    float variance;
    float whitecap;
    float pattern;  // foam texture (0..1)
};

FlowDetail flowDetail(float2 local, float2 velocity, float rough)
{
    FlowDetail r;
    r.deriv = 0.0;
    r.variance = 0.0;
    r.whitecap = 0.0;
    r.pattern = 0.0;
    float period = water.flow.x;
    bool flowMap = water.flow.x > 0.0 && water.quality.y > 0.0;
    float phase = water.flow.y;
    uint first = 3u - uint(clamp(water.quality.x, 1.0, 3.0));
    [unroll]
    for (uint k = 0u; k < 2u; ++k)
    {
        if (!flowMap && k == 1u) break;
        float p = frac(phase + 0.5 * float(k));
        float weight = flowMap ? 1.0 - abs(2.0 * p - 1.0) : 1.0;
        // Each phase restarts from a different place (no visible pulse at the reset).
        float index = water.flow.z + (k == 1u && phase < 0.5 ? -1.0 : 0.0);
        float2 jump = flowMap ? frac(float2(0.37, 0.61) * (index * 2.0 + float(k))) * 23.0 : 0.0;
        float2 at = local - (flowMap ? velocity * (p * period) : 0.0) + jump;
        for (uint c = first; c < kWaterCascades; ++c)
        {
            float2 uv = waveUv(at, c);
            float3 uvw = float3(uv, float(c));
            r.deriv += waveDerivatives.Sample(waterSampler, uvw) * weight;
            float lod = waveDerivatives.CalculateLevelOfDetailUnclamped(waterSampler, uv);
            r.variance += lostVariance(c, lod) * weight;
            if (c < 2u) r.whitecap += waveDisplacement.Sample(waterSampler, uvw).a * (c == 0u ? 1.0 : 0.6) * weight;
        }
        // Detail: the finest cascade 4.7 times smaller, rougher and faster in the rapids.
        {
            float scale = water.wind.z * (1.0 + rough);
            float2 uv = waveUv(at, 2u) * scale + water.wind.xy * (water.anchor.z * 0.04);
            r.deriv.xy += waveDerivatives.Sample(waterSampler, float3(uv, 2.0)).xy * (0.9 + rough * 1.5) * weight;
            float lod = waveDerivatives.CalculateLevelOfDetailUnclamped(waterSampler, uv);
            r.variance += lostVariance(3u, lod) * weight;
        }
        float4 f = foamTexture.Sample(waterSampler, at * 0.35);
        float4 g = foamTexture.Sample(waterSampler, at * 0.11 + 0.3);
        r.pattern += saturate(f.r * 0.7 + g.g * 0.5) * weight;
    }
    return r;
}

struct WaterShading
{
    float4 color;          // premultiplied: rgb, a coverage
    float3 normal;
    float roughness;
    float3 reflectionWeight;
};

WaterShading shadeWater(WaterVSOutput input)
{
    float3 world = input.worldPosition;
    float3 toCamera = frame.cameraPosition.xyz - world;
    float viewDistance = length(toCamera);
    float3 V = toCamera / max(viewDistance, 1e-4);
    float2 xz = input.grid;
    WaterOptics optics = waterOptics();

    // ---- The flow ---------------------------------------------------------------------------
    float4 flow = waterFlow.Sample(linearClamp, fieldUv(xz));
    float depth = flow.z;
    float core;
    float2 nearest;
    float nearestCirculation, nearestCore;
    float2 swirl = vortexVelocity(xz, core, nearest, nearestCirculation, nearestCore);
    float2 velocity = flow.xy + swirl;
    float speed = length(velocity);
    float maxSpeed = water.flow.w;
    float2 advected = speed > maxSpeed ? velocity * (maxSpeed / speed) : velocity;
    float rough = saturate((length(flow.xy) - 1.0) / 4.0);

    // ---- Surface: normal, roughness ---------------------------------------------------------
    FlowDetail detail = flowDetail(input.local, advected, rough);
    float scale = waveScale(depth, length(flow.xy)) + rough * 0.6;
    float2 slope = detail.deriv.xy / max(1.0 + detail.deriv.zw, 0.25) * scale;
    float2 funnelSlope;
    vortexFunnel(xz, depth, funnelSlope);
    slope += input.surface.xy + funnelSlope;
    // Wakes: their own slope (finite differences) and foam.
    float wakeFoam;
    float h0 = wakeHeight(xz, wakeFoam);
    {
        const float e = 0.2;
        float f1, f2;
        slope += float2(wakeHeight(xz + float2(e, 0.0), f1) - h0, wakeHeight(xz + float2(0.0, e), f2) - h0) / e;
    }
    float3 N = normalize(float3(-slope.x, 1.0, -slope.y));
    float jacobian = (1.0 + detail.deriv.z * scale) * (1.0 + detail.deriv.w * scale);
    float variance = detail.variance * scale * scale + rough * 0.02;
    float3 dndx = ddx(N), dndy = ddy(N);
    variance += min(0.5 * max(dot(dndx, dndx), dot(dndy, dndy)), 0.18);
    float alpha = clamp(sqrt(2.0 * variance), 0.02, 0.7);
    float roughness = sqrt(alpha);
    float NoV = dot(N, V);
    if (NoV < 0.02)
    {
        N = normalize(N + V * (0.02 - NoV));
        NoV = 0.02;
    }

    // ---- Light ------------------------------------------------------------------------------
    float3 L = -frame.sunDirection.xyz;
    float NoL = saturate(dot(N, L));
    uint cascade = kCascadeCount;
    float shadow = 1.0;
    if (L.y > 0.0) shadow = waterShadow(world, input.viewDepth, cascade) * sunCloudShadow(world);
    float3 sun = frame.sunColor.rgb * shadow;
    float3 skyIrradiance = irradianceMap.SampleLevel(linearClamp, float3(0.0, 1.0, 0.0), 0).rgb * frame.iblParams.x;
    skyIrradiance = waterSkyIrradiance(world, V, skyIrradiance);
    WaterReflection refl = waterReflection(N, V, L, NoV, NoL, alpha, roughness, sun);

    // ---- Below the surface --------------------------------------------------------------------
    WaterBelow below;
    float surfaceY = world.y - input.surface.w;
    if (water.quality.w > 0.0)
    {
        WaterCaustics caustics;
        below = waterBelow(caustics, refractionColor, refractionDepth, water.refraction.xy, optics, world, V, viewDistance,
                           input.viewDepth, input.position.xy, N, L, sun, shadow, skyIrradiance, surfaceY);
    }
    else
    {
        NoWaterCaustics none;
        below = waterBelow(none, refractionColor, refractionDepth, water.refraction.xy, optics, world, V, viewDistance,
                           input.viewDepth, input.position.xy, N, L, sun, shadow, skyIrradiance, surfaceY);
    }
    float crest = saturate(input.surface.w / max(water.foam.w * 0.5, 0.05));
    float3 subsurface = waterSubsurface(optics, N, V, L, NoV, crest, sun);

    // ---- Foam ---------------------------------------------------------------------------------
    float carried = water.quality.z > 0.0 ? carriedFoam(xz) : 0.0;
    if (water.quality.z <= 0.0)
    {
        // Low quality: the flow's foam from this frame's speed only.
        carried = water.foam.z * saturate((length(flow.xy) - 1.2) / 3.5);
    }
    // Not around the whirlpools' cores (the drain's inflow is fast there): their streaks below.
    carried *= 1.0 - core;
    // The whirlpools: thin foam streaks on logarithmic spirals winding into the core (the pattern
    // turns rigidly at the core's angular speed, so it never winds up), a broken lip of foam at
    // the funnel's rim and a dark throat. Streaks only: the water between them stays clear.
    float spiralFoam = 0.0, throat = 0.0;
    if (nearestCirculation != 0.0)
    {
        float r = max(length(nearest), 1e-3);
        float rc = nearestCore;
        float strength = saturate(abs(nearestCirculation) / 30.0);
        float theta = atan2(nearest.y, nearest.x) * sign(nearestCirculation);
        float omega = abs(nearestCirculation) / (2.0 * PI * rc * rc);
        float spin = water.anchor.w * min(omega, 6.0) * 0.5;
        float logr = log(r / rc);
        // Main arms and finer streaks between them (different counts and windings).
        float main = 0.5 + 0.5 * sin(4.0 * (theta + spin) + 5.0 * logr);
        float fine = 0.5 + 0.5 * sin(9.0 * (theta + spin * 1.3) + 11.0 * logr + detail.pattern * 2.0);
        float lines = smoothstep(0.88, 0.985, main) + 0.4 * smoothstep(0.92, 0.995, fine);
        float envelope = smoothstep(rc * 0.9, rc * 1.8, r) * (1.0 - smoothstep(rc * 2.5, rc * 8.0, r));
        float breakup = saturate(detail.pattern * 1.8 - 0.25);
        float lip = exp(-pow((r - rc * 1.15) / (rc * 0.3), 2.0)) * saturate(0.4 + main);
        spiralFoam = saturate((lines * envelope + lip * 0.8) * breakup) * strength * saturate(water.foam.z * 1.5);
        throat = (1.0 - smoothstep(rc * 0.25, rc * 1.2, r)) * strength;
    }
    float whitecap = saturate((water.foam.x - jacobian) * water.foam.y) * 0.6 + detail.whitecap * water.foamColor.a;
    float coverage = saturate(whitecap * scale + carried + wakeFoam);
    float foamDetail = detail.pattern;
    float foam = waterFoamCover(coverage, foamDetail);
    // Shore: bands that lap the bank, broken up by the texture.
    float verticalDepth = below.hasFloor ? below.depthBelow : depth;
    float shoreBand = saturate(1.0 - verticalDepth / 0.8);
    float surf = 0.5 + 0.5 * sin(verticalDepth * 7.0 - water.anchor.w * 1.3 + foamDetail * 6.0);
    float shoreFoam = water.shallowColor.a * shoreBand * shoreBand * saturate(foamDetail * 1.6 - 0.35 + surf * 0.4);
    foam = saturate(max(max(foam, shoreFoam), spiralFoam));
    float3 foamLight = waterFoamLight(optics, N, L, sun, skyIrradiance);

    // ---- Combine ------------------------------------------------------------------------------
    float3 color = (1.0 - refl.fresnel) * (below.under + subsurface) + refl.fresnel * refl.environment + refl.specular;
    // The throat: steep walls of water looking down into the drain, little light comes back.
    color *= lerp(1.0, 0.3, throat);
    color = lerp(color, waterFoamTint(foamLight, foam), foam * (1.0 - 0.7 * throat));
    // Soft edge: fades in over the first 6 cm of depth (no hard line where water meets ground).
    float edge = below.hasFloor ? saturate(verticalDepth / 0.06) : 1.0;
    if (frame.debug.x != 0)
    {
        switch (frame.debug.x)
        {
        case 2: color = N * 0.5 + 0.5; color *= color; break;
        case 3: color = float3(0.0, roughness, 0.0); break;
        case 5: color = shadow.xxx; break;
        case 9: color = 0.0; break;
        default: break;
        }
    }
    if (frame.debug.y != 0 && cascade < kCascadeCount) color *= kCascadeColors[cascade];

    WaterShading s;
    s.color = float4(color * edge, edge);
    s.normal = N;
    s.roughness = roughness;
    s.reflectionWeight = refl.fresnel * (1.0 - foam) * edge * smoothstep(0.025, 0.06, refl.fresnel);
    return s;
}

WaterShading shadeUnderside(WaterVSOutput input)
{
    float3 world = input.worldPosition;
    float3 V = normalize(frame.cameraPosition.xyz - world);
    float2 slope = input.surface.xy;
    float3 N = -normalize(float3(-slope.x, 1.0, -slope.y));
    WaterShading s;
    s.color = float4(waterUnderside(waterOptics(), N, V), 1.0);
    s.normal = N;
    s.roughness = 1.0;
    s.reflectionWeight = 0.0;
    return s;
}

float4 finishColor(WaterVSOutput input, WaterShading s)
{
    float4 c = s.color;
    if (frame.debug.x == 0 && c.a > 0.0)
        c.rgb = applyFog(frame, fogVolume, linearClamp, input.position.xy, input.viewDepth, c.rgb / c.a) * c.a;
    return c;
}

WaterShading shadeSurface(WaterVSOutput input, bool front)
{
    if (input.surface.z < 0.5) discard;  // no water near: the sunk triangles of dry ground
    return front ? shadeWater(input) : shadeUnderside(input);
}

struct WaterOutput
{
    float4 color  : SV_Target0;
    float2 motion : SV_Target1;
};

[shader("fragment")]
WaterOutput waterForward(WaterVSOutput input, bool front : SV_IsFrontFace)
{
    WaterShading s = shadeSurface(input, front);
    WaterOutput o;
    o.color = finishColor(input, s);
    o.motion = motionVector(input.currentClip, input.previousClip);
    if (frame.debug.x == 8) o.color = float4(abs(o.motion) * frame.renderSize.xy * 0.05, 0.0, 1.0);
    return o;
}

struct WaterSsrOutput
{
    float4 color      : SV_Target0;
    float2 motion     : SV_Target1;
    float2 normal     : SV_Target2;
    float4 reflection : SV_Target3;
};

[shader("fragment")]
WaterSsrOutput waterForwardSsr(WaterVSOutput input, bool front : SV_IsFrontFace)
{
    WaterShading s = shadeSurface(input, front);
    WaterSsrOutput o;
    o.color = finishColor(input, s);
    o.motion = motionVector(input.currentClip, input.previousClip);
    if (frame.debug.x == 8) o.color = float4(abs(o.motion) * frame.renderSize.xy * 0.05, 0.0, 1.0);
    o.normal = octEncode(s.normal);
    o.reflection = float4(s.reflectionWeight, s.roughness);
    return o;
}

// ---- Under water (water_lighting.slang waterUnderwaterTerms) ------------------------------------

struct UnderwaterVSOutput
{
    float4 position : SV_Position;
    float2 uv       : TEXCOORD0;
};

[shader("vertex")]
UnderwaterVSOutput waterUnderwaterVertex(uint id : SV_VertexID)
{
    UnderwaterVSOutput o;
    fullscreenTriangle(id, 0.0, o.position, o.uv);
    return o;
}

[shader("fragment")]
float4 waterUnderwaterTransmittance(UnderwaterVSOutput input) : SV_Target0
{
    float3 t, s;
    WaterCaustics caustics;
    waterUnderwaterTerms(caustics, waterOptics(), water.shafts, frame.cameraPosition.y + water.shafts.w, refractionDepth,
                         water.refraction.xy, input.uv, input.position.xy, t, s, false);
    return float4(t, 1.0);
}

[shader("fragment")]
float4 waterUnderwaterScatter(UnderwaterVSOutput input) : SV_Target0
{
    float3 t, s;
    WaterCaustics caustics;
    waterUnderwaterTerms(caustics, waterOptics(), water.shafts, frame.cameraPosition.y + water.shafts.w, refractionDepth,
                         water.refraction.xy, input.uv, input.position.xy, t, s, true);
    return float4(s, 0.0);
}
