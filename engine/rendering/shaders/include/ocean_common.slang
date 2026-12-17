// Ocean surface geometry and parameters (README "Ocean"), shared by ocean.slang.
//
// Mesh: camera-centred CDLOD (as the terrain, Strugar 2009) over an unbounded plane. The CPU
// selects world-aligned quadtree nodes around the camera every frame (OceanRenderer::
// select_nodes) and culls them against the view; each visible node is one instance of the same
// 32 x 32 cell grid (no vertex buffer). Odd vertices morph onto the next coarser grid near the
// end of a node's distance range, so neighbours of different levels meet without cracks and a
// split never pops. Each vertex is then moved by the three cascades' displacement, sampled at a
// mip chosen from its distance (continuous, so shared edge vertices match): far vertices see
// only the long waves, which keeps the coarse grid from aliasing.
//
// Texture coordinates: world xz relative to an anchor near the camera (`local`), plus each
// cascade's offset of that anchor within its tile, keep float precision far from the origin.
//
// Bindings here: b1 OceanUniforms, t0 displacement array (this frame), t13 displacement array
// (last frame: motion vectors), s0 ocean sampler (repeat, anisotropic), storage slot 8 nodes.
#pragma once

static const uint kOceanCascadeCount = 3u;
static const float kOceanResolution = 256.0;

struct OceanUniforms
{
    float4 camera;          // xyz camera (world), w vertical term of the morph distance (m)
    float4 prevCamera;      // the same last frame
    float4 grid;            // x cells per node side, y 1 / cells, z sea level (m), w vertex footprint per metre of distance
    float4 sizes;           // xyz cascade tile sizes (m), w unused
    float4 offsets[2];      // anchor offset within each tile (m): [0].xy cascade 0, [0].zw 1, [1].xy 2
    float4 anchor;          // xy anchor (world xz), z time (s), w displacement fade start distance (m)
    float4 deepColor;       // rgb deep water color, a subsurface strength
    float4 absorption;      // rgb absorption per metre, a refraction strength
    float4 foamColor;       // rgb, a whitecap amount
    float4 shore;           // x shore foam, y unresolved slope variance, z significant wave height (m), w shallow tint strength
    float4 variance[12];    // lost slope variance: cascade c (3 = the detail layer), mip m at [c * 3 + m / 4][m % 4]
    float4 refraction;      // xy refraction texture size, zw 1 / size
    float4 shallowColor;    // rgb shallow color (for the subsurface tint), a unused
    float4 wind;            // xy wind direction (x, z), z detail layer scale, w unused
    float4 foam;            // x Jacobian threshold of the summed cascades, y gain, zw unused
    // Local detail (OceanRenderer, ocean_local.slang).
    float4 wake;            // xy world xz of the wake grid's corner, z texel (m), w 1 / extent; w 0 = no wakes
    float4 shoreFrame;      // xy world xz of the depth grid's corner, z texel (m), w 1 / extent; w 0 = no terrain
    float4 shoreWave;       // x amplitude (m), y angular frequency (rad/s), z depth where they start (m), w 0 = off
    float4 caustics;        // x 1 / tile (m), y strength (0 = off), z first depth, w second depth (m)
    float4 shafts;          // x strength (0 = off), y steps, z max distance (m), w unused
};

struct OceanNode
{
    float4 rect;   // xz of the node's corner (world), size (m), level
    float4 morph;  // x morph start, y morph end (m; start >= end = no morph), zw unused
};

[[vk::binding(1)]] ConstantBuffer<OceanUniforms> ocean : register(b1);
[[vk::binding(16)]] Texture2DArray<float4> oceanDisplacement : register(t0);
[[vk::binding(29)]] Texture2DArray<float4> oceanPreviousDisplacement : register(t13);
[[vk::binding(32)]] SamplerState oceanSampler : register(s0);
[[vk::binding(72)]] StructuredBuffer<OceanNode> oceanNodes : register(t8, space1);
[[vk::binding(31)]] Texture2D<float4> oceanWake : register(t15);      // r height, g previous, b foam
[[vk::binding(80)]] Texture2D<float4> oceanShore : register(t16);     // r depth, gb depth gradient, a depth
[[vk::binding(81)]] Texture2D<float4> oceanCaustics : register(t17);  // r focus at caustics.z, g at caustics.w

float2 oceanCascadeOffset(uint c)
{
    return c == 0u ? ocean.offsets[0].xy : (c == 1u ? ocean.offsets[0].zw : ocean.offsets[1].xy);
}

// Texture coordinate of cascade c at `local` (world xz - anchor). Texel i sits at i * size / N.
float2 oceanUv(float2 local, uint c)
{
    return (local + oceanCascadeOffset(c)) / ocean.sizes[c] + 0.5 / kOceanResolution;
}

float oceanMorphDistance(float2 xz, float4 camera)
{
    float2 d = xz - camera.xz;
    return sqrt(dot(d, d) + camera.w * camera.w);
}

float2 oceanMorphedPosition(OceanNode node, float2 grid, float4 camera, out float distance)
{
    float cell = node.rect.z * ocean.grid.y;
    float2 xz = node.rect.xy + grid * cell;
    distance = oceanMorphDistance(xz, camera);
    float morph = 0.0;
    if (node.morph.y > node.morph.x) morph = saturate((distance - node.morph.x) / (node.morph.y - node.morph.x));
    float2 odd = grid - 2.0 * floor(grid * 0.5);
    return node.rect.xy + (grid - odd * morph) * cell;
}

// Sum of the cascades' displacement at `local`, each at the mip that suits a vertex spacing
// of `footprint` metres.
float3 oceanSampleDisplacement(Texture2DArray<float4> tex, float2 local, float footprint)
{
    float3 d = 0.0;
    [unroll]
    for (uint c = 0u; c < kOceanCascadeCount; ++c)
    {
        float texel = ocean.sizes[c] / kOceanResolution;
        float lod = log2(max(footprint / texel, 1.0));
        d += tex.SampleLevel(oceanSampler, float3(oceanUv(local, c), float(c)), lod).xyz;
    }
    return d;
}

// ---- Local detail: wakes, shore waves (ocean_local.slang fills the textures) --------------------

// Wake height (m) at world xz, faded out toward the grid's border.
float oceanWakeHeight(float2 xz, out float foam)
{
    foam = 0.0;
    if (ocean.wake.w <= 0.0) return 0.0;
    float2 uv = (xz - ocean.wake.xy) * ocean.wake.w;
    if (any(uv <= 0.0) || any(uv >= 1.0)) return 0.0;
    float4 w = oceanWake.SampleLevel(linearClamp, uv, 0.0);
    float2 e = min(uv, 1.0 - uv);
    float fade = saturate(min(e.x, e.y) * 12.0);
    foam = saturate(w.b + w.a) * fade;  // the hull's foam and the propeller's churn
    return w.r * fade;
}

// Water depth (m, below the sea level; large in the open sea) and its gradient at world xz.
float4 oceanDepth(float2 xz)
{
    if (ocean.shoreFrame.w <= 0.0) return float4(1000.0, 0.0, 0.0, 1000.0);
    float2 uv = (xz - ocean.shoreFrame.xy) * ocean.shoreFrame.w;
    if (any(uv <= 0.0) || any(uv >= 1.0)) return float4(1000.0, 0.0, 0.0, 1000.0);
    return oceanShore.SampleLevel(linearClamp, uv, 0.0);
}

// How much of the open-sea waves reach water this shallow: they lose height over the last
// few metres (the shore waves take over).
float oceanShallowScale(float depth)
{
    float reach = max(ocean.shore.z * 2.5, 2.0);
    return lerp(0.12, 1.0, saturate(depth / reach));
}

struct ShoreWave
{
    float3 offset;  // displacement (m): toward the shore and up
    float foam;     // breaking crests and the surf behind them (0..1)
    float breaking; // 0 = a swell, 1 = breaking
};

// Waves that run up a beach: crests parallel to the depth contours, travelling toward the
// shore at the shallow-water speed sqrt(g d) (phase from the travel time 2 sqrt(d) / (s sqrt(g))
// on a slope s), growing as the water gets shallower (shoaling, d^-1/4), steepening and leaning
// forward once their height nears the depth (breaking above about 0.4 d), then foam.
ShoreWave oceanShoreWave(float2 xz, float4 depthInfo)
{
    ShoreWave w;
    w.offset = 0.0;
    w.foam = 0.0;
    w.breaking = 0.0;
    float depth = depthInfo.r;
    float start = ocean.shoreWave.z;
    if (ocean.shoreWave.w <= 0.0 || depth >= start || depthInfo.a <= -0.5) return w;
    float2 gradient = depthInfo.gb;
    float slope = length(gradient);
    if (slope < 1e-3) return w;
    float2 dir = -gradient / slope;  // toward shallower water
    slope = clamp(slope, 0.015, 0.6);
    float omega = ocean.shoreWave.y;
    float d = max(depth, 0.02);
    float phase = omega * ocean.anchor.z + 2.0 * omega * sqrt(d) / (slope * sqrt(9.81));
    float amplitude = ocean.shoreWave.x * pow(start / max(d, 0.4), 0.25);
    amplitude = min(amplitude, 0.32 * d + 0.02);
    float fade = smoothstep(start, start * 0.55, depth) * saturate(depthInfo.a / 0.15 + 0.3);
    amplitude *= fade;
    float breaking = saturate((amplitude / d - 0.22) / 0.18);
    float c = 0.5 + 0.5 * cos(phase);
    float crest = pow(c, 1.0 + 2.5 * breaking);
    float k = omega / sqrt(9.81 * d);
    float lean = min(amplitude * (0.25 + 0.5 * breaking), 0.5 / k);
    w.offset = float3(dir.x, 0.0, dir.y) * (lean * sin(phase)) + float3(0.0, amplitude * (crest * 2.0 - 0.6), 0.0);
    // Foam on the breaking crest and in the surf it leaves behind (the side toward the sea).
    float trail = pow(saturate(0.5 + 0.5 * cos(phase - 0.9)), 3.0);
    w.foam = breaking * saturate(smoothstep(0.75, 1.0, crest) * 0.6 + trail * 0.45) * fade;
    w.breaking = breaking;
    return w;
}

struct OceanVertex
{
    float3 world;          // displaced, this frame
    float3 previousWorld;  // displaced, last frame (its camera's morph, its waves)
    float2 local;          // undisplaced xz - anchor (texture lookups)
    float height;          // vertical displacement (m)
};

OceanVertex oceanVertex(uint vertexId, uint instanceId)
{
    OceanNode node = oceanNodes[instanceId];
    uint side = uint(ocean.grid.x) + 1u;
    float2 grid = float2(float(vertexId % side), float(vertexId / side));
    float distance, previousDistance;
    float2 xz = oceanMorphedPosition(node, grid, ocean.camera, distance);
    float2 previousXz = oceanMorphedPosition(node, grid, ocean.prevCamera, previousDistance);
    float2 local = xz - ocean.anchor.xy;
    float2 previousLocal = previousXz - ocean.anchor.xy;
    float footprint = max(distance * ocean.grid.w, 0.05);
    float previousFootprint = max(previousDistance * ocean.grid.w, 0.05);
    float3 d = oceanSampleDisplacement(oceanDisplacement, local, footprint);
    float3 pd = oceanSampleDisplacement(oceanPreviousDisplacement, previousLocal, previousFootprint);
    // Shallow water: the open-sea waves give way to the shore waves; wakes on top.
    float4 depthInfo = oceanDepth(xz);
    float shallow = oceanShallowScale(depthInfo.r);
    ShoreWave shoreWave = oceanShoreWave(xz, depthInfo);
    float wakeFoam;
    float3 localDetail = shoreWave.offset + float3(0.0, oceanWakeHeight(xz, wakeFoam), 0.0);
    d = d * shallow + localDetail;
    pd = pd * shallow + localDetail;
    OceanVertex v;
    v.world = float3(xz.x + d.x, ocean.grid.z + d.y, xz.y + d.z);
    v.previousWorld = float3(previousXz.x + pd.x, ocean.grid.z + pd.y, previousXz.y + pd.z);
    v.local = local;
    v.height = d.y;
    return v;
}
