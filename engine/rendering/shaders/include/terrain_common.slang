// Terrain geometry shared by the terrain's draw shaders (terrain.slang: depth prepass and
// forward; terrain_shadow.slang: shadow cascades). README "Terrain".
//
// Continuous LOD (CDLOD, Strugar 2009). The CPU selects a quadtree of nodes every frame
// (TerrainRenderer::select_nodes); each selected node is drawn as the same 64 x 64 cell grid
// (no vertex buffer: the vertex id is the grid position) scaled to the node. A node at level
// L has cells of 2^L heightmap texels. Near the far end of its distance range each vertex
// morphs toward the next coarser grid: odd grid vertices slide onto their lower even
// neighbour, so at morph 1 the node is exactly the coarser grid. Neighbouring nodes differ by
// at most one level, and where they meet the finer node is fully morphed, so there are no
// cracks; the morph is continuous in the camera position, so nothing pops when a node splits.
// Heights are read with manual bilinear filtering from the R32F heightmap (exact at texels).
//
// Holes (README "Terrain holes"): t19 is the hole coverage (R8, a mip per LOD level). A vertex
// whose texel is mostly hole at its node's level gets a NaN position, which discards every
// triangle that uses it (the same rule as the physics height field at the finest level).
//
// Bindings used here: b1 TerrainUniforms, t0 heights, t19 holes, storage slot 8 nodes, 9 visible entries.
#pragma once

struct TerrainUniforms
{
    float4 origin;      // xyz world position of local (0, 0, 0) (the -x / -z corner at height 0), w spacing (m)
    float4 size;        // x size (m), y samples per side, z 1 / size, w height scale (m)
    float4 camera;      // xyz camera position (local), w vertical distance term of the morph metric (m)
    float4 prevCamera;  // the same for the previous frame
    float4 grid;        // x cells per node side (64), y 1 / 64, z texture scale, w frame time (s)
    float4 material0;   // x snow height (m), y snow line width (m), z cos(rock slope), w rock blend (cos units)
    float4 material1;   // x dirt amount, y min height (m), z max height (m), w beach height (m, 0 = none)
    float4 grassTint;   // rgb
    float4 dirtTint;
    float4 rockTint;
    float4 snowTint;
    float4 sunShadow;   // x 1 = the sun shadow mask is valid (terrain.slang, beyond the cascades), y 1 = t19 holes bound
    // Baked lightmap (README "Baked lightmaps", terrain): page UV = local xz / size * xy + zw.
    float4 lightmap;
    uint4 lightmapInfo;  // x page + 1 (0 = none), y flags (1 full, 2 directional), z intensity bits, w page size
    // Terrain water (README "Terrain water"): the wetness grid (terrain.slang, storage slot 10).
    float4 water;        // xy grid corner (world xz), z 1 / texel size, w strength (0 = no water)
    uint4 waterSize;     // x, y texels
};

struct TerrainNode
{
    float4 rect;   // x, z of the node's first texel, node size in texels, level
    float4 morph;  // x morph start, y morph end (m; start >= end = no morph), z min height, w max height (m)
};

[[vk::binding(1)]] ConstantBuffer<TerrainUniforms> terrain : register(b1);
[[vk::binding(16)]] Texture2D<float> terrainHeights : register(t0);
[[vk::binding(83)]] Texture2D<float> terrainHoles : register(t19);
[[vk::binding(72)]] StructuredBuffer<TerrainNode> terrainNodes : register(t8, space1);
[[vk::binding(73)]] StructuredBuffer<uint> terrainEntries : register(t9, space1);

static const uint kTerrainGridVertices = 65u;  // per side

float terrainLoadHeight(int2 t)
{
    int last = int(terrain.size.y) - 1;
    return terrainHeights.Load(int3(clamp(t, int2(0, 0), int2(last, last)), 0));
}

// Height at a texel position (bilinear; exact at whole texels).
float terrainSampleHeight(float2 t)
{
    float2 f0 = floor(t);
    float2 f = t - f0;
    int2 i = int2(f0);
    float h00 = terrainLoadHeight(i);
    float h10 = terrainLoadHeight(i + int2(1, 0));
    float h01 = terrainLoadHeight(i + int2(0, 1));
    float h11 = terrainLoadHeight(i + int2(1, 1));
    return lerp(lerp(h00, h10, f.x), lerp(h01, h11, f.x), f.y);
}

// Distance for the morph: horizontal distance combined with the camera's height above (or
// below) the terrain's whole height range. Continuous across nodes, so shared edge vertices
// morph alike (README "Terrain": why not the plain 3D distance).
float terrainMorphDistance(float2 localXZ, float4 camera)
{
    float2 d = localXZ - camera.xz;
    return sqrt(dot(d, d) + camera.w * camera.w);
}

struct TerrainVertex
{
    float3 local;          // this frame, local metres
    float3 previousLocal;  // last frame's camera morph (motion vectors)
    float morph;
    uint level;
    bool hole;  // the vertex sits on a hole: its triangles are discarded (terrainHolePosition)
};

// A clip position that makes the rasterizer drop every triangle using the vertex.
float4 terrainHolePosition()
{
    float nan = asfloat(0x7fc00000u);
    return float4(nan, nan, nan, nan);
}

bool terrainIsHole(TerrainNode node, float2 grid)
{
    if (terrain.sunShadow.y < 0.5)
        return false;
    uint level = uint(node.rect.w);
    float cell = node.rect.z * terrain.grid.y;
    int2 t = int2(node.rect.xy + grid * cell) >> level;
    return terrainHoles.Load(int3(t, int(min(level, 7u)))) > 0.5;
}

float3 terrainMorphedPosition(TerrainNode node, float2 grid, float4 camera, out float morph)
{
    float cell = node.rect.z * terrain.grid.y;  // texels per grid cell
    float spacing = terrain.origin.w;
    float2 t = node.rect.xy + grid * cell;
    float2 xz = t * spacing;
    morph = 0.0;
    if (node.morph.y > node.morph.x)
        morph = saturate((terrainMorphDistance(xz, camera) - node.morph.x) / (node.morph.y - node.morph.x));
    // Odd grid vertices slide onto their lower even neighbour.
    float2 odd = grid - 2.0 * floor(grid * 0.5);
    float2 tm = node.rect.xy + (grid - odd * morph) * cell;
    return float3(tm.x * spacing, terrainSampleHeight(tm), tm.y * spacing);
}

TerrainVertex terrainVertex(uint vertexId, uint instanceId, uint baseInstance)
{
    uint nodeIndex = terrainEntries[instanceId + baseInstance];
    TerrainNode node = terrainNodes[nodeIndex];
    float2 grid = float2(float(vertexId % kTerrainGridVertices), float(vertexId / kTerrainGridVertices));
    TerrainVertex v;
    v.local = terrainMorphedPosition(node, grid, terrain.camera, v.morph);
    float previousMorph;
    v.previousLocal = terrainMorphedPosition(node, grid, terrain.prevCamera, previousMorph);
    v.level = uint(node.rect.w);
    v.hole = terrainIsHole(node, grid);
    return v;
}
