// The terrain's material layer weights (README "Terrain"): which of the four layers (0 grass,
// 1 dirt, 2 rock, 3 snow) shows at a point, from the slope, the height, the landscape noise and
// the large-scale occlusion. Shared by the terrain's shading (terrain.slang) and the grass
// (grass.slang: blades grow where the ground shows grass), so both agree. The CPU scatter of
// vegetation layers uses the same rules without the noise (simulation/VegetationScatter.cpp,
// surface_weights). Needs include/terrain_common.slang (the TerrainUniforms binding).
#pragma once

struct TerrainWeights
{
    float4 w;        // grass, dirt, rock, snow (sum 1)
    float h01;       // height within the terrain's range (0 lowest, 1 highest)
};

// `p`: local position (m), `slopeCos`: the macro normal's y, `largeAO`: the normal map's
// occlusion, `noise`: the landscape noise layer (rgb in [-1, 1]).
TerrainWeights terrainLayerWeights(float3 p, float slopeCos, float largeAO, float3 noise)
{
    float n1 = noise.x, n2 = noise.y, n3 = noise.z;
    float h01 = saturate((p.y - terrain.material1.y) / max(terrain.material1.z - terrain.material1.y, 1.0));
    // Rock: steep ground, and less steep ground higher up (thin alpine soil).
    float rockCos = terrain.material0.z + 0.1 * smoothstep(0.5, 0.9, h01 + 0.1 * n1);
    float rock = 1.0 - smoothstep(rockCos - terrain.material0.w, rockCos + terrain.material0.w,
                                  slopeCos + 0.05 * n2 + 0.02 * n3);
    float snowLine = terrain.material0.x + terrain.material0.y * (1.6 * n1 + 0.6 * n2);
    float snow = smoothstep(snowLine - terrain.material0.y, snowLine + terrain.material0.y, p.y) *
                 smoothstep(0.62, 0.8, slopeCos + 0.1 * n3);
    float dirtNoise = 0.5 + 0.9 * n2 + 0.35 * n3;
    float dirt = smoothstep(1.0 - terrain.material1.x, 1.25 - terrain.material1.x, dirtNoise);
    dirt = max(dirt, smoothstep(0.55, 0.3, largeAO) * 0.5);                                 // hollows and gullies
    dirt = max(dirt, (1.0 - smoothstep(rockCos + 0.01, rockCos + 0.05, slopeCos + 0.03 * n3)) * 0.55);  // just below rock
    if (terrain.material1.w > 0.0)  // beach: sand and pebbles below the beach line, also under water
        dirt = max(dirt, 1.0 - smoothstep(terrain.material1.w - 0.8, terrain.material1.w + 0.8, p.y + 1.2 * n2 + 0.5 * n3));

    TerrainWeights t;
    t.w.w = snow;
    t.w.z = rock * (1.0 - snow);
    t.w.y = dirt * (1.0 - t.w.w - t.w.z);
    t.w.x = 1.0 - t.w.y - t.w.z - t.w.w;
    t.h01 = h01;
    return t;
}

// How dry the grass looks (0 lush .. 1 dry): sunny crests and higher ground dry out, hollows
// stay green.
float terrainGrassDryness(float3 noise, float h01, float largeAO)
{
    return saturate(0.45 + 0.9 * noise.x + 0.35 * noise.y + 0.5 * h01 - 0.6 * (1.0 - largeAO));
}
