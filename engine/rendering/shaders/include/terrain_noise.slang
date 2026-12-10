// The terrain height function on the GPU: a line-for-line mirror of
// engine/simulation/TerrainNoise.cpp (keep the two identical: same constants, same
// operations in the same order). The CPU builds the heights physics and Lua use; the GPU
// builds the heights the renderer draws; tests/simulation/TerrainGpuTests.cpp checks that
// they agree (fast math leaves about a millimetre).
#pragma once

struct TerrainGenParams
{
    float4 shape0;  // x 1 / feature size, y lacunarity, z gain, w ridges
    float4 shape1;  // x warp, y erosion, z valley shape, w height (m)
    float4 grid;    // x spacing (m), y size (m), z border (fraction of the size), w island (fraction of the half size)
    uint4 counts;   // x octaves, y ridge octaves, z seed, w samples per side
    uint4 band;     // x first row of this dispatch, y rows, z first column, w columns (0 = all; normals, patches)
};

uint latticeHash(int x, int y, uint seed)
{
    uint h = uint(x) * 0x8da6b343u;
    h ^= uint(y) * 0xd8163841u;
    h ^= seed * 0xcb1ab31fu;
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    h ^= h >> 16;
    return h;
}

float2 latticeGradient(uint h)
{
    return float2(float(h & 0xFFFFu) * 3.0518043793392844e-5 - 1.0, float(h >> 16) * 3.0518043793392844e-5 - 1.0);
}

// Gradient noise with derivatives: x value, yz d/dx, d/dy.
float3 gradientNoiseD(float x, float y, uint seed)
{
    float fx = floor(x);
    float fy = floor(y);
    int ix = int(fx);
    int iy = int(fy);
    float u = x - fx;
    float v = y - fy;
    float su = u * u * u * (u * (u * 6.0 - 15.0) + 10.0);
    float sv = v * v * v * (v * (v * 6.0 - 15.0) + 10.0);
    float dsu = 30.0 * u * u * (u * (u - 2.0) + 1.0);
    float dsv = 30.0 * v * v * (v * (v - 2.0) + 1.0);
    float2 ga = latticeGradient(latticeHash(ix, iy, seed));
    float2 gb = latticeGradient(latticeHash(ix + 1, iy, seed));
    float2 gc = latticeGradient(latticeHash(ix, iy + 1, seed));
    float2 gd = latticeGradient(latticeHash(ix + 1, iy + 1, seed));
    float va = ga.x * u + ga.y * v;
    float vb = gb.x * (u - 1.0) + gb.y * v;
    float vc = gc.x * u + gc.y * (v - 1.0);
    float vd = gd.x * (u - 1.0) + gd.y * (v - 1.0);
    float k1 = vb - va;
    float k2 = vc - va;
    float k4 = va - vb - vc + vd;
    float dx = ga.x + (gb.x - ga.x) * su + (gc.x - ga.x) * sv + (ga.x - gb.x - gc.x + gd.x) * su * sv +
               dsu * (k1 + k4 * sv);
    float dy = ga.y + (gb.y - ga.y) * su + (gc.y - ga.y) * sv + (ga.y - gb.y - gc.y + gd.y) * su * sv +
               dsv * (k2 + k4 * su);
    return float3(va + k1 * su + k2 * sv + k4 * su * sv, dx, dy);
}

float gradientNoise(float x, float y, uint seed)
{
    float fx = floor(x);
    float fy = floor(y);
    int ix = int(fx);
    int iy = int(fy);
    float u = x - fx;
    float v = y - fy;
    float su = u * u * u * (u * (u * 6.0 - 15.0) + 10.0);
    float sv = v * v * v * (v * (v * 6.0 - 15.0) + 10.0);
    float2 ga = latticeGradient(latticeHash(ix, iy, seed));
    float2 gb = latticeGradient(latticeHash(ix + 1, iy, seed));
    float2 gc = latticeGradient(latticeHash(ix, iy + 1, seed));
    float2 gd = latticeGradient(latticeHash(ix + 1, iy + 1, seed));
    float va = ga.x * u + ga.y * v;
    float vb = gb.x * (u - 1.0) + gb.y * v;
    float vc = gc.x * u + gc.y * (v - 1.0);
    float vd = gd.x * (u - 1.0) + gd.y * (v - 1.0);
    float k1 = vb - va;
    float k2 = vc - va;
    float k4 = va - vb - vc + vd;
    return va + k1 * su + k2 * sv + k4 * su * sv;
}

float terrainWarpFbm(float x, float y, uint seed)
{
    float sum = 0.0;
    float amp = 0.5;
    for (uint o = 0u; o < 3u; ++o)
    {
        sum += amp * gradientNoise(x, y, seed + o);
        float nx = 2.0 * (0.8 * x - 0.6 * y);
        float ny = 2.0 * (0.6 * x + 0.8 * y);
        x = nx;
        y = ny;
        amp *= 0.5;
    }
    return sum;
}

// Height in metres at local position (x, z).
float terrainHeight(TerrainGenParams p, float x, float z)
{
    float invFeature = p.shape0.x;
    float lacunarity = p.shape0.y;
    float gain = p.shape0.z;
    float ridges = p.shape0.w;
    float warp = p.shape1.x;
    float erosion = p.shape1.y;
    float valleyShape = p.shape1.z;
    float heightScale = p.shape1.w;
    uint octaves = p.counts.x;
    uint ridgeOctaves = p.counts.y;
    uint seed = p.counts.z;

    float px = x * invFeature;
    float pz = z * invFeature;

    // 1. Domain warp.
    float wx = terrainWarpFbm(px * 0.5 + 5.2, pz * 0.5 + 1.3, seed ^ 0x51u);
    float wz = terrainWarpFbm(px * 0.5 + 1.7, pz * 0.5 + 9.2, seed ^ 0xA7u);
    float qx = px + warp * wx;
    float qz = pz + warp * wz;

    // 2. Base: fBm with slope-damped octaves.
    float a = 0.0, b = 1.0, norm = 0.0, ddx = 0.0, ddz = 0.0;
    float nx = qx, nz = qz;
    for (uint o = 0u; o < octaves; ++o)
    {
        float3 n = gradientNoiseD(nx, nz, seed + 17u * o);
        ddx += n.y;
        ddz += n.z;
        a += b * n.x / (1.0 + erosion * (ddx * ddx + ddz * ddz));
        norm += b;
        b *= gain;
        float rx = lacunarity * (0.8 * nx - 0.6 * nz);
        float rz = lacunarity * (0.6 * nx + 0.8 * nz);
        nx = rx;
        nz = rz;
    }
    // 3. Normalized base height with widened valleys.
    float h = saturate(0.5 + 1.1 * a / norm);
    h = pow(h, valleyShape);

    // 4. Ridged mountains under a low-frequency mask.
    float r = 0.0, amp = 0.5, prev = 1.0;
    float rx = qx * 1.7 + 3.1, rz = qz * 1.7 + 7.7;
    for (uint o = 0u; o < ridgeOctaves; ++o)
    {
        float n = gradientNoise(rx, rz, seed + 101u + 13u * o);
        float t = saturate(1.0 - 1.6 * abs(n));
        t = t * t;
        r += t * amp * prev;
        prev = t;
        amp *= gain;
        float sx = lacunarity * (0.8 * rx - 0.6 * rz);
        float sz = lacunarity * (0.6 * rx + 0.8 * rz);
        rx = sx;
        rz = sz;
    }
    float mask = smoothstep(-0.12, 0.38, gradientNoise(qx * 0.45 + 11.5, qz * 0.45 + 4.2, seed + 211u));
    // 5. Rim: within `border` of an edge the ground rises and the ridges take over.
    float size = p.grid.y;
    float border = p.grid.z;
    float rim = 0.0;
    if (border > 0.0)
    {
        float wobble = 0.12 * border * (wx + wz);
        float ex = min(x, size - x) / size + wobble;
        float ez = min(z, size - z) / size - wobble;
        float rx = smoothstep(border, 0.0, ex);
        float rz = smoothstep(border, 0.0, ez);
        rim = min(rx * rx + rz * rz, 1.0);  // rounded corners
        mask = max(mask, rim);
    }
    h += ridges * mask * r * (0.35 + 0.65 * h);
    h += rim * (0.25 + 0.55 * r);
    // 6. Island: radial falloff toward the edges, the inside lifted to at least 20% of the height.
    float island = p.grid.w;
    if (island > 0.0)
    {
        float cx = x / size - 0.5;
        float cz = z / size - 0.5;
        float radius = 2.0 * sqrt(cx * cx + cz * cz) + 0.18 * island * (wx - wz);
        float fall = smoothstep(1.0, 1.0 - island, radius);
        h = (0.2 + 0.8 * h) * fall;
    }
    return h * heightScale;
}
