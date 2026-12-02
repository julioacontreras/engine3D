// Cloud noise textures (README "Volumetric clouds"), generated once at renderer init. All tile
// exactly (every lattice wraps at the texture's period), so the field repeats without seams.
//   weatherMain (2D, RGBA8): r coverage (large-scale Perlin fbm sharpened by Worley cells: where
//                clouds grow), g type variation, b, a unused.
//   baseMain (3D, RGBA8):    r Perlin-Worley (billowy shapes), g b a Worley fbm at rising
//                frequencies (Schneider 2015).
//   detailMain (3D, RGBA8):  r g b Worley fbm at rising frequencies (erosion of the edges).
// Bindings: b0 NoiseParams, u0 output (2D), u1 output (3D). (Slang numbers the Metal textures of
// a module with several entry points from 0 in declaration order: keep these first and in order.)

struct NoiseParams
{
    uint4 size;  // x texture size (texels per side), y seed
};

[[vk::binding(0)]] ConstantBuffer<NoiseParams> params : register(b0);
[[vk::binding(48)]] RWTexture2D<float4> output2d : register(u0);
[[vk::binding(49)]] RWTexture3D<float4> output3d : register(u1);

uint hash3(uint3 p, uint seed)
{
    uint h = p.x * 0x8da6b343u ^ p.y * 0xd8163841u ^ p.z * 0xcb1ab31fu ^ seed * 0x9e3779b9u;
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    h ^= h >> 16;
    return h;
}

float3 random3(uint3 p, uint seed)
{
    uint h = hash3(p, seed);
    uint h2 = hash3(p, seed + 101u);
    uint h3 = hash3(p, seed + 203u);
    return float3(float(h >> 8), float(h2 >> 8), float(h3 >> 8)) * (1.0 / 16777216.0);
}

uint3 wrap(int3 c, int period)
{
    return uint3(((c % period) + period) % period);
}

// Gradient (Perlin) noise with a period of `period` cells; p in cells. Range about [-1, 1].
float perlin3(float3 p, int period, uint seed)
{
    int3 i = int3(floor(p));
    float3 f = p - float3(i);
    float3 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float result = 0.0;
    float nx[2][2][2];
    [unroll] for (int z = 0; z < 2; ++z)
    [unroll] for (int y = 0; y < 2; ++y)
    [unroll] for (int x = 0; x < 2; ++x)
    {
        int3 c = i + int3(x, y, z);
        float3 g = normalize(random3(wrap(c, period), seed) * 2.0 - 1.0 + 1e-5);
        nx[z][y][x] = dot(g, f - float3(x, y, z));
    }
    float x00 = lerp(nx[0][0][0], nx[0][0][1], u.x), x10 = lerp(nx[0][1][0], nx[0][1][1], u.x);
    float x01 = lerp(nx[1][0][0], nx[1][0][1], u.x), x11 = lerp(nx[1][1][0], nx[1][1][1], u.x);
    result = lerp(lerp(x00, x10, u.y), lerp(x01, x11, u.y), u.z);
    return result * 1.15;
}

// Worley (cellular) noise: 1 - distance to the nearest feature point (one per cell), period
// `period` cells; p in cells. Range [0, 1], 1 at the points.
float worley3(float3 p, int period, uint seed)
{
    int3 i = int3(floor(p));
    float3 f = p - float3(i);
    float best = 8.0;
    for (int z = -1; z <= 1; ++z)
    for (int y = -1; y <= 1; ++y)
    for (int x = -1; x <= 1; ++x)
    {
        int3 o = int3(x, y, z);
        float3 fp = float3(o) + random3(wrap(i + o, period), seed);
        float3 d = fp - f;
        best = min(best, dot(d, d));
    }
    return 1.0 - saturate(sqrt(best));
}

// Worley fbm (three octaves, x2 frequency each) with the base frequency `cells` per tile.
float worleyFbm(float3 uvw, int cells, uint seed)
{
    float f = float(cells);
    return worley3(uvw * f, cells, seed) * 0.625 + worley3(uvw * (f * 2.0), cells * 2, seed + 17u) * 0.25 +
           worley3(uvw * (f * 4.0), cells * 4, seed + 31u) * 0.125;
}

float perlinFbm(float3 uvw, int cells, int octaves, uint seed)
{
    float sum = 0.0, amp = 0.5, norm = 0.0;
    int c = cells;
    for (int o = 0; o < octaves; ++o)
    {
        sum += perlin3(uvw * float(c), c, seed + uint(o) * 13u) * amp;
        norm += amp;
        amp *= 0.5;
        c *= 2;
    }
    return sum / norm;
}

float remap(float v, float lo, float hi, float newLo, float newHi)
{
    return newLo + (v - lo) / (hi - lo) * (newHi - newLo);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void weatherMain(uint3 id : SV_DispatchThreadID)
{
    uint n = params.size.x;
    if (any(id.xy >= n)) return;
    float3 uvw = float3((float2(id.xy) + 0.5) / float(n), 0.37);
    uint seed = params.size.y;
    // Coverage: large weather systems (8 cells per tile: ~4 km at the 32 km tile) with fields of
    // individual clouds inside them (Worley cells, 24 per tile).
    float large = perlinFbm(uvw, 8, 4, seed) * 0.5 + 0.5;
    float cells = worleyFbm(uvw, 24, seed + 7u);
    float coverage = saturate(remap(large, 0.15, 0.85, 0.0, 1.0) * 0.65 + cells * 0.45);
    float type = saturate(perlinFbm(uvw + 0.31, 4, 3, seed + 53u) * 0.8 + 0.5);
    output2d[id.xy] = float4(coverage, type, 0.0, 1.0);
}

[shader("compute")]
[numthreads(4, 4, 4)]
void baseMain(uint3 id : SV_DispatchThreadID)
{
    uint n = params.size.x;
    if (any(id >= n)) return;
    float3 uvw = (float3(id) + 0.5) / float(n);
    uint seed = params.size.y;
    float perlin = saturate(perlinFbm(uvw, 4, 5, seed) * 0.5 + 0.5);
    float w = worleyFbm(uvw, 4, seed + 3u);
    // Perlin-Worley: billowy Worley shapes connected by the Perlin noise.
    float pw = saturate(remap(perlin, w - 1.0, 1.0, 0.0, 1.0));
    float g = worleyFbm(uvw, 8, seed + 11u);
    float b = worleyFbm(uvw, 16, seed + 23u);
    float a = worleyFbm(uvw, 32, seed + 37u);
    output3d[id] = float4(pw, g, b, a);
}

[shader("compute")]
[numthreads(4, 4, 4)]
void detailMain(uint3 id : SV_DispatchThreadID)
{
    uint n = params.size.x;
    if (any(id >= n)) return;
    float3 uvw = (float3(id) + 0.5) / float(n);
    uint seed = params.size.y + 1000u;
    output3d[id] = float4(worleyFbm(uvw, 2, seed), worleyFbm(uvw, 4, seed + 5u), worleyFbm(uvw, 8, seed + 9u), 1.0);
}
