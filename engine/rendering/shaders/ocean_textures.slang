// Ocean foam texture, generated once at renderer init (README "Ocean"). Tileable, 512 x 512
// RGBA8 (mips generated after):
//   r  lacy foam: the edges of three octaves of cellular (Worley) noise, the web that sea foam
//      forms as bubbles burst;
//   g  bubble clusters: the inside of small cells, broken up by value noise;
//   b  low-frequency value noise (breaks up the shore bands);
//   a  1.
// Bindings: u0 output (mip 0).

[[vk::binding(48)]] RWTexture2D<float4> foamOut : register(u0);

static const uint kSize = 512u;

uint hash2(uint2 p, uint seed)
{
    uint h = p.x * 0x8da6b343u ^ p.y * 0xd8163841u ^ seed * 0xcb1ab31fu;
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    h ^= h >> 16;
    return h;
}

float2 random2(uint2 cell, uint seed)
{
    uint h = hash2(cell, seed);
    return float2(float(h & 0xFFFFu), float(h >> 16)) / 65535.0;
}

// Periodic Worley noise with `cells` cells per side: (F1, F2) distances in cell units.
float2 worley(float2 uv, uint cells, uint seed)
{
    float2 p = uv * float(cells);
    float2 base = floor(p);
    float f1 = 8.0, f2 = 8.0;
    for (int j = -1; j <= 1; ++j)
    {
        for (int i = -1; i <= 1; ++i)
        {
            float2 cell = base + float2(i, j);
            uint2 wrapped = uint2((int2(cell) + int(cells)) % int(cells));
            float2 point = cell + 0.15 + 0.7 * random2(wrapped, seed);
            float d = length(point - p);
            if (d < f1)
            {
                f2 = f1;
                f1 = d;
            }
            else if (d < f2)
            {
                f2 = d;
            }
        }
    }
    return float2(f1, f2);
}

float valueNoise(float2 uv, uint cells, uint seed)
{
    float2 p = uv * float(cells);
    float2 base = floor(p);
    float2 f = p - base;
    f = f * f * (3.0 - 2.0 * f);
    int2 b = int2(base);
    int n = int(cells);
    float v00 = random2(uint2((b + int2(0, 0) + n) % n), seed).x;
    float v10 = random2(uint2((b + int2(1, 0) + n) % n), seed).x;
    float v01 = random2(uint2((b + int2(0, 1) + n) % n), seed).x;
    float v11 = random2(uint2((b + int2(1, 1) + n) % n), seed).x;
    return lerp(lerp(v00, v10, f.x), lerp(v01, v11, f.x), f.y);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void generateFoam(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= kSize || id.y >= kSize) return;
    float2 uv = (float2(id.xy) + 0.5) / float(kSize);
    float web = 0.0;
    float weight = 0.0;
    uint cells = 6u;
    float amp = 1.0;
    for (uint o = 0u; o < 3u; ++o)
    {
        float2 f = worley(uv, cells, 11u + o);
        float edgeDistance = f.y - f.x;
        float thickness = 0.06 + 0.1 * valueNoise(uv, cells, 31u + o);
        web += amp * (1.0 - smoothstep(0.0, thickness, edgeDistance));
        weight += amp;
        cells *= 2u;
        amp *= 0.6;
    }
    web /= weight;
    float breakup = valueNoise(uv, 8u, 5u) * 0.6 + valueNoise(uv, 32u, 6u) * 0.4;
    web = saturate(web * (0.55 + 0.9 * breakup));

    float2 b = worley(uv, 48u, 77u);
    float bubbles = (1.0 - smoothstep(0.15, 0.45, b.x)) * valueNoise(uv, 16u, 78u);
    float low = valueNoise(uv, 4u, 90u) * 0.65 + valueNoise(uv, 12u, 91u) * 0.35;
    foamOut[id.xy] = float4(web, saturate(bubbles * 1.4 + web * 0.3), low, 1.0);
}
