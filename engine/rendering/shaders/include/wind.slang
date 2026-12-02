// The scene's wind field on the GPU (Phase 9c): a line-for-line mirror of simulation/Wind.cpp
// (wind_at, gust_factor, value_noise), so vegetation sways in the same gusts that push the
// particles. README "Vegetation".
#pragma once

struct WindParams
{
    float4 a;  // xy direction the wind blows toward (x, z), z mean speed (m/s), w gust strength
    float4 b;  // x gust size (m), y turbulence, z gust phase, w swirl phase (wind::WindPhase)
};

static const int kWindLatticeMask = 255;  // wind::kLatticePeriod - 1
static const float kWindSwirlSize = 6.0;  // wind::kSwirlSize

uint windHash3(uint x, uint y, uint seed)
{
    uint h = x * 0x8da6b343u ^ y * 0xd8163841u ^ seed * 0xcb1ab31fu;
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    h ^= h >> 16;
    return h;
}

float windLattice(int x, int y, uint seed)
{
    return float(windHash3(uint(x & kWindLatticeMask), uint(y & kWindLatticeMask), seed) >> 8) * (1.0 / 16777216.0);
}

float windValueNoise(float x, float y, uint seed)
{
    float fx = floor(x), fy = floor(y);
    int ix = int(fx), iy = int(fy);
    float tx = x - fx, ty = y - fy;
    tx = tx * tx * (3.0 - 2.0 * tx);
    ty = ty * ty * (3.0 - 2.0 * ty);
    float a = windLattice(ix, iy, seed), b = windLattice(ix + 1, iy, seed);
    float c = windLattice(ix, iy + 1, seed), d = windLattice(ix + 1, iy + 1, seed);
    float top = a + (b - a) * tx;
    return top + ((c + (d - c) * tx) - top) * ty;
}

float windGustFactor(WindParams w, float3 p)
{
    float gusts = w.a.w;
    if (gusts <= 0.0) return 1.0;
    float2 d = w.a.xy;
    float size = w.b.x;
    float u = (p.x * d.x + p.z * d.y) / size - w.b.z;
    float v = (p.z * d.x - p.x * d.y) / (size * 2.0);
    float g = 0.65 * windValueNoise(u, v, 11u) + 0.35 * windValueNoise(2.1 * u + 17.0, 2.1 * v + 5.0, 12u);
    return 1.0 + gusts * (2.0 * smoothstep(0.35, 0.85, g) - 0.5);
}

// Horizontal wind velocity (x, z) at p (m/s).
float2 windAt(WindParams w, float3 p)
{
    float2 d = w.a.xy;
    float scale = w.a.z * windGustFactor(w, p);
    float turbulence = w.b.y;
    if (turbulence > 0.0)
    {
        float s = w.b.w;
        float x = p.x / kWindSwirlSize, z = p.z / kWindSwirlSize;
        float a = windValueNoise(x + s, z - 0.7 * s, 21u) - 0.5;
        float b = windValueNoise(x - 0.6 * s + 31.0, z + s, 22u) - 0.5;
        float angle = turbulence * a * 1.2;
        float c = cos(angle), sn = sin(angle);
        d = float2(d.x * c - d.y * sn, d.x * sn + d.y * c);
        scale *= 1.0 + turbulence * b * 0.8;
    }
    return d * scale;
}
