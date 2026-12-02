// The ocean's wave spectrum on the GPU: a line-for-line mirror of
// engine/simulation/OceanSpectrum.cpp (keep the two identical: same constants, same operations
// in the same order). The CPU evaluates the long waves that move floating bodies; the GPU
// evaluates every wave; tests/simulation/OceanGpuTests.cpp checks that they agree.
#pragma once

static const float kOceanGravity = 9.81;
static const float kOceanPi = 3.14159265358979;
static const uint kOceanCascades = 3u;

struct OceanSimParams
{
    float4 spectrum;   // x alpha, y peak omega (rad/s), z gamma, w wave scale
    float4 wind;       // xy unit wind direction (x, z), z spread, w choppiness
    float4 sizes;      // xyz cascade tile sizes (m), w 2 pi / repeat period (rad/s per quantum)
    float4 bandMin;    // xyz k_min per cascade (rad/m)
    float4 bandMax;    // xyz k_max per cascade (rad/m)
    float4 time;       // x wave clock wrapped to the repeat period (s), y / repeat period, z frame dt (s), w foam reset (1)
    float4 foam;       // x unused, y unused, z decay per second, w calm (1 = no waves)
    float4 foamThreshold;  // xyz Jacobian below which foam forms, per cascade (OceanSpectrum.h: FoamThresholds)
    float4 foamGain;       // xyz per cascade: foam strength per unit of Jacobian below the threshold
    uint4 counts;      // x resolution, y log2 resolution, z seed, w ping-pong index of the output
    float4 gerstner[kOceanCascades * 8u * 2u];  // per wave: (kx, kz, amplitude, quantum), (phase, 0, 0, 0)
};

uint oceanModeHash(uint seed, uint cascade, int nx, int nz)
{
    uint h = uint(nx) * 0x8da6b343u;
    h ^= uint(nz) * 0xd8163841u;
    h ^= (seed + cascade * 0x9e3779b9u) * 0xcb1ab31fu;
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    h ^= h >> 16;
    return h;
}

float2 oceanModeGaussian(uint h)
{
    uint g = h ^ 0x5bd1e995u;
    g ^= g >> 16;
    g *= 0x7feb352du;
    g ^= g >> 15;
    g *= 0x846ca68bu;
    g ^= g >> 16;
    float u1 = (float(h >> 8) + 0.5) * (1.0 / 16777216.0);
    float u2 = float(g >> 8) * (1.0 / 16777216.0);
    float r = sqrt(-2.0 * log(u1));
    float a = 2.0 * kOceanPi * u2;
    return float2(r * cos(a), r * sin(a));
}

float oceanJonswap(OceanSimParams p, float omega)
{
    if (omega <= 0.0) return 0.0;
    float peakOmega = p.spectrum.y;
    float r = peakOmega / omega;
    float r2 = r * r;
    float sigma = omega <= peakOmega ? 0.07 : 0.09;
    float d = omega - peakOmega;
    float peak = exp(-(d * d) / (2.0 * sigma * sigma * peakOmega * peakOmega));
    float o2 = omega * omega;
    return p.spectrum.x * kOceanGravity * kOceanGravity / (o2 * o2 * omega) * exp(-1.25 * r2 * r2) *
           pow(p.spectrum.z, peak);
}

float oceanSpreading(OceanSimParams p, float omega, float theta)
{
    float ratio = omega / p.spectrum.y;
    float beta;
    if (ratio < 0.95)
        beta = 2.61 * pow(ratio, 1.3);
    else if (ratio < 1.6)
        beta = 2.28 * pow(ratio, -1.3);
    else
    {
        float e = -0.4 + 0.8393 * exp(-0.567 * log(ratio * ratio));
        beta = pow(10.0, e);
    }
    float x = min(abs(beta * theta), 15.0);
    float sech = 2.0 / (exp(x) + exp(-x));
    float d = beta / (2.0 * tanh(beta * kOceanPi)) * sech * sech;
    float spread = p.wind.z;
    return (1.0 - spread) * d + spread * (0.5 / kOceanPi);
}

// h0 of mode (nx, nz) of cascade c; 0 outside the cascade's band.
float2 oceanInitialAmplitude(OceanSimParams p, uint c, int nx, int nz)
{
    if (p.foam.w != 0.0) return 0.0;
    float size = p.sizes[c];
    float dk = 2.0 * kOceanPi / size;
    float kx = float(nx) * dk;
    float kz = float(nz) * dk;
    float k = sqrt(kx * kx + kz * kz);
    if (k <= 0.0 || k < p.bandMin[c] || k >= p.bandMax[c]) return 0.0;
    float omega = sqrt(kOceanGravity * k);
    float domega = kOceanGravity / (2.0 * omega);
    float theta = atan2(kx * p.wind.y - kz * p.wind.x, kx * p.wind.x + kz * p.wind.y);
    float s = oceanJonswap(p, omega) * oceanSpreading(p, omega, theta) * domega / k;
    float amplitude = 0.5 * dk * sqrt(s) * p.spectrum.w;
    return oceanModeGaussian(oceanModeHash(p.counts.z, c, nx, nz)) * amplitude;
}

uint oceanFrequencyQuantum(float k, float omegaStep)
{
    float omega = sqrt(kOceanGravity * k);
    return uint(floor(omega / omegaStep));
}
