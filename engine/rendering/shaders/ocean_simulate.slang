// Ocean wave simulation (README "Ocean"), every frame, three cascades of 256 x 256:
//
//   oceanFftRows     one thread group per row of every cascade's spectrum: evaluates the
//                    spectrum at this frame's time (the mirror of OceanSpectrum.cpp, so no
//                    stored initial spectrum: a changed wind applies at once), packs the
//                    eight real fields into four complex ones and runs the inverse FFT along x
//                    in thread group memory (radix 2, bit-reversed load).
//   oceanFftColumns  one thread group per column: inverse FFT along z, then the assembly:
//                    displacement (dx, dy, dz) and derivatives, the Jacobian of the horizontal
//                    displacement and the foam it leaves (accumulated over frames, decaying).
//   oceanGerstner    the cheap mode: a few Gerstner waves per cascade summed per texel, then
//                    the same assembly.
//
// Fields per mode (h = h(k, t), lambda = choppiness):
//   Dx = i kx/k h lambda, Dz = i kz/k h lambda, Dy = h,
//   Dy_dx = i kx h, Dy_dz = i kz h, Dx_dx = -kx^2/k h lambda, Dz_dz = -kz^2/k h lambda,
//   Dx_dz = -kx kz/k h lambda; packed as c0 = Dx + i Dz, c1 = Dy + i Dx_dz,
//   c2 = Dy_dx + i Dy_dz, c3 = Dx_dx + i Dz_dz (each field is real, so its spectrum is
//   Hermitian and the pair separates into the real and imaginary parts).
// Modes are indexed from -N/2, so texel (x, z) of the transform carries (-1)^(x + z).
//
// Outputs (mip 0, the renderer generates the mips): displacement array (rgb dx, dy, dz in
// metres, a foam 0..1) and derivatives array (Dy_dx, Dy_dz, Dx_dx, Dz_dz), one layer per
// cascade. Bindings: b0 OceanSimParams; storage buffers 8 FFT data (2 x float4 per texel per
// cascade), 9 foam (float per texel per cascade); storage textures u0 displacement, u1
// derivatives.

#include "include/ocean_spectrum.slang"

static const uint kN = 256u;
static const uint kLogN = 8u;

[[vk::binding(0)]] ConstantBuffer<OceanSimParams> sim : register(b0);
[[vk::binding(72)]] RWStructuredBuffer<float4> fftData : register(u8, space1);
[[vk::binding(73)]] RWStructuredBuffer<float> foamData : register(u9, space1);
[[vk::binding(48)]] RWTexture2DArray<float4> displacementOut : register(u0);
[[vk::binding(49)]] RWTexture2DArray<float4> derivativesOut : register(u1);

groupshared float4 shA[2][kN];  // (c0, c1)
groupshared float4 shB[2][kN];  // (c2, c3)

float2 cmul(float2 a, float2 b) { return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
float2 mulI(float2 a) { return float2(-a.y, a.x); }

uint bitReverse(uint i)
{
    return reversebits(i) >> (32u - kLogN);
}

// Inverse FFT of the values in shA[0] / shB[0] (loaded bit-reversed); the result ends in
// shA[r] / shB[r], r returned.
uint fftInShared(uint i)
{
    uint src = 0u;
    [unroll]
    for (uint s = 0u; s < kLogN; ++s)
    {
        uint m = 2u << s;
        uint half = m >> 1;
        uint k = i & (m - 1u);
        uint base = i - k;
        uint j = k < half ? k : k - half;
        float angle = 2.0 * kOceanPi * float(j) / float(m);
        float2 w = float2(cos(angle), sin(angle));
        float4 ea = shA[src][base + j], oa = shA[src][base + j + half];
        float4 eb = shB[src][base + j], ob = shB[src][base + j + half];
        float sign = k < half ? 1.0 : -1.0;
        float4 ra, rb;
        ra.xy = ea.xy + sign * cmul(w, oa.xy);
        ra.zw = ea.zw + sign * cmul(w, oa.zw);
        rb.xy = eb.xy + sign * cmul(w, ob.xy);
        rb.zw = eb.zw + sign * cmul(w, ob.zw);
        shA[1u - src][i] = ra;
        shB[1u - src][i] = rb;
        GroupMemoryBarrierWithGroupSync();
        src = 1u - src;
    }
    return src;
}

uint fftIndex(uint cascade, uint row, uint column)
{
    return ((cascade * kN + row) * kN + column) * 2u;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void oceanFftRows(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
    uint i = gtid.x;      // column (kx index)
    uint row = gid.y;     // kz index
    uint c = gid.z;       // cascade
    int nx = int(i) - int(kN / 2u);
    int nz = int(row) - int(kN / 2u);
    float2 h0 = oceanInitialAmplitude(sim, c, nx, nz);
    float2 minus = oceanInitialAmplitude(sim, c, -nx, -nz);
    float2 h0m = float2(minus.x, -minus.y);
    float4 a = 0.0, b = 0.0;
    if (any(h0 != 0.0) || any(h0m != 0.0))
    {
        float dk = 2.0 * kOceanPi / sim.sizes[c];
        float kx = float(nx) * dk, kz = float(nz) * dk;
        float k = sqrt(kx * kx + kz * kz);
        uint quantum = oceanFrequencyQuantum(k, sim.sizes.w);
        float q = float(quantum) * sim.time.y;
        float phase = 2.0 * kOceanPi * (q - floor(q));
        float cs = cos(phase), sn = sin(phase);
        // h = h0 e^(-i phase) + conj(h0(-k)) e^(i phase)
        float2 ea = float2(h0.x * cs + h0.y * sn, h0.y * cs - h0.x * sn);
        float2 eb = float2(h0m.x * cs - h0m.y * sn, h0m.y * cs + h0m.x * sn);
        float2 h = ea + eb;
        float chop = sim.wind.w;
        float2 ih = mulI(h);
        float2 dx = ih * (kx / k) * chop;
        float2 dz = ih * (kz / k) * chop;
        float2 dyDx = ih * kx;
        float2 dyDz = ih * kz;
        float2 dxDx = -h * (kx * kx / k) * chop;
        float2 dzDz = -h * (kz * kz / k) * chop;
        float2 dxDz = -h * (kx * kz / k) * chop;
        a.xy = dx + mulI(dz);
        a.zw = h + mulI(dxDz);
        b.xy = dyDx + mulI(dyDz);
        b.zw = dxDx + mulI(dzDz);
    }
    uint r = bitReverse(i);
    shA[0][r] = a;
    shB[0][r] = b;
    GroupMemoryBarrierWithGroupSync();
    uint src = fftInShared(i);
    uint o = fftIndex(c, row, i);
    fftData[o] = shA[src][i];
    fftData[o + 1u] = shB[src][i];
}

// Foam from the Jacobian of the horizontal displacement (crests folding over), accumulated
// over frames and fading.
float accumulateFoam(uint index, uint c, float jacobian)
{
    float fresh = saturate((sim.foamThreshold[c] - jacobian) * sim.foamGain[c]);
    float previous = sim.time.w != 0.0 ? 0.0 : foamData[index];
    float foam = max(previous * exp(-sim.foam.z * sim.time.z), fresh);
    foamData[index] = foam;
    return foam;
}

void writeTexel(uint2 texel, uint c, float3 d, float dyDx, float dyDz, float dxDx, float dzDz, float dxDz)
{
    float jacobian = (1.0 + dxDx) * (1.0 + dzDz) - dxDz * dxDz;
    float foam = accumulateFoam((c * kN + texel.y) * kN + texel.x, c, jacobian);
    displacementOut[uint3(texel, c)] = float4(d, foam);
    derivativesOut[uint3(texel, c)] = float4(dyDx, dyDz, dxDx, dzDz);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void oceanFftColumns(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
    uint i = gtid.x;    // row (z)
    uint column = gid.y;
    uint c = gid.z;
    uint o = fftIndex(c, i, column);
    uint r = bitReverse(i);
    shA[0][r] = fftData[o];
    shB[0][r] = fftData[o + 1u];
    GroupMemoryBarrierWithGroupSync();
    uint src = fftInShared(i);
    float s = ((column + i) & 1u) != 0u ? -1.0 : 1.0;
    float4 a = shA[src][i] * s;
    float4 b = shB[src][i] * s;
    // a = (Dx, Dz, Dy, Dx_dz), b = (Dy_dx, Dy_dz, Dx_dx, Dz_dz)
    writeTexel(uint2(column, i), c, float3(a.x, a.z, a.y), b.x, b.y, b.z, b.w, a.w);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void oceanGerstner(uint3 id : SV_DispatchThreadID)
{
    uint c = id.z;
    if (id.x >= kN || id.y >= kN) return;
    float size = sim.sizes[c];
    float2 p = float2(id.xy) * (size / float(kN));
    float chop = sim.wind.w;
    float3 d = 0.0;
    float dyDx = 0.0, dyDz = 0.0, dxDx = 0.0, dzDz = 0.0, dxDz = 0.0;
    for (uint w = 0u; w < 8u; ++w)
    {
        float4 wave = sim.gerstner[(c * 8u + w) * 2u];
        float phase0 = sim.gerstner[(c * 8u + w) * 2u + 1u].x;
        float amplitude = wave.z;
        if (amplitude <= 0.0) continue;
        float2 kv = wave.xy;
        float k = length(kv);
        float q = wave.w * sim.time.y;
        float timePhase = 2.0 * kOceanPi * (q - floor(q));
        float theta = dot(kv, p) - timePhase + phase0;
        float cs = cos(theta), sn = sin(theta);
        float2 dir = kv / k;
        d.y += amplitude * cs;
        d.x -= chop * dir.x * amplitude * sn;
        d.z -= chop * dir.y * amplitude * sn;
        dyDx -= amplitude * sn * kv.x;
        dyDz -= amplitude * sn * kv.y;
        dxDx -= chop * kv.x * dir.x * amplitude * cs;
        dzDz -= chop * kv.y * dir.y * amplitude * cs;
        dxDz -= chop * kv.y * dir.x * amplitude * cs;
    }
    writeTexel(id.xy, c, d, dyDx, dyDz, dxDx, dzDz, dxDz);
}
