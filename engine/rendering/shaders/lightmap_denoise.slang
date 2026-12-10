// GPU denoiser of a lightmap bake (README "Baked lightmaps", LightmapDenoiser.h): one pass of the
// edge-aware a-trous filter of LightmapBake.cpp (atrous_filter) per dispatch, the same weights:
// a 5x5 B3-spline kernel at `step` texels, times cos^32 of the normals, exp(-distance off the
// texel's plane / texel size), exp(-|luminance difference| / (4 sigma + 2% + eps)), and texels
// farther apart in the world than 3 x texel size x step are never mixed (another chart).
// `sigma` is the center texel's noise estimate (standard deviation of its mean) x the pass's
// scale (halved every pass). Also readPage: a texture array layer read back as float4 (tests).
//
// Bindings: b0 DenoiseParams; storage t8 gbuffer (3 float4 per texel: position + covered,
// normal + texel size, geometric normal + instance), t9 input, u10 output (2 float4 per texel:
// rgb + sigma, direction + valid). readPage: t0 page (2D array), u10 output (float4 per texel).

#include "include/common.slang"

struct DenoiseParams
{
    uint4 size;    // x page size (texels), y step, z layer (readPage), w unused
    float4 scale;  // x sigma scale of this pass
};

[[vk::binding(0)]] ConstantBuffer<DenoiseParams> params : register(b0);
[[vk::binding(16)]] Texture2DArray<float4> page : register(t0);
[[vk::binding(72)]] StructuredBuffer<float4> gbuffer : register(t8, space1);
[[vk::binding(73)]] StructuredBuffer<float4> filterIn : register(t9, space1);
[[vk::binding(74)]] RWStructuredBuffer<float4> filterOut : register(u10, space1);

static const float kKernel[5] = { 1.0 / 16.0, 1.0 / 4.0, 3.0 / 8.0, 1.0 / 4.0, 1.0 / 16.0 };

[shader("compute")]
[numthreads(8, 8, 1)]
void atrous(uint3 id : SV_DispatchThreadID)
{
    uint size = params.size.x;
    if (id.x >= size || id.y >= size) return;
    uint i = id.y * size + id.x;
    float4 c = filterIn[i * 2 + 0];
    float4 d = filterIn[i * 2 + 1];
    if (d.w == 0.0)
    {
        filterOut[i * 2 + 0] = c;
        filterOut[i * 2 + 1] = d;
        return;
    }
    int step = int(params.size.y);
    float3 p = gbuffer[i * 3 + 0].xyz;
    float4 nt = gbuffer[i * 3 + 1];
    float3 n = nt.xyz;
    float texel = max(nt.w, 1e-4);
    float lum = luminance(c.rgb);
    float sl = 4.0 * c.w * params.scale.x + 0.02 * lum + 1e-5;
    float3 cs = 0.0;
    float3 ds = 0.0;
    float ws = 0.0;
    for (int dy = -2; dy <= 2; ++dy)
    {
        int qy = int(id.y) + dy * step;
        if (qy < 0 || qy >= int(size)) continue;
        for (int dx = -2; dx <= 2; ++dx)
        {
            int qx = int(id.x) + dx * step;
            if (qx < 0 || qx >= int(size)) continue;
            uint q = uint(qy) * size + uint(qx);
            float4 qd = filterIn[q * 2 + 1];
            if (qd.w == 0.0) continue;
            float3 pq = gbuffer[q * 3 + 0].xyz - p;
            float dist = length(pq);
            if (dist > 3.0 * texel * float(step) + 1e-4) continue;
            float plane = abs(dot(n, pq)) / texel;
            float wn = pow(max(dot(n, gbuffer[q * 3 + 1].xyz), 0.0), 32.0);
            float3 qc = filterIn[q * 2 + 0].rgb;
            float wl = exp(-abs(luminance(qc) - lum) / sl);
            float w = kKernel[dx + 2] * kKernel[dy + 2] * wn * wl * exp(-plane);
            cs += qc * w;
            ds += qd.xyz * w;
            ws += w;
        }
    }
    if (ws > 0.0)
    {
        c.rgb = cs / ws;
        d.xyz = ds / ws;
    }
    filterOut[i * 2 + 0] = c;
    filterOut[i * 2 + 1] = d;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void readPage(uint3 id : SV_DispatchThreadID)
{
    uint size = params.size.x;
    if (id.x >= size || id.y >= size) return;
    filterOut[id.y * size + id.x] = page.Load(int4(int(id.x), int(id.y), int(params.size.z), 0));
}
