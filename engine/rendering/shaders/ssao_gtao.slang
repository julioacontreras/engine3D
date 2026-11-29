// SSAO pass 2: ground-truth ambient occlusion (GTAO, Jimenez et al. 2016, structured as
// in Intel's XeGTAO) at half resolution. Per texel: a few view-space slices around the
// view vector; in each, the horizon on both sides is searched in screen space, and the
// cosine-weighted visible arc between the two horizons is integrated analytically
// against the projected normal. The result is the fraction of cosine-weighted ambient
// light that reaches the point, i.e. what multiplies irradiance in pbr.slang.
//
// Samples beyond `radius` (world units) fade to the tangent-plane horizon (falloff), so
// distant occluders in front of a surface do not darken it (no dark halos around objects).
// Normals are reconstructed from depth, choosing the neighbour with the smaller depth
// difference on each axis so silhouettes do not produce wrong normals.
//
// Noise: slice rotation and step offsets come from a 4x4 Bayer pattern, which the 5x5
// tent-weighted blur (ssao_blur.slang) averages exactly (all 16 phases weighted equally).
//
// Bindings: b0 SsaoParams, t0 linear depth (half res), u1 raw AO (R16F, half res).

#include "include/common.slang"
#include "include/ssao_common.slang"

[[vk::binding(0)]] ConstantBuffer<SsaoParams> params : register(b0);
[[vk::binding(16)]] Texture2D<float> linearDepth : register(t0);
[[vk::binding(49)]] RWTexture2D<float> aoOut : register(u1);

static const float kBayer4[16] = { 0.0, 8.0, 2.0, 10.0, 12.0, 4.0, 14.0, 6.0,
                                   3.0, 11.0, 1.0, 9.0, 15.0, 7.0, 13.0, 5.0 };

float loadDepth(int2 c)
{
    c = clamp(c, int2(0, 0), int2(params.size.xy) - 1);
    return linearDepth.Load(int3(c, 0));
}

float3 positionAt(int2 c)
{
    return ssaoViewPosition(params, float2(c) + 0.5, loadDepth(c));
}

float fastAcos(float x)
{
    // Lagarde's approximation, max error ~0.0001 rad over [-1, 1].
    float ax = abs(x);
    float r = (-0.156583 * ax + PI * 0.5) * sqrt(max(1.0 - ax, 0.0));
    return x >= 0.0 ? r : PI - r;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void computeMain(uint3 id : SV_DispatchThreadID)
{
    if (any(float2(id.xy) >= params.size.xy)) return;
    int2 c = int2(id.xy);
    float z = loadDepth(c);
    if (z >= kSkyDepth * 0.5)
    {
        aoOut[id.xy] = 1.0;
        return;
    }
    float3 P = ssaoViewPosition(params, float2(c) + 0.5, z);
    float3 V = normalize(-P);

    // Normal from depth: per axis, the neighbour closer in depth.
    float3 pl = positionAt(c + int2(-1, 0));
    float3 pr = positionAt(c + int2(1, 0));
    float3 pu = positionAt(c + int2(0, -1));
    float3 pd = positionAt(c + int2(0, 1));
    float3 dx = abs(pr.z - z) < abs(z - pl.z) ? pr - P : P - pl;
    float3 dy = abs(pd.z - z) < abs(z - pu.z) ? pd - P : P - pu;
    float3 N = normalize(cross(dx, dy));
    if (dot(N, V) < 0.0) N = -N;

    float radius = params.proj.w;
    // World radius -> AO texels at this depth (half the texture height spans 1 NDC unit).
    float radiusPixels = radius * 0.5 * params.size.y / (z * params.proj.y);
    if (radiusPixels < 1.0)
    {
        aoOut[id.xy] = 1.0;
        return;
    }
    radiusPixels = min(radiusPixels, params.params.y);
    float falloffRange = max(params.params.x * radius, 1e-4);

    uint phase = (id.x & 3u) + (id.y & 3u) * 4u;
    float sliceNoise = (kBayer4[phase] + 0.5) / 16.0;
    float stepNoise = frac(sliceNoise * 7.0 + 0.37);  // decorrelated from the slice rotation

    uint sliceCount = uint(params.params.z);
    uint stepCount = uint(params.params.w);
    float visibility = 0.0;
    for (uint s = 0; s < sliceCount; ++s)
    {
        float phi = (float(s) + sliceNoise) * PI / float(sliceCount);
        float2 dir = float2(cos(phi), sin(phi));            // screen space, y down
        float3 directionVec = float3(dir.x, -dir.y, 0.0);  // the same direction in view space (y up)
        float3 orthoDirection = directionVec - dot(directionVec, V) * V;
        float3 axis = normalize(cross(directionVec, V));
        float3 projectedNormal = N - axis * dot(N, axis);
        float projectedLength = length(projectedNormal);
        if (projectedLength < 1e-4) { visibility += 1.0; continue; }
        float signN = dot(orthoDirection, projectedNormal) >= 0.0 ? 1.0 : -1.0;
        float cosN = saturate(dot(projectedNormal, V) / projectedLength);
        float n = signN * fastAcos(cosN);

        // Side +1 samples along +dir (the orthoDirection side), side -1 opposite.
        float horizonCos[2];
        [unroll]
        for (int side = 0; side < 2; ++side)
        {
            float sideSign = side == 0 ? 1.0 : -1.0;
            float lowHorizon = cos(n + sideSign * PI * 0.5);  // tangent plane: no occlusion
            float maxCos = lowHorizon;
            for (uint j = 0; j < stepCount; ++j)
            {
                float t = (float(j) + stepNoise) / float(stepCount);
                t = t * t;  // more samples near the center
                float distance = max(t * radiusPixels, float(j) + 1.0);
                int2 sc = c + int2(round(sideSign * dir * distance));
                float3 S = positionAt(sc);
                float3 delta = S - P;
                float len = length(delta);
                float sampleCos = dot(delta, V) / max(len, 1e-5);
                float weight = saturate((radius - len) / falloffRange);
                maxCos = max(maxCos, lerp(lowHorizon, sampleCos, weight));
            }
            horizonCos[side] = maxCos;
        }
        float h1 = fastAcos(horizonCos[0]);
        float h0 = -fastAcos(horizonCos[1]);
        h0 = n + clamp(h0 - n, -PI * 0.5, PI * 0.5);
        h1 = n + clamp(h1 - n, -PI * 0.5, PI * 0.5);
        float arc0 = (cosN + 2.0 * h0 * sin(n) - cos(2.0 * h0 - n)) * 0.25;
        float arc1 = (cosN + 2.0 * h1 * sin(n) - cos(2.0 * h1 - n)) * 0.25;
        visibility += projectedLength * (arc0 + arc1);
    }
    aoOut[id.xy] = saturate(visibility / float(sliceCount));
}
