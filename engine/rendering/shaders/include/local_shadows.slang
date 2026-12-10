// Shadows of point and spot lights (README "Local light shadows"; C++: rendering/LocalShadows.h).
// Included by pbr_lighting.slang. Bindings: b6 LocalShadowData, t18 the local shadow layers
// (a 2D-array depth texture, reverse Z), sampled with the cascades' comparison sampler (s2).
#pragma once

static const uint kMaxLocalShadowLayers = 24;
static const uint kMaxLocalShadowLights = 8;  // = kMaxLights

struct LocalShadowData
{
    float4x4 viewProj[kMaxLocalShadowLayers];
    float4 viewParams[kMaxLocalShadowLayers];  // x texel size per metre of view depth, y near plane
    uint4 lights[kMaxLocalShadowLights];       // x faces 0..3 layers, y faces 4..5 | count << 16, z fade bits
    float4 params;                             // x resolution, y 1 / resolution, z normal offset (texels), w on
};

[[vk::binding(6)]] ConstantBuffer<LocalShadowData> localShadows : register(b6);
[[vk::binding(82)]] Texture2DArray<float> localShadowMap : register(t18);

// 5x5 PCF with 9 bilinear comparison taps (Castano 2013), as the sun's cascades.
float sampleLocalShadowPCF(float2 uv, float depth, float layer, SamplerComparisonState cmp)
{
    float size = localShadows.params.x;
    float invSize = localShadows.params.y;
    float2 st = uv * size;
    float2 base = floor(st + 0.5);
    float s = st.x + 0.5 - base.x;
    float t = st.y + 0.5 - base.y;
    base = (base - 0.5) * invSize;

    float uw0 = 4.0 - 3.0 * s, uw1 = 7.0, uw2 = 1.0 + 3.0 * s;
    float u0 = (3.0 - 2.0 * s) / uw0 - 2.0, u1 = (3.0 + s) / uw1, u2 = s / uw2 + 2.0;
    float vw0 = 4.0 - 3.0 * t, vw1 = 7.0, vw2 = 1.0 + 3.0 * t;
    float v0 = (3.0 - 2.0 * t) / vw0 - 2.0, v1 = (3.0 + t) / vw1, v2 = t / vw2 + 2.0;

    float sum = 0.0;
    sum += uw0 * vw0 * localShadowMap.SampleCmpLevelZero(cmp, float3(base + float2(u0, v0) * invSize, layer), depth);
    sum += uw1 * vw0 * localShadowMap.SampleCmpLevelZero(cmp, float3(base + float2(u1, v0) * invSize, layer), depth);
    sum += uw2 * vw0 * localShadowMap.SampleCmpLevelZero(cmp, float3(base + float2(u2, v0) * invSize, layer), depth);
    sum += uw0 * vw1 * localShadowMap.SampleCmpLevelZero(cmp, float3(base + float2(u0, v1) * invSize, layer), depth);
    sum += uw1 * vw1 * localShadowMap.SampleCmpLevelZero(cmp, float3(base + float2(u1, v1) * invSize, layer), depth);
    sum += uw2 * vw1 * localShadowMap.SampleCmpLevelZero(cmp, float3(base + float2(u2, v1) * invSize, layer), depth);
    sum += uw0 * vw2 * localShadowMap.SampleCmpLevelZero(cmp, float3(base + float2(u0, v2) * invSize, layer), depth);
    sum += uw1 * vw2 * localShadowMap.SampleCmpLevelZero(cmp, float3(base + float2(u1, v2) * invSize, layer), depth);
    sum += uw2 * vw2 * localShadowMap.SampleCmpLevelZero(cmp, float3(base + float2(u2, v2) * invSize, layer), depth);
    return sum / 144.0;
}

// Visibility of light `index` at a surface point (1 = lit or no shadow). `toLight`: light
// position - surface position; `normal`: geometric normal (normal offset); `NoL` its cosine.
float localLightShadow(uint index, float3 worldPosition, float3 toLight, float3 normal, float NoL,
                       SamplerComparisonState cmp)
{
    if (localShadows.params.w == 0.0 || index >= kMaxLocalShadowLights) return 1.0;
    uint4 info = localShadows.lights[index];
    uint count = info.y >> 16;
    if (count == 0u) return 1.0;
    uint face = 0u;
    if (count == 6u)
    {
        // Cube face by the major axis of (point - light): +X -X +Y -Y +Z -Z (LocalShadows.cpp).
        float3 d = -toLight;
        float3 a = abs(d);
        if (a.x >= a.y && a.x >= a.z) face = d.x > 0.0 ? 0u : 1u;
        else if (a.y >= a.z) face = d.y > 0.0 ? 2u : 3u;
        else face = d.z > 0.0 ? 4u : 5u;
    }
    uint layer = (face < 4u ? (info.x >> (8u * face)) : (info.y >> (8u * (face - 4u)))) & 0xFFu;
    float4x4 m = localShadows.viewProj[layer];
    // Normal offset: a fraction of the shadow texel at the receiver's depth, more at grazing angles.
    float viewDepth = mul(m, float4(worldPosition, 1.0)).w;
    float offset = localShadows.viewParams[layer].x * max(viewDepth, 0.0) * localShadows.params.z * (1.0 - 0.5 * NoL);
    float4 clip = mul(m, float4(worldPosition + normal * offset, 1.0));
    if (clip.w <= 1e-4) return 1.0;
    float3 ndc = clip.xyz / clip.w;
    float2 uv = ndc.xy * float2(0.5, -0.5) + 0.5;
    if (any(uv < 0.0) || any(uv > 1.0) || ndc.z <= 0.0 || ndc.z > 1.0) return 1.0;
    float shadow = sampleLocalShadowPCF(uv, ndc.z, float(layer), cmp);
    float fade = asfloat(info.z);
    return lerp(1.0, shadow, saturate(fade));
}
