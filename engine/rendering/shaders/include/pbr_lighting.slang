// Lighting shared by the scene's forward shaders (pbr.slang, terrain.slang): the frame
// uniforms and the lighting textures with their bindings (b0, t5..t12, t14, s1..s3; light
// probes: b5, t13, t15 unless NO_PROBE_LIGHTING is defined before the include), SSAO
// upsampling, cascaded sun shadows, the BRDF terms of the sun and the punctual lights, and
// the screen-space reflection inputs. A shader that includes it declares its own material
// bindings (b1, t0..t4, s0) and storage buffers. Bindings: see pbr.slang.
#pragma once

#include "common.slang"
#include "fog_apply.slang"
#include "cloud_shadow.slang"
#include "probe_common.slang"
#include "local_shadows.slang"

[[vk::binding(0)]] ConstantBuffer<FrameData> frame : register(b0);
[[vk::binding(21)]] TextureCube irradianceMap : register(t5);
[[vk::binding(22)]] TextureCube prefilteredMap : register(t6);
[[vk::binding(23)]] Texture2D<float4> brdfLut : register(t7);
[[vk::binding(24)]] Texture2DArray<float> shadowMap : register(t8);
[[vk::binding(25)]] Texture2D<float> ssaoTexture : register(t9);
[[vk::binding(26)]] Texture2D<float> ssaoDepth : register(t10);
[[vk::binding(27)]] Texture3D<float4> fogVolume : register(t11);
[[vk::binding(28)]] Texture2D<float> contactShadows : register(t12);
[[vk::binding(30)]] Texture2D<float> cloudShadowMap : register(t14);  // README "Volumetric clouds"
[[vk::binding(33)]] SamplerState linearClamp : register(s1);
[[vk::binding(34)]] SamplerComparisonState shadowSampler : register(s2);
[[vk::binding(35)]] SamplerState dataSampler : register(s3);
#ifndef NO_PROBE_LIGHTING
// Light probes (Phase 10a; README "Light probes"): the volume (its quarter-resolution irradiance
// at t15 when reflection.z is 1) and the reflection probes.
[[vk::binding(5)]] ConstantBuffer<ProbeLightingData> probeLighting : register(b5);
[[vk::binding(29)]] TextureCubeArray<float4> reflectionProbes : register(t13);
[[vk::binding(31)]] Texture2D<float4> probeAtlas : register(t15);
#include "probe_reflections.slang"
#endif

// ---- Ambient occlusion ------------------------------------------------------------------------
// Bilateral upsample of the half-resolution SSAO: the four nearest AO texels, bilinear
// weights times a depth similarity weight, so occlusion does not bleed across silhouettes.
float sampleSsao(float2 pixel, float viewDepth)
{
    if (frame.aoParams.x == 0.0) return 1.0;
    float2 aoSize = frame.aoParams.zw;
    float2 p = pixel * aoSize * frame.renderSize.zw - 0.5;
    float2 base = floor(p);
    float2 f = p - base;
    int2 maxCoord = int2(aoSize) - 1;
    float sum = 0.0;
    float weightSum = 0.0;
    [unroll]
    for (int i = 0; i < 4; ++i)
    {
        int2 o = int2(i & 1, i >> 1);
        int2 c = clamp(int2(base) + o, int2(0, 0), maxCoord);
        float d = ssaoDepth.Load(int3(c, 0));
        float a = ssaoTexture.Load(int3(c, 0));
        float bilinear = (o.x == 1 ? f.x : 1.0 - f.x) * (o.y == 1 ? f.y : 1.0 - f.y);
        float similarity = exp(-abs(d - viewDepth) / (0.03 * viewDepth + 1e-3));
        float w = bilinear * similarity + 1e-5;
        sum += a * w;
        weightSum += w;
    }
    return pow(saturate(sum / weightSum), frame.aoParams.y);
}

// Multi-bounce approximation (Jimenez et al. 2016, GTAO): bright surfaces receive light
// that bounced off their occluders, so their occlusion is weaker.
float3 multiBounceAO(float visibility, float3 albedo)
{
    float3 a = 2.0404 * albedo - 0.3324;
    float3 b = -4.7951 * albedo + 0.6417;
    float3 c = 2.7552 * albedo + 0.6903;
    float x = visibility;
    return max(x, ((x * a + b) * x + c) * x);
}

// ---- Shadows -------------------------------------------------------------------------------
// 5x5 PCF with 9 bilinear comparison taps (the "optimized PCF" weights of Castano 2013).
float sampleShadowPCF(float2 uv, float depth, uint cascade)
{
    float size = frame.shadowParams.z;
    float invSize = 1.0 / size;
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
    float layer = float(cascade);
    sum += uw0 * vw0 * shadowMap.SampleCmpLevelZero(shadowSampler, float3(base + float2(u0, v0) * invSize, layer), depth);
    sum += uw1 * vw0 * shadowMap.SampleCmpLevelZero(shadowSampler, float3(base + float2(u1, v0) * invSize, layer), depth);
    sum += uw2 * vw0 * shadowMap.SampleCmpLevelZero(shadowSampler, float3(base + float2(u2, v0) * invSize, layer), depth);
    sum += uw0 * vw1 * shadowMap.SampleCmpLevelZero(shadowSampler, float3(base + float2(u0, v1) * invSize, layer), depth);
    sum += uw1 * vw1 * shadowMap.SampleCmpLevelZero(shadowSampler, float3(base + float2(u1, v1) * invSize, layer), depth);
    sum += uw2 * vw1 * shadowMap.SampleCmpLevelZero(shadowSampler, float3(base + float2(u2, v1) * invSize, layer), depth);
    sum += uw0 * vw2 * shadowMap.SampleCmpLevelZero(shadowSampler, float3(base + float2(u0, v2) * invSize, layer), depth);
    sum += uw1 * vw2 * shadowMap.SampleCmpLevelZero(shadowSampler, float3(base + float2(u1, v2) * invSize, layer), depth);
    sum += uw2 * vw2 * shadowMap.SampleCmpLevelZero(shadowSampler, float3(base + float2(u2, v2) * invSize, layer), depth);
    return sum / 144.0;
}

float cascadeShadow(uint cascade, float3 worldPosition, float3 geometricNormal, float NoL)
{
    // Normal offset: move the lookup along the surface normal by a fraction of a shadow
    // texel, more at grazing angles. Together with the slope-scaled raster bias in the
    // shadow pass this removes acne without visible peter-panning.
    float offset = frame.cascadeTexelSize[cascade] * frame.shadowParams.x * (1.0 - 0.5 * NoL);
    float3 p = worldPosition + geometricNormal * offset;
    float4 clip = mul(frame.cascadeViewProj[cascade], float4(p, 1.0));
    float2 uv = clip.xy * float2(0.5, -0.5) + 0.5;
    if (any(uv < 0.0) || any(uv > 1.0) || clip.z < 0.0 || clip.z > 1.0) return 1.0;
    return sampleShadowPCF(uv, clip.z, cascade);
}

// The sun through the cloud layer at a world point (1 without clouds).
float sunCloudShadow(float3 worldPosition)
{
    return cloudShadow(frame, cloudShadowMap, linearClamp, worldPosition);
}

// The cascaded shadow map's visibility and the cascade used (for the debug visualization).
float sunShadowCascades(float3 worldPosition, float3 geometricNormal, float NoL, float viewDepth, out uint cascade)
{
    cascade = kCascadeCount;
    if (frame.shadowParams.w == 0.0) return 1.0;
    for (uint c = 0; c < kCascadeCount; ++c)
    {
        if (viewDepth < frame.cascadeSplits[c]) { cascade = c; break; }
    }
    if (cascade >= kCascadeCount) return 1.0;
    float shadow = cascadeShadow(cascade, worldPosition, geometricNormal, NoL);

    // Blend into the next cascade (or fade out after the last) near the far end of this
    // one, so cascade transitions are not visible as seams.
    float splitFar = frame.cascadeSplits[cascade];
    float splitNear = cascade == 0 ? 0.0 : frame.cascadeSplits[cascade - 1];
    float blendStart = splitFar - (splitFar - splitNear) * frame.shadowParams.y;
    if (viewDepth > blendStart)
    {
        float t = saturate((viewDepth - blendStart) / max(splitFar - blendStart, 1e-4));
        float next = cascade + 1 < kCascadeCount ? cascadeShadow(cascade + 1, worldPosition, geometricNormal, NoL) : 1.0;
        shadow = lerp(shadow, next, t);
    }
    return shadow;
}

// Returns the sun's visibility (cascaded shadow map times the clouds' shadow) and the cascade
// used (for the debug visualization).
float sunShadow(float3 worldPosition, float3 geometricNormal, float NoL, float viewDepth, out uint cascade)
{
    return sunShadowCascades(worldPosition, geometricNormal, NoL, viewDepth, cascade) * sunCloudShadow(worldPosition);
}

// ---- Weather on surfaces (README "Weather") -------------------------------------------------
float weatherHash(float2 p)
{
    uint2 q = uint2(int2(floor(p)) + 32768);
    uint h = q.x * 0x8da6b343u ^ q.y * 0xd8163841u;
    h = (h ^ (h >> 13)) * 0x5bd1e995u;
    return float(h >> 8) * (1.0 / 16777216.0);
}

float weatherNoise(float2 p)
{
    float2 i = floor(p);
    float2 f = p - i;
    f = f * f * (3.0 - 2.0 * f);
    float a = weatherHash(i), b = weatherHash(i + float2(1.0, 0.0));
    float c = weatherHash(i + float2(0.0, 1.0)), d = weatherHash(i + float2(1.0, 1.0));
    return lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y);
}

// Rain occlusion (README "Weather"): 1 where the rain reaches `p`, 0 under a roof. The map holds
// the highest surface the rain falls on per cell around the camera (runtime/RainOcclusion.h); a
// surface more than half a metre below it is sheltered. The four nearest cells are blended, so
// the edge of a shelter is soft (rain blown in) over about a cell.
float rainOcclusionHeight(int2 c)
{
    uint i = uint(c.y) * kRainOcclusionSize + uint(c.x);
    uint4 v = frame.rainHeights[i >> 3];
    uint j = (i >> 1) & 3u;
    uint word = j == 0u ? v.x : j == 1u ? v.y : j == 2u ? v.z : v.w;
    return f16tof32((word >> ((i & 1u) * 16u)) & 0xFFFFu) + frame.rainOcclusion.w;
}

float rainExposure(float3 p)
{
    if (frame.rainOcclusion.z <= 0.0) return 1.0;
    float2 g = (p.xz - frame.rainOcclusion.xy) * frame.rainOcclusion.z - 0.5;
    int2 c = int2(floor(g));
    if (any(c < int2(0, 0)) || any(c > int2(int(kRainOcclusionSize) - 2, int(kRainOcclusionSize) - 2))) return 1.0;
    float2 f = g - float2(c);
    float4 e = float4(rainOcclusionHeight(c), rainOcclusionHeight(c + int2(1, 0)),
                      rainOcclusionHeight(c + int2(0, 1)), rainOcclusionHeight(c + int2(1, 1)));
    e = saturate((p.y - e) * 2.0 + 1.0);
    return lerp(lerp(e.x, e.y, f.x), lerp(e.z, e.w, f.x), f.y);
}

// Wet and snowy surfaces (Lagarde 2013, "Water drop"): rain darkens porous materials (the water
// fills their pores and less light scatters back out) and smooths them (a film of water on top),
// most on faces turned up to the sky; on flat ground water gathers in puddles (mirror-smooth,
// flat normal, dark). Snow settles on upward faces. `porosity` 0 = metal or glass, 1 = soil.
void applySurfaceWeather(inout float3 baseColor, inout float roughness, inout float metallic, inout float3 N,
                         float3 geometricNormal, float3 worldPosition, float porosity)
{
    float wet = frame.weather.x;
    float snow = frame.weather.y;
    if (wet <= 0.0 && snow <= 0.0) return;
    // Under a roof neither rain nor snow arrives (README "Weather": rain occlusion).
    float exposed = rainExposure(worldPosition);
    wet *= exposed;
    snow *= exposed;
    float up = geometricNormal.y;
    if (wet > 0.0)
    {
        float exposure = saturate(up * 0.6 + 0.5);  // vertical faces get some rain too
        float w = wet * exposure;
        float p = porosity * (1.0 - metallic);
        baseColor *= lerp(1.0, 0.5, w * p);
        roughness = lerp(roughness, roughness * 0.3 + 0.05, w * smoothstep(0.1, 0.7, up));
        // Puddles: flat ground, where a low noise dips; they spread as the ground soaks.
        float flat = smoothstep(0.93, 0.985, up);
        if (flat > 0.0)
        {
            float n = weatherNoise(worldPosition.xz * 0.45) * 0.7 + weatherNoise(worldPosition.xz * 1.9) * 0.3;
            float puddle = saturate((n - (1.08 - wet * 0.55)) * 9.0) * flat * p;
            baseColor *= lerp(1.0, 0.6, puddle);
            roughness = lerp(roughness, 0.03, puddle);
            N = normalize(lerp(N, geometricNormal, puddle));
        }
    }
    if (snow > 0.0)
    {
        float n = weatherNoise(worldPosition.xz * 2.3);
        float cover = saturate((up - 0.55 + n * 0.25) * 4.0) * saturate(snow * 1.4 - n * 0.4);
        baseColor = lerp(baseColor, float3(0.82, 0.84, 0.88), cover);
        roughness = lerp(roughness, 0.7, cover);
        metallic = lerp(metallic, 0.0, cover);
        N = normalize(lerp(N, geometricNormal, cover * 0.7));
    }
}

// ---- Lighting --------------------------------------------------------------------------------
struct Surface
{
    float3 diffuseColor;
    float3 f0;
    float roughness;  // perceptual
    float alpha;      // roughness^2
    float3 energyCompensation;
};

// `diffuseWeight` 0: specular only (lightmapped surfaces in "full" mode take the light's diffuse
// part from the lightmap; README "Baked lightmaps").
float3 directLight(Surface s, float3 N, float3 V, float3 L, float3 radiance, float diffuseWeight = 1.0)
{
    float NoL = saturate(dot(N, L));
    if (NoL <= 0.0) return 0.0;
    float3 H = normalize(V + L);
    float NoV = max(dot(N, V), 1e-4);
    float NoH = saturate(dot(N, H));
    float VoH = saturate(dot(V, H));
    float D = D_GGX(NoH, s.alpha);
    float Vis = V_SmithGGXCorrelated(NoV, NoL, s.alpha);
    float3 F = F_Schlick(s.f0, VoH);
    float3 specular = (D * Vis) * F * s.energyCompensation;
    float3 diffuse = s.diffuseColor * (diffuseWeight / PI);
    return (diffuse + specular) * radiance * NoL;
}

// `geometricNormal`: for the shadow lookups' normal offset (zero: the shading normal is used).
float3 punctualLights(Surface s, float3 N, float3 V, float3 worldPosition, float diffuseWeight = 1.0,
                      float3 geometricNormal = float3(0.0, 0.0, 0.0))
{
    float3 sum = 0.0;
    float3 offsetNormal = dot(geometricNormal, geometricNormal) > 0.0 ? geometricNormal : N;
    uint count = min(frame.debug.z, kMaxLights);
    for (uint i = 0; i < count; ++i)
    {
        Light light = frame.lights[i];
        float3 toLight = light.positionRange.xyz - worldPosition;
        float d2 = max(dot(toLight, toLight), 1e-4);
        float3 L = toLight * rsqrt(d2);
        float attenuation = 1.0 / d2;
        float range = light.positionRange.w;
        if (range > 0.0)
        {
            float r = d2 / (range * range);
            float w = saturate(1.0 - r * r);
            attenuation *= w * w;
        }
        if (light.directionType.w > 0.5)
        {
            float cd = dot(light.directionType.xyz, -L);
            float a = saturate(cd * light.spot.x + light.spot.y);
            attenuation *= a * a;
        }
        // Shadow (README "Local light shadows"): only where the light reaches.
        if (attenuation > 0.0 && dot(N, L) > 0.0)
        {
            float NoLg = saturate(dot(offsetNormal, L));
            attenuation *= localLightShadow(i, worldPosition, toLight, offsetNormal, NoLg, shadowSampler);
        }
        sum += directLight(s, N, V, L, light.color.rgb * attenuation, diffuseWeight);
    }
    return sum;
}

static const float3 kCascadeColors[4] = { float3(1.0, 0.25, 0.25), float3(0.25, 1.0, 0.25),
                                          float3(0.3, 0.45, 1.0), float3(1.0, 1.0, 0.25) };

// What screen-space reflections need from the forward pass (fragmentForwardSsr).
struct ReflectionInputs
{
    float3 normal;
    float roughness;
    float3 specularWeight;  // what multiplies the prefiltered environment (without the IBL scale)
};


// LOD debug view: level 0 white, 1 green, 2 yellow, 3 red.
static const float3 kLodColors[4] = { float3(0.9, 0.9, 0.9), float3(0.15, 0.8, 0.15), float3(0.9, 0.8, 0.1),
                                      float3(0.9, 0.15, 0.1) };

// Octahedral encoding of a unit vector into [0, 1]^2.
float2 octEncode(float3 n)
{
    n /= abs(n.x) + abs(n.y) + abs(n.z);
    float2 p = n.xy;
    if (n.z < 0.0) p = (1.0 - abs(n.yx)) * select(n.xy >= 0.0, 1.0, -1.0);
    return p * 0.5 + 0.5;
}


// ---- Indirect light (Phase 10a) ---------------------------------------------------------------
// Diffuse irradiance (E / pi) and specular radiance of the environment at a surface: the probe
// volume's irradiance where it covers the point (faded to the sky at its edge), the local
// reflection probes, then the sky. The sky values come in already scaled by the IBL intensity.
struct IndirectLight
{
    float3 irradiance;
    float3 specular;
    float probeWeight;      // how much of the irradiance came from the volume (0..1)
    float visibility;       // mean Chebyshev visibility of the probes (debug)
    float localReflection;  // how much of the specular came from local probes (0..1)
};

#ifndef NO_PROBE_LIGHTING
// The quarter-resolution probe irradiance of probe_gather.slang (t15 when
// ProbeLightingData.reflection.z is 1), upsampled like the SSAO: the four nearest
// texels, bilinear weights times depth similarity (their depth: the SSAO depth texel the gather
// used). rgb premultiplied by a (the volume's weight).
float4 sampleProbeGather(float2 pixel, float viewDepth)
{
    float2 aoSize = frame.aoParams.zw;
    float2 size = ceil(aoSize * 0.5);
    float2 p = pixel * aoSize * 0.5 * frame.renderSize.zw - 0.5;
    float2 base = floor(p);
    float2 f = p - base;
    int2 maxCoord = int2(size) - 1;
    float4 sum = 0.0;
    float weightSum = 0.0;
    [unroll]
    for (int i = 0; i < 4; ++i)
    {
        int2 o = int2(i & 1, i >> 1);
        int2 c = clamp(int2(base) + o, int2(0, 0), maxCoord);
        float d = ssaoDepth.Load(int3(min(c * 2, int2(aoSize) - 1), 0));
        float bilinear = (o.x == 1 ? f.x : 1.0 - f.x) * (o.y == 1 ? f.y : 1.0 - f.y);
        float w = bilinear * exp(-abs(d - viewDepth) / (0.03 * viewDepth + 1e-3)) + 1e-5;
        sum += probeAtlas.Load(int3(c, 0)) * w;
        weightSum += w;
    }
    return sum / weightSum;
}
#endif

// `pixel` / `viewDepth`: the fragment's position (the half-resolution probe irradiance).
// `useVolume` false: the diffuse part comes from elsewhere (a lightmap): the volume is not sampled.
IndirectLight indirectLight(float3 position, float3 N, float3 V, float3 R, float roughness, float3 skyIrradiance,
                            float3 skySpecular, float2 pixel, float viewDepth, bool useVolume = true)
{
    IndirectLight o;
    o.irradiance = skyIrradiance;
    o.specular = skySpecular;
    o.probeWeight = 0.0;
    o.visibility = 0.0;
    o.localReflection = 0.0;
#ifndef NO_PROBE_LIGHTING
    // The volume's irradiance comes from the quarter-resolution gather (probe_gather.slang): sampling
    // 8 probes here would cost ~3 ms at 1440p in the forward shaders.
    if (probeLighting.reflection.z == 1u && useVolume)
    {
        float4 g = sampleProbeGather(pixel, viewDepth);
        o.probeWeight = saturate(g.a);
        o.visibility = 1.0;
        o.irradiance = skyIrradiance * (1.0 - o.probeWeight) + g.rgb;
    }
    if (probeLighting.reflection.x > 0)
    {
        o.specular = blendReflectionProbes(position, R, roughness, skySpecular, o.localReflection);
    }
#endif
    return o;
}
