// Water lighting shared by the ocean (ocean.slang) and the terrain water (water.slang), so both
// surfaces look like the same water (README "Ocean", "Terrain water"). The callers compute the
// surface (normal, roughness, foam coverage) from their own waves; this file lights it:
//
//   - waterReflection: Fresnel (F0 0.02, less on rough water) between the prefiltered environment
//     and the sun's GGX highlight;
//   - waterBelow: the scene behind the surface (half-resolution refraction copy, offset by the
//     normal) attenuated by the water column per channel (absorption from the clarity and the
//     shallow color), the light the water scatters (deep color, lit by the sun and the sky), and
//     the caustics the caller focuses on the floor;
//   - waterSubsurface: light through thin crests facing away from the sun;
//   - waterUnderside: the surface seen from below (Snell's window);
//   - waterUnderwaterTerms: the full-screen tint and light shafts with the camera under water.
//
// Caustics differ per surface (the ocean's tile, the terrain water's flow), so the functions that
// need them take an IWaterCaustics.
//
// Needs include/pbr_lighting.slang (frame, IBL maps, shadow map, samplers) included before, with
// NO_PROBE_LIGHTING defined (t13 and t15 belong to the water); the probe volume binds at b5 / t19.
#pragma once

#include "probe_common.slang"

// Light probes (README "Light probes"): water inside a probe volume (a pool, a flooded hall) takes
// the volume's irradiance instead of the open sky's; t13 and t15 are the water's own here, so the
// volume binds at b5 and t19 and is sampled directly (8 probes, only where the volume covers).
[[vk::binding(5)]] ConstantBuffer<ProbeLightingData> waterProbes : register(b5);
[[vk::binding(83)]] Texture2D<float4> waterProbeAtlas : register(t19);

// The optical properties of a body of water.
struct WaterOptics
{
    float3 deepColor;     // light scattered back by deep water
    float subsurface;     // light through crests (0..2)
    float3 absorption;    // per metre, per channel
    float refraction;     // distortion of what is seen through the surface (0..2)
    float3 shallowColor;  // tint of the light through crests
    float3 foamColor;
};

// Where the light the waves focus on a floor comes from: 1 = no caustics.
interface IWaterCaustics
{
    // The focus on a floor `depth` metres under the surface, where the refracted sun ray that
    // reaches it entered the water at world xz `entry`.
    float focus(float2 entry, float depth, float lodBias);
};

struct NoWaterCaustics : IWaterCaustics
{
    float focus(float2 entry, float depth, float lodBias) { return 1.0; }
};

float3 waterSkyIrradiance(float3 world, float3 V, float3 sky)
{
    float covered;
    float4 e = sampleProbeVolumes(waterProbes, waterProbeAtlas, linearClamp, world, float3(0.0, 1.0, 0.0), V, covered);
    return sky * (1.0 - e.a) + e.rgb * frame.iblParams.x;
}

// Sun shadow on the water: one bilinear comparison tap of the cascade that covers the pixel
// (the surface moves and TAA blends frames, so a 9-tap PCF buys nothing visible), fading out
// over the last 10% of the shadow distance.
float waterShadow(float3 world, float viewDepth, out uint cascade)
{
    cascade = kCascadeCount;
    if (frame.shadowParams.w == 0.0) return 1.0;
    for (uint c = 0; c < kCascadeCount; ++c)
    {
        if (viewDepth < frame.cascadeSplits[c]) { cascade = c; break; }
    }
    if (cascade >= kCascadeCount) return 1.0;
    float3 p = world + float3(0.0, frame.cascadeTexelSize[cascade] * 2.0, 0.0);
    float4 clip = mul(frame.cascadeViewProj[cascade], float4(p, 1.0));
    float2 uv = clip.xy * float2(0.5, -0.5) + 0.5;
    if (any(uv < 0.0) || any(uv > 1.0) || clip.z < 0.0 || clip.z > 1.0) return 1.0;
    float s = shadowMap.SampleCmpLevelZero(shadowSampler, float3(uv, float(cascade)), clip.z);
    float last = frame.cascadeSplits[kCascadeCount - 1];
    return lerp(s, 1.0, saturate((viewDepth - last * 0.9) / (last * 0.1)));
}

// The caustics texture (ocean_local.slang oceanCaustics: r focus at params.z metres, g at
// params.w) at `uv` for a floor `depth` metres down: deeper floors see a softer, weaker pattern
// (blurrier mips, then it fades out). params.y is the strength (0 = off).
float waterCausticsFocus(Texture2D<float4> caustics, SamplerState s, float2 uv, float depth, float4 params, float lodBias)
{
    if (params.y <= 0.0 || depth <= 0.0) return 1.0;
    float lod = log2(1.0 + depth * 0.2) + lodBias;
    float4 c = caustics.SampleLevel(s, uv, lod);
    float focus = lerp(c.r, c.g, saturate((depth - params.z) / max(params.w - params.z, 0.1)));
    float fade = saturate(depth / 0.3) * exp(-depth / 14.0);
    return max(1.0 + params.y * (focus - 1.0) * fade, 0.0);
}

// The sun's direction of travel under the surface (refracted at the calm surface).
float3 waterSunUnderwater()
{
    float3 T = refract(normalize(frame.sunDirection.xyz), float3(0.0, 1.0, 0.0), 1.0 / 1.33);
    if (dot(T, T) < 1e-4 || T.y > -0.05) T = normalize(float3(frame.sunDirection.x, -1.0, frame.sunDirection.z));
    return T;
}

// Where the refracted sun ray that reaches `p` (under a surface at height `surfaceY`) entered the water.
float2 waterSunEntry(float3 p, float3 T, float surfaceY)
{
    float depth = max(surfaceY - p.y, 0.0);
    return p.xz - T.xz * (depth / max(-T.y, 0.05));
}

// Light scattered back by the water body (single scattering, isotropic): the deep color under
// the sun (refracted in, so not cut off at grazing sun) and the sky.
float3 waterScattered(WaterOptics o, float3 sun, float3 L, float3 skyIrradiance)
{
    return o.deepColor * (sun * (0.35 + 0.65 * saturate(L.y)) + skyIrradiance) / PI;
}

struct WaterReflection
{
    float fresnel;
    float3 environment;  // prefiltered environment along the reflected ray
    float3 specular;     // the sun's highlight
};

WaterReflection waterReflection(float3 N, float3 V, float3 L, float NoV, float NoL, float alpha, float roughness, float3 sun)
{
    WaterReflection r;
    // Fresnel of water (F0 = 0.02), Schlick.
    r.fresnel = 0.02 + 0.98 * pow(1.0 - NoV, 5.0);
    // Rough water reflects less at grazing angles (shadowing of the wave facets).
    r.fresnel *= lerp(1.0, 0.7, saturate(roughness * 1.5 - 0.3));
    float3 R = reflect(-V, N);
    R.y = abs(R.y);
    r.environment = prefilteredMap.SampleLevel(linearClamp, R, roughness * frame.iblParams.y).rgb * frame.iblParams.x;
    // Sun highlight (GGX), clamped so a single pixel cannot hold the sun's full radiance.
    float3 H = normalize(V + L);
    float NoH = saturate(dot(N, H));
    float VoH = saturate(dot(V, H));
    float sunSpecular = D_GGX(NoH, alpha) * V_SmithGGXCorrelated(NoV, max(NoL, 1e-4), alpha) *
                        (0.02 + 0.98 * pow(1.0 - VoH, 5.0)) * NoL;
    r.specular = sun * min(sunSpecular, 120.0);
    return r;
}

struct WaterBelow
{
    float3 under;       // the light from below the surface toward the camera
    float depthBelow;   // vertical depth (m) of the floor seen through the pixel (1e4: none)
    bool hasFloor;
};

// The light from below the surface at a pixel: the scene behind it (refraction copy, offset by the
// normal, scaled by the water in between: no offset at the shoreline) attenuated by the water
// column (the view path plus the depth: shallow water is lit through its own column) and the
// caustics on the floor where the sun reaches it, plus the light the water scatters.
WaterBelow waterBelow<C : IWaterCaustics>(C caustics, Texture2D<float4> refractionColor, Texture2D<float> refractionDepth,
                                          float2 refractionSize, WaterOptics o, float3 world, float3 V,
                                          float viewDistance, float viewDepth, float2 pixel, float3 N, float3 L,
                                          float3 sun, float shadow, float3 skyIrradiance, float surfaceY)
{
    float2 screenUv = pixel * frame.renderSize.zw;
    int2 last = int2(refractionSize) - 1;
    float sceneDepth = refractionDepth.Load(int3(clamp(int2(screenUv * refractionSize), int2(0, 0), last), 0));
    float waterColumn = max(sceneDepth - viewDepth, 0.0);
    float2 offset = N.xz * float2(1.0, -1.0) * o.refraction * 0.06 * saturate(waterColumn * 0.5) /
                    max(viewDepth * 0.08, 1.0);
    float2 refrUv = screenUv + offset;
    float refrDepth = refractionDepth.Load(int3(clamp(int2(refrUv * refractionSize), int2(0, 0), last), 0));
    if (refrDepth < viewDepth)
    {
        refrUv = screenUv;  // what the offset found is in front of the water: no refraction there
        refrDepth = sceneDepth;
    }
    float3 behind = refractionColor.SampleLevel(linearClamp, refrUv, 0).rgb;
    // Path through the water along the (refracted, approximated by the view) ray.
    float rayScale = viewDistance / max(viewDepth, 1e-3);
    float path = refrDepth > 1e5 ? 1e4 : max(refrDepth - viewDepth, 0.0) * rayScale;
    float3 floorPoint = frame.cameraPosition.xyz - V * (refrDepth * rayScale);
    WaterBelow b;
    b.hasFloor = refrDepth <= 1e5;
    b.depthBelow = b.hasFloor ? max(world.y - floorPoint.y, 0.0) : 1e4;
    float3 transmittance = exp(-o.absorption * (path + b.depthBelow));
    if (b.hasFloor && L.y > 0.0)
        behind *= lerp(1.0, caustics.focus(waterSunEntry(floorPoint, waterSunUnderwater(), surfaceY), b.depthBelow, 0.0), shadow);
    float3 viewTransmittance = exp(-o.absorption * path);
    b.under = behind * transmittance + waterScattered(o, sun, L, skyIrradiance) * (1.0 - viewTransmittance);
    return b;
}

// Subsurface light through the crests: the sun behind a wave, seen through its thin top. `crest`
// 0..1: how far above the mean level the point is (relative to the waves' height).
float3 waterSubsurface(WaterOptics o, float3 N, float3 V, float3 L, float NoV, float crest, float3 sun)
{
    float3 Lh = normalize(float3(L.x, 0.0, L.z) + 1e-5);
    float back = pow(saturate(dot(-V, Lh)), 3.0) * saturate(L.y * 4.0 + 0.2);
    float thin = saturate(0.4 + dot(N, -Lh)) * (0.5 + 0.5 * saturate(1.0 - NoV));
    return o.shallowColor * 0.22 * sun * o.subsurface * back * crest * crest * thin;
}

float3 waterFoamLight(WaterOptics o, float3 N, float3 L, float3 sun, float3 skyIrradiance)
{
    return o.foamColor * (sun * saturate(dot(N, L) * 0.6 + 0.4) + skyIrradiance) / PI;
}

// Foam opacity (0..1) from its coverage (0..1, how much foam the simulation holds here) and the
// foam texture's pattern (0..1). Thin, old foam shows only the brightest threads of the pattern,
// half see-through; more coverage widens them into patches, and full coverage fills the patch
// with soft dimples. The transitions are wide on purpose: a narrow step over the texture's cell
// web breaks the edge of a patch into hard-edged shards.
float waterFoamCover(float coverage, float pattern)
{
    float c = saturate(coverage);
    float t = 1.0 - 1.3 * c;
    float threads = smoothstep(t - 0.1, t + 0.5, pattern);
    return threads * smoothstep(0.0, 0.65, c) * 0.94;
}

// Thin foam lets the water's colour through and is a little darker than a full patch.
float3 waterFoamTint(float3 foamLight, float foam)
{
    return foamLight * lerp(0.72, 1.0, foam);
}

// The surface seen from below (the camera under water, or a crest between the camera and the
// rest of the water): the water's own scattered light, plus the sky through Snell's window
// (inside the critical angle, about 49 degrees from the normal; total internal reflection
// beyond it). N faces down, toward the camera.
float3 waterUnderside(WaterOptics o, float3 N, float3 V)
{
    float3 L = -frame.sunDirection.xyz;
    float3 sun = frame.sunColor.rgb * saturate(L.y * 4.0);
    float3 skyIrradiance = irradianceMap.SampleLevel(linearClamp, float3(0.0, 1.0, 0.0), 0).rgb * frame.iblParams.x;
    float3 scattered = waterScattered(o, sun, L, skyIrradiance);
    float cosine = saturate(dot(N, V));
    float window = smoothstep(0.62, 0.72, cosine);
    float3 through = refract(-V, N, 1.33);
    float3 sky = prefilteredMap.SampleLevel(linearClamp, normalize(through + float3(0.0, 1e-3, 0.0)), 1.0).rgb *
                 frame.iblParams.x;
    return scattered * 1.5 + sky * window * 0.9;
}

// ---- Under water ------------------------------------------------------------------------------
// With the camera below the surface, two full-screen draws after the surface: the first
// multiplies the scene by the water's transmittance along each view ray (to the scene behind,
// or to the calm surface for rays going up), the second adds the light the water scatters along
// it (blend states set by the pipelines: Zero/SrcColor, then One/One).

float waterUnderwaterNoise(float2 pixel)
{
    float2 p = pixel + frac(frame.jitter.xy * 517.0) * 64.0;
    return frac(52.9829189 * frac(dot(p, float2(0.06711056, 0.00583715))));
}

// Sunlight scattered toward the camera along the view ray under the surface: light shafts. The
// ray is marched in `shafts.y` steps; at each the sun reaches the point through the water above
// it (absorbed), the caustics (where it entered: the shafts flicker with the surface) and the
// shadow map (rocks and hulls cut dark gaps). Forward-scattering phase (Henyey-Greenstein,
// g 0.6): bright toward the sun. shafts: x strength (0 = off), y steps, z max distance (m).
float3 waterLightShafts<C : IWaterCaustics>(C caustics, WaterOptics o, float4 shafts, float surfaceY, float3 dir,
                                            float forward, float distance, float2 pixel)
{
    if (shafts.x <= 0.0) return 0.0;
    float3 L = -frame.sunDirection.xyz;
    if (L.y <= 0.0) return 0.0;
    float3 T = waterSunUnderwater();
    uint steps = clamp(uint(shafts.y), 4u, 48u);
    float marched = min(distance, shafts.z);
    float dt = marched / float(steps);
    float jitter = waterUnderwaterNoise(pixel);
    float3 sum = 0.0;
    for (uint i = 0u; i < steps; ++i)
    {
        float t = (float(i) + jitter) * dt;
        float3 p = frame.cameraPosition.xyz + dir * t;
        float depth = surfaceY - p.y;
        if (depth <= 0.0) continue;
        uint cascade;
        float shadow = waterShadow(p, t * forward, cascade);
        float focus = caustics.focus(waterSunEntry(p, T, surfaceY), depth, 1.0);
        float3 down = exp(-o.absorption * (depth / max(-T.y, 0.05) + t));
        sum += down * (shadow * focus);
    }
    const float g = 0.6;
    float cosTheta = dot(T, -dir);
    float phase = (1.0 - g * g) / (4.0 * PI * pow(max(1.0 + g * g - 2.0 * g * cosTheta, 1e-3), 1.5));
    float3 albedo = o.deepColor / max(max(o.deepColor.r, max(o.deepColor.g, o.deepColor.b)), 1e-3);
    return frame.sunColor.rgb * saturate(L.y * 4.0) * sum * dt * phase * albedo * (shafts.x * 0.5);
}

// The full-screen terms at `uv` (0..1) with the camera under a surface at height `surfaceY`.
void waterUnderwaterTerms<C : IWaterCaustics>(C caustics, WaterOptics o, float4 shafts, float surfaceY,
                                              Texture2D<float> refractionDepth, float2 refractionSize, float2 uv,
                                              float2 pixel, out float3 transmittance, out float3 inscatter,
                                              bool scatterPass)
{
    float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    float4 far = mul(frame.invViewProj, float4(ndc, 1e-4, 1.0));
    float3 dir = normalize(far.xyz / far.w - frame.cameraPosition.xyz);
    float forward = max(-mul(frame.view, float4(dir, 0.0)).z, 1e-3);
    int2 texel = clamp(int2(uv * refractionSize), int2(0, 0), int2(refractionSize) - 1);
    float sceneDistance = refractionDepth.Load(int3(texel, 0)) / forward;
    float rise = surfaceY - frame.cameraPosition.y;
    float surfaceDistance = dir.y > 1e-4 ? rise / dir.y : 1e6;
    float d = min(min(sceneDistance, surfaceDistance), 400.0);
    transmittance = exp(-o.absorption * d);
    float3 L = -frame.sunDirection.xyz;
    float depth = max(rise, 0.0);
    // Sun and sky light reaching the camera's depth (absorbed on the way down).
    float3 down = exp(-o.absorption * depth);
    float3 sun = frame.sunColor.rgb * saturate(L.y * 4.0) * down;
    float3 skyIrradiance = irradianceMap.SampleLevel(linearClamp, float3(0.0, 1.0, 0.0), 0).rgb * frame.iblParams.x * down;
    float3 scattered = waterScattered(o, sun, L, skyIrradiance);
    inscatter = scattered * 1.5 * (1.0 - transmittance);
    if (scatterPass) inscatter += waterLightShafts(caustics, o, shafts, surfaceY, dir, forward, d, pixel);
    // Caustics on what is seen under the water (multiplied in with the transmittance).
    if (!scatterPass && sceneDistance < surfaceDistance && sceneDistance < 400.0 && L.y > 0.0)
    {
        float3 p = frame.cameraPosition.xyz + dir * sceneDistance;
        float below = surfaceY - p.y;
        uint cascade;
        float shadow = waterShadow(p, sceneDistance * forward, cascade);
        transmittance *= lerp(1.0, caustics.focus(waterSunEntry(p, waterSunUnderwater(), surfaceY), below, 0.0), shadow);
    }
}
