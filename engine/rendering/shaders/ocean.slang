// Ocean surface: vertex displacement and shading (README "Ocean"). Drawn after the opaque
// forward pass into the HDR color (premultiplied blending: the shoreline fades into the
// full-resolution ground), with depth writes, motion vectors and the screen-space reflection
// inputs, so SSR, TAA, particles and fog treat the water like any surface.
//
// Shading, per pixel:
//   - normal from the three cascades' derivatives (anisotropic, mipmapped), the Jacobian of the
//     choppy displacement folded in;
//   - roughness from the slope variance the mips filtered away and the waves shorter than the
//     finest cascade (OceanSpectrum.h: SlopeVarianceTable), plus the normal's screen-space
//     variation: far water widens the sun's reflection into a glitter path instead of
//     sparkling (no fireflies under TAA);
//   - Fresnel (F0 0.02) between the reflection (prefiltered environment; SSR replaces it where
//     it finds the scene) with the sun's GGX highlight, and the light from below: the scene
//     behind the surface (half-resolution copy, offset by the normal) attenuated by the water
//     column it crosses (per-channel absorption: shallows turquoise, depth blue) plus the light
//     scattered by the water itself (deep color, lit by the sun and the sky);
//   - subsurface light through wave crests facing away from the sun;
//   - whitecap foam (Jacobian foam accumulated by the simulation x a procedural foam texture)
//     and shore foam where the water is shallow; the edge fades out within a few centimetres of
//     depth;
//   - sun shadows (cascades), volumetric fog.
//
// Bindings: b0 FrameData, b1 OceanUniforms; t0 displacement, t1 derivatives, t2 foam texture,
// t3 refraction color (half res), t4 refraction depth (half res, view depth), t5..t12 lighting
// (pbr_lighting.slang), t13 last frame's displacement, t15 wakes, t16 water depth, t17 caustics
// (ocean_common.slang, ocean_local.slang); s0 ocean sampler, s1 linear clamp, s2 shadow, s3 data
// sampler; storage slot 8 nodes.

#include "include/common.slang"
#include "include/fog_apply.slang"
#define NO_PROBE_LIGHTING  // t13 is the previous displacement here; the open sea keeps the sky's light
#include "include/pbr_lighting.slang"
#include "include/ocean_common.slang"
#include "include/probe_common.slang"

// Light probes (README "Light probes"): water inside a probe volume (a pool, a flooded hall) takes
// the volume's irradiance instead of the open sky's; t13 and t15 are the ocean's own here, so the
// volume binds at b5 and t19 and is sampled directly (8 probes, only where the volume covers).
[[vk::binding(5)]] ConstantBuffer<ProbeLightingData> oceanProbes : register(b5);
[[vk::binding(83)]] Texture2D<float4> oceanProbeAtlas : register(t19);

float3 waterSkyIrradiance(float3 world, float3 V, float3 sky)
{
    ProbeVolume v = oceanProbes.volume;
    float w = probeVolumeWeight(v, world);
    if (w <= 0.0) return sky;
    float weightSum;
    float visibility;
    float3 e = sampleProbeIrradiance(v, oceanProbeAtlas, linearClamp, world, float3(0.0, 1.0, 0.0), V, weightSum, visibility);
    return weightSum > 0.0 ? lerp(sky, e * v.atlasSize.z * frame.iblParams.x, w) : sky;
}

[[vk::binding(17)]] Texture2DArray<float4> oceanDerivatives : register(t1);
[[vk::binding(18)]] Texture2D<float4> foamTexture : register(t2);
[[vk::binding(19)]] Texture2D<float4> refractionColor : register(t3);
[[vk::binding(20)]] Texture2D<float> refractionDepth : register(t4);

struct OceanVSInput
{
    uint vertexId   : SV_VertexID;
    uint instanceId : SV_InstanceID;
};

struct OceanVSOutput
{
    float4 position      : SV_Position;
    float3 worldPosition : POSITION1;
    float2 local         : TEXCOORD0;
    float  viewDepth     : TEXCOORD1;
    float4 currentClip   : TEXCOORD2;
    float4 previousClip  : TEXCOORD3;
    float  height        : TEXCOORD4;
};

[shader("vertex")]
OceanVSOutput oceanVertexMain(OceanVSInput input)
{
    OceanVertex v = oceanVertex(input.vertexId, input.instanceId);
    float4 world = float4(v.world, 1.0);
    OceanVSOutput o;
    o.position = mul(frame.viewProj, world);
    o.worldPosition = v.world;
    o.local = v.local;
    o.viewDepth = -mul(frame.view, world).z;
    o.currentClip = mul(frame.unjitteredViewProj, world);
    o.previousClip = mul(frame.prevUnjitteredViewProj, float4(v.previousWorld, 1.0));
    o.height = v.height;
    return o;
}

float lostVariance(uint c, float lod)
{
    float m = clamp(lod, 0.0, 8.0);
    uint m0 = uint(floor(m));
    uint m1 = min(m0 + 1u, 8u);
    float a = ocean.variance[c * 3u + m0 / 4u][m0 % 4u];
    float b = ocean.variance[c * 3u + m1 / 4u][m1 % 4u];
    return lerp(a, b, m - float(m0));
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

// The light the waves focus on a floor `depth` metres under the surface at world xz (the point
// where the sun's refracted ray entered the water): 1 = no caustics. Deeper floors see a softer,
// weaker pattern (blurrier mips, then it fades out).
float causticsAt(float2 entryXz, float depth, float lodBias = 0.0)
{
    if (ocean.caustics.y <= 0.0 || depth <= 0.0) return 1.0;
    float2 uv = oceanUv(entryXz - ocean.anchor.xy, 2u);
    float lod = log2(1.0 + depth * 0.2) + lodBias;
    float4 c = oceanCaustics.SampleLevel(oceanSampler, uv, lod);
    float focus = lerp(c.r, c.g, saturate((depth - ocean.caustics.z) / max(ocean.caustics.w - ocean.caustics.z, 0.1)));
    float fade = saturate(depth / 0.3) * exp(-depth / 14.0);
    return max(1.0 + ocean.caustics.y * (focus - 1.0) * fade, 0.0);
}

// The sun's direction of travel under the surface (refracted at the calm surface).
float3 sunUnderwater()
{
    float3 T = refract(normalize(frame.sunDirection.xyz), float3(0.0, 1.0, 0.0), 1.0 / 1.33);
    if (dot(T, T) < 1e-4 || T.y > -0.05) T = normalize(float3(frame.sunDirection.x, -1.0, frame.sunDirection.z));
    return T;
}

// Where the refracted sun ray that reaches `p` (under the surface) entered the water.
float2 sunEntry(float3 p, float3 T)
{
    float depth = max(ocean.grid.z - p.y, 0.0);
    return p.xz - T.xz * (depth / max(-T.y, 0.05));
}

// Height of the local detail (shore waves and wakes) at world xz (finite differences: normal).
float localHeight(float2 xz)
{
    float4 depthInfo = oceanDepth(xz);
    float foam;
    return oceanShoreWave(xz, depthInfo).offset.y + oceanWakeHeight(xz, foam);
}

struct WaterShading
{
    float4 color;          // premultiplied: rgb, a coverage
    float3 normal;
    float roughness;
    float3 reflectionWeight;
};

// The surface seen from below (the camera under water, or a crest between the camera and the
// rest of the water): the water's own scattered light, plus the sky through Snell's window
// (inside the critical angle, about 49 degrees from the normal; total internal reflection
// beyond it).
WaterShading shadeUnderside(OceanVSOutput input)
{
    float3 world = input.worldPosition;
    float3 V = normalize(frame.cameraPosition.xyz - world);
    float4 deriv = 0.0;
    [unroll]
    for (uint c = 0u; c < kOceanCascadeCount; ++c)
        deriv += oceanDerivatives.Sample(oceanSampler, float3(oceanUv(input.local, c), float(c)));
    float2 slope = deriv.xy / max(1.0 + deriv.zw, 0.25);
    float3 N = -normalize(float3(-slope.x, 1.0, -slope.y));  // facing down, toward the camera
    float3 L = -frame.sunDirection.xyz;
    float3 sun = frame.sunColor.rgb * saturate(L.y * 4.0);
    float3 skyIrradiance = irradianceMap.SampleLevel(linearClamp, float3(0.0, 1.0, 0.0), 0).rgb * frame.iblParams.x;
    float3 scattered = ocean.deepColor.rgb * (sun * (0.35 + 0.65 * saturate(L.y)) + skyIrradiance) / PI;
    float cosine = saturate(dot(N, V));
    float window = smoothstep(0.62, 0.72, cosine);
    float3 through = refract(-V, N, 1.33);
    float3 sky = prefilteredMap.SampleLevel(linearClamp, normalize(through + float3(0.0, 1e-3, 0.0)), 1.0).rgb *
                 frame.iblParams.x;
    WaterShading s;
    s.color = float4(scattered * 1.5 + sky * window * 0.9, 1.0);
    s.normal = N;
    s.roughness = 1.0;
    s.reflectionWeight = 0.0;
    return s;
}

WaterShading shadeWater(OceanVSOutput input)
{
    float3 world = input.worldPosition;
    float3 toCamera = frame.cameraPosition.xyz - world;
    float viewDistance = length(toCamera);
    float3 V = toCamera / max(viewDistance, 1e-4);

    // ---- Surface: normal, roughness, foam from the cascades ------------------------------------
    float4 deriv = 0.0;
    float variance = ocean.shore.y;
    float whitecap = 0.0;
    [unroll]
    for (uint c = 0u; c < kOceanCascadeCount; ++c)
    {
        float2 uv = oceanUv(input.local, c);
        float3 uvw = float3(uv, float(c));
        deriv += oceanDerivatives.Sample(oceanSampler, uvw);
        float lod = oceanDerivatives.CalculateLevelOfDetailUnclamped(oceanSampler, uv);
        variance += lostVariance(c, lod);
        if (c < 2u) whitecap += oceanDisplacement.Sample(oceanSampler, uvw).a * (c == 0u ? 1.0 : 0.6);
    }
    // Detail: the finest cascade 4.7 times smaller, drifting downwind (ripples near the camera;
    // its mips average it away with distance and its variance takes over).
    {
        float2 uv = oceanUv(input.local, 2u) * ocean.wind.z + ocean.wind.xy * (ocean.anchor.z * 0.04);
        deriv.xy += oceanDerivatives.Sample(oceanSampler, float3(uv, 2.0)).xy * 0.9;
        float lod = oceanDerivatives.CalculateLevelOfDetailUnclamped(oceanSampler, uv);
        variance += lostVariance(3u, lod);
    }
    float2 slope = deriv.xy / max(1.0 + deriv.zw, 0.25);
    // Local detail: the open-sea waves calm down in shallow water; shore waves and wakes add
    // their own slope (finite differences) and foam.
    float2 xz = input.local + ocean.anchor.xy;
    float4 depthInfo = oceanDepth(xz);
    slope *= oceanShallowScale(depthInfo.r);
    ShoreWave shoreWave = oceanShoreWave(xz, depthInfo);
    float wakeFoam;
    float h0 = shoreWave.offset.y + oceanWakeHeight(xz, wakeFoam);
    {
        const float e = 0.2;
        slope += float2(localHeight(xz + float2(e, 0.0)) - h0, localHeight(xz + float2(0.0, e)) - h0) / e;
    }
    float3 N = normalize(float3(-slope.x, 1.0, -slope.y));
    float jacobian = (1.0 + deriv.z) * (1.0 + deriv.w);

    // Normal variation across the pixel (geometric specular anti-aliasing, Tokuyoshi-Kaplanyan).
    float3 dndx = ddx(N), dndy = ddy(N);
    variance += min(0.5 * max(dot(dndx, dndx), dot(dndy, dndy)), 0.18);
    float alpha = clamp(sqrt(2.0 * variance), 0.025, 0.7);
    float roughness = sqrt(alpha);

    // Facing: a normal that looks away from the camera (steep wave backs at grazing angles)
    // is bent toward it, so the reflection stays above the horizon.
    float NoV = dot(N, V);
    if (NoV < 0.02)
    {
        N = normalize(N + V * (0.02 - NoV));
        NoV = 0.02;
    }

    // ---- Light ------------------------------------------------------------------------------
    float3 L = -frame.sunDirection.xyz;
    float NoL = saturate(dot(N, L));
    uint cascade = kCascadeCount;
    float shadow = 1.0;
    if (L.y > 0.0) shadow = waterShadow(world, input.viewDepth, cascade) * sunCloudShadow(world);
    float3 sun = frame.sunColor.rgb * shadow;
    float3 skyIrradiance = irradianceMap.SampleLevel(linearClamp, float3(0.0, 1.0, 0.0), 0).rgb * frame.iblParams.x;
    skyIrradiance = waterSkyIrradiance(world, V, skyIrradiance);

    // Fresnel of water (F0 = 0.02), Schlick.
    float fresnel = 0.02 + 0.98 * pow(1.0 - NoV, 5.0);
    // Rough water reflects less at grazing angles (shadowing of the wave facets).
    fresnel *= lerp(1.0, 0.7, saturate(roughness * 1.5 - 0.3));

    float3 R = reflect(-V, N);
    R.y = abs(R.y);
    float3 environment = prefilteredMap.SampleLevel(linearClamp, R, roughness * frame.iblParams.y).rgb * frame.iblParams.x;

    // Sun highlight (GGX), clamped so a single pixel cannot hold the sun's full radiance.
    float3 H = normalize(V + L);
    float NoH = saturate(dot(N, H));
    float VoH = saturate(dot(V, H));
    float sunSpecular = D_GGX(NoH, alpha) * V_SmithGGXCorrelated(NoV, max(NoL, 1e-4), alpha) *
                        (0.02 + 0.98 * pow(1.0 - VoH, 5.0)) * NoL;
    float3 specular = sun * min(sunSpecular, 120.0);

    // ---- Below the surface --------------------------------------------------------------------
    float2 screenUv = input.position.xy * frame.renderSize.zw;
    float2 refrPixel = screenUv * ocean.refraction.xy;
    float sceneDepth = refractionDepth.Load(int3(clamp(int2(refrPixel), int2(0, 0), int2(ocean.refraction.xy) - 1), 0));
    float waterColumn = max(sceneDepth - input.viewDepth, 0.0);
    // Offset by the normal, scaled by the water in between (no offset at the shoreline).
    float2 offset = N.xz * float2(1.0, -1.0) * ocean.absorption.a * 0.06 * saturate(waterColumn * 0.5) /
                    max(input.viewDepth * 0.08, 1.0);
    float2 refrUv = screenUv + offset;
    float refrDepth = refractionDepth.Load(int3(clamp(int2(refrUv * ocean.refraction.xy), int2(0, 0),
                                                       int2(ocean.refraction.xy) - 1), 0));
    if (refrDepth < input.viewDepth)
    {
        refrUv = screenUv;  // what the offset found is in front of the water: no refraction there
        refrDepth = sceneDepth;
    }
    float3 behind = refractionColor.SampleLevel(linearClamp, refrUv, 0).rgb;
    // Path through the water along the (refracted, approximated by the view) ray.
    float rayScale = viewDistance / max(input.viewDepth, 1e-3);
    float path = refrDepth > 1e5 ? 1e4 : max(refrDepth - input.viewDepth, 0.0) * rayScale;
    // Light travels down to the floor and back up: the view path plus the depth (shallow
    // water is lit through its own column), absorption per channel.
    float3 floorPoint = frame.cameraPosition.xyz - V * (refrDepth * rayScale);
    float depthBelow = refrDepth > 1e5 ? 1e4 : max(world.y - floorPoint.y, 0.0);
    float3 transmittance = exp(-ocean.absorption.rgb * (path + depthBelow));
    // Caustics on the floor (where the sun reaches it).
    if (refrDepth <= 1e5 && L.y > 0.0)
        behind *= lerp(1.0, causticsAt(sunEntry(floorPoint, sunUnderwater()), depthBelow), shadow);
    // Light scattered back by the water body (single scattering, isotropic): the deep color
    // under the sun (refracted in, so not cut off at grazing sun) and the sky.
    float3 scattered = ocean.deepColor.rgb * (sun * (0.35 + 0.65 * saturate(L.y)) + skyIrradiance) / PI;
    float3 viewTransmittance = exp(-ocean.absorption.rgb * path);
    float3 under = behind * transmittance + scattered * (1.0 - viewTransmittance);

    // Subsurface light through the crests: the sun behind a wave, seen through its thin top
    // (only above the mean level, strongest on faces turned away from the sun).
    float3 Lh = normalize(float3(L.x, 0.0, L.z) + 1e-5);
    float back = pow(saturate(dot(-V, Lh)), 3.0) * saturate(L.y * 4.0 + 0.2);
    float crest = saturate(input.height / max(ocean.shore.z * 0.5, 0.05));
    float thin = saturate(0.4 + dot(N, -Lh)) * (0.5 + 0.5 * saturate(1.0 - NoV));
    float3 sssColor = ocean.shallowColor.rgb * 0.22;
    float3 subsurface = sssColor * sun * ocean.deepColor.a * back * crest * crest * thin;

    // ---- Foam ---------------------------------------------------------------------------------
    float verticalDepth = depthBelow;
    float4 pattern = foamTexture.Sample(oceanSampler, input.local * 0.35 + float2(0.0, ocean.anchor.z * 0.01));
    float4 pattern2 = foamTexture.Sample(oceanSampler, input.local * 0.11 - float2(ocean.anchor.z * 0.006, 0.0));
    float foamDetail = saturate(pattern.r * 0.7 + pattern2.g * 0.5);
    float crestFoam = saturate((ocean.foam.x - jacobian) * ocean.foam.y) * 0.6 + whitecap + (shoreWave.foam + wakeFoam) * (0.4 + 0.6 * pattern2.g);
    float coverage = saturate(crestFoam);
    // Little coverage shows only the brightest lines of the foam texture (old, thinning foam),
    // full coverage the whole patch with holes.
    float foam = smoothstep(1.0 - 1.4 * coverage, 1.2 - 1.4 * coverage, foamDetail);
    // Shore: bands that ride in with the time, broken up by the texture.
    float shoreBand = saturate(1.0 - verticalDepth / 1.2);
    float surf = 0.5 + 0.5 * sin(verticalDepth * 5.0 - ocean.anchor.z * 1.7 + pattern2.b * 6.0);
    float shoreFoam = ocean.shore.x * shoreBand * shoreBand * saturate(foamDetail * 1.6 - 0.35 + surf * 0.4);
    foam = saturate(max(foam, shoreFoam));
    float3 foamLight = ocean.foamColor.rgb * (sun * saturate(dot(N, L) * 0.6 + 0.4) + skyIrradiance) / PI;

    // ---- Combine --------------------------------------------------------------------------------
    float3 water = (1.0 - fresnel) * (under + subsurface) + fresnel * environment + specular;
    float3 color = lerp(water, foamLight, foam);
    // Soft edge: fades in over the first 8 cm of depth (no hard line where water meets ground).
    float edge = refrDepth > 1e5 ? 1.0 : saturate(verticalDepth / 0.08);
    if (frame.debug.x != 0)
    {
        switch (frame.debug.x)
        {
        case 2: color = N * 0.5 + 0.5; color *= color; break;
        case 3: color = float3(0.0, roughness, 0.0); break;
        case 5: color = shadow.xxx; break;
        case 9: color = 0.0; break;
        default: break;
        }
    }
    if (frame.debug.y != 0 && cascade < kCascadeCount) color *= kCascadeColors[cascade];

    WaterShading s;
    s.color = float4(color * edge, edge);
    s.normal = N;
    s.roughness = roughness;
    // Screen-space reflections only where the reflection is strong enough to show (the trace
    // skips weights under 0.01): near the camera, looking down, the water reflects 2-3% and
    // keeps the environment's reflection.
    s.reflectionWeight = fresnel * (1.0 - foam) * edge * smoothstep(0.025, 0.06, fresnel);
    return s;
}

float4 finishColor(OceanVSOutput input, WaterShading s)
{
    float4 c = s.color;
    if (frame.debug.x == 0 && c.a > 0.0)
        c.rgb = applyFog(frame, fogVolume, linearClamp, input.position.xy, input.viewDepth, c.rgb / c.a) * c.a;
    return c;
}

struct OceanOutput
{
    float4 color  : SV_Target0;
    float2 motion : SV_Target1;
};

// Front faces are the surface seen from above (the grid winds counter-clockwise seen from +y).
WaterShading shadeSurface(OceanVSOutput input, bool front)
{
    return front ? shadeWater(input) : shadeUnderside(input);
}

[shader("fragment")]
OceanOutput oceanForward(OceanVSOutput input, bool front : SV_IsFrontFace)
{
    WaterShading s = shadeSurface(input, front);
    OceanOutput o;
    o.color = finishColor(input, s);
    o.motion = motionVector(input.currentClip, input.previousClip);
    if (frame.debug.x == 8) o.color = float4(abs(o.motion) * frame.renderSize.xy * 0.05, 0.0, 1.0);
    return o;
}

struct OceanSsrOutput
{
    float4 color      : SV_Target0;
    float2 motion     : SV_Target1;
    float2 normal     : SV_Target2;
    float4 reflection : SV_Target3;
};

[shader("fragment")]
OceanSsrOutput oceanForwardSsr(OceanVSOutput input, bool front : SV_IsFrontFace)
{
    WaterShading s = shadeSurface(input, front);
    OceanSsrOutput o;
    o.color = finishColor(input, s);
    o.motion = motionVector(input.currentClip, input.previousClip);
    if (frame.debug.x == 8) o.color = float4(abs(o.motion) * frame.renderSize.xy * 0.05, 0.0, 1.0);
    o.normal = octEncode(s.normal);
    // The SSR composite multiplies its term by this weight (rgb) and replaces the environment
    // the shader added with what it found on screen.
    o.reflection = float4(s.reflectionWeight, s.roughness);
    return o;
}

// ---- Under water ------------------------------------------------------------------------------
// With the camera below the surface, two full-screen draws after the surface: the first
// multiplies the scene by the water's transmittance along each view ray (to the scene behind,
// or to the calm surface for rays going up), the second adds the light the water scatters along
// it (blend states set by the pipelines: Zero/SrcColor, then One/One).

struct UnderwaterVSOutput
{
    float4 position : SV_Position;
    float2 uv       : TEXCOORD0;
};

[shader("vertex")]
UnderwaterVSOutput oceanUnderwaterVertex(uint id : SV_VertexID)
{
    UnderwaterVSOutput o;
    fullscreenTriangle(id, 0.0, o.position, o.uv);
    return o;
}

float underwaterNoise(float2 pixel)
{
    float2 p = pixel + frac(frame.jitter.xy * 517.0) * 64.0;
    return frac(52.9829189 * frac(dot(p, float2(0.06711056, 0.00583715))));
}

// Sunlight scattered toward the camera along the view ray under the surface: light shafts. The
// ray is marched in `shafts.y` steps; at each the sun reaches the point through the water above
// it (absorbed), the waves' caustics (where it entered: the shafts flicker with the surface) and
// the shadow map (rocks and hulls cut dark gaps). Forward-scattering phase (Henyey-Greenstein,
// g 0.6): bright toward the sun.
float3 lightShafts(float3 dir, float forward, float distance, float2 pixel)
{
    if (ocean.shafts.x <= 0.0) return 0.0;
    float3 L = -frame.sunDirection.xyz;
    if (L.y <= 0.0) return 0.0;
    float3 T = sunUnderwater();
    uint steps = clamp(uint(ocean.shafts.y), 4u, 48u);
    float marched = min(distance, ocean.shafts.z);
    float dt = marched / float(steps);
    float jitter = underwaterNoise(pixel);
    float3 sum = 0.0;
    for (uint i = 0u; i < steps; ++i)
    {
        float t = (float(i) + jitter) * dt;
        float3 p = frame.cameraPosition.xyz + dir * t;
        float depth = ocean.grid.z - p.y;
        if (depth <= 0.0) continue;
        uint cascade;
        float shadow = waterShadow(p, t * forward, cascade);
        float focus = causticsAt(sunEntry(p, T), depth, 1.0);
        float3 down = exp(-ocean.absorption.rgb * (depth / max(-T.y, 0.05) + t));
        sum += down * (shadow * focus);
    }
    const float g = 0.6;
    float cosTheta = dot(T, -dir);
    float phase = (1.0 - g * g) / (4.0 * PI * pow(max(1.0 + g * g - 2.0 * g * cosTheta, 1e-3), 1.5));
    float3 albedo = ocean.deepColor.rgb / max(max(ocean.deepColor.r, max(ocean.deepColor.g, ocean.deepColor.b)), 1e-3);
    return frame.sunColor.rgb * saturate(L.y * 4.0) * sum * dt * phase * albedo * (ocean.shafts.x * 0.5);
}

void underwaterTerms(UnderwaterVSOutput input, out float3 transmittance, out float3 inscatter, bool scatterPass)
{
    float2 ndc = float2(input.uv.x * 2.0 - 1.0, 1.0 - input.uv.y * 2.0);
    float4 far = mul(frame.invViewProj, float4(ndc, 1e-4, 1.0));
    float3 dir = normalize(far.xyz / far.w - frame.cameraPosition.xyz);
    float forward = max(-mul(frame.view, float4(dir, 0.0)).z, 1e-3);
    int2 texel = clamp(int2(input.uv * ocean.refraction.xy), int2(0, 0), int2(ocean.refraction.xy) - 1);
    float sceneDistance = refractionDepth.Load(int3(texel, 0)) / forward;
    float rise = ocean.grid.z - frame.cameraPosition.y;
    float surfaceDistance = dir.y > 1e-4 ? rise / dir.y : 1e6;
    float d = min(min(sceneDistance, surfaceDistance), 400.0);
    transmittance = exp(-ocean.absorption.rgb * d);
    float3 L = -frame.sunDirection.xyz;
    float depth = max(rise, 0.0);
    // Sun and sky light reaching the camera's depth (absorbed on the way down).
    float3 down = exp(-ocean.absorption.rgb * depth);
    float3 sun = frame.sunColor.rgb * saturate(L.y * 4.0) * down;
    float3 skyIrradiance = irradianceMap.SampleLevel(linearClamp, float3(0.0, 1.0, 0.0), 0).rgb * frame.iblParams.x * down;
    float3 scattered = ocean.deepColor.rgb * (sun * (0.35 + 0.65 * saturate(L.y)) + skyIrradiance) / PI;
    inscatter = scattered * 1.5 * (1.0 - transmittance);
    if (scatterPass) inscatter += lightShafts(dir, forward, d, input.position.xy);
    // Caustics on what is seen under the water (multiplied in with the transmittance).
    if (!scatterPass && sceneDistance < surfaceDistance && sceneDistance < 400.0 && L.y > 0.0)
    {
        float3 p = frame.cameraPosition.xyz + dir * sceneDistance;
        float below = ocean.grid.z - p.y;
        uint cascade;
        float shadow = waterShadow(p, sceneDistance * forward, cascade);
        transmittance *= lerp(1.0, causticsAt(sunEntry(p, sunUnderwater()), below), shadow);
    }
}

[shader("fragment")]
float4 oceanUnderwaterTransmittance(UnderwaterVSOutput input) : SV_Target0
{
    float3 t, s;
    underwaterTerms(input, t, s, false);
    return float4(t, 1.0);
}

[shader("fragment")]
float4 oceanUnderwaterScatter(UnderwaterVSOutput input) : SV_Target0
{
    float3 t, s;
    underwaterTerms(input, t, s, true);
    return float4(s, 0.0);
}
