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
#include "include/water_lighting.slang"  // shared with the terrain water (water.slang)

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

// The light the waves focus on a floor `depth` metres under the surface at world xz (the point
// where the sun's refracted ray entered the water): 1 = no caustics.
float causticsAt(float2 entryXz, float depth, float lodBias = 0.0)
{
    return waterCausticsFocus(oceanCaustics, oceanSampler, oceanUv(entryXz - ocean.anchor.xy, 2u), depth, ocean.caustics, lodBias);
}

struct OceanCaustics : IWaterCaustics
{
    float focus(float2 entry, float depth, float lodBias) { return causticsAt(entry, depth, lodBias); }
};

WaterOptics oceanOptics()
{
    WaterOptics o;
    o.deepColor = ocean.deepColor.rgb;
    o.subsurface = ocean.deepColor.a;
    o.absorption = ocean.absorption.rgb;
    o.refraction = ocean.absorption.a;
    o.shallowColor = ocean.shallowColor.rgb;
    o.foamColor = ocean.foamColor.rgb;
    return o;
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
// rest of the water): water_lighting.slang waterUnderside.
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
    WaterShading s;
    s.color = float4(waterUnderside(oceanOptics(), N, V), 1.0);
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

    WaterReflection refl = waterReflection(N, V, L, NoV, NoL, alpha, roughness, sun);
    float fresnel = refl.fresnel;

    // ---- Below the surface (water_lighting.slang) -------------------------------------------------
    WaterOptics optics = oceanOptics();
    OceanCaustics caustics;
    WaterBelow below = waterBelow(caustics, refractionColor, refractionDepth, ocean.refraction.xy, optics, world, V,
                                  viewDistance, input.viewDepth, input.position.xy, N, L, sun, shadow, skyIrradiance,
                                  ocean.grid.z);
    float crest = saturate(input.height / max(ocean.shore.z * 0.5, 0.05));
    float3 subsurface = waterSubsurface(optics, N, V, L, NoV, crest, sun);

    // ---- Foam ---------------------------------------------------------------------------------
    float verticalDepth = below.depthBelow;
    float4 pattern = foamTexture.Sample(oceanSampler, input.local * 0.35 + float2(0.0, ocean.anchor.z * 0.01));
    float4 pattern2 = foamTexture.Sample(oceanSampler, input.local * 0.11 - float2(ocean.anchor.z * 0.006, 0.0));
    float foamDetail = saturate(pattern.r * 0.7 + pattern2.g * 0.5);
    float crestFoam = saturate((ocean.foam.x - jacobian) * ocean.foam.y) * 0.6 + whitecap + (shoreWave.foam + wakeFoam) * (0.4 + 0.6 * pattern2.g);
    float coverage = saturate(crestFoam);
    // Little coverage shows only the brightest threads of the foam texture (old, thinning foam),
    // full coverage a soft patch.
    float foam = waterFoamCover(coverage, foamDetail);
    // Shore: bands that ride in with the time, broken up by the texture.
    float shoreBand = saturate(1.0 - verticalDepth / 1.2);
    float surf = 0.5 + 0.5 * sin(verticalDepth * 5.0 - ocean.anchor.z * 1.7 + pattern2.b * 6.0);
    float shoreFoam = ocean.shore.x * shoreBand * shoreBand * saturate(foamDetail * 1.6 - 0.35 + surf * 0.4);
    foam = saturate(max(foam, shoreFoam));
    float3 foamLight = waterFoamLight(optics, N, L, sun, skyIrradiance);

    // ---- Combine --------------------------------------------------------------------------------
    float3 water = (1.0 - fresnel) * (below.under + subsurface) + fresnel * refl.environment + refl.specular;
    float3 color = lerp(water, waterFoamTint(foamLight, foam), foam);
    // Soft edge: fades in over the first 8 cm of depth (no hard line where water meets ground).
    float edge = below.hasFloor ? saturate(verticalDepth / 0.08) : 1.0;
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

// ---- Under water (water_lighting.slang waterUnderwaterTerms) ------------------------------------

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

[shader("fragment")]
float4 oceanUnderwaterTransmittance(UnderwaterVSOutput input) : SV_Target0
{
    float3 t, s;
    OceanCaustics caustics;
    waterUnderwaterTerms(caustics, oceanOptics(), ocean.shafts, ocean.grid.z, refractionDepth, ocean.refraction.xy,
                         input.uv, input.position.xy, t, s, false);
    return float4(t, 1.0);
}

[shader("fragment")]
float4 oceanUnderwaterScatter(UnderwaterVSOutput input) : SV_Target0
{
    float3 t, s;
    OceanCaustics caustics;
    waterUnderwaterTerms(caustics, oceanOptics(), ocean.shafts, ocean.grid.z, refractionDepth, ocean.refraction.xy,
                         input.uv, input.position.xy, t, s, true);
    return float4(s, 0.0);
}
