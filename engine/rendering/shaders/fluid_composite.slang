// Screen-space fluid, the surface (Phase 9d; README "Fluid"). After the opaque scene and the
// ocean, before SSR: a full-screen pass (scissored to the fluid's region) that shades the
// smoothed particle depth as a water surface into the HDR color, writes its depth, motion
// vectors and the SSR inputs (so reflections, TAA and particles treat it like any surface);
// then the spray droplets.
//
// Shading, per pixel:
//   - position from the smoothed view depth, normal from its screen-space differences (the
//     smaller one-sided difference on each axis, so silhouettes do not smear);
//   - refraction: the scene color copy behind the water, offset by the normal in proportion to
//     the thickness (not where the offset lands on something in front of the water);
//   - Beer-Lambert absorption by the thickness (per channel) plus the light the water body
//     scatters back (sun and sky);
//   - Fresnel (F0 0.02) reflection of the prefiltered sky and the sun's highlight (cascaded
//     shadows, cloud shadows); SSR replaces the sky's reflection where it finds the scene;
//   - foam from the particles' churn (thickness pass, G): white, diffusely lit;
//   - volumetric fog at the surface.
//
// Bindings: b0 FrameData, b1 FluidDraw; t0 smoothed depth, t1 thickness (half res), t2 motion of
// the nearest particle, t3 scene color copy, t4 scene depth (copy of the opaque scene's, for the
// refraction test), t5 irradiance, t6 prefiltered environment, t7 cascaded shadow map, t8 fog
// volume, t9 cloud shadow map, t10 light probe atlas (b2 its ProbeLightingData); s0 linear clamp, s1 shadow comparison; storage 8 work (spray).

#include "include/common.slang"
#include "include/fog_apply.slang"
#include "include/cloud_shadow.slang"
#include "include/fluid_common.slang"
#include "include/fluid_draw.slang"
#include "include/probe_common.slang"

[[vk::binding(0)]] ConstantBuffer<FrameData> frame : register(b0);
[[vk::binding(1)]] ConstantBuffer<FluidDraw> draw : register(b1);
[[vk::binding(16)]] Texture2D<float> fluidDepth : register(t0);
[[vk::binding(17)]] Texture2D<float2> fluidThickness : register(t1);
[[vk::binding(18)]] Texture2D<float2> fluidMotion : register(t2);
[[vk::binding(19)]] Texture2D<float4> sceneColor : register(t3);
[[vk::binding(20)]] Texture2D<float> sceneDepthCopy : register(t4);
[[vk::binding(21)]] TextureCube irradianceMap : register(t5);
[[vk::binding(22)]] TextureCube prefilteredMap : register(t6);
[[vk::binding(23)]] Texture2DArray<float> shadowMap : register(t7);
[[vk::binding(24)]] Texture3D<float4> fogVolume : register(t8);
[[vk::binding(25)]] Texture2D<float> cloudShadowMap : register(t9);
// Light probes (README "Light probes", "Probe-lit fluid"): water inside a probe volume takes its irradiance
// (the diffuse part: scattering in the body of water, foam, spray) instead of the open sky's.
[[vk::binding(2)]] ConstantBuffer<ProbeLightingData> fluidProbes : register(b2);
[[vk::binding(26)]] Texture2D<float4> fluidProbeAtlas : register(t10);
[[vk::binding(32)]] SamplerState linearClamp : register(s0);
[[vk::binding(33)]] SamplerComparisonState shadowSampler : register(s1);
[[vk::binding(72)]] StructuredBuffer<float4> work : register(t8, space1);

struct FullscreenOutput
{
    float4 position : SV_Position;
    float2 uv       : TEXCOORD0;
};

[shader("vertex")]
FullscreenOutput fluidFullscreenVertex(uint id : SV_VertexID)
{
    FullscreenOutput o;
    fullscreenTriangle(id, 0.0, o.position, o.uv);
    return o;
}

// View-space position of a pixel at a linear view depth.
float3 viewPosition(float2 uv, float depth)
{
    float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    // proj[0][0], proj[1][1] scale x and y; proj[2][0], proj[2][1] hold the jitter offsets.
    float2 xy = (ndc + float2(frame.proj[0][2], frame.proj[1][2])) / float2(frame.proj[0][0], frame.proj[1][1]);
    return float3(xy * depth, -depth);
}

float sunShadowTap(float3 world, float viewDepth)
{
    if (frame.shadowParams.w == 0.0) return 1.0;
    uint cascade = kCascadeCount;
    for (uint c = 0; c < kCascadeCount; ++c)
    {
        if (viewDepth < frame.cascadeSplits[c]) { cascade = c; break; }
    }
    if (cascade >= kCascadeCount) return 1.0;
    float3 p = world + float3(0.0, frame.cascadeTexelSize[cascade] * 2.0, 0.0);
    float4 clip = mul(frame.cascadeViewProj[cascade], float4(p, 1.0));
    float2 uv = clip.xy * float2(0.5, -0.5) + 0.5;
    if (any(uv < 0.0) || any(uv > 1.0) || clip.z < 0.0 || clip.z > 1.0) return 1.0;
    return shadowMap.SampleCmpLevelZero(shadowSampler, float3(uv, float(cascade)), clip.z);
}

float2 octEncodeFluid(float3 n)
{
    n /= abs(n.x) + abs(n.y) + abs(n.z);
    float2 p = n.xy;
    if (n.z < 0.0) p = (1.0 - abs(n.yx)) * select(n.xy >= 0.0, 1.0, -1.0);
    return p * 0.5 + 0.5;
}

// The sky's irradiance `sky` (already scaled) where no probe volume covers `world`, the volumes'
// where they do (blended like the ocean's waterSkyIrradiance; 8 probes per volume, skipped outside).
float3 probeLitIrradiance(float3 world, float3 N, float3 V, float3 sky)
{
    if (fluidProbes.volumeInfo.x == 0u) return sky;
    float covered;
    float4 e = sampleProbeVolumes(fluidProbes, fluidProbeAtlas, linearClamp, world, N, V, covered);
    return sky * (1.0 - e.a) + e.rgb * frame.iblParams.x;
}

struct FluidSurface
{
    float4 color;
    float2 motion;
    float3 normal;
    float roughness;
    float3 reflectionWeight;
    float deviceDepth;
};

// Half-resolution surface (FluidDraw.surface.x = 2; README "Fluid", "Half-resolution surface"):
// the smoothed depth at a full-resolution uv from the four nearest surface texels, bilinear
// weights over the texels that hold water and lie on the nearest layer (within `range` of the
// nearest; a farther layer or the background never blends into an edge). 0: no water here
// (less than half of the bilinear weight on water: the silhouette stays sharp at the internal
// resolution instead of growing blocks).
float upsampledDepth(float2 uv)
{
    float2 size = draw.surface.yz;
    float2 f = uv * size - 0.5;
    int2 i0 = int2(floor(f));
    float2 t = f - float2(i0);
    int2 last = int2(size) - 1;
    float d[4];
    float w[4] = { (1.0 - t.x) * (1.0 - t.y), t.x * (1.0 - t.y), (1.0 - t.x) * t.y, t.x * t.y };
    float nearest = 1e30;
    [unroll]
    for (int k = 0; k < 4; ++k)
    {
        int2 q = clamp(i0 + int2(k & 1, k >> 1), int2(0, 0), last);
        d[k] = fluidDepth.Load(int3(q, 0));
        if (d[k] > 0.0) nearest = min(nearest, d[k]);
    }
    if (nearest >= 1e30) return 0.0;
    float range = 4.0 * draw.particle.x + 0.02 * nearest;
    float sum = 0.0, weights = 0.0, wet = 0.0;
    [unroll]
    for (int k = 0; k < 4; ++k)
    {
        if (d[k] <= 0.0) continue;
        wet += w[k];
        if (d[k] - nearest > range) continue;
        sum += w[k] * d[k];
        weights += w[k];
    }
    if (wet < 0.5 || weights <= 0.0) return 0.0;
    return sum / weights;
}

// The smoothed depth at a full-resolution pixel / uv (either resolution).
float surfaceDepth(int2 pixel, float2 uv)
{
    if (draw.surface.x > 1.0) return upsampledDepth(uv);
    int2 last = int2(frame.renderSize.xy) - 1;
    return fluidDepth.Load(int3(clamp(pixel, int2(0, 0), last), 0));
}

FluidSurface shadeFluid(FullscreenOutput input)
{
    int2 pixel = int2(input.position.xy);
    float2 uv = input.uv;
    float d = surfaceDepth(pixel, uv);
    if (d <= 0.0) discard;
    // Normals from neighbours a surface texel away (one internal pixel at full resolution).
    float2 texel = frame.renderSize.zw * draw.surface.x;
    int step = int(draw.surface.x);
    float3 P = viewPosition(uv, d);

    // Normal from the depth: the smaller one-sided difference on each axis.
    float dr = surfaceDepth(pixel + int2(step, 0), uv + float2(texel.x, 0.0));
    float dl = surfaceDepth(pixel - int2(step, 0), uv - float2(texel.x, 0.0));
    float dd = surfaceDepth(pixel + int2(0, step), uv + float2(0.0, texel.y));
    float du = surfaceDepth(pixel - int2(0, step), uv - float2(0.0, texel.y));
    float3 ddxP = (dr > 0.0 ? viewPosition(uv + float2(texel.x, 0.0), dr) : P) - P;
    float3 ddxN = P - (dl > 0.0 ? viewPosition(uv - float2(texel.x, 0.0), dl) : P);
    float3 ddyP = (dd > 0.0 ? viewPosition(uv + float2(0.0, texel.y), dd) : P) - P;
    float3 ddyN = P - (du > 0.0 ? viewPosition(uv - float2(0.0, texel.y), du) : P);
    float3 dx = (dr <= 0.0 || (dl > 0.0 && abs(ddxN.z) < abs(ddxP.z))) ? ddxN : ddxP;
    float3 dy = (dd <= 0.0 || (du > 0.0 && abs(ddyN.z) < abs(ddyP.z))) ? ddyN : ddyP;
    float3 nView = cross(dy, dx);
    float nLen = length(nView);
    nView = nLen > 1e-12 ? nView / nLen : float3(0.0, 0.0, 1.0);
    if (nView.z < 0.0) nView = -nView;  // toward the camera
    float3x3 viewRot = float3x3(frame.view[0].xyz, frame.view[1].xyz, frame.view[2].xyz);
    float3 N = normalize(mul(transpose(viewRot), nView));
    // world = R^T (P - t) for view = [R | t] (rows of frame.view: R's rows with t in w).
    float3 world = mul(transpose(viewRot), P - float3(frame.view[0].w, frame.view[1].w, frame.view[2].w));

    float3 toCamera = frame.cameraPosition.xyz - world;
    float3 V = normalize(toCamera);
    float NoV = max(dot(N, V), 0.02);

    // ---- Thickness and foam (half resolution, bilinear) -----------------------------------------
    float2 tf = fluidThickness.SampleLevel(linearClamp, uv, 0);
    float thickness = max(tf.x, 0.0);
    float foam = saturate(tf.y / max(tf.x, 1e-4) * draw.scatter.w * 2.0) * saturate(thickness * 20.0);

    // ---- Light ------------------------------------------------------------------------------------
    float3 L = -frame.sunDirection.xyz;
    float shadow = L.y > 0.0 ? sunShadowTap(world, d) * cloudShadow(frame, cloudShadowMap, linearClamp, world) : 1.0;
    float3 sun = frame.sunColor.rgb * shadow;
    float3 skyIrradiance = probeLitIrradiance(world, N, V, irradianceMap.SampleLevel(linearClamp, N, 0).rgb * frame.iblParams.x);
    float3 skyUp = probeLitIrradiance(world, float3(0.0, 1.0, 0.0), V,
                                      irradianceMap.SampleLevel(linearClamp, float3(0.0, 1.0, 0.0), 0).rgb * frame.iblParams.x);

    float fresnel = 0.02 + 0.98 * pow(1.0 - NoV, 5.0);
    float roughness = 0.08;
    float alpha = roughness * roughness;
    float3 R = reflect(-V, N);
    float3 environment = prefilteredMap.SampleLevel(linearClamp, R, roughness * frame.iblParams.y).rgb * frame.iblParams.x;
    float NoL = saturate(dot(N, L));
    float3 H = normalize(V + L);
    float sunSpecular = D_GGX(saturate(dot(N, H)), alpha) * V_SmithGGXCorrelated(NoV, max(NoL, 1e-4), alpha) *
                        (0.02 + 0.98 * pow(1.0 - saturate(dot(V, H)), 5.0)) * NoL;
    float3 specular = sun * min(sunSpecular, 200.0);

    // ---- Below the surface -------------------------------------------------------------------------
    float2 offset = nView.xy * float2(-1.0, 1.0) * draw.absorption.w * 0.04 * saturate(thickness * 4.0) /
                    max(d * 0.25, 1.0);
    float2 refrUv = uv + offset;
    float fluidDevice = 0.0;
    {
        float4 clip = mul(frame.proj, float4(P, 1.0));
        fluidDevice = clip.z / clip.w;
    }
    if (sceneDepthCopy.SampleLevel(linearClamp, refrUv, 0) > fluidDevice) refrUv = uv;  // in front of the water
    float3 behind = sceneColor.SampleLevel(linearClamp, refrUv, 0).rgb;
    float3 transmittance = exp(-draw.absorption.rgb * thickness);
    float3 scattered = draw.scatter.rgb * (sun * (0.4 + 0.6 * saturate(L.y)) + skyUp) / PI;
    float3 under = behind * transmittance + scattered * (1.0 - transmittance);

    float3 foamLight = float3(0.9, 0.92, 0.94) * (sun * saturate(dot(N, L) * 0.6 + 0.4) + skyIrradiance) / PI;
    float3 water = (1.0 - fresnel) * under + fresnel * environment + specular * (1.0 - foam);
    float3 color = lerp(water, foamLight, foam);
    if (frame.debug.x == 0) color = applyFog(frame, fogVolume, linearClamp, input.position.xy, d, color);
    else if (frame.debug.x == 2) color = (N * 0.5 + 0.5) * (N * 0.5 + 0.5);
    else if (frame.debug.x == 9) color = 0.0;
    else if (frame.debug.x == 10) color = frac(d * 20.0).xxx;  // depth contours (5 cm)

    FluidSurface s;
    s.color = float4(color, 1.0);
    s.motion = fluidMotion.Load(int3(int2(input.position.xy / draw.surface.x), 0));
    if (frame.debug.x == 8) s.color = float4(abs(s.motion) * frame.renderSize.xy * 0.05, 0.0, 1.0);
    s.normal = N;
    s.roughness = roughness;
    s.reflectionWeight = fresnel * (1.0 - foam) * smoothstep(0.025, 0.06, fresnel);
    // Depth of the smoothed surface (jittered projection, as the rasterized scene).
    float4 clip = mul(frame.proj, float4(P, 1.0));
    s.deviceDepth = clip.z / clip.w;
    return s;
}

struct CompositeOutput
{
    float4 color  : SV_Target0;
    float2 motion : SV_Target1;
    float depth   : SV_Depth;
};

[shader("fragment")]
CompositeOutput fluidComposite(FullscreenOutput input)
{
    FluidSurface s = shadeFluid(input);
    CompositeOutput o;
    o.color = s.color;
    o.motion = s.motion;
    o.depth = s.deviceDepth;
    return o;
}

struct CompositeSsrOutput
{
    float4 color      : SV_Target0;
    float2 motion     : SV_Target1;
    float2 normal     : SV_Target2;
    float4 reflection : SV_Target3;
    float depth       : SV_Depth;
};

[shader("fragment")]
CompositeSsrOutput fluidCompositeSsr(FullscreenOutput input)
{
    FluidSurface s = shadeFluid(input);
    CompositeSsrOutput o;
    o.color = s.color;
    o.motion = s.motion;
    o.normal = octEncodeFluid(s.normal);
    o.reflection = float4(s.reflectionWeight, s.roughness);
    o.depth = s.deviceDepth;
    return o;
}

// ---- Spray: droplets flying free ------------------------------------------------------------------

struct SprayVSOutput
{
    float4 position : SV_Position;
    float2 corner   : TEXCOORD0;
    float  fade     : TEXCOORD1;
    float3 world    : TEXCOORD2;
    float  viewDepth : TEXCOORD3;
    float3 ambient  : TEXCOORD4;  // sky or probe irradiance from above, per droplet
};

[shader("vertex")]
SprayVSOutput fluidSprayVertex(uint vertexId : SV_VertexID, uint instanceId : SV_InstanceID)
{
    FluidParticle p = loadParticle(work, draw, instanceId);
    SprayVSOutput o;
    o.corner = float2((vertexId & 1u) != 0u ? 1.0 : -1.0, (vertexId & 2u) != 0u ? 1.0 : -1.0);
    o.world = p.position;
    o.ambient = 0.0;
    o.fade = 1.0 - saturate(p.density / max(draw.spray.x, 1e-3));
    float3 center = mul(frame.view, float4(p.position, 1.0)).xyz;
    o.viewDepth = -center.z;
    if (p.density >= draw.spray.x)
    {
        o.position = float4(2.0, 2.0, 2.0, 1.0);
        return o;
    }
    float3 skyUp = irradianceMap.SampleLevel(linearClamp, float3(0.0, 1.0, 0.0), 0).rgb * frame.iblParams.x;
    o.ambient = probeLitIrradiance(p.position, float3(0.0, 1.0, 0.0), normalize(frame.cameraPosition.xyz - p.position), skyUp);
    // Stretched a little along the motion so fast droplets read as streaks under TAA.
    float r = draw.particle.x * draw.spray.y;
    o.position = mul(frame.proj, float4(center + float3(o.corner * r, 0.0), 1.0));
    return o;
}

[shader("fragment")]
float4 fluidSprayFragment(SprayVSOutput input) : SV_Target0
{
    float r2 = dot(input.corner, input.corner);
    if (r2 > 1.0) discard;
    // Soft, translucent mist rather than beads: a smooth bell that is clearer at the rim and
    // fades with the droplet's isolation.
    float bell = 1.0 - r2;
    float a = bell * bell * (0.25 + 0.4 * input.fade);
    float3 L = -frame.sunDirection.xyz;
    float3 sky = input.ambient;
    float sh = L.y > 0.0 ? sunShadowTap(input.world, input.viewDepth) : 1.0;
    float3 c = float3(0.85, 0.9, 0.95) * (frame.sunColor.rgb * sh * 0.5 + sky) / PI;
    if (frame.debug.x == 0) c = applyFog(frame, fogVolume, linearClamp, input.position.xy, input.viewDepth, c);
    return float4(c * a, a);
}
