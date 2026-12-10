// Octahedral impostors of vegetation layers (Phase 9c; README "Impostors"): far instances drawn
// as one camera-facing quad each (include/impostor_draw.slang), in the depth prepass and the
// forward pass. The atlases were baked from the model at load (impostor_bake.slang): albedo with
// coverage, and the model-space normal, depth and a foliage flag. Lighting is the scene's PBR
// lighting (sun with cascaded shadows at the baked depth, IBL, SSAO, fog) with the leaves'
// transmission, so impostors match the meshes they replace. In the cross-fade band the prepass
// keeps the pixels the mesh's dither leaves (vegetation.slang).
//
// Bindings: b0 FrameData, b2 VegetationUniforms, b3 VegetationLayerData; t0 albedo atlas (sRGB,
// a coverage), t1 normal atlas (xy octahedral normal, z depth, w foliage), t5..t12 lighting;
// s0 atlas sampler (trilinear, clamp); storage slots 8 instances, 9 visible entries.

#include "include/common.slang"
#include "include/fog_apply.slang"
#include "include/pbr_lighting.slang"
#include "include/vegetation_common.slang"

[[vk::binding(3)]] ConstantBuffer<VegetationLayerData> layer : register(b3);
[[vk::binding(16)]] Texture2D<float4> impostorAlbedo : register(t0);
[[vk::binding(17)]] Texture2D<float4> impostorNormal : register(t1);
[[vk::binding(32)]] SamplerState atlasSampler : register(s0);

#include "include/impostor_draw.slang"

struct ImpVSInput
{
    uint vertexId     : SV_VertexID;
    uint instanceId   : SV_InstanceID;
    uint baseInstance : SV_StartInstanceLocation;
};

struct ImpVSOutput
{
    float4 position      : SV_Position;
    float3 worldPosition : POSITION1;
    float  viewDepth     : TEXCOORD0;
    float4 currentClip   : TEXCOORD1;
    float4 previousClip  : TEXCOORD2;
    float2 local0        : TEXCOORD3;
    float2 local1        : TEXCOORD4;
    float2 local2        : TEXCOORD5;
    nointerpolation uint4 frames  : TEXCOORD6;  // x f0, y f1, z f2 (x | y << 16)
    nointerpolation float4 weights : TEXCOORD7;  // xyz frame weights, w mesh share
    nointerpolation float4 extra   : TEXCOORD8;  // the instance's rotation (normals)
    nointerpolation float4 view    : TEXCOORD9;  // xyz direction toward the viewer, w radius
};

uint packFrame(uint2 f) { return f.x | (f.y << 16); }
uint2 unpackFrame(uint v) { return uint2(v & 0xFFFFu, v >> 16); }

[shader("vertex")]
ImpVSOutput impostorVertex(ImpVSInput input)
{
    VegetationInstance inst = vegInstances[vegEntries[input.instanceId + input.baseInstance]];
    float3 center = vegCenter(inst, layer);
    ImpostorBillboard b = impostorBillboard(inst, input.vertexId, veg.camera.xyz - center);
    // The whole billboard sways with the wind at two thirds of the plant's height.
    float scale = inst.positionScale.w;
    float treeHeight = layer.shape.y * scale;
    float h = max(b.world.y - inst.positionScale.y, 0.0);
    float seed = vegSeed(inst);
    float3 sway = vegSway(veg.wind, veg.camera.w, inst.positionScale.xyz, h, treeHeight, layer.shape.z, seed, 0.0, false);
    float3 prevSway = vegSway(veg.prevWind, veg.prevCamera.w, inst.positionScale.xyz, h, treeHeight, layer.shape.z, seed,
                              0.0, false);
    float4 world = float4(b.world + sway, 1.0);
    ImpVSOutput o;
    o.position = mul(frame.viewProj, world);
    o.worldPosition = world.xyz;
    o.viewDepth = -mul(frame.view, world).z;
    o.currentClip = mul(frame.unjitteredViewProj, world);
    o.previousClip = mul(frame.prevUnjitteredViewProj, float4(b.world + prevSway, 1.0));
    o.local0 = b.local[0];
    o.local1 = b.local[1];
    o.local2 = b.local[2];
    o.frames = uint4(packFrame(b.frames[0]), packFrame(b.frames[1]), packFrame(b.frames[2]), 0u);
    o.weights = float4(b.weights, vegMeshShare(layer, distance(center, veg.camera.xyz)));
    o.extra = inst.extra;
    o.view = float4(b.viewDir, b.radius);
    return o;
}

struct ImpostorSurface
{
    float4 albedo;  // rgb linear, a coverage
    float3 normal;  // world
    float depth;    // toward the viewer from the billboard plane, in radii (-1..1)
    float foliage;
};

ImpostorSurface impostorSurface(ImpVSOutput input)
{
    float bias = frame.ssrParams.z;
    float2 locals[3] = { input.local0, input.local1, input.local2 };
    ImpostorSurface s;
    s.albedo = 0.0;
    float3 n = 0.0;
    float depth = 0.0, foliage = 0.0;
    [unroll]
    for (uint k = 0u; k < 3u; ++k)
    {
        float w = input.weights[k];
        if (w <= 0.0) continue;
        uint2 f = unpackFrame(input.frames[k]);
        float4 a = impostorFrameSample(impostorAlbedo, atlasSampler, f, locals[k], bias);
        float4 d = impostorFrameSample(impostorNormal, atlasSampler, f, locals[k], bias);
        float cw = w * a.a;
        s.albedo += float4(a.rgb * cw, cw);
        n += impostorNormalDecode(d.xy) * cw;
        depth += (d.z * 2.0 - 1.0) * cw;
        foliage += d.w * cw;
    }
    float coverage = max(s.albedo.a, 1e-4);
    s.albedo.rgb /= coverage;  // coverage-weighted: empty texels of a frame do not darken the blend
    s.normal = normalize(vegRotate(input.extra, normalize(n + float3(0.0, 1e-5, 0.0))));
    s.depth = depth / coverage;
    s.foliage = saturate(foliage / coverage);
    return s;
}

// Coverage blended from the three frames like the shading (one frame alone would make the
// silhouette jump where the dominant frame changes; measured: one sample saved 0.04 ms).
[shader("fragment")]
void impostorDepth(ImpVSOutput input)
{
    if (input.weights.w > 0.0 && vegDither(input.position.xy, veg.sun.w) < input.weights.w) discard;
    float2 locals[3] = { input.local0, input.local1, input.local2 };
    float alpha = 0.0;
    [unroll]
    for (uint k = 0u; k < 3u; ++k)
    {
        if (input.weights[k] > 0.0)
            alpha += impostorFrameSample(impostorAlbedo, atlasSampler, unpackFrame(input.frames[k]), locals[k],
                                         frame.ssrParams.z).a * input.weights[k];
    }
    if (alpha < 0.5) discard;
}

float4 impostorShade(ImpVSOutput input)
{
    ImpostorSurface m = impostorSurface(input);
    float3 N = m.normal;
    float3 V = input.view.xyz;
    float3 surface = input.worldPosition + V * (m.depth * input.view.w);
    float NoV = max(dot(N, V), 1e-4);
    float roughness = lerp(0.85, 0.7, m.foliage);
    Surface s;
    s.diffuseColor = m.albedo.rgb;
    s.f0 = float3(0.04, 0.04, 0.04) * lerp(1.0, 0.6, m.foliage);
    s.roughness = roughness;
    s.alpha = roughness * roughness;
    float2 dfg = brdfLut.SampleLevel(linearClamp, float2(NoV, roughness), 0).xy;
    s.energyCompensation = 1.0 + s.f0 * (1.0 / max(dfg.x + dfg.y, 1e-3) - 1.0);

    float3 L = -frame.sunDirection.xyz;
    float NoL = dot(N, L);
    uint cascade = kCascadeCount;
    float shadow = sunShadow(surface, NoL >= 0.0 ? N : -N, abs(NoL), input.viewDepth, cascade);
    float3 sun = frame.sunColor.rgb * shadow;
    float3 color = directLight(s, N, V, L, sun);
    float back = saturate(-NoL);
    float forward = pow(saturate(dot(-V, L)), 4.0);
    color += s.diffuseColor * sun * m.foliage * back * (0.3 + 0.7 * forward) / PI;
    // Inside the canopy (baked depth behind the billboard plane) gets less sky.
    float canopyAO = lerp(1.0, lerp(0.55, 1.0, saturate(m.depth * 0.5 + 0.5)), m.foliage);
    float ssao = sampleSsao(input.position.xy, input.viewDepth);
    float ao = min(canopyAO, ssao);
    float3 E = s.f0 * dfg.x + dfg.y;
    float3 R = reflect(-V, N);
    float3 irradiance = irradianceMap.SampleLevel(linearClamp, N, 0).rgb;
    float3 prefiltered = prefilteredMap.SampleLevel(linearClamp, R, roughness * frame.iblParams.y).rgb;
    // Light probes (README "Light probes"): the volume's gathered irradiance and the reflection
    // probes where they cover the impostor, the sky elsewhere (as for model vegetation).
    IndirectLight env = indirectLight(surface, N, V, R, roughness, irradiance * frame.iblParams.x,
                                      prefiltered * frame.iblParams.x, input.position.xy, input.viewDepth);
    color += s.diffuseColor * env.irradiance * (1.0 - E) * multiBounceAO(ao, s.diffuseColor) + env.specular * E * ao;
    switch (frame.debug.x)
    {
    case 1: color = m.albedo.rgb; break;
    case 2: color = N * 0.5 + 0.5; color *= color; break;
    case 5: color = shadow.xxx; break;
    case 7: color = ao.xxx; break;
    case 9: color = 0.0; break;
    case 10: color = float3(0.2, 0.5, 0.95) * (0.25 + 0.75 * saturate(NoL * 0.5 + 0.5)); break;  // impostor
    default: break;
    }
    if (frame.debug.y != 0 && cascade < kCascadeCount) color *= kCascadeColors[cascade];
    return float4(color, 1.0);
}

struct ImpForwardOutput
{
    float4 color  : SV_Target0;
    float2 motion : SV_Target1;
};

[shader("fragment")]
ImpForwardOutput impostorForward(ImpVSOutput input)
{
    ImpForwardOutput o;
    o.color = impostorShade(input);
    if (frame.debug.x == 0)
        o.color.rgb = applyFog(frame, fogVolume, linearClamp, input.position.xy, input.viewDepth, o.color.rgb);
    o.motion = motionVector(input.currentClip, input.previousClip);
    if (frame.debug.x == 8) o.color = float4(abs(o.motion) * frame.renderSize.xy * 0.05, 0.0, 1.0);
    return o;
}

struct ImpForwardSsrOutput
{
    float4 color      : SV_Target0;
    float2 motion     : SV_Target1;
    float2 normal     : SV_Target2;
    float4 reflection : SV_Target3;
};

[shader("fragment")]
ImpForwardSsrOutput impostorForwardSsr(ImpVSOutput input)
{
    ImpForwardSsrOutput o;
    o.color = impostorShade(input);
    if (frame.debug.x == 0)
        o.color.rgb = applyFog(frame, fogVolume, linearClamp, input.position.xy, input.viewDepth, o.color.rgb);
    o.motion = motionVector(input.currentClip, input.previousClip);
    if (frame.debug.x == 8) o.color = float4(abs(o.motion) * frame.renderSize.xy * 0.05, 0.0, 1.0);
    o.normal = octEncode(input.view.xyz);
    o.reflection = float4(0.0, 0.0, 0.0, 1.0);
    return o;
}
