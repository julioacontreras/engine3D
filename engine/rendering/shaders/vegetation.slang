// Vegetation model layers (Phase 9c; README "Vegetation"): the scattered instances of a glTF
// model (trees, bushes, rocks) in the depth prepass and the forward pass. One instanced indexed
// draw per (layer, LOD, draw item); the instances are the entries the culling pass wrote
// (vegetation_cull.slang). Prepass and forward use the same vertex function and library, so
// their depths match (forward tests Equal).
//
// Vertex: instance transform (yaw, tilt, scale), wind sway (include/vegetation_common.slang:
// the plant bends downwind with the gusts, leaves of alpha-tested materials flutter), and last
// frame's sway for the motion vectors.
// Prepass fragment: alpha test, and the dithered cross-fade toward the impostor (the mesh keeps
// the pixels below its share; impostor.slang draws the others).
// Forward: the PBR lighting of pbr.slang (sun with cascaded shadows, punctual lights, IBL, SSAO,
// fog) plus light through leaves: alpha-tested (foliage) materials transmit the sun to their
// back side and toward a viewer looking into the sun. Vegetation writes no SSR inputs (rough).
//
// Bindings: b0 FrameData, b1 MaterialData, b2 VegetationUniforms, b3 VegetationLayerData;
// t0..t4 material textures (as pbr.slang), t5..t12 lighting (include/pbr_lighting.slang);
// s0 material sampler; storage slots 8 instances, 9 visible entries.

#include "include/common.slang"
#include "include/fog_apply.slang"
#include "include/pbr_lighting.slang"
#include "include/vegetation_common.slang"

struct MaterialData
{
    float4 baseColorFactor;
    float4 emissiveFactor;  // rgb, w = alpha cutoff (0 = opaque material)
    float4 params;          // x metallic, y roughness, z normal scale, w occlusion strength
};

[[vk::binding(1)]] ConstantBuffer<MaterialData> material : register(b1);
[[vk::binding(3)]] ConstantBuffer<VegetationLayerData> layer : register(b3);
[[vk::binding(16)]] Texture2D baseColorTexture : register(t0);
[[vk::binding(17)]] Texture2D metallicRoughnessTexture : register(t1);
[[vk::binding(18)]] Texture2D normalTexture : register(t2);
[[vk::binding(19)]] Texture2D occlusionTexture : register(t3);
[[vk::binding(20)]] Texture2D emissiveTexture : register(t4);
[[vk::binding(32)]] SamplerState materialSampler : register(s0);

struct VegVSInput
{
    float3 position : POSITION;
    float3 normal   : NORMAL;
    float4 tangent  : TANGENT;
    float2 uv       : TEXCOORD0;
    uint instanceId   : SV_InstanceID;
    uint baseInstance : SV_StartInstanceLocation;
};

struct VegVSOutput
{
    float4 position      : SV_Position;
    float3 worldPosition : POSITION1;
    float3 normal        : NORMAL;
    float4 tangent       : TANGENT;
    float2 uv            : TEXCOORD0;
    float  viewDepth     : TEXCOORD1;
    float4 currentClip   : TEXCOORD2;
    float4 previousClip  : TEXCOORD3;
    nointerpolation float meshShare : TEXCOORD4;  // cross-fade (1 = mesh only)
    nointerpolation float variation : TEXCOORD5;  // per-instance color variation in [-1, 1]
};

[shader("vertex")]
VegVSOutput vegMeshVertex(VegVSInput input)
{
    VegetationInstance inst = vegInstances[vegEntries[input.instanceId + input.baseInstance]];
    float scale = inst.positionScale.w;
    float3 root = inst.positionScale.xyz;
    float seed = vegSeed(inst);
    float3 local = input.position * scale;
    float height = (input.position.y - layer.shape.x) * scale;
    float treeHeight = layer.shape.y * scale;
    bool foliage = material.emissiveFactor.w > 0.0;
    float3 rotated = vegRotate(inst.extra, local);
    float3 sway = vegSway(veg.wind, veg.camera.w, root, height, treeHeight, layer.shape.z, seed, local, foliage);
    float3 prevSway = vegSway(veg.prevWind, veg.prevCamera.w, root, height, treeHeight, layer.shape.z, seed, local, foliage);
    float4 world = float4(root + rotated + sway, 1.0);
    float4 previousWorld = float4(root + rotated + prevSway, 1.0);

    VegVSOutput o;
    o.position = mul(frame.viewProj, world);
    o.worldPosition = world.xyz;
    o.normal = normalize(vegRotate(inst.extra, input.normal));
    o.tangent = float4(normalize(vegRotate(inst.extra, input.tangent.xyz)), input.tangent.w);
    o.uv = input.uv;
    o.viewDepth = -mul(frame.view, world).z;
    o.currentClip = mul(frame.unjitteredViewProj, world);
    o.previousClip = mul(frame.prevUnjitteredViewProj, previousWorld);
    o.meshShare = vegMeshShare(layer, distance(vegCenter(inst, layer), veg.camera.xyz));
    o.variation = frac(seed * 7.31) * 2.0 - 1.0;
    return o;
}

[shader("fragment")]
void vegMeshDepth(VegVSOutput input)
{
    if (input.meshShare < 1.0 && vegDither(input.position.xy, veg.sun.w) >= input.meshShare) discard;
    if (material.emissiveFactor.w > 0.0)
    {
        float alpha = baseColorTexture.SampleBias(materialSampler, input.uv, frame.ssrParams.z).a * material.baseColorFactor.a;
        if (alpha < material.emissiveFactor.w) discard;
    }
}

float4 vegShade(VegVSOutput input, bool frontFacing)
{
    bool foliage = material.emissiveFactor.w > 0.0;
    float4 baseColor = baseColorTexture.SampleBias(materialSampler, input.uv, frame.ssrParams.z) * material.baseColorFactor;
    // Per-instance variation: foliage a little lighter / darker and more or less yellow.
    if (foliage) baseColor.rgb *= float3(1.0 + 0.10 * input.variation, 1.0 + 0.04 * input.variation, 1.0 - 0.10 * input.variation);

    float3 n = input.normal;
    float3 t = input.tangent.xyz;
    if (!frontFacing) { n = -n; t = -t; }
    float3 geometricNormal = normalize(n);
    float3 b = cross(n, t) * input.tangent.w;
    float3 tn = normalTexture.SampleBias(materialSampler, input.uv, frame.ssrParams.z).xyz * 2.0 - 1.0;
    tn.xy *= material.params.z;
    float3 N = normalize(t * tn.x + b * tn.y + n * tn.z);
    if (any(isnan(N))) N = geometricNormal;

    float4 mr = metallicRoughnessTexture.SampleBias(dataSampler, input.uv, frame.ssrParams.z);
    float metallic = saturate(mr.b * material.params.x);
    float roughness = clamp(mr.g * material.params.y, kMinRoughness, 1.0);
    float ao = lerp(1.0, occlusionTexture.SampleBias(dataSampler, input.uv, frame.ssrParams.z).r, material.params.w);

    float3 V = normalize(frame.cameraPosition.xyz - input.worldPosition);
    float NoV = max(dot(N, V), 1e-4);
    Surface s;
    s.diffuseColor = baseColor.rgb * (1.0 - metallic);
    s.f0 = lerp(float3(0.04, 0.04, 0.04) * (foliage ? 0.6 : 1.0), baseColor.rgb, metallic);
    s.roughness = roughness;
    s.alpha = roughness * roughness;
    float2 dfg = brdfLut.SampleLevel(linearClamp, float2(NoV, roughness), 0).xy;
    s.energyCompensation = 1.0 + s.f0 * (1.0 / max(dfg.x + dfg.y, 1e-3) - 1.0);

    float3 L = -frame.sunDirection.xyz;
    float geomNoL = dot(geometricNormal, L);
    uint cascade = kCascadeCount;
    float shadow = 0.0;
    // Leaves are lit from behind too: their shadow lookup runs on both sides.
    if (geomNoL > 0.0 || foliage || frame.debug.y != 0)
        shadow = sunShadow(input.worldPosition, geomNoL >= 0.0 ? geometricNormal : -geometricNormal, abs(geomNoL),
                           input.viewDepth, cascade);
    float contact = frame.ssrParams.y != 0.0 ? contactShadows.Load(int3(int2(input.position.xy), 0)) : 1.0;
    shadow *= lerp(1.0, contact, 1.0 - saturate((input.viewDepth - 15.0) / 15.0));
    float3 sun = frame.sunColor.rgb * shadow;
    float3 color = directLight(s, N, V, L, sun);
    if (foliage)
    {
        // Light through the leaf: diffuse transmission to the back side, and forward
        // scattering toward a viewer who looks into the sun through the canopy.
        // Only the side away from the sun transmits; more of it toward a viewer facing the sun.
        float back = saturate(-dot(N, L));
        float forward = pow(saturate(dot(-V, L)), 4.0);
        color += s.diffuseColor * sun * back * (0.3 + 0.7 * forward) / PI;
    }
    color += punctualLights(s, N, V, input.worldPosition);

    float ssao = sampleSsao(input.position.xy, input.viewDepth);
    ao = min(ao, ssao);
    float3 diffuseAO = multiBounceAO(ao, s.diffuseColor);
    float3 E = s.f0 * dfg.x + dfg.y;
    float3 irradiance = irradianceMap.SampleLevel(linearClamp, N, 0).rgb;
    if (foliage) irradiance = 0.7 * irradiance + 0.3 * irradianceMap.SampleLevel(linearClamp, -N, 0).rgb;  // sky through the leaf
    float3 R = reflect(-V, N);
    float3 prefiltered = prefilteredMap.SampleLevel(linearClamp, R, roughness * frame.iblParams.y).rgb;
    // Light probes (README "Light probes"), where a volume or reflection probe covers the plant.
    IndirectLight env = indirectLight(input.worldPosition, N, V, R, roughness, irradiance * frame.iblParams.x,
                                      prefiltered * frame.iblParams.x, input.position.xy, input.viewDepth);
    float specularAO = saturate(pow(NoV + ao, exp2(-16.0 * s.alpha - 1.0)) - 1.0 + ao);
    color += s.diffuseColor * env.irradiance * (1.0 - E) * diffuseAO + env.specular * E * s.energyCompensation * specularAO;

    switch (frame.debug.x)
    {
    case 1: color = baseColor.rgb; break;
    case 2: color = N * 0.5 + 0.5; color *= color; break;
    case 3: color = float3(0.0, roughness, metallic); break;
    case 5: color = shadow.xxx; break;
    case 6: color = ssao.xxx; break;
    case 7: color = ao.xxx; break;
    case 9: color = 0.0; break;
    case 10: color = kLodColors[min(layer.info.w, 3u)] * (0.25 + 0.75 * saturate(dot(N, L) * 0.5 + 0.5)); break;
    case 11: color = contact.xxx; break;
    default: break;
    }
    if (frame.debug.y != 0 && cascade < kCascadeCount) color *= kCascadeColors[cascade];
    return float4(color, 1.0);
}

struct VegForwardOutput
{
    float4 color  : SV_Target0;
    float2 motion : SV_Target1;
};

[shader("fragment")]
VegForwardOutput vegMeshForward(VegVSOutput input, bool frontFacing : SV_IsFrontFace)
{
    VegForwardOutput o;
    o.color = vegShade(input, frontFacing);
    if (frame.debug.x == 0)
        o.color.rgb = applyFog(frame, fogVolume, linearClamp, input.position.xy, input.viewDepth, o.color.rgb);
    o.motion = motionVector(input.currentClip, input.previousClip);
    if (frame.debug.x == 8) o.color = float4(abs(o.motion) * frame.renderSize.xy * 0.05, 0.0, 1.0);
    return o;
}

struct VegForwardSsrOutput
{
    float4 color      : SV_Target0;
    float2 motion     : SV_Target1;
    float2 normal     : SV_Target2;
    float4 reflection : SV_Target3;
};

[shader("fragment")]
VegForwardSsrOutput vegMeshForwardSsr(VegVSOutput input, bool frontFacing : SV_IsFrontFace)
{
    VegForwardSsrOutput o;
    o.color = vegShade(input, frontFacing);
    if (frame.debug.x == 0)
        o.color.rgb = applyFog(frame, fogVolume, linearClamp, input.position.xy, input.viewDepth, o.color.rgb);
    o.motion = motionVector(input.currentClip, input.previousClip);
    if (frame.debug.x == 8) o.color = float4(abs(o.motion) * frame.renderSize.xy * 0.05, 0.0, 1.0);
    o.normal = octEncode(normalize(input.normal));
    o.reflection = float4(0.0, 0.0, 0.0, 1.0);  // rough: no screen-space reflections (the IBL stays)
    return o;
}
