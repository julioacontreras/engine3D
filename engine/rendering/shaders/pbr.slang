// Forward PBR shader (glTF metallic-roughness): Cook-Torrance GGX specular with height-
// correlated Smith visibility and multiple-scattering energy compensation, Lambert
// diffuse, a shadowed directional sun (cascaded shadow maps, 5x5 PCF), up to kMaxLights
// punctual lights (KHR_lights_punctual falloff), split-sum image-based lighting and
// emissive. Writes linear scene-referred radiance to the HDR target (and screen-space
// motion to the second target); exposure and tone mapping happen in tonemap.slang.
//
// The forward pass runs after a depth prepass (vertexMain + fragmentDepthMasked, or no
// fragment stage for opaque materials) with depth test Equal and no depth write: every
// pixel is shaded once, and alpha-tested materials need no discard here (the prepass
// discarded), so the GPU's hidden surface removal stays effective. Prepass and forward
// pass use the same vertex function, vertex layout and library, so their depths match.
//
// SSAO (ssao_*.slang, computed from the prepass depth) multiplies indirect light only:
// the sun and punctual lights are occluded by shadows, not by ambient occlusion.
//
// Entry points: vertexMain, fragmentForward, fragmentDepthMasked (prepass alpha test),
// fragmentDepthDither / fragmentDepthMaskedDither (prepass with a LOD cross-fade).
// Bindings (engine/rendering/README.md):
//   b0 FrameData, b1 MaterialData; storage slots 8 instanceData, 9 drawEntries, 10 skinned
//   vertices (include/instancing.slang: each draw is an instanced batch; skinned instances
//   read their posed vertices from the skinning pass)
//   t0 base color (sRGB), t1 metallic-roughness (G roughness, B metallic), t2 normal,
//   t3 occlusion (R), t4 emissive (sRGB), t5 irradiance cube, t6 prefiltered specular (t11: integrated fog volume)
//   cube, t7 BRDF LUT, t8 cascaded shadow map (2D array, reverse-Z depth), t9 SSAO (half
//   resolution, blurred), t10 SSAO linear view depth (same size, for the bilateral upsample),
//   t12 contact shadows (screen-space sun visibility, contact_shadows.slang; white when off)
//   t16 baked lightmap irradiance (2D array, RGB9E5, E / pi), t17 its dominant direction (RGBA8),
//   storage slot 11 the model's lightmap UVs (float2 per vertex; README "Baked lightmaps"),
//   s0 detail sampler (trilinear, 8x anisotropic, repeat: base color, normal),
//   s1 linear clamp, s2 shadow comparison sampler (GreaterEqual),
//   s3 data sampler (trilinear, repeat: metallic-roughness, occlusion, emissive; anisotropic
//   filtering on these low-contrast maps cost ~0.5 ms at 1440p for no visible gain)

#include "include/common.slang"
#include "include/fog_apply.slang"
#include "include/instancing.slang"
#include "include/lod_dither.slang"
#include "include/pbr_lighting.slang"
#define VGEO_DRAW
#include "include/vgeo_common.slang"

struct MaterialData
{
    float4 baseColorFactor;
    float4 emissiveFactor;  // rgb, w = alpha cutoff
    float4 params;          // x metallic, y roughness, z normal scale, w occlusion strength
};

[[vk::binding(1)]] ConstantBuffer<MaterialData> material : register(b1);
[[vk::binding(16)]] Texture2D baseColorTexture : register(t0);
[[vk::binding(17)]] Texture2D metallicRoughnessTexture : register(t1);
[[vk::binding(18)]] Texture2D normalTexture : register(t2);
[[vk::binding(19)]] Texture2D occlusionTexture : register(t3);
[[vk::binding(20)]] Texture2D emissiveTexture : register(t4);
[[vk::binding(32)]] SamplerState materialSampler : register(s0);
// Baked lightmaps (Phase 10b): slots 16+ use Vulkan bindings 80+ (rhi/Types.h).
[[vk::binding(80)]] Texture2DArray<float4> lightmapIrradiance : register(t16);
[[vk::binding(81)]] Texture2DArray<float4> lightmapDirection : register(t17);
[[vk::binding(75)]] StructuredBuffer<float2> lightmapUvs : register(t11, space1);

struct VSInput
{
    float3 position : POSITION;
    float3 normal   : NORMAL;
    float4 tangent  : TANGENT;
    float2 uv       : TEXCOORD0;
    uint vertexId     : SV_VertexID;
    uint instanceId   : SV_InstanceID;
    uint baseInstance : SV_StartInstanceLocation;
};

struct VSOutput
{
    float4 position      : SV_Position;
    float3 worldPosition : POSITION1;
    float3 normal        : NORMAL;
    float4 tangent       : TANGENT;
    float2 uv            : TEXCOORD0;
    float  viewDepth     : TEXCOORD1;
    float4 currentClip   : TEXCOORD2;  // unjittered, for motion vectors
    float4 previousClip  : TEXCOORD3;
    nointerpolation uint lod : TEXCOORD4;  // level of detail (LOD debug view)
    float2 lightmapUv    : TEXCOORD5;
    nointerpolation uint4 lightmapInfo : TEXCOORD6;  // InstanceData::lightmapInfo (x 0 = none)
    nointerpolation uint entry : TEXCOORD7;  // visible-list entry (LOD cross-fade bits)
};

struct ForwardOutput
{
    float4 color  : SV_Target0;
    float2 motion : SV_Target1;
};

// The vertex work shared by the batched draws and the cluster draws: model space in, world, clip
// and motion out. `vertexIndex` is the model vertex (lightmap UVs).
VSOutput transformVertex(InstanceData instance, float3 position, float3 previousPosition, float3 normal, float4 tangent,
                         float2 uv, uint vertexIndex)
{
    // Node transforms of the glTF file are baked into the vertices at load time; the
    // instance's model matrix places it in the world.
    VSOutput output;
    float4 local = float4(position, 1.0);
    float4 world = mul(instance.model, local);
    output.position = mul(frame.viewProj, world);
    output.worldPosition = world.xyz;
    output.normal = normalize(mul(instance.normalModel, float4(normal, 0.0)).xyz);
    output.tangent = float4(normalize(mul(instance.model, float4(tangent.xyz, 0.0)).xyz), tangent.w);
    output.uv = uv;
    output.lightmapInfo = instance.lightmapInfo;
    output.lightmapUv = 0.0;
    if (instance.lightmapInfo.x != 0u)
        output.lightmapUv = lightmapUvs[vertexIndex] * instance.lightmap.xy + instance.lightmap.zw;
    output.viewDepth = -mul(frame.view, world).z;
    // Motion vectors: this frame's position against the previous frame's transform (and
    // pose) seen by the previous camera.
    output.currentClip = mul(frame.unjitteredViewProj, world);
    output.previousClip = mul(frame.prevUnjitteredViewProj, mul(instance.prevModel, float4(previousPosition, 1.0)));
    output.lod = 0u;
    output.entry = 0u;
    return output;
}

[shader("vertex")]
VSOutput vertexMain(VSInput input)
{
    uint entry = drawEntry(input.instanceId, input.baseInstance);
    InstanceData instance = entryInstance(entry);
    float3 position = input.position;
    float3 previousPosition = input.position;
    float3 normal = input.normal;
    float3 tangent = input.tangent.xyz;
    if (isSkinnedVertex(instance, input.vertexId))
    {
        // Posed by the skinning pass (model space); last frame's pose for the motion vector.
        SkinnedVertex v = loadSkinnedVertex(instance, input.vertexId);
        position = v.position;
        previousPosition = v.previousPosition;
        normal = v.normal;
        tangent = v.tangent;
    }
    VSOutput output = transformVertex(instance, position, previousPosition, normal, float4(tangent, input.tangent.w),
                                      input.uv, input.vertexId);
    output.lod = entryLod(entry);
    output.entry = entry;
    return output;
}

struct ClusterVSInput
{
    uint vertexId     : SV_VertexID;
    uint instanceId   : SV_InstanceID;
    uint baseInstance : SV_StartInstanceLocation;
};

// Cluster draws of the virtual geometry (include/vgeo_common.slang; README "Virtual geometry"):
// prepass and forward pass use this same function, so their depths match. `lod` carries the DAG
// depth (bit 8 set: a cluster) and `entry` the scene cluster index, for the debug views.
[shader("vertex")]
VSOutput vertexCluster(ClusterVSInput input)
{
    VgVertex v = vgFetch(input.vertexId, input.instanceId, input.baseInstance);
    InstanceData instance = instanceData[v.instance];
    VSOutput output = transformVertex(instance, v.position, v.position, v.normal, v.tangent, v.uv, v.index);
    if (!v.valid) output.position = float4(0.0, 0.0, 0.0, 1.0);
    output.lod = 0x100u | v.depth;
    output.entry = v.cluster;
    return output;
}

// The material's textures at a point: sampled with the hardware's derivatives (the draws), or with
// explicit ones (the visibility buffer's resolve, which shades pixels of several triangles at once).
struct MaterialSample
{
    float4 baseColor;
    float3 normal;     // tangent-space normal map texel (0..1)
    float4 metallicRoughness;
    float occlusion;
    float3 emissive;
};

MaterialSample sampleMaterial(float2 uv)
{
    MaterialSample m;
    m.baseColor = baseColorTexture.SampleBias(materialSampler, uv, frame.ssrParams.z);
    m.normal = normalTexture.SampleBias(materialSampler, uv, frame.ssrParams.z).xyz;
    m.metallicRoughness = metallicRoughnessTexture.SampleBias(dataSampler, uv, frame.ssrParams.z);
    m.occlusion = occlusionTexture.SampleBias(dataSampler, uv, frame.ssrParams.z).r;
    m.emissive = emissiveTexture.SampleBias(dataSampler, uv, frame.ssrParams.z).rgb;
    return m;
}

// The mip bias (TAA upsampling: frame.ssrParams.z) scales the explicit gradients instead.
MaterialSample sampleMaterialGrad(float2 uv, float2 dx, float2 dy)
{
    float bias = exp2(frame.ssrParams.z);
    dx *= bias;
    dy *= bias;
    MaterialSample m;
    m.baseColor = baseColorTexture.SampleGrad(materialSampler, uv, dx, dy);
    m.normal = normalTexture.SampleGrad(materialSampler, uv, dx, dy).xyz;
    m.metallicRoughness = metallicRoughnessTexture.SampleGrad(dataSampler, uv, dx, dy);
    m.occlusion = occlusionTexture.SampleGrad(dataSampler, uv, dx, dy).r;
    m.emissive = emissiveTexture.SampleGrad(dataSampler, uv, dx, dy).rgb;
    return m;
}

float4 shade(VSOutput input, bool frontFacing, out ReflectionInputs refl)
{
    return shadeSample(input, frontFacing, sampleMaterial(input.uv), refl);
}

float4 shadeSample(VSOutput input, bool frontFacing, MaterialSample texel, out ReflectionInputs refl)
{
    float4 baseColor = texel.baseColor * material.baseColorFactor;

    // Tangent frame. Interpolated vectors are used without per-pixel orthogonalization
    // to match MikkTSpace bakers; back faces of double-sided materials flip the frame.
    float3 n = input.normal;
    float3 t = input.tangent.xyz;
    if (!frontFacing) { n = -n; t = -t; }
    float3 geometricNormal = normalize(n);
    float3 b = cross(n, t) * input.tangent.w;
    float3 tn = texel.normal * 2.0 - 1.0;
    tn.xy *= material.params.z;
    float3 N = normalize(t * tn.x + b * tn.y + n * tn.z);
    if (any(isnan(N))) N = geometricNormal;  // degenerate tangents

    float4 mr = texel.metallicRoughness;
    float metallic = saturate(mr.b * material.params.x);
    float roughness = clamp(mr.g * material.params.y, kMinRoughness, 1.0);
    float ao = lerp(1.0, texel.occlusion, material.params.w);
    float3 emissive = texel.emissive * material.emissiveFactor.rgb;
    // Rain and snow (README "Weather"): wet, darker, glossier upward faces and puddles.
    applySurfaceWeather(baseColor.rgb, roughness, metallic, N, geometricNormal, input.worldPosition, 1.0);
    roughness = max(roughness, kMinRoughness);

    float3 V = normalize(frame.cameraPosition.xyz - input.worldPosition);
    float NoV = max(dot(N, V), 1e-4);

    Surface s;
    s.diffuseColor = baseColor.rgb * (1.0 - metallic);
    s.f0 = lerp(float3(0.04, 0.04, 0.04), baseColor.rgb, metallic);
    s.roughness = roughness;
    s.alpha = roughness * roughness;
    float2 dfg = brdfLut.SampleLevel(linearClamp, float2(NoV, roughness), 0).xy;
    // Multiple-scattering energy compensation (Fdez-Aguera 2019, as in Filament).
    s.energyCompensation = 1.0 + s.f0 * (1.0 / max(dfg.x + dfg.y, 1e-3) - 1.0);

    // Sun
    float3 L = -frame.sunDirection.xyz;
    float geomNoL = saturate(dot(geometricNormal, L));
    uint cascade;
    // Surfaces facing away from the sun are unlit by it anyway: skip the shadow lookup.
    float shadow = 0.0;
    cascade = kCascadeCount;
    if (geomNoL > 0.0 || frame.debug.y != 0)
        shadow = sunShadow(input.worldPosition, geometricNormal, geomNoL, input.viewDepth, cascade);
    // Contact shadows: small occluders the shadow map is too coarse for (screen space).
    float contact = frame.ssrParams.y != 0.0 ? contactShadows.Load(int3(int2(input.position.xy), 0)) : 1.0;
    shadow *= contact;
    // Baked lightmap (README "Baked lightmaps"): the static surface's diffuse indirect light (and in
    // "full" mode the lights' diffuse direct light too, with ray-traced soft shadows).
    bool lightmapped = input.lightmapInfo.x != 0u;
    bool bakedDirect = lightmapped && (input.lightmapInfo.y & 1u) != 0u;
    float3 baked = 0.0;
    if (lightmapped)
    {
        float3 uvw = float3(input.lightmapUv, float(input.lightmapInfo.x - 1u));
        baked = lightmapIrradiance.SampleLevel(linearClamp, uvw, 0).rgb * asfloat(input.lightmapInfo.z);
        if ((input.lightmapInfo.y & 2u) != 0u)
        {
            // Dominant direction x directionality: brighter where the normal map faces the light,
            // unchanged on the surface's own normal.
            float3 v = lightmapDirection.SampleLevel(linearClamp, uvw, 0).xyz * 2.0 - 1.0;
            baked *= max(1.0 + dot(N, v), 0.0) / max(1.0 + dot(geometricNormal, v), 0.05);
        }
    }
    float directDiffuse = bakedDirect ? 0.0 : 1.0;
    float3 color = directLight(s, N, V, L, frame.sunColor.rgb * shadow, directDiffuse);

    color += punctualLights(s, N, V, input.worldPosition, directDiffuse, geometricNormal);

    // Image-based lighting (split sum). Occlusion applies to indirect light only. The
    // material's baked AO and SSAO mostly see the same small-scale occluders, so the
    // smaller of the two is used instead of their product (as Filament does).
    float ssao = sampleSsao(input.position.xy, input.viewDepth);
    float materialAO = ao;
    ao = min(ao, ssao);
    float3 diffuseAO = multiBounceAO(ao, s.diffuseColor);
    float3 E = s.f0 * dfg.x + dfg.y;
    float3 irradiance = irradianceMap.SampleLevel(linearClamp, N, 0).rgb * frame.iblParams.x;
    float3 R = reflect(-V, N);
    float3 prefiltered = prefilteredMap.SampleLevel(linearClamp, R, roughness * frame.iblParams.y).rgb * frame.iblParams.x;
    // Light probes (README "Light probes"): the volume's irradiance and the local reflection
    // probes replace the sky's where they cover the point.
    IndirectLight env = indirectLight(input.worldPosition, N, V, R, roughness, irradiance, prefiltered,
                                      input.position.xy, input.viewDepth, !lightmapped);
    if (lightmapped) env.irradiance = baked;
    float specularAO = saturate(pow(NoV + ao, exp2(-16.0 * s.alpha - 1.0)) - 1.0 + ao);  // Lagarde 2014
    // A bake's direct light is not ambient: SSAO and material AO darken only its indirect part
    // (in "full" mode the lightmap holds both: AO applies to all of it, slightly too dark in the sun).
    float3 indirect = s.diffuseColor * env.irradiance * (1.0 - E) * diffuseAO +
                      env.specular * E * s.energyCompensation * specularAO;
    refl.normal = N;
    refl.roughness = roughness;
    refl.specularWeight = E * s.energyCompensation * specularAO;
    color += indirect;
    color += emissive;

    switch (frame.debug.x)
    {
    case 1: color = baseColor.rgb; break;
    case 2: color = N * 0.5 + 0.5; color *= color; break;  // squared: the sRGB target re-encodes
    case 3: color = float3(0.0, roughness, metallic); break;
    case 4: color = materialAO.xxx; break;
    case 5: color = shadow.xxx; break;
    case 6: color = ssao.xxx; break;
    case 7: color = ao.xxx; break;
    case 9: color = 0.0; break;  // SSR view: ssr_composite.slang adds the raw reflections
    case 10:  // LOD level; virtual geometry: the DAG depth from green (full detail) to red
        color = (input.lod & 0x100u) != 0u ? lerp(float3(0.1, 0.9, 0.2), float3(1.0, 0.15, 0.1), saturate(float(input.lod & 0xFFu) / 8.0))
                                            : kLodColors[min(input.lod, 3u)];
        color *= 0.25 + 0.75 * saturate(dot(N, L) * 0.5 + 0.5);
        break;
    case 19:  // virtual geometry clusters (other geometry grey)
    {
        float3 c = float3(0.35, 0.35, 0.35);
        if ((input.lod & 0x100u) != 0u)
        {
            uint h = input.entry * 2654435761u;
            h ^= h >> 15;
            c = float3(float(h & 255u), float((h >> 8) & 255u), float((h >> 16) & 255u)) / 255.0 * 0.8 + 0.2;
        }
        color = c * (0.25 + 0.75 * saturate(dot(N, L) * 0.5 + 0.5));
        break;
    }
    case 11: color = contact.xxx; break;
    case 12: color = env.irradiance; break;  // indirect diffuse irradiance (probes where they cover)
    case 13: color = lerp(float3(0.05, 0.05, 0.2), env.visibility.xxx, env.probeWeight); break;  // probe visibility
    case 14: color = env.specular; break;  // specular environment (local reflection probes, then the sky)
    case 15: color = float3(env.localReflection, env.probeWeight, 0.0); break;  // coverage: red local probes, green volume
    case 16: color = lightmapped ? baked : float3(0.4, 0.0, 0.4); break;  // lightmap only (magenta: not lightmapped)
    case 17:  // lightmap UV checker: 4 x 4-texel squares
    {
        if (!lightmapped) { color = float3(0.4, 0.0, 0.4); break; }
        float2 t = floor(input.lightmapUv * float(input.lightmapInfo.w) / 4.0);
        color = (uint(t.x + t.y) & 1u) != 0u ? float3(0.8, 0.8, 0.8) : float3(0.15, 0.15, 0.15);
        break;
    }
    case 18:  // lightmap texel density: red < 4, yellow ~ 6, green ~ 8-11, blue > 16 texels per metre
    {
        if (!lightmapped) { color = float3(0.4, 0.0, 0.4); break; }
        float texels = length(ddx(input.lightmapUv)) * float(input.lightmapInfo.w);
        float metres = max(length(ddx(input.worldPosition)), 1e-6);
        float d = log2(max(texels / metres, 1e-3));
        color = d < 2.0 ? float3(1.0, 0.1, 0.1)
                        : d < 3.5 ? lerp(float3(1.0, 0.8, 0.1), float3(0.1, 0.9, 0.1), saturate(d - 2.5))
                                  : lerp(float3(0.1, 0.9, 0.1), float3(0.1, 0.3, 1.0), saturate(d - 3.5));
        break;
    }
    default: break;
    }
    if (frame.debug.y != 0 && cascade < kCascadeCount) color *= kCascadeColors[cascade];
    return float4(color, 1.0);
}

[shader("fragment")]
ForwardOutput fragmentForward(VSOutput input, bool frontFacing : SV_IsFrontFace)
{
    ForwardOutput output;
    ReflectionInputs refl;
    output.color = shade(input, frontFacing, refl);
    if (frame.debug.x == 0)  // volumetric fog (and aerial perspective) between the camera and the surface
        output.color.rgb = applyFog(frame, fogVolume, linearClamp, input.position.xy, input.viewDepth, output.color.rgb);
    output.motion = motionVector(input.currentClip, input.previousClip);
    if (frame.debug.x == 8)
        output.color = float4(abs(output.motion) * frame.renderSize.xy * 0.05, 0.0, 1.0);  // 20 px = full
    return output;
}

struct ForwardSsrOutput
{
    float4 color      : SV_Target0;
    float2 motion     : SV_Target1;
    float2 normal     : SV_Target2;  // octahedral world normal (RG16F)
    float4 reflection : SV_Target3;  // rgb specular weight, a perceptual roughness (RGBA8)
};

// Forward pass with screen-space reflections on: also writes the SSR inputs.
[shader("fragment")]
ForwardSsrOutput fragmentForwardSsr(VSOutput input, bool frontFacing : SV_IsFrontFace)
{
    ForwardSsrOutput output;
    ReflectionInputs refl;
    output.color = shade(input, frontFacing, refl);
    if (frame.debug.x == 0)
        output.color.rgb = applyFog(frame, fogVolume, linearClamp, input.position.xy, input.viewDepth, output.color.rgb);
    output.motion = motionVector(input.currentClip, input.previousClip);
    if (frame.debug.x == 8)
        output.color = float4(abs(output.motion) * frame.renderSize.xy * 0.05, 0.0, 1.0);
    output.normal = octEncode(refl.normal);
    output.reflection = float4(saturate(refl.specularWeight), refl.roughness);
    return output;
}

// Depth prepass for alpha-tested materials.
[shader("fragment")]
void fragmentDepthMasked(VSOutput input)
{
    float alpha = baseColorTexture.SampleBias(materialSampler, input.uv, frame.ssrParams.z).a * material.baseColorFactor.a;
    if (alpha < material.emissiveFactor.w) discard;
}

// Depth prepass of batches with a LOD cross-fade this frame (include/lod_dither.slang): the
// fading levels' screen-door masks, shifted every frame (frame.debug.w) for TAA. The forward
// pass needs no test: its depth Equal test only passes where the prepass kept the fragment.
[shader("fragment")]
void fragmentDepthDither(VSOutput input)
{
    if (!lodDitherKeep(input.entry, uint2(input.position.xy), frame.debug.w & 15u)) discard;
}

[shader("fragment")]
void fragmentDepthMaskedDither(VSOutput input)
{
    if (!lodDitherKeep(input.entry, uint2(input.position.xy), frame.debug.w & 15u)) discard;
    float alpha = baseColorTexture.SampleBias(materialSampler, input.uv, frame.ssrParams.z).a * material.baseColorFactor.a;
    if (alpha < material.emissiveFactor.w) discard;
}

// ---- Visibility buffer (README "Virtual geometry", "Visibility buffer") ----------------------------
// The virtual geometry's main view is rasterized once into the scene depth and a 32-bit visibility
// buffer (vgeo_common.slang vgVisibilityId: draw entry and triangle), by these draws for the large
// clusters and by vgeo_raster.slang for the small ones; the forward pass then shades each batch's
// pixels with tile quads (vgeo_tiles.slang), rebuilding the triangle, its perspective-correct
// barycentrics and their screen derivatives (for texture filtering) at every pixel.

[[vk::binding(83)]] Texture2D<uint> visibilityBuffer : register(t19);
[[vk::binding(79)]] StructuredBuffer<uint> resolveTiles : register(t15, space1);

struct VisibilityOutput
{
    float4 position : SV_Position;
    float2 uv       : TEXCOORD0;
    nointerpolation uint id : TEXCOORD1;
};

// Same position as vertexCluster (transformVertex): the depth matches the forward-drawn clusters'.
[shader("vertex")]
VisibilityOutput vertexClusterVisibility(ClusterVSInput input)
{
    VgVertex v = vgFetch(input.vertexId, input.instanceId, input.baseInstance);
    InstanceData instance = instanceData[v.instance];
    VisibilityOutput o;
    o.position = v.valid ? mul(frame.viewProj, mul(instance.model, float4(v.position, 1.0))) : float4(0.0, 0.0, 0.0, 1.0);
    o.uv = v.uv;
    o.id = vgVisibilityId(input.instanceId + input.baseInstance, input.vertexId / 3u);
    return o;
}

[shader("fragment")]
uint fragmentVisibility(VisibilityOutput input) : SV_Target0
{
    return input.id;
}

[shader("fragment")]
uint fragmentVisibilityMasked(VisibilityOutput input) : SV_Target0
{
    float alpha = baseColorTexture.SampleBias(materialSampler, input.uv, frame.ssrParams.z).a * material.baseColorFactor.a;
    if (alpha < material.emissiveFactor.w) discard;
    return input.id;
}

struct ResolveVSOutput
{
    float4 position : SV_Position;
    nointerpolation uint batch : TEXCOORD0;
};

// One quad per tile of this batch (vgeo_tiles.slang): six vertices, the tile from the instance.
[shader("vertex")]
ResolveVSOutput vertexResolveTile(ClusterVSInput input)
{
    uint packed = resolveTiles[input.instanceId + input.baseInstance];
    uint2 tile = uint2(packed & 1023u, (packed >> 10u) & 1023u);
    uint corner = input.vertexId % 6u;
    uint2 c = uint2(corner == 1u || corner == 3u || corner == 4u ? 1u : 0u, corner == 2u || corner == 4u || corner == 5u ? 1u : 0u);
    float2 pixel = float2((tile + c) * kVgTileSize);
    float2 ndc = float2(pixel.x / frame.renderSize.x * 2.0 - 1.0, 1.0 - pixel.y / frame.renderSize.y * 2.0);
    ResolveVSOutput o;
    o.position = float4(ndc, 0.0, 1.0);
    o.batch = packed >> 20u;
    return o;
}

// Perspective-correct barycentrics of the pixel at `ndc` on the triangle with clip positions a, b, c
// (columns of x, y, w): the ray through the pixel meets the triangle where (x, y, w) is proportional
// to (ndc, 1), so the weights are proportional to the inverse matrix times (ndc, 1). Holds for
// triangles that cross the camera plane (clipped by the hardware) too.
float3 clipBarycentrics(float3 a, float3 b, float3 c, float2 ndc)
{
    float3 q = float3(ndc, 1.0);
    float3 u = float3(dot(cross(b, c), q), dot(cross(c, a), q), dot(cross(a, b), q));
    return u / (u.x + u.y + u.z);
}

struct ResolvedPixel
{
    VSOutput v;
    bool frontFacing;
    float2 uvDx;
    float2 uvDy;
};

ResolvedPixel resolvePixel(uint id, float2 pixel)
{
    uint entry = vgVisibilityEntry(id);
    uint triangle = vgVisibilityTriangle(id);
    uint instanceIndex = drawEntries[entry * kVgEntryUints];
    uint clusterIndex = drawEntries[entry * kVgEntryUints + 1u];
    VgCluster cl = vgClusters[clusterIndex];
    InstanceData instance = instanceData[instanceIndex];
    uint at = cl.firstIndex + triangle * 3u;
    uint index[3];
    float3 position[3], normal[3];
    float4 tangent[3];
    float2 uv[3];
    float4 clip[3];
    [unroll]
    for (uint k = 0u; k < 3u; ++k)
    {
        index[k] = vgIndices[at + k];
        float4 a = vgVertices[index[k] * 3u];
        float4 b = vgVertices[index[k] * 3u + 1u];
        float4 d = vgVertices[index[k] * 3u + 2u];
        position[k] = a.xyz;
        normal[k] = normalize(mul(instance.normalModel, float4(a.w, b.x, b.y, 0.0)).xyz);
        tangent[k] = float4(normalize(mul(instance.model, float4(b.z, b.w, d.x, 0.0)).xyz), d.y);
        uv[k] = d.zw;
        clip[k] = mul(frame.viewProj, mul(instance.model, float4(a.xyz, 1.0)));
    }
    float3 ca = clip[0].xyw, cb = clip[1].xyw, cc = clip[2].xyw;
    float2 size = frame.renderSize.xy;
    float2 ndc = float2(pixel.x / size.x * 2.0 - 1.0, 1.0 - pixel.y / size.y * 2.0);
    float3 l = clipBarycentrics(ca, cb, cc, ndc);
    float3 lx = clipBarycentrics(ca, cb, cc, ndc + float2(2.0 / size.x, 0.0)) - l;
    float3 ly = clipBarycentrics(ca, cb, cc, ndc - float2(0.0, 2.0 / size.y)) - l;

    ResolvedPixel r;
    float3 local = position[0] * l.x + position[1] * l.y + position[2] * l.z;
    float4 world = mul(instance.model, float4(local, 1.0));
    float4 clipNow = mul(frame.viewProj, world);
    r.v.position = float4(pixel, clipNow.z / clipNow.w, clipNow.w);
    r.v.worldPosition = world.xyz;
    r.v.normal = normal[0] * l.x + normal[1] * l.y + normal[2] * l.z;
    r.v.tangent = tangent[0] * l.x + tangent[1] * l.y + tangent[2] * l.z;
    r.v.uv = uv[0] * l.x + uv[1] * l.y + uv[2] * l.z;
    r.uvDx = uv[0] * lx.x + uv[1] * lx.y + uv[2] * lx.z;
    r.uvDy = uv[0] * ly.x + uv[1] * ly.y + uv[2] * ly.z;
    r.v.viewDepth = -mul(frame.view, world).z;
    r.v.currentClip = mul(frame.unjitteredViewProj, world);
    r.v.previousClip = mul(frame.prevUnjitteredViewProj, mul(instance.prevModel, float4(local, 1.0)));
    r.v.lod = 0x100u | vgDepth(cl);
    r.v.entry = clusterIndex;
    r.v.lightmapInfo = instance.lightmapInfo;
    r.v.lightmapUv = 0.0;
    if (instance.lightmapInfo.x != 0u)
    {
        float2 lm = lightmapUvs[index[0]] * l.x + lightmapUvs[index[1]] * l.y + lightmapUvs[index[2]] * l.z;
        r.v.lightmapUv = lm * instance.lightmap.xy + instance.lightmap.zw;
    }
    // Counter-clockwise front faces (glTF): the sign of the clip-space determinant (the screen-space
    // area's sign times the three w, all positive where the triangle is visible).
    r.frontFacing = dot(ca, cross(cb, cc)) > 0.0;
    return r;
}

// This batch's pixel of the tile, or discarded.
ResolvedPixel resolveOrDiscard(ResolveVSOutput input)
{
    uint id = visibilityBuffer.Load(int3(int2(input.position.xy), 0));
    if (id == 0u) discard;
    if (drawEntries[vgVisibilityEntry(id) * kVgEntryUints + 2u] != input.batch) discard;
    return resolvePixel(id, input.position.xy);
}

[shader("fragment")]
ForwardOutput fragmentResolve(ResolveVSOutput input)
{
    ResolvedPixel r = resolveOrDiscard(input);
    ForwardOutput output;
    ReflectionInputs refl;
    output.color = shadeSample(r.v, r.frontFacing, sampleMaterialGrad(r.v.uv, r.uvDx, r.uvDy), refl);
    if (frame.debug.x == 0)
        output.color.rgb = applyFog(frame, fogVolume, linearClamp, r.v.position.xy, r.v.viewDepth, output.color.rgb);
    output.motion = motionVector(r.v.currentClip, r.v.previousClip);
    if (frame.debug.x == 8)
        output.color = float4(abs(output.motion) * frame.renderSize.xy * 0.05, 0.0, 1.0);
    return output;
}

[shader("fragment")]
ForwardSsrOutput fragmentResolveSsr(ResolveVSOutput input)
{
    ResolvedPixel r = resolveOrDiscard(input);
    ForwardSsrOutput output;
    ReflectionInputs refl;
    output.color = shadeSample(r.v, r.frontFacing, sampleMaterialGrad(r.v.uv, r.uvDx, r.uvDy), refl);
    if (frame.debug.x == 0)
        output.color.rgb = applyFog(frame, fogVolume, linearClamp, r.v.position.xy, r.v.viewDepth, output.color.rgb);
    output.motion = motionVector(r.v.currentClip, r.v.previousClip);
    if (frame.debug.x == 8)
        output.color = float4(abs(output.motion) * frame.renderSize.xy * 0.05, 0.0, 1.0);
    output.normal = octEncode(refl.normal);
    output.reflection = float4(saturate(refl.specularWeight), refl.roughness);
    return output;
}
