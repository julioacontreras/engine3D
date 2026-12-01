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
// Entry points: vertexMain, fragmentForward, fragmentDepthMasked (prepass alpha test).
// Bindings (engine/rendering/README.md):
//   b0 FrameData, b1 MaterialData; storage slots 8 instanceData, 9 drawEntries, 10 skinned
//   vertices (include/instancing.slang: each draw is an instanced batch; skinned instances
//   read their posed vertices from the skinning pass)
//   t0 base color (sRGB), t1 metallic-roughness (G roughness, B metallic), t2 normal,
//   t3 occlusion (R), t4 emissive (sRGB), t5 irradiance cube, t6 prefiltered specular (t11: integrated fog volume)
//   cube, t7 BRDF LUT, t8 cascaded shadow map (2D array, reverse-Z depth), t9 SSAO (half
//   resolution, blurred), t10 SSAO linear view depth (same size, for the bilateral upsample),
//   t12 contact shadows (screen-space sun visibility, contact_shadows.slang; white when off)
//   s0 detail sampler (trilinear, 8x anisotropic, repeat: base color, normal),
//   s1 linear clamp, s2 shadow comparison sampler (GreaterEqual),
//   s3 data sampler (trilinear, repeat: metallic-roughness, occlusion, emissive; anisotropic
//   filtering on these low-contrast maps cost ~0.5 ms at 1440p for no visible gain)

#include "include/common.slang"
#include "include/fog_apply.slang"
#include "include/instancing.slang"

struct MaterialData
{
    float4 baseColorFactor;
    float4 emissiveFactor;  // rgb, w = alpha cutoff
    float4 params;          // x metallic, y roughness, z normal scale, w occlusion strength
};

[[vk::binding(0)]] ConstantBuffer<FrameData> frame : register(b0);
[[vk::binding(1)]] ConstantBuffer<MaterialData> material : register(b1);
[[vk::binding(16)]] Texture2D baseColorTexture : register(t0);
[[vk::binding(17)]] Texture2D metallicRoughnessTexture : register(t1);
[[vk::binding(18)]] Texture2D normalTexture : register(t2);
[[vk::binding(19)]] Texture2D occlusionTexture : register(t3);
[[vk::binding(20)]] Texture2D emissiveTexture : register(t4);
[[vk::binding(21)]] TextureCube irradianceMap : register(t5);
[[vk::binding(22)]] TextureCube prefilteredMap : register(t6);
[[vk::binding(23)]] Texture2D<float4> brdfLut : register(t7);
[[vk::binding(24)]] Texture2DArray<float> shadowMap : register(t8);
[[vk::binding(25)]] Texture2D<float> ssaoTexture : register(t9);
[[vk::binding(26)]] Texture2D<float> ssaoDepth : register(t10);
[[vk::binding(27)]] Texture3D<float4> fogVolume : register(t11);
[[vk::binding(28)]] Texture2D<float> contactShadows : register(t12);
[[vk::binding(32)]] SamplerState materialSampler : register(s0);
[[vk::binding(33)]] SamplerState linearClamp : register(s1);
[[vk::binding(34)]] SamplerComparisonState shadowSampler : register(s2);
[[vk::binding(35)]] SamplerState dataSampler : register(s3);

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
};

struct ForwardOutput
{
    float4 color  : SV_Target0;
    float2 motion : SV_Target1;
};

[shader("vertex")]
VSOutput vertexMain(VSInput input)
{
    // Node transforms of the glTF file are baked into the vertices at load time; the
    // instance's model matrix places it in the world.
    VSOutput output;
    uint entry = drawEntry(input.instanceId, input.baseInstance);
    InstanceData instance = entryInstance(entry);
    output.lod = entryLod(entry);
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
    float4 local = float4(position, 1.0);
    float4 world = mul(instance.model, local);
    output.position = mul(frame.viewProj, world);
    output.worldPosition = world.xyz;
    output.normal = normalize(mul(instance.normalModel, float4(normal, 0.0)).xyz);
    output.tangent = float4(normalize(mul(instance.model, float4(tangent, 0.0)).xyz), input.tangent.w);
    output.uv = input.uv;
    output.viewDepth = -mul(frame.view, world).z;
    // Motion vectors: this frame's position against the previous frame's transform (and
    // pose) seen by the previous camera.
    output.currentClip = mul(frame.unjitteredViewProj, world);
    output.previousClip = mul(frame.prevUnjitteredViewProj, mul(instance.prevModel, float4(previousPosition, 1.0)));
    return output;
}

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

// Returns the sun's visibility and the cascade used (for the debug visualization).
float sunShadow(float3 worldPosition, float3 geometricNormal, float NoL, float viewDepth, out uint cascade)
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

// ---- Lighting --------------------------------------------------------------------------------
struct Surface
{
    float3 diffuseColor;
    float3 f0;
    float roughness;  // perceptual
    float alpha;      // roughness^2
    float3 energyCompensation;
};

float3 directLight(Surface s, float3 N, float3 V, float3 L, float3 radiance)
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
    float3 diffuse = s.diffuseColor / PI;
    return (diffuse + specular) * radiance * NoL;
}

float3 punctualLights(Surface s, float3 N, float3 V, float3 worldPosition)
{
    float3 sum = 0.0;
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
        sum += directLight(s, N, V, L, light.color.rgb * attenuation);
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

float4 shade(VSOutput input, bool frontFacing, out ReflectionInputs refl)
{
    float4 baseColor = baseColorTexture.SampleBias(materialSampler, input.uv, frame.ssrParams.z) * material.baseColorFactor;

    // Tangent frame. Interpolated vectors are used without per-pixel orthogonalization
    // to match MikkTSpace bakers; back faces of double-sided materials flip the frame.
    float3 n = input.normal;
    float3 t = input.tangent.xyz;
    if (!frontFacing) { n = -n; t = -t; }
    float3 geometricNormal = normalize(n);
    float3 b = cross(n, t) * input.tangent.w;
    float3 tn = normalTexture.SampleBias(materialSampler, input.uv, frame.ssrParams.z).xyz * 2.0 - 1.0;
    tn.xy *= material.params.z;
    float3 N = normalize(t * tn.x + b * tn.y + n * tn.z);
    if (any(isnan(N))) N = geometricNormal;  // degenerate tangents

    float4 mr = metallicRoughnessTexture.SampleBias(dataSampler, input.uv, frame.ssrParams.z);
    float metallic = saturate(mr.b * material.params.x);
    float roughness = clamp(mr.g * material.params.y, kMinRoughness, 1.0);
    float ao = lerp(1.0, occlusionTexture.SampleBias(dataSampler, input.uv, frame.ssrParams.z).r, material.params.w);
    float3 emissive = emissiveTexture.SampleBias(dataSampler, input.uv, frame.ssrParams.z).rgb * material.emissiveFactor.rgb;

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
    float3 color = directLight(s, N, V, L, frame.sunColor.rgb * shadow);

    color += punctualLights(s, N, V, input.worldPosition);

    // Image-based lighting (split sum). Occlusion applies to indirect light only. The
    // material's baked AO and SSAO mostly see the same small-scale occluders, so the
    // smaller of the two is used instead of their product (as Filament does).
    float ssao = sampleSsao(input.position.xy, input.viewDepth);
    float materialAO = ao;
    ao = min(ao, ssao);
    float3 diffuseAO = multiBounceAO(ao, s.diffuseColor);
    float3 E = s.f0 * dfg.x + dfg.y;
    float3 irradiance = irradianceMap.SampleLevel(linearClamp, N, 0).rgb;
    float3 R = reflect(-V, N);
    float3 prefiltered = prefilteredMap.SampleLevel(linearClamp, R, roughness * frame.iblParams.y).rgb;
    float specularAO = saturate(pow(NoV + ao, exp2(-16.0 * s.alpha - 1.0)) - 1.0 + ao);  // Lagarde 2014
    float3 indirect = s.diffuseColor * irradiance * (1.0 - E) * diffuseAO +
                      prefiltered * E * s.energyCompensation * specularAO;
    refl.normal = N;
    refl.roughness = roughness;
    refl.specularWeight = E * s.energyCompensation * specularAO;
    color += indirect * frame.iblParams.x;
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
    case 10: color = kLodColors[min(input.lod, 3u)] * (0.25 + 0.75 * saturate(dot(N, L) * 0.5 + 0.5)); break;
    case 11: color = contact.xxx; break;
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

// Octahedral encoding of a unit vector into [0, 1]^2.
float2 octEncode(float3 n)
{
    n /= abs(n.x) + abs(n.y) + abs(n.z);
    float2 p = n.xy;
    if (n.z < 0.0) p = (1.0 - abs(n.yx)) * select(n.xy >= 0.0, 1.0, -1.0);
    return p * 0.5 + 0.5;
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
