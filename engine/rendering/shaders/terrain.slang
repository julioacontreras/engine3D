// Terrain: depth prepass (terrainVertex only) and forward shading (README "Terrain").
// Geometry: include/terrain_common.slang (CDLOD nodes, morphing). Prepass and forward use
// the same vertex function and library, so their depths are identical (forward tests Equal).
//
// Material: four layers (0 grass, 1 dirt, 2 rock, 3 snow) from two texture arrays generated
// at renderer init (terrain_textures.slang). Per pixel:
//   - macro normal and large-scale occlusion from the normal map (computed from the heights at
//     load, terrain_normals.slang);
//   - layer weights from slope (rock, which also takes gentler ground higher up), height (snow
//     line, jittered by noise), noise patches and hollows (dirt), the rest grass; each pixel
//     then blends its two strongest layers by height (each layer's height channel: rocks poke
//     through grass, snow fills hollows first);
//   - every layer is sampled at two scales blended by distance (no visible repeat far away),
//     rock with tri-planar projection on steep slopes (no stretching on cliffs);
//   - low-frequency noise (layer 4 of the albedo array) varies hue and brightness across the
//     landscape, and dries the grass on crests and higher up;
//   - the terrain writes no screen-space reflection inputs (its SSR weight is 0: rough ground,
//     the IBL reflection stays), and fades contact shadows with distance and grazing angle;
//   - lighting: the same sun (cascaded shadows, contact shadows), punctual lights, IBL, SSAO
//     and fog as pbr.slang (include/pbr_lighting.slang).
//
// Bindings: b0 FrameData, b1 TerrainUniforms; t0 heights (R32F), t1 normal map (RGBA8: xyz
// normal, a occlusion), t2 layer albedo array (rgb sqrt(albedo), a cavity), t3 layer detail
// array (xy normal, z height, w roughness), t5..t12 lighting (pbr_lighting.slang), t16 / t17 the
// baked lightmap's irradiance and direction (README "Baked lightmaps", terrain);
// s0 material sampler (anisotropic, repeat), s1 linear clamp, s2 shadow, s3 data sampler,
// s4 normal map sampler (anisotropic, clamp).
// Storage slots 8 nodes, 9 visible entries.

#include "include/common.slang"
#include "include/fog_apply.slang"
#include "include/pbr_lighting.slang"
#include "include/terrain_common.slang"
#include "include/terrain_weights.slang"

[[vk::binding(17)]] Texture2D<float4> terrainNormalMap : register(t1);
[[vk::binding(18)]] Texture2DArray<float4> layerAlbedo : register(t2);
[[vk::binding(19)]] Texture2DArray<float4> layerDetail : register(t3);
[[vk::binding(20)]] Texture2D<float> terrainSunShadow : register(t4);  // TerrainRenderer sun shadow mask
[[vk::binding(32)]] SamplerState materialSampler : register(s0);
[[vk::binding(36)]] SamplerState normalMapSampler : register(s4);  // anisotropic, clamp
// Baked lightmaps (slots 16+ use Vulkan bindings 80+, as in pbr.slang).
[[vk::binding(80)]] Texture2DArray<float4> lightmapIrradiance : register(t16);
[[vk::binding(81)]] Texture2DArray<float4> lightmapDirection : register(t17);
// Terrain water (README "Terrain water"): how wet the ground is (0..1; 1 under water, fading over
// minutes after it leaves), a float per texel of the water grid, row-major.
[[vk::binding(74)]] StructuredBuffer<float> waterWetness : register(t10, space1);

float waterWetnessAt(float2 xz)
{
    if (terrain.water.w <= 0.0) return 0.0;
    float2 p = (xz - terrain.water.xy) * terrain.water.z - 0.5;
    float2 size = float2(terrain.waterSize.xy);
    if (any(p < -0.5) || any(p > size - 0.5)) return 0.0;
    int2 last = int2(terrain.waterSize.xy) - 1;
    int2 i0 = clamp(int2(floor(p)), int2(0, 0), last);
    int2 i1 = min(i0 + 1, last);
    float2 f = saturate(p - floor(p));
    uint w = terrain.waterSize.x;
    float a = waterWetness[uint(i0.y) * w + uint(i0.x)], b = waterWetness[uint(i0.y) * w + uint(i1.x)];
    float c = waterWetness[uint(i1.y) * w + uint(i0.x)], d = waterWetness[uint(i1.y) * w + uint(i1.x)];
    return saturate(lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y)) * terrain.water.w;
}

struct TerrainVSInput
{
    uint vertexId     : SV_VertexID;
    uint instanceId   : SV_InstanceID;
    uint baseInstance : SV_StartInstanceLocation;
};

struct TerrainVSOutput
{
    float4 position      : SV_Position;
    float3 worldPosition : POSITION1;
    float3 local         : TEXCOORD0;
    float  viewDepth     : TEXCOORD1;
    float4 currentClip   : TEXCOORD2;
    float4 previousClip  : TEXCOORD3;
    nointerpolation uint level : TEXCOORD4;
};

[shader("vertex")]
TerrainVSOutput terrainVertexMain(TerrainVSInput input)
{
    TerrainVertex v = terrainVertex(input.vertexId, input.instanceId, input.baseInstance);
    float4 world = float4(v.local + terrain.origin.xyz, 1.0);
    float4 previousWorld = float4(v.previousLocal + terrain.origin.xyz, 1.0);
    TerrainVSOutput o;
    o.position = mul(frame.viewProj, world);
    o.worldPosition = world.xyz;
    o.local = v.local;
    o.viewDepth = -mul(frame.view, world).z;
    o.currentClip = mul(frame.unjitteredViewProj, world);
    o.previousClip = mul(frame.prevUnjitteredViewProj, previousWorld);
    o.level = v.level;
    if (v.hole)
        o.position = terrainHolePosition();
    return o;
}

// ---- Material ---------------------------------------------------------------------------------
static const uint kGrass = 0u;
static const uint kDirt = 1u;
static const uint kRock = 2u;
static const uint kSnow = 3u;
// Metres covered by one repeat of each layer's texture at the near scale.
static const float kLayerTile[4] = { 2.5, 3.5, 6.0, 5.0 };
static const float kFarScale = 0.19;  // far repeat = near / this (~5x larger)

struct LayerSample
{
    float3 albedo;
    float cavity;
    float2 normal;  // tangent-space xy
    float height;
    float roughness;
};

LayerSample decodeLayer(float4 a, float4 d)
{
    LayerSample s;
    s.albedo = a.rgb * a.rgb;
    s.cavity = a.a;
    s.normal = d.xy * 2.0 - 1.0;
    s.height = d.z;
    s.roughness = d.w;
    return s;
}

LayerSample mixLayer(LayerSample a, LayerSample b, float t)
{
    LayerSample s;
    s.albedo = lerp(a.albedo, b.albedo, t);
    s.cavity = lerp(a.cavity, b.cavity, t);
    s.normal = lerp(a.normal, b.normal, t);
    s.height = lerp(a.height, b.height, t);
    s.roughness = lerp(a.roughness, b.roughness, t);
    return s;
}

// One layer at one planar projection, both distance scales blended by `farBlend`.
LayerSample sampleLayer(uint layer, float2 planeUv, float farBlend)
{
    float bias = frame.ssrParams.z;
    float2 uv = planeUv / (kLayerTile[layer] * terrain.grid.z);
    LayerSample nearS, farS;
    if (farBlend < 0.999)
        nearS = decodeLayer(layerAlbedo.SampleBias(materialSampler, float3(uv, float(layer)), bias),
                            layerDetail.SampleBias(materialSampler, float3(uv, float(layer)), bias));
    if (farBlend > 0.001)
        farS = decodeLayer(layerAlbedo.SampleBias(materialSampler, float3(uv * kFarScale + 0.37, float(layer)), bias),
                           layerDetail.SampleBias(materialSampler, float3(uv * kFarScale + 0.37, float(layer)), bias));
    if (farBlend <= 0.001) return nearS;
    if (farBlend >= 0.999) return farS;
    return mixLayer(nearS, farS, farBlend);
}

// Layer sample with its world-space normal perturbation. Rock on steep slopes: tri-planar.
LayerSample sampleProjected(uint layer, float3 p, float3 N, float farBlend, out float3 perturb)
{
    if (layer == kRock && N.y < 0.8)
    {
        float3 w = pow(abs(N), 8.0);
        w /= w.x + w.y + w.z;
        LayerSample sum = (LayerSample)0;
        perturb = 0.0;
        bool first = true;
        float acc = 0.0;
        if (w.y > 0.05)
        {
            LayerSample s = sampleLayer(layer, p.xz, farBlend);
            sum = s;
            acc = w.y;
            perturb += w.y * float3(s.normal.x, 0.0, s.normal.y);
            first = false;
        }
        if (w.x > 0.05)
        {
            LayerSample s = sampleLayer(layer, float2(p.z, -p.y), farBlend);
            sum = first ? s : mixLayer(sum, s, w.x / (acc + w.x));
            acc += w.x;
            perturb += w.x * float3(0.0, -s.normal.y, s.normal.x) ;
            first = false;
        }
        if (w.z > 0.05)
        {
            LayerSample s = sampleLayer(layer, float2(p.x, -p.y), farBlend);
            sum = first ? s : mixLayer(sum, s, w.z / (acc + w.z));
            perturb += w.z * float3(s.normal.x, -s.normal.y, 0.0);
        }
        return sum;
    }
    LayerSample s = sampleLayer(layer, p.xz, farBlend);
    perturb = float3(s.normal.x, 0.0, s.normal.y);
    return s;
}

struct TerrainSurface
{
    float3 albedo;
    float3 N;          // shading normal
    float3 macroN;     // geometric (heightfield) normal
    float roughness;
    float occlusion;   // large-scale (heightfield) x small-scale (layer cavity)
};

// Cost (README "Terrain"): every pixel blends at most its two strongest layers, so it samples
// two layers (four with the distance blend, more for tri-planar rock) instead of four, and
// keeps two layer samples in registers. The landscape noise is one texture sample.
TerrainSurface terrainMaterial(TerrainVSOutput input)
{
    float3 p = input.local;
    float samples = terrain.size.y;
    float2 nuv = (p.xz / terrain.origin.w + 0.5) / samples;
    float4 nm = terrainNormalMap.SampleBias(normalMapSampler, nuv, frame.ssrParams.z);
    float3 macroN = normalize(nm.xyz * 2.0 - 1.0);
    float largeAO = nm.w;

    // Low-frequency variation (fixed in the world, so it never swims): layer 4 of the albedo
    // array, repeating every 600 m.
    float3 noise = layerAlbedo.SampleLevel(materialSampler, float3(p.xz / 600.0, 4.0), 0.0).rgb * 2.0 - 1.0;
    // Layer weights (include/terrain_weights.slang, shared with the grass).
    TerrainWeights tw = terrainLayerWeights(p, macroN.y, largeAO, noise);
    float4 w = tw.w;
    float h01 = tw.h01;

    // The two strongest layers.
    uint a = 0u;
    [unroll] for (uint i = 1u; i < 4u; ++i) if (w[i] > w[a]) a = i;
    uint b = a == 0u ? 1u : 0u;
    [unroll] for (uint i = 0u; i < 4u; ++i) if (i != a && w[i] > w[b]) b = i;
    float wa = w[a], wb = w[b];

    float farBlend = saturate((input.viewDepth - 22.0) / 28.0);
    float3 perturbA, perturbB = 0.0;
    LayerSample la = sampleProjected(a, p, macroN, farBlend, perturbA);
    LayerSample lb = (LayerSample)0;
    float tb = 0.0;
    if (wb > 0.01)
    {
        lb = sampleProjected(b, p, macroN, farBlend, perturbB);
        // Height blending: the layer whose (weight + height) is higher wins, with a 0.2 margin.
        float ha = wa + la.height, hb = wb + lb.height;
        float m = max(ha, hb) - 0.2;
        float ka = max(ha - m, 0.0), kb = max(hb - m, 0.0);
        tb = kb / max(ka + kb, 1e-4);
    }
    const float3 tints[4] = { terrain.grassTint.rgb, terrain.dirtTint.rgb, terrain.rockTint.rgb, terrain.snowTint.rgb };
    TerrainSurface s;
    s.albedo = lerp(la.albedo * tints[a], lb.albedo * tints[b], tb);
    s.roughness = lerp(la.roughness, lb.roughness, tb);
    float cavity = lerp(la.cavity, lb.cavity, tb);
    float3 perturb = lerp(perturbA, perturbB, tb);
    float grassW = (a == 0u ? 1.0 - tb : 0.0) + (b == 0u ? tb : 0.0);
    float snowW = (a == 3u ? 1.0 - tb : 0.0) + (b == 3u ? tb : 0.0);

    // Hue and brightness across the landscape (less on snow).
    float vary = 0.82 + 0.25 * noise.x + 0.14 * noise.y;
    s.albedo *= lerp(vary, 1.0, snowW * 0.7);
    // Grass dries toward yellow-brown on sunny crests and higher up, stays lush in hollows.
    float dry = terrainGrassDryness(noise, h01, largeAO);
    float3 dried = s.albedo * float3(1.45, 1.15, 0.7);
    s.albedo = lerp(s.albedo, dried, grassW * smoothstep(0.35, 0.85, dry) * 0.8);
    // Detail normals fade with distance (their mip average is flat anyway) to keep the far
    // field stable.
    float detail = lerp(1.0, 0.45, farBlend);
    s.macroN = macroN;
    s.N = normalize(macroN + perturb * detail);
    s.occlusion = largeAO * lerp(1.0, cavity, 0.8);
    return s;
}

// ---- Forward ------------------------------------------------------------------------------------
static const float3 kTerrainLodColors[8] = { float3(0.9, 0.9, 0.9), float3(0.15, 0.8, 0.15), float3(0.9, 0.8, 0.1),
                                             float3(0.9, 0.15, 0.1), float3(0.2, 0.5, 0.95), float3(0.8, 0.3, 0.9),
                                             float3(0.2, 0.85, 0.85), float3(0.5, 0.5, 0.5) };

float4 shadeTerrain(TerrainVSOutput input, out ReflectionInputs refl)
{
    TerrainSurface m = terrainMaterial(input);
    float3 N = m.N;
    // Rain and snow (README "Weather"): soaked soil and grass, puddles in the flats.
    float metallic = 0.0;
    applySurfaceWeather(m.albedo, m.roughness, metallic, N, m.macroN, input.worldPosition, 1.0);
    // Ground the terrain water covers or has just left: soaked (darker) and glossier, most on
    // gentle slopes, where a film of water stays. Roughness stops at 0.58 (a damp sheen, not a
    // mirror: wet mud under a full sun otherwise shows blown-out highlights metres across).
    float soaked = waterWetnessAt(input.worldPosition.xz);
    if (soaked > 0.0)
    {
        m.albedo *= lerp(1.0, 0.45, soaked);
        m.roughness = lerp(m.roughness, min(m.roughness, 0.58), soaked * smoothstep(0.3, 0.8, m.macroN.y));
    }
    float3 V = normalize(frame.cameraPosition.xyz - input.worldPosition);
    float NoV = max(dot(N, V), 1e-4);
    float roughness = clamp(m.roughness, kMinRoughness, 1.0);

    Surface s;
    s.diffuseColor = m.albedo;
    s.f0 = float3(0.04, 0.04, 0.04);
    s.roughness = roughness;
    s.alpha = roughness * roughness;
    float2 dfg = brdfLut.SampleLevel(linearClamp, float2(NoV, roughness), 0).xy;
    s.energyCompensation = 1.0 + s.f0 * (1.0 / max(dfg.x + dfg.y, 1e-3) - 1.0);

    float3 L = -frame.sunDirection.xyz;
    float geomNoL = saturate(dot(m.macroN, L));
    // Baked lightmap (README "Baked lightmaps", terrain): sky light and bounces (in "full" mode the
    // sun's and lamps' diffuse light too) over the heightfield, shaded by what stands on it.
    bool lightmapped = terrain.lightmapInfo.x != 0u;
    float3 baked = 0.0;
    float2 lightmapUv = 0.0;
    if (lightmapped)
    {
        lightmapUv = input.local.xz * terrain.size.z * terrain.lightmap.xy + terrain.lightmap.zw;
        float3 uvw = float3(lightmapUv, float(terrain.lightmapInfo.x - 1u));
        baked = lightmapIrradiance.SampleLevel(linearClamp, uvw, 0).rgb * asfloat(terrain.lightmapInfo.z);
        if ((terrain.lightmapInfo.y & 2u) != 0u)
        {
            float3 v = lightmapDirection.SampleLevel(linearClamp, uvw, 0).xyz * 2.0 - 1.0;
            baked *= max(1.0 + dot(N, v), 0.0) / max(1.0 + dot(m.macroN, v), 0.05);
        }
    }
    float directDiffuse = lightmapped && (terrain.lightmapInfo.y & 1u) != 0u ? 0.0 : 1.0;
    uint cascade = kCascadeCount;
    float shadow = 0.0;
    if (geomNoL > 0.0 || frame.debug.y != 0)
    {
        // Shadow terminator: at a low sun, the folds between the LOD triangles (cells of about
        // view distance / 128 metres) shadow the triangles behind them, while the surface is
        // lit by its smooth normal. The lookup moves off the surface by about half a cell.
        float3 lookup = input.worldPosition + m.macroN * (0.15 + input.viewDepth * 0.005);
        shadow = sunShadow(lookup, m.macroN, geomNoL, input.viewDepth, cascade);
        // Beyond the cascades (fading in over the last quarter of the last one): the
        // heightfield's own shadow from the sun mask, so distant mountains still shadow valleys.
        if (terrain.sunShadow.x != 0.0)
        {
            float2 uv = (input.worldPosition.xz - terrain.origin.xz) * terrain.size.z;
            float mask = terrainSunShadow.SampleLevel(linearClamp, uv, 0.0);
            float lastSplit = frame.cascadeSplits[kCascadeCount - 1];
            float far = saturate((input.viewDepth - 0.75 * lastSplit) / (0.25 * lastSplit));
            shadow = lerp(shadow, min(shadow, mask), far);
        }
    }
    float contact = frame.ssrParams.y != 0.0 ? contactShadows.Load(int3(int2(input.position.xy), 0)) : 1.0;
    // Contact shadows are for small occluders near the camera (a character's feet). On the
    // terrain the depth buffer's own slope at grazing angles (hatched bands) and the folds of
    // the coarser LOD triangles (dark wedges) read as occlusion, so they fade out between 6 and
    // 12 m and at grazing view angles; the cascades cover the rest.
    float grazing = saturate(dot(m.macroN, V) * 5.0);
    contact = lerp(1.0, contact, grazing * (1.0 - saturate((input.viewDepth - 6.0) / 6.0)));
    shadow *= contact;
    // The shading normal can face the sun where the heightfield does not: no light there.
    float3 color = directLight(s, N, V, L, frame.sunColor.rgb * shadow * smoothstep(0.0, 0.08, geomNoL), directDiffuse);
    color += punctualLights(s, N, V, input.worldPosition, directDiffuse, m.macroN);

    float ssao = sampleSsao(input.position.xy, input.viewDepth);
    float ao = min(m.occlusion, ssao);
    float3 diffuseAO = multiBounceAO(ao, s.diffuseColor);
    float3 E = s.f0 * dfg.x + dfg.y;
    float3 irradiance = irradianceMap.SampleLevel(linearClamp, N, 0).rgb * frame.iblParams.x;
    float3 R = reflect(-V, N);
    float3 prefiltered = prefilteredMap.SampleLevel(linearClamp, R, roughness * frame.iblParams.y).rgb * frame.iblParams.x;
    // Light probes (README "Light probes"), where a volume or reflection probe covers the ground.
    IndirectLight env = indirectLight(input.worldPosition, N, V, R, roughness, irradiance, prefiltered,
                                      input.position.xy, input.viewDepth, !lightmapped);
    if (lightmapped) env.irradiance = baked;
    float specularAO = saturate(pow(NoV + ao, exp2(-16.0 * s.alpha - 1.0)) - 1.0 + ao);
    float3 indirect = s.diffuseColor * env.irradiance * (1.0 - E) * diffuseAO +
                      env.specular * E * s.energyCompensation * specularAO;
    refl.normal = N;
    refl.roughness = roughness;
    refl.specularWeight = E * s.energyCompensation * specularAO;
    color += indirect;

    switch (frame.debug.x)
    {
    case 1: color = m.albedo; break;
    case 2: color = N * 0.5 + 0.5; color *= color; break;
    case 3: color = float3(0.0, roughness, 0.0); break;
    case 4: color = m.occlusion.xxx; break;
    case 5: color = shadow.xxx; break;
    case 6: color = ssao.xxx; break;
    case 7: color = ao.xxx; break;
    case 9: color = 0.0; break;
    case 10: color = kTerrainLodColors[min(input.level, 7u)] * (0.25 + 0.75 * saturate(dot(N, L) * 0.5 + 0.5)); break;
    case 11: color = contact.xxx; break;
    case 12: color = env.irradiance; break;
    case 16: color = lightmapped ? baked : float3(0.4, 0.0, 0.4); break;  // lightmap only (magenta: none)
    case 17:  // lightmap UV checker: 4 x 4-texel squares
    {
        if (!lightmapped) { color = float3(0.4, 0.0, 0.4); break; }
        float2 t = floor(lightmapUv * float(terrain.lightmapInfo.w) / 4.0);
        color = fmod(t.x + t.y, 2.0) < 0.5 ? float3(0.8, 0.8, 0.8) : float3(0.2, 0.2, 0.2);
        break;
    }
    default: break;
    }
    if (frame.debug.y != 0 && cascade < kCascadeCount) color *= kCascadeColors[cascade];
    return float4(color, 1.0);
}

struct TerrainForwardOutput
{
    float4 color  : SV_Target0;
    float2 motion : SV_Target1;
};

[shader("fragment")]
TerrainForwardOutput terrainForward(TerrainVSOutput input)
{
    TerrainForwardOutput o;
    ReflectionInputs refl;
    o.color = shadeTerrain(input, refl);
    if (frame.debug.x == 0)
        o.color.rgb = applyFog(frame, fogVolume, linearClamp, input.position.xy, input.viewDepth, o.color.rgb);
    o.motion = motionVector(input.currentClip, input.previousClip);
    if (frame.debug.x == 8) o.color = float4(abs(o.motion) * frame.renderSize.xy * 0.05, 0.0, 1.0);
    return o;
}

struct TerrainForwardSsrOutput
{
    float4 color      : SV_Target0;
    float2 motion     : SV_Target1;
    float2 normal     : SV_Target2;
    float4 reflection : SV_Target3;
};

[shader("fragment")]
TerrainForwardSsrOutput terrainForwardSsr(TerrainVSOutput input)
{
    TerrainForwardSsrOutput o;
    ReflectionInputs refl;
    o.color = shadeTerrain(input, refl);
    if (frame.debug.x == 0)
        o.color.rgb = applyFog(frame, fogVolume, linearClamp, input.position.xy, input.viewDepth, o.color.rgb);
    o.motion = motionVector(input.currentClip, input.previousClip);
    if (frame.debug.x == 8) o.color = float4(abs(o.motion) * frame.renderSize.xy * 0.05, 0.0, 1.0);
    o.normal = octEncode(refl.normal);
    // The terrain opts out of screen-space reflections (rough ground; the IBL reflection
    // stays): weight 0 and roughness 1 skip the trace and the composite for its pixels.
    o.reflection = float4(0.0, 0.0, 0.0, 1.0);
    return o;
}
