// Grass (Phase 9c; README "Vegetation"): blades generated in the vertex shader on visible tiles
// of the terrain (grass_cull.slang), in the depth prepass (vertex only) and the forward pass.
// Nothing is stored per blade: blade b of tile (x, z) takes its position, facing, height and
// color variation from a hash, its ground height from the terrain's heights (the exact surface
// the terrain draws near the camera), and its density from the terrain's own layer weights
// (include/terrain_weights.slang): blades grow where the ground shows grass and thin out at its
// edges. Each blade is 7 vertices (3 segments and a tip), curved over by `bend` and pushed
// downwind by the wind field (include/wind.slang) with a quick flutter; last frame's wind gives
// the motion vectors. Distant tiles draw fewer blades (three LODs) that grow wider, every blade
// fades in by its index as the density falls with distance (no popping), with fewer segments
// (7, 5 and 3 vertices per blade), and the last quarter
// of the distance shrinks the blades into the ground, where the terrain's grass texture takes over.
//
// Shading: the terrain's grass color at the root (its grass layer averaged, the same landscape
// variation and drying), a sun-bleached tip, darker toward the root (self-shadowing), two-sided
// lighting with light through the blade, cascaded sun shadows, IBL, SSAO and fog.
//
// Shadows (grassShadowVertex): the same blades, within a distance of the camera, into the
// nearest sun cascades (b3 GrassShadowData); only the tiles visible to the camera cast.
//
// Bindings: b0 FrameData, b1 TerrainUniforms, b2 VegetationUniforms; t0 heights, t1 terrain
// normal map, t2 terrain layer albedo array, t5..t12 lighting; s0 material sampler, s4 normal
// map sampler; storage slot 9 tile entries (this band's list starts at the draw's first instance).

#define VEG_NO_INSTANCE_BUFFERS
#include "include/common.slang"
#include "include/fog_apply.slang"
#include "include/pbr_lighting.slang"
#include "include/terrain_common.slang"
#include "include/terrain_weights.slang"
#include "include/vegetation_common.slang"

[[vk::binding(17)]] Texture2D<float4> terrainNormalMap : register(t1);
[[vk::binding(18)]] Texture2DArray<float4> layerAlbedo : register(t2);
[[vk::binding(32)]] SamplerState materialSampler : register(s0);
[[vk::binding(36)]] SamplerState normalMapSampler : register(s4);
// Grass interaction (README "Grass interaction"; rendering/GrassTrail.h): the push from
// characters and bodies around the camera; FrameData::grassTrail places it.
[[vk::binding(19)]] Texture2D<float2> grassTrail : register(t3);
// The terrain's baked lightmap (README "Baked lightmaps", terrain; Vulkan binding 80 as in pbr.slang).
[[vk::binding(80)]] Texture2DArray<float4> lightmapIrradiance : register(t16);

float2 grassTrailPush(float2 xz)
{
    if (frame.grassTrail.w <= 0.0) return float2(0.0, 0.0);
    float2 uv = (xz - frame.grassTrail.xy) * frame.grassTrail.z;
    if (any(uv < float2(0.0, 0.0)) || any(uv >= float2(1.0, 1.0))) return float2(0.0, 0.0);
    uint2 size;
    grassTrail.GetDimensions(size.x, size.y);
    return grassTrail.Load(int3(int2(uv * float2(size)), 0));
}

// Vertices per blade in each LOD band: 3 segments (7), 2 segments (5), one triangle (3).
static const uint kBladeVertices[3] = { 7u, 5u, 3u };

struct GrassVSInput
{
    uint vertexId     : SV_VertexID;
    uint instanceId   : SV_InstanceID;
    uint baseInstance : SV_StartInstanceLocation;
};

struct GrassVSOutput
{
    float4 position      : SV_Position;
    float3 worldPosition : POSITION1;
    float3 normal        : NORMAL;       // blade normal (one side)
    float3 groundNormal  : TEXCOORD0;
    float3 albedo        : TEXCOORD1;
    float  t             : TEXCOORD2;    // 0 at the root, 1 at the tip
    float  viewDepth     : TEXCOORD3;
    float4 currentClip   : TEXCOORD4;
    float4 previousClip  : TEXCOORD5;
};

uint grassHash(uint x)
{
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

float grassUnit(uint h) { return float(h >> 8) * (1.0 / 16777216.0); }

// Share of the near density kept at distance d (1 near, falling as 1 / d further out).
float grassDensityShare(float d)
{
    float start = veg.grass3.y * veg.grass1.x;
    return d <= start ? 1.0 : max(start / d, 0.06);
}

GrassVSOutput collapsed()
{
    GrassVSOutput o = (GrassVSOutput)0;
    o.position = float4(0.0, 0.0, -2.0, 1.0);  // outside the clip volume: the triangle is dropped
    return o;
}

struct GrassShadowData
{
    float4x4 lightViewProj;  // the cascade's
    float4 params;           // x distance from the camera up to which blades cast (m)
};
[[vk::binding(3)]] ConstantBuffer<GrassShadowData> grassShadow : register(b3);

// The blade's center line at t (local offset from the root) for a lean vector (units of height).
float3 bladePoint(float t, float height, float2 lean)
{
    float len = length(lean);
    if (len > 0.75) lean *= 0.75 / len;
    float l2 = min(dot(lean, lean), 0.56);  // at most ~0.75 of the height sideways (a storm)
    return float3(lean.x * height * t * t, height * t * (1.0 - 0.38 * l2 * t), lean.y * height * t * t);
}

// One blade vertex (both vertex entry points; an entry point is not called from another, whose
// outputs Slang legalizes for its own stage).
GrassVSOutput grassBladeVertex(GrassVSInput input)
{
    uint code = terrainEntries[input.instanceId + input.baseInstance];
    int2 tile = int2(int(code & 0xFFFFu) - 32768, int(code >> 16) - 32768);
    uint lod = min(input.baseInstance / max(uint(veg.grass3.z), 1u), 2u);  // band lists start at lod x max tiles
    uint verts = kBladeVertices[lod];
    uint blade = input.vertexId / verts;
    uint k = input.vertexId % verts;
    float T = veg.grass1.w;
    uint h0 = grassHash(uint(tile.x) * 0x8da6b343u ^ grassHash(uint(tile.y) * 0xd8163841u ^ grassHash(blade + 0x9e3779b9u)));
    float2 xz = (float2(tile) + float2(grassUnit(h0), grassUnit(grassHash(h0 ^ 1u)))) * T;
    float2 localXZ = xz - terrain.origin.xz;
    if (any(localXZ < 0.0) || any(localXZ > terrain.size.x)) return collapsed();

    // Thinning with distance: blade b exists while b < density share x blades per tile.
    float d = length(xz - veg.camera.xz);
    float D = veg.grass1.x;
    float share = grassDensityShare(d);
    float exist = saturate(share * veg.grass3.x - float(blade));
    if (exist <= 0.0 || d > D) return collapsed();
    // Terrain holes (README "Terrain holes"): no blades on removed ground.
    if (terrain.sunShadow.y > 0.5)
    {
        int2 c = int2(floor(localXZ / terrain.origin.w));
        float h = max(max(terrainHoles.Load(int3(c, 0)), terrainHoles.Load(int3(c + int2(1, 0), 0))),
                      max(terrainHoles.Load(int3(c + int2(0, 1), 0)), terrainHoles.Load(int3(c + int2(1, 1), 0))));
        if (h > 0.5)
            return collapsed();
    }

    // Ground and the terrain's layers there.
    float spacing = terrain.origin.w;
    float groundY = terrainSampleHeight(localXZ / spacing);
    float3 p = float3(localXZ.x, groundY, localXZ.y);
    float2 nuv = (localXZ / spacing + 0.5) / terrain.size.y;
    float4 nm = terrainNormalMap.SampleLevel(normalMapSampler, nuv, 0.0);
    float3 macroN = normalize(nm.xyz * 2.0 - 1.0);
    float3 noise = layerAlbedo.SampleLevel(materialSampler, float3(p.xz / 600.0, 4.0), 0.0).rgb * 2.0 - 1.0;
    TerrainWeights tw = terrainLayerWeights(p, macroN.y, nm.w, noise);
    uint mask = uint(veg.grass3.w);
    float grassW = ((mask & 1u) != 0u ? tw.w.x : 0.0) + ((mask & 2u) != 0u ? tw.w.y : 0.0) +
                   ((mask & 4u) != 0u ? tw.w.z : 0.0) + ((mask & 8u) != 0u ? tw.w.w : 0.0);
    float fit = smoothstep(0.3, 0.75, grassW);
    fit *= smoothstep(veg.grass2.x - 0.06, veg.grass2.x + 0.02, macroN.y);  // slope
    fit *= smoothstep(veg.grass2.y - 0.5, veg.grass2.y + 0.5, groundY) * (1.0 - smoothstep(veg.grass2.z - 0.5, veg.grass2.z + 0.5, groundY));
    fit *= smoothstep(veg.grass2.w, veg.grass2.w + 0.8, groundY);  // bare above the water and the beach
    float r1 = grassUnit(grassHash(h0 ^ 2u));
    if (r1 >= fit) return collapsed();

    // Blade shape.
    float r2 = grassUnit(grassHash(h0 ^ 3u)), r3 = grassUnit(grassHash(h0 ^ 4u)), r4 = grassUnit(grassHash(h0 ^ 5u));
    float height = veg.grass0.y * (1.0 - veg.grass0.z * 0.5 + veg.grass0.z * r2) * lerp(0.55, 1.0, saturate((fit - r1) * 4.0));
    height *= exist * (1.0 - smoothstep(0.72 * D, D, d));
    if (height < 0.01) return collapsed();
    float width = veg.grass0.w / sqrt(max(share, 0.06)) * lerp(0.8, 1.2, r3);
    width = max(width, 0.7 * d / veg.view.x);  // at least ~0.7 pixel wide (no sparkling)
    float yaw = r4 * 6.2831853;
    float2 facing = float2(-sin(yaw), cos(yaw));
    float3 side = float3(cos(yaw), 0.0, sin(yaw));

    float3 root = float3(xz.x, groundY + terrain.origin.y, xz.y);
    bool tip = k == verts - 1u;
    float t = tip ? 1.0 : float(k >> 1) / float(verts >> 1);
    float sideSign = tip ? 0.0 : ((k & 1u) != 0u ? 1.0 : -1.0);
    float bendRest = veg.grass1.y * (0.6 + 0.8 * r2);
    float swayAmount = veg.grass1.z;

    float2 wNow = windAt(veg.wind, root);
    float2 wPrev = windAt(veg.prevWind, root);
    float phase = r3 * 6.2831853;
    float2 leanNow = facing * bendRest +
                     wNow * swayAmount * (0.045 + 0.0035 * length(wNow)) * (1.0 + 0.18 * sin(veg.camera.w * 5.0 + phase));
    float2 leanPrev = facing * bendRest +
                      wPrev * swayAmount * (0.045 + 0.0035 * length(wPrev)) * (1.0 + 0.18 * sin(veg.prevCamera.w * 5.0 + phase));
    // Pushed over by a character or a body passing through (both frames: no motion smear).
    float2 trodden = grassTrailPush(root.xz) * 1.6;
    leanNow += trodden;
    leanPrev += trodden;
    height *= 1.0 - 0.45 * saturate(length(trodden) / 1.6);  // flattened, not only leaning
    float halfWidth = 0.5 * width * sqrt(max(1.0 - t * t * t, 0.0));  // full width most of the way, pointed tip
    float3 offset = side * (sideSign * halfWidth);
    float3 c = bladePoint(t, height, leanNow);
    float3 cPrev = bladePoint(t, height, leanPrev);
    float3 world = root + c + offset;
    float3 previousWorld = root + cPrev + offset;

    // Normal: across the blade's curve, rounded toward the edges.
    float3 dc = bladePoint(min(t + 0.05, 1.0), height, leanNow) - bladePoint(max(t - 0.05, 0.0), height, leanNow);
    float3 n = normalize(cross(side, dc));
    n = normalize(n + side * (sideSign * 0.15));

    // Color: the terrain's grass at the root (as terrain.slang shades it), varied per blade.
    float2 layerUv = p.xz / (2.5 * terrain.grid.z);
    float4 ga = layerAlbedo.SampleLevel(materialSampler, float3(layerUv, 0.0), 5.0);
    float3 albedo = ga.rgb * ga.rgb * terrain.grassTint.rgb;
    albedo *= 0.82 + 0.25 * noise.x + 0.14 * noise.y;
    float dry = terrainGrassDryness(noise, tw.h01, nm.w);
    albedo = lerp(albedo, albedo * float3(1.45, 1.15, 0.7), smoothstep(0.35, 0.85, dry) * 0.8);
    albedo *= veg.grassColor.rgb * lerp(float3(0.85, 0.9, 0.85), float3(1.12, 1.1, 1.0), r2);

    GrassVSOutput o;
    float4 w4 = float4(world, 1.0);
    o.position = mul(frame.viewProj, w4);
    o.worldPosition = world;
    o.normal = n;
    o.groundNormal = macroN;
    o.albedo = albedo;
    o.t = t;
    o.viewDepth = -mul(frame.view, w4).z;
    o.currentClip = mul(frame.unjitteredViewProj, w4);
    o.previousClip = mul(frame.prevUnjitteredViewProj, float4(previousWorld, 1.0));
    return o;
}

[shader("vertex")]
GrassVSOutput grassVertex(GrassVSInput input)
{
    return grassBladeVertex(input);
}

[shader("vertex")]
float4 grassShadowVertex(GrassVSInput input) : SV_Position
{
    GrassVSOutput o = grassBladeVertex(input);
    if (o.position.z < -1.0) return o.position;  // collapsed blade
    if (length(o.worldPosition.xz - veg.camera.xz) > grassShadow.params.x) return float4(0.0, 0.0, -2.0, 1.0);
    return mul(grassShadow.lightViewProj, float4(o.worldPosition, 1.0));
}

float4 shadeGrass(GrassVSOutput input, bool frontFacing)
{
    float3 n = normalize(input.normal);
    if (!frontFacing) n = -n;
    float3 groundN = normalize(input.groundNormal);
    // Far away a blade is a few pixels of a field: shade it more like the ground under it, so the
    // thinning blades blend into the terrain's own grass instead of reading as dark stubble.
    float far = saturate(input.viewDepth / (0.6 * veg.grass1.x));
    float3 N = normalize(lerp(n, groundN, lerp(0.4, 0.85, far)));
    float3 V = normalize(frame.cameraPosition.xyz - input.worldPosition);
    float3 albedo = input.albedo * lerp(float3(1.0, 1.0, 1.0), veg.grassTip.rgb, input.t * input.t);
    float rootAO = lerp(lerp(0.45, 1.0, pow(input.t, 0.6)), 1.0, far * 0.6);

    float roughness = 0.7;
    float NoV = max(dot(N, V), 1e-4);
    Surface s;
    s.diffuseColor = albedo;
    s.f0 = float3(0.03, 0.03, 0.03);
    s.roughness = roughness;
    s.alpha = roughness * roughness;
    float2 dfg = brdfLut.SampleLevel(linearClamp, float2(NoV, roughness), 0).xy;
    s.energyCompensation = 1.0 + s.f0 * (1.0 / max(dfg.x + dfg.y, 1e-3) - 1.0);

    float3 L = -frame.sunDirection.xyz;
    float groundNoL = saturate(dot(groundN, L));
    uint cascade = kCascadeCount;
    float shadow = sunShadow(input.worldPosition + groundN * 0.05, groundN, groundNoL, input.viewDepth, cascade);
    float contact = frame.ssrParams.y != 0.0 ? contactShadows.Load(int3(int2(input.position.xy), 0)) : 1.0;
    shadow *= lerp(1.0, contact, 0.5 * (1.0 - saturate((input.viewDepth - 8.0) / 8.0)));
    float3 sun = frame.sunColor.rgb * shadow * lerp(0.7, 1.0, input.t);  // lower blades sit in each other's shade
    float3 color = directLight(s, N, V, L, sun);
    float back = saturate(-dot(n, L));
    float forward = pow(saturate(dot(-V, L)), 4.0);
    color += albedo * sun * back * (0.3 + 0.7 * forward) * input.t / PI;

    float ssao = sampleSsao(input.position.xy, input.viewDepth);
    float ao = min(rootAO, ssao);
    float3 E = s.f0 * dfg.x + dfg.y;
    float3 R = reflect(-V, N);
    float3 irradiance = irradianceMap.SampleLevel(linearClamp, N, 0).rgb;
    float3 prefiltered = prefilteredMap.SampleLevel(linearClamp, R, roughness * frame.iblParams.y).rgb;
    // Light probes (README "Light probes"): the volume's gathered irradiance and the reflection
    // probes where they cover the blade, the sky elsewhere.
    // A lightmapped terrain ("indirect" mode: its lightmap holds no direct light): the ground's baked
    // irradiance under the blade instead (sky occlusion and bounces by what stands on the ground).
    bool lightmapped = terrain.lightmapInfo.x != 0u && (terrain.lightmapInfo.y & 1u) == 0u;
    IndirectLight env = indirectLight(input.worldPosition, N, V, R, roughness, irradiance * frame.iblParams.x,
                                      prefiltered * frame.iblParams.x, input.position.xy, input.viewDepth, !lightmapped);
    if (lightmapped)
    {
        float2 uv = (input.worldPosition.xz - terrain.origin.xz) * terrain.size.z * terrain.lightmap.xy + terrain.lightmap.zw;
        env.irradiance = lightmapIrradiance.SampleLevel(linearClamp, float3(uv, float(terrain.lightmapInfo.x - 1u)), 0).rgb *
                         asfloat(terrain.lightmapInfo.z);
    }
    // The sky's reflection is mostly hidden by the neighbouring blades (grazing angles in a field).
    color += albedo * env.irradiance * (1.0 - E) * multiBounceAO(ao, albedo) + env.specular * E * ao * 0.35;

    switch (frame.debug.x)
    {
    case 1: color = albedo; break;
    case 2: color = N * 0.5 + 0.5; color *= color; break;
    case 5: color = shadow.xxx; break;
    case 6: color = ssao.xxx; break;
    case 7: color = ao.xxx; break;
    case 9: color = 0.0; break;
    case 11: color = contact.xxx; break;
    default: break;
    }
    if (frame.debug.y != 0 && cascade < kCascadeCount) color *= kCascadeColors[cascade];
    return float4(color, 1.0);
}

struct GrassForwardOutput
{
    float4 color  : SV_Target0;
    float2 motion : SV_Target1;
};

[shader("fragment")]
GrassForwardOutput grassForward(GrassVSOutput input, bool frontFacing : SV_IsFrontFace)
{
    GrassForwardOutput o;
    o.color = shadeGrass(input, frontFacing);
    if (frame.debug.x == 0)
        o.color.rgb = applyFog(frame, fogVolume, linearClamp, input.position.xy, input.viewDepth, o.color.rgb);
    o.motion = motionVector(input.currentClip, input.previousClip);
    if (frame.debug.x == 8) o.color = float4(abs(o.motion) * frame.renderSize.xy * 0.05, 0.0, 1.0);
    return o;
}

struct GrassForwardSsrOutput
{
    float4 color      : SV_Target0;
    float2 motion     : SV_Target1;
    float2 normal     : SV_Target2;
    float4 reflection : SV_Target3;
};

[shader("fragment")]
GrassForwardSsrOutput grassForwardSsr(GrassVSOutput input, bool frontFacing : SV_IsFrontFace)
{
    GrassForwardSsrOutput o;
    o.color = shadeGrass(input, frontFacing);
    if (frame.debug.x == 0)
        o.color.rgb = applyFog(frame, fogVolume, linearClamp, input.position.xy, input.viewDepth, o.color.rgb);
    o.motion = motionVector(input.currentClip, input.previousClip);
    if (frame.debug.x == 8) o.color = float4(abs(o.motion) * frame.renderSize.xy * 0.05, 0.0, 1.0);
    o.normal = octEncode(normalize(input.groundNormal));
    o.reflection = float4(0.0, 0.0, 0.0, 1.0);
    return o;
}
