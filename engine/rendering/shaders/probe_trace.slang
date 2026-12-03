// Light probes (Phase 10a; README "Light probes"): hardware ray tracing (inline ray queries)
// against the scene's static geometry.
//   traceProbes: one thread per ray of the probes updated this frame. Each ray finds its closest
//     hit (alpha-tested geometry by its material's coverage), shades it with the sun (shadow
//     ray), the punctual lights, emissive and the probes' own irradiance at the hit (last
//     frame's state: light bounces once more every update), or returns the sky. Writes radiance
//     and hit distance (negative for back faces) for probe_blend.slang.
//   captureReflection: one thread per texel of a reflection probe's cube faces: the same
//     shading seen from the probe (textured albedo, the sky where nothing is hit).
// Hit data: the ray tracing scene's combined vertices and indices (RayTracedScene.cpp), one
// record per geometry (draw item) and per instance, and each material's albedo layer.
//
// Bindings: b0 FrameData, b1 ProbeTraceParams, b2 ProbeLightingData; t0 material albedo
// layers, t1 probe atlas, t2 sky cube; s0 linear clamp, s1 linear repeat; storage (space1)
// t8 vertices, t9 indices, t10 geometry records, t11 scene (top-level structure), t12
// instance records, u13 ray results (RW), t14 material records; u3 capture faces (RW 2D array).

#include "include/common.slang"
#include "include/probe_common.slang"

struct ProbeTraceParams
{
    float4 rotation0;  // rows of this update's ray rotation (xyz)
    float4 rotation1;
    float4 rotation2;
    uint4 range;       // x first probe, y probes this update, z rays per probe, w probes in the volume
    float4 params;     // x max ray distance (m), y sky scale, z sky mip for probe rays, w bounce (multi-bounce strength)
    uint4 flags;       // x punctual light count, y frame index, z albedo mip for probe rays, w first capture face
    float4 capture;    // xyz capture position, w face size (texels)
};

[[vk::binding(0)]] ConstantBuffer<FrameData> frame : register(b0);
[[vk::binding(1)]] ConstantBuffer<ProbeTraceParams> trace : register(b1);
[[vk::binding(2)]] ConstantBuffer<ProbeLightingData> lighting : register(b2);
[[vk::binding(16)]] Texture2DArray<float4> materialAlbedo : register(t0);
[[vk::binding(17)]] Texture2D<float4> probeAtlas : register(t1);
[[vk::binding(18)]] TextureCube<float4> skyCube : register(t2);
[[vk::binding(32)]] SamplerState linearClamp : register(s0);
[[vk::binding(33)]] SamplerState linearRepeat : register(s1);
[[vk::binding(72)]] StructuredBuffer<float> rtVertices : register(t8, space1);
[[vk::binding(73)]] StructuredBuffer<uint> rtIndices : register(t9, space1);
[[vk::binding(74)]] StructuredBuffer<uint4> rtGeometries : register(t10, space1);
[[vk::binding(75)]] RaytracingAccelerationStructure scene : register(t11, space1);
[[vk::binding(76)]] StructuredBuffer<float4> rtInstances : register(t12, space1);
[[vk::binding(77)]] RWStructuredBuffer<float4> rayResults : register(u13, space1);
[[vk::binding(78)]] StructuredBuffer<float4> rtMaterials : register(t14, space1);
[[vk::binding(51)]] RWTexture2DArray<float4> captureOut : register(u3);

static const uint kVertexFloats = 12;  // MeshVertex: position, normal, tangent, uv
static const uint kGeometryDoubleSided = 1u;
static const uint kGeometryMasked = 2u;
static const uint kStaticMask = 0x01u;

// ---- Geometry ---------------------------------------------------------------------------------
// Geometry record: x first index (combined index buffer), y first vertex (combined vertices), z
// material (albedo layer), w flags. Instance record: three rows of the normal matrix; row 0's w
// holds the instance's first geometry record, row 1's w the sign of the transform's determinant.
uint4 geometryRecord(uint instance, uint geometry)
{
    return rtGeometries[asuint(rtInstances[instance * 3].w) + geometry];
}

float3 vertexPosition(uint v) { return float3(rtVertices[v * kVertexFloats], rtVertices[v * kVertexFloats + 1], rtVertices[v * kVertexFloats + 2]); }
float3 vertexNormal(uint v) { return float3(rtVertices[v * kVertexFloats + 3], rtVertices[v * kVertexFloats + 4], rtVertices[v * kVertexFloats + 5]); }
float2 vertexUv(uint v) { return float2(rtVertices[v * kVertexFloats + 10], rtVertices[v * kVertexFloats + 11]); }

uint3 triangleVertices(uint4 g, uint primitive)
{
    uint i = g.x + primitive * 3;
    return uint3(rtIndices[i], rtIndices[i + 1], rtIndices[i + 2]) + g.y;
}

float2 interpolateUv(uint3 t, float2 bary)
{
    return vertexUv(t.x) * (1.0 - bary.x - bary.y) + vertexUv(t.y) * bary.x + vertexUv(t.z) * bary.y;
}

// Alpha test of an alpha-tested candidate (its material's albedo layer at a coarse mip).
bool acceptCandidate(uint instance, uint geometry, uint primitive, float2 bary)
{
    uint4 g = geometryRecord(instance, geometry);
    if ((g.w & kGeometryMasked) == 0u) return true;
    float2 uv = interpolateUv(triangleVertices(g, primitive), bary);
    float alpha = materialAlbedo.SampleLevel(linearRepeat, float3(uv, float(g.z)), 2.0).a;
    return alpha >= rtMaterials[g.z * 2].w;
}

struct Hit
{
    float t;
    float3 position;
    float3 normal;          // shading normal, on the side the ray came from
    float3 geometricNormal; // on the side the ray came from
    bool backface;          // the ray hit the back of a one-sided surface (inside geometry)
    uint material;
    float2 uv;
};

bool traceClosest(float3 origin, float3 direction, float tMax, out Hit hit)
{
    hit = (Hit)0;
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = 0.0;
    ray.TMax = tMax;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, kStaticMask, ray);
    while (q.Proceed())
    {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE &&
            acceptCandidate(q.CandidateInstanceID(), q.CandidateGeometryIndex(), q.CandidatePrimitiveIndex(),
                            q.CandidateTriangleBarycentrics()))
        {
            q.CommitNonOpaqueTriangleHit();
        }
    }
    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) return false;
    uint instance = q.CommittedInstanceID();
    uint4 g = geometryRecord(instance, q.CommittedGeometryIndex());
    uint3 tri = triangleVertices(g, q.CommittedPrimitiveIndex());
    float2 b = q.CommittedTriangleBarycentrics();
    float3 w = float3(1.0 - b.x - b.y, b.x, b.y);
    float3x3 normalMatrix = float3x3(rtInstances[instance * 3].xyz, rtInstances[instance * 3 + 1].xyz,
                                     rtInstances[instance * 3 + 2].xyz);
    float mirror = rtInstances[instance * 3 + 1].w;
    float3 p0 = vertexPosition(tri.x), p1 = vertexPosition(tri.y), p2 = vertexPosition(tri.z);
    float3 n = mul(normalMatrix, vertexNormal(tri.x) * w.x + vertexNormal(tri.y) * w.y + vertexNormal(tri.z) * w.z);
    float3 ng = mul(normalMatrix, cross(p1 - p0, p2 - p0)) * mirror;
    // Degenerate triangles and normals (they exist in real assets): fall back so no NaN reaches
    // the probes (it would spread through the bounces).
    float ngLength = length(ng), nLength = length(n);
    if (!(nLength > 1e-12)) n = ngLength > 1e-20 ? ng : -direction;
    if (!(ngLength > 1e-20)) ng = n;
    ng = normalize(ng);
    n = normalize(n);
    hit.t = q.CommittedRayT();
    hit.position = origin + direction * hit.t;
    bool front = dot(ng, direction) < 0.0;
    hit.backface = !front && (g.w & kGeometryDoubleSided) == 0u;
    if (!front) ng = -ng;
    if (dot(n, ng) < 0.0) n = -n;
    hit.geometricNormal = ng;
    hit.normal = n;
    hit.material = g.z;
    hit.uv = vertexUv(tri.x) * w.x + vertexUv(tri.y) * w.y + vertexUv(tri.z) * w.z;
    return true;
}

// 1 when nothing (opaque, or alpha-tested and covering) is between origin and origin + d * tMax.
float traceShadow(float3 origin, float3 direction, float tMax)
{
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = 0.0;
    ray.TMax = tMax;
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(scene, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, kStaticMask, ray);
    while (q.Proceed())
    {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE &&
            acceptCandidate(q.CandidateInstanceID(), q.CandidateGeometryIndex(), q.CandidatePrimitiveIndex(),
                            q.CandidateTriangleBarycentrics()))
        {
            q.CommitNonOpaqueTriangleHit();
        }
    }
    return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? 0.0 : 1.0;
}

float3 skyRadiance(float3 direction, float mip)
{
    return skyCube.SampleLevel(linearClamp, direction, mip).rgb * trace.params.y;
}

// Outgoing (diffuse) radiance at a hit toward the ray's origin: albedo x (sun + punctual lights
// + the probes' irradiance) + emissive. Units as the forward pass: the sun's illuminance x NoL /
// pi, the probes and the sky irradiance store E / pi.
float3 shadeHit(Hit h, float3 rayDirection, float albedoMip)
{
    float4 albedo = materialAlbedo.SampleLevel(linearRepeat, float3(h.uv, float(h.material)), albedoMip);
    float4 m0 = rtMaterials[h.material * 2];      // rgb emissive, w alpha cutoff
    float4 m1 = rtMaterials[h.material * 2 + 1];  // x metallic
    float3 diffuse = min(albedo.rgb, 0.95) * (1.0 - m1.x);
    float3 origin = h.position + h.geometricNormal * (0.01 + 1e-4 * h.t);
    float3 irradiance = 0.0;  // E / pi
    float3 L = -frame.sunDirection.xyz;
    float NoL = dot(h.normal, L);
    if (NoL > 0.0 && dot(frame.sunColor.rgb, 1.0) > 0.0)
        irradiance += frame.sunColor.rgb * (NoL / PI) * traceShadow(origin, L, 1.0e4);
    uint lights = min(trace.flags.x, kMaxLights);
    for (uint i = 0; i < lights; ++i)
    {
        Light light = frame.lights[i];
        float3 toLight = light.positionRange.xyz - h.position;
        float d2 = max(dot(toLight, toLight), 1e-4);
        float dist = sqrt(d2);
        float3 Ll = toLight / dist;
        float nl = dot(h.normal, Ll);
        if (nl <= 0.0) continue;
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
            float a = saturate(dot(light.directionType.xyz, -Ll) * light.spot.x + light.spot.y);
            attenuation *= a * a;
        }
        if (attenuation * dot(light.color.rgb, 1.0) <= 1e-5) continue;
        irradiance += light.color.rgb * attenuation * (nl / PI) * traceShadow(origin, Ll, dist - 0.02);
    }
    // More bounces: the probes' irradiance at the hit (last update's), else the sky's.
    if (trace.params.w > 0.0)
    {
        float weight;
        float visibility;
        float3 probes = sampleProbeIrradiance(lighting.volume, probeAtlas, linearClamp, h.position, h.normal,
                                              -rayDirection, weight, visibility);
        float volume = probeVolumeWeight(lighting.volume, h.position);
        float3 sky = skyRadiance(h.normal, 6.0);
        float3 indirect = weight > 0.0 ? lerp(sky, probes * lighting.volume.atlasSize.z, volume) : sky * (1.0 - volume);
        irradiance += indirect * trace.params.w;
    }
    return diffuse * irradiance + m0.rgb;
}

// ---- Probe rays ---------------------------------------------------------------------------------
float3 fibonacciDirection(uint i, uint n)
{
    const float golden = 0.6180339887498949;
    float frac = float(i) * golden;
    frac -= floor(frac);
    float phi = 2.0 * PI * frac;
    float z = 1.0 - (2.0 * float(i) + 1.0) / float(n);
    float r = sqrt(max(0.0, 1.0 - z * z));
    return float3(r * cos(phi), r * sin(phi), z);
}

float3 rayDirection(uint ray, uint rays)
{
    float3 d = fibonacciDirection(ray, rays);
    return normalize(float3(dot(trace.rotation0.xyz, d), dot(trace.rotation1.xyz, d), dot(trace.rotation2.xyz, d)));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void traceProbes(uint3 id : SV_DispatchThreadID)
{
    uint rays = trace.range.z;
    uint slot = id.x / rays;
    uint ray = id.x % rays;
    if (slot >= trace.range.y) return;
    ProbeVolume v = lighting.volume;
    uint probe = (trace.range.x + slot) % trace.range.w;
    float4 data = probeData(probeAtlas, v, probe);
    float3 origin = probeGridPosition(v, probeCoord(v, probe)) + data.xyz;
    float3 dir = rayDirection(ray, rays);
    Hit h;
    float4 result;
    if (!traceClosest(origin, dir, trace.params.x, h))
    {
        result = float4(skyRadiance(dir, trace.params.z), 1.0e4);
    }
    else if (h.backface)
    {
        // Inside geometry (relocation and classification count these; irradiance skips them).
        result = float4(0.0, 0.0, 0.0, -0.2 * h.t);
    }
    else
    {
        result = float4(shadeHit(h, dir, float(trace.flags.z)), h.t);
    }
    result.rgb = min(result.rgb, 60000.0);
    if (any(isnan(result)) || any(isinf(result.rgb))) result = float4(0.0, 0.0, 0.0, -1.0);
    rayResults[slot * rays + ray] = result;
}

// ---- Reflection probe capture -------------------------------------------------------------------
[shader("compute")]
[numthreads(8, 8, 1)]
void captureReflection(uint3 id : SV_DispatchThreadID)
{
    uint size = uint(trace.capture.w);
    if (id.x >= size || id.y >= size) return;
    uint face = trace.flags.w + id.z;
    float3 dir = cubeDirection(face, (float2(id.xy) + 0.5) / float(size));
    Hit h;
    float3 radiance;
    if (!traceClosest(trace.capture.xyz, dir, trace.params.x, h))
        radiance = skyRadiance(dir, 0.0);
    else if (h.backface)
        radiance = 0.0;
    else
        radiance = shadeHit(h, dir, 0.0);
    radiance = min(radiance, 60000.0);
    if (any(isnan(radiance))) radiance = 0.0;
    captureOut[uint3(id.xy, face)] = float4(radiance, 1.0);
}
