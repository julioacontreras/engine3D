// GPU particle simulation (Phase 6c; README "Particles"). One global pool of particles,
// a dead list (free slots), two alive lists (ping-pong: this frame's simulation reads one
// and writes the other) and per emitter instance ("slot") a draw range and an indirect
// draw. Every frame, each in its own compute pass (dependent dispatches):
//   particleBegin    reset this frame's per-slot draw counts and the output alive count
//   particleEmit     new particles (CPU-computed counts per slot): pop the dead list,
//                    initialize, append to the input alive list (simulated this frame)
//   particleEmitMesh the same for one mesh emitter instance: area-weighted triangles of its
//                    mesh (rendering/ParticleMesh.h), skinned meshes from this frame's posed
//                    vertices (one dispatch per instance)
//   particleArgs     the simulate dispatch size from the input alive count
//   particleSimulate age, forces (gravity, drag toward the wind, curl-noise turbulence),
//                    collision (scene depth or the top-down height map), lighting of lit
//                    emitters (sun through the cascades, sky, punctual lights); survivors go
//                    to the output alive list and their slot's draw range, the dead to the
//                    dead list; collisions may queue splash requests
//   particleSplash   splash particles from the queue (pops only: no concurrent pushes)
//   particleFinish   per slot: alive count (next frame's budget check), indirect draw
//                    arguments, statistics for the CPU
//   particleSort     back-to-front sort of a slot's draw range (alpha emitters)
//   particleRibbon   trail points of ribbon emitters (a ring of kRibbonPoints per ribbon)
// particleInit fills the dead list once.
//
// Bindings: b0 FrameData, b1 ParticleSimParams; t0 scene depth, t1 cascaded shadow map,
// t2 irradiance cube, t3 top-down occlusion map; s0 linear clamp, s1 shadow comparison;
// storage 8 table (descriptions + curves), 9 emitter records, 10 frame lists,
// 11 particles (RW), 12 index lists (RW), 13 counters + draw arguments (RW),
// 14 statistics (RW, CPU-readable), 15 ribbon points (RW); b2 MeshEmitParams, storage 4
// collider shapes, 5 emission table, 6 mesh vertices (particleEmitMesh).

#include "include/common.slang"
#include "include/particle_common.slang"
#include "include/cloud_shadow.slang"
#include "include/probe_common.slang"

struct SimParams
{
    float4x4 occlusionViewProj;
    float4 camera;      // xyz position, w dt
    float4 wind;        // xyz wind, w time
    uint4 counts;       // x pool size, y alive list read this frame, z emitter slots, w sort count
    uint4 counts2;      // x ribbon count, y spawn list count, z frame index, w flags (1 occlusion map valid)
    float4 depth;       // xy render size, z proj[2][2], w proj[3][2]
    float4 occlusion;   // x map bottom (m), y map top (m), z resolution, w collider shapes
    float4 forward;     // xyz camera forward, w sort distance range
};

[[vk::binding(0)]] ConstantBuffer<FrameData> frame : register(b0);
[[vk::binding(1)]] ConstantBuffer<SimParams> sim : register(b1);

struct MeshEmitParams
{
    float4x4 world;  // model space -> world (the mesh instance's, with its unbake)
    uint4 info;      // x slot, y first triangle, z triangle count, w flags (1 skinned)
    uint4 skin;      // x posed vertex offset (skinned: index = x + vertex)
};
#if PARTICLE_EMIT_MESH
[[vk::binding(2)]] ConstantBuffer<MeshEmitParams> meshEmit : register(b2);
#endif
[[vk::binding(16)]] Texture2D<float> sceneDepth : register(t0);
[[vk::binding(17)]] Texture2DArray<float> shadowMap : register(t1);
[[vk::binding(18)]] TextureCube irradianceMap : register(t2);
[[vk::binding(19)]] Texture2D<float> occlusionMap : register(t3);
[[vk::binding(20)]] Texture2D<float> cloudShadowMap : register(t4);
// Light probes (README "Light probes", "Probe-lit grass, impostors, particles and water"): b5 the
// probe lighting data, t5 the volume's atlas (sampled directly: particles are not in the depth
// buffer the gather reads).
[[vk::binding(5)]] ConstantBuffer<ProbeLightingData> particleProbes : register(b5);
[[vk::binding(21)]] Texture2D<float4> particleProbeAtlas : register(t5);
[[vk::binding(32)]] SamplerState linearClamp : register(s0);
[[vk::binding(33)]] SamplerComparisonState shadowSampler : register(s1);
[[vk::binding(72)]] StructuredBuffer<float4> table : register(t8, space1);
[[vk::binding(73)]] StructuredBuffer<EmitterRecord> emitters : register(t9, space1);
[[vk::binding(74)]] StructuredBuffer<uint> lists : register(t10, space1);
[[vk::binding(75)]] RWStructuredBuffer<Particle> particles : register(u11, space1);
[[vk::binding(76)]] RWStructuredBuffer<uint> indices : register(u12, space1);
[[vk::binding(77)]] RWStructuredBuffer<uint> counters : register(u13, space1);
#if PARTICLE_EMIT_MESH
// particle_emit_mesh.slang (this file with PARTICLE_EMIT_MESH): the mesh emitter kernel takes the
// slots of the stats and ribbon buffers, which it does not use, for its triangle table and the
// mesh's vertex buffer (storage slots are 8..15 on both backends).
[[vk::binding(78)]] StructuredBuffer<uint4> emissionTable : register(t14, space1);
[[vk::binding(79)]] StructuredBuffer<float4> meshVertices : register(t15, space1);
#else
[[vk::binding(78)]] RWStructuredBuffer<uint> stats : register(u14, space1);
[[vk::binding(79)]] RWStructuredBuffer<RibbonPoint> ribbons : register(u15, space1);
#endif

uint pool() { return sim.counts.x; }
uint deadBase() { return 0u; }
uint aliveBase(uint list) { return pool() * (1u + list); }
uint drawBase() { return pool() * 3u; }
uint splashBase() { return pool() * 4u; }
uint listIn() { return sim.counts.y; }
uint listOut() { return 1u - sim.counts.y; }

// ---- Lighting (lit emitters) -------------------------------------------------------------------
float sunVisibility(float3 p, float viewDepth)
{
    if (frame.shadowParams.w == 0.0) return 1.0;
    uint cascade = kCascadeCount;
    for (uint c = 0; c < kCascadeCount; ++c)
    {
        if (viewDepth < frame.cascadeSplits[c]) { cascade = c; break; }
    }
    if (cascade >= kCascadeCount) return 1.0;
    float4 clip = mul(frame.cascadeViewProj[cascade], float4(p, 1.0));
    float2 uv = clip.xy * float2(0.5, -0.5) + 0.5;
    if (any(uv < 0.0) || any(uv > 1.0) || clip.z < 0.0 || clip.z > 1.0) return 1.0;
    // Two taps half a texel apart: a little softer than one bilinear comparison.
    float t = 0.5 / frame.shadowParams.z;
    float a = shadowMap.SampleCmpLevelZero(shadowSampler, float3(uv + float2(t, t), float(cascade)), clip.z);
    float b = shadowMap.SampleCmpLevelZero(shadowSampler, float3(uv - float2(t, t), float(cascade)), clip.z);
    return 0.5 * (a + b);
}

// rgb: sky + punctual radiance reaching an omnidirectional particle (albedo multiplies it in
// the fragment shader), a: sun visibility.
float4 particleLight(float3 p)
{
    float viewDepth = -mul(frame.view, float4(p, 1.0)).z;
    float vis = sunVisibility(p, viewDepth) * cloudShadow(frame, cloudShadowMap, linearClamp, p);
    float3 up = irradianceMap.SampleLevel(linearClamp, float3(0.0, 1.0, 0.0), 0).rgb;
    float3 down = irradianceMap.SampleLevel(linearClamp, float3(0.0, -1.0, 0.0), 0).rgb;
    float3 side = irradianceMap.SampleLevel(linearClamp, normalize(p - frame.cameraPosition.xyz + 1e-4), 0).rgb;
    float3 ambient = (0.35 * up + 0.25 * down + 0.4 * side) * frame.iblParams.x;
    // Inside a probe volume: its irradiance from above and below instead of the open sky's.
    ProbeVolume v = particleProbes.volume;
    float volume = probeVolumeWeight(v, p);
    if (volume > 0.0)
    {
        float3 V = normalize(frame.cameraPosition.xyz - p + 1e-4);
        float wu, wd, vis;
        float3 eu = sampleProbeIrradiance(v, particleProbeAtlas, linearClamp, p, float3(0.0, 1.0, 0.0), V, wu, vis);
        float3 ed = sampleProbeIrradiance(v, particleProbeAtlas, linearClamp, p, float3(0.0, -1.0, 0.0), V, wd, vis);
        if (wu > 0.0 && wd > 0.0)
        {
            float3 probes = (0.6 * eu + 0.4 * ed) * v.atlasSize.z * frame.iblParams.x;
            ambient = lerp(ambient, probes, volume);
        }
    }
    float3 punctual = 0.0;
    uint count = min(frame.debug.z, kMaxLights);
    for (uint i = 0; i < count; ++i)
    {
        Light light = frame.lights[i];
        float3 toLight = light.positionRange.xyz - p;
        float d2 = max(dot(toLight, toLight), 1e-2);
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
            float cd = dot(light.directionType.xyz, -toLight * rsqrt(d2));
            float a = saturate(cd * light.spot.x + light.spot.y);
            attenuation *= a * a;
        }
        punctual += light.color.rgb * attenuation;
    }
    return float4(ambient + punctual * (1.0 / PI), vis);
}

void storeLight(inout Particle p, float4 light)
{
    light.rgb = min(light.rgb, 60000.0);  // half range
    p.lightRG = packHalf2(light.r, light.g);
    p.lightBA = packHalf2(light.b, light.a);
}

// ---- Curl noise (Bridson et al. 2007): the curl of a smooth vector potential is a
// divergence-free velocity field, so particles swirl without bunching up. The potential is
// a sum of rotated sine products (cheap, smooth, non-repeating over a scene).
float3 potential(float3 p)
{
    float3 q = float3(p.y + 1.7 * sin(0.63 * p.z), p.z + 1.3 * sin(0.71 * p.x), p.x + 1.1 * sin(0.57 * p.y));
    float3 a = float3(sin(q.x) * cos(1.3 * q.y), sin(q.y + 2.1) * cos(1.1 * q.z), sin(q.z + 4.2) * cos(0.9 * q.x));
    float3 r = float3(2.03 * p.z + 3.1, 2.11 * p.x + 1.7, 1.97 * p.y + 5.3);
    float3 b = float3(sin(r.x) * cos(1.7 * r.y), sin(r.y) * cos(1.9 * r.z), sin(r.z) * cos(1.5 * r.x));
    return a + 0.5 * b;
}

float3 curlNoise(float3 p)
{
    const float e = 0.1;
    float3 dx = potential(p + float3(e, 0, 0)) - potential(p - float3(e, 0, 0));
    float3 dy = potential(p + float3(0, e, 0)) - potential(p - float3(0, e, 0));
    float3 dz = potential(p + float3(0, 0, e)) - potential(p - float3(0, 0, e));
    return float3(dy.z - dz.y, dz.x - dx.z, dx.y - dy.x) * (1.0 / (2.0 * e));
}

// ---- Shapes --------------------------------------------------------------------------------------
float3 randomDirection(uint seed, uint stream)
{
    float z = random01(seed, stream) * 2.0 - 1.0;
    float a = random01(seed, stream + 1u) * 2.0 * PI;
    float r = sqrt(max(1.0 - z * z, 0.0));
    return float3(r * cos(a), z, r * sin(a));
}

// Local position and direction of a new particle.
void sampleShape(EmitterDesc d, uint seed, out float3 position, out float3 direction)
{
    uint type = uint(d.shape.x);
    float radius = d.shape.y;
    float thickness = saturate(d.shape.z);
    float u = random01(seed, 10u);
    position = 0.0;
    direction = float3(0.0, 1.0, 0.0);
    if (type == 0u)  // point
    {
        direction = randomDirection(seed, 11u);
    }
    else if (type == 1u || type == 2u)  // sphere, hemisphere
    {
        direction = randomDirection(seed, 11u);
        if (type == 2u) direction.y = abs(direction.y);
        float inner = pow(1.0 - thickness, 3.0);
        position = direction * radius * pow(lerp(inner, 1.0, u), 1.0 / 3.0);
    }
    else if (type == 3u)  // cone
    {
        float cosA = cos(d.shape.w);
        float c = lerp(1.0, cosA, random01(seed, 12u));
        float s = sqrt(max(1.0 - c * c, 0.0));
        float phi = random01(seed, 13u) * 2.0 * PI;
        direction = float3(s * cos(phi), c, s * sin(phi));
        float r = radius * sqrt(u);
        position = float3(cos(phi) * r, 0.0, sin(phi) * r);
    }
    else if (type == 4u)  // box
    {
        position = (float3(u, random01(seed, 12u), random01(seed, 13u)) * 2.0 - 1.0) * d.box.xyz;
    }
    else  // disc
    {
        float inner = (1.0 - thickness) * (1.0 - thickness);
        float r = radius * sqrt(lerp(inner, 1.0, u));
        float phi = random01(seed, 13u) * 2.0 * PI;
        position = float3(cos(phi) * r, 0.0, sin(phi) * r);
    }
    position += d.offset.xyz;
}

Particle newParticle(EmitterRecord e, EmitterDesc d, uint slot, uint seed, float t)
{
    Particle p;
    float3 local, dir;
    sampleShape(d, seed, local, dir);
    float speed = lerp(d.speedLife.x, d.speedLife.y, random01(seed, 1u));
    if (d.volume.x > 0.0)
    {
        // Weather volume around the camera (anywhere in it: steady density from the first frame).
        float3 r = float3(random01(seed, 20u), random01(seed, 21u), random01(seed, 22u)) * 2.0 - 1.0;
        p.position = sim.camera.xyz + float3(0.0, d.volume.w, 0.0) + r * d.volume.xyz;
        p.velocity = (d.velocity.xyz + dir * speed) * e.previous.w;
    }
    else
    {
        float3 world = mul(e.world, float4(local, 1.0)).xyz;
        // Spread spawns of a moving emitter along its path this frame (world space only: a
        // local-space particle sits at its local position under this frame's transform).
        p.position = world;
        if (d.box.w == 0.0) p.position += (e.previous.xyz - emitterOrigin(e)) * (1.0 - t);
        p.velocity = mul(e.world, float4(dir * speed + d.velocity.xyz, 0.0)).xyz + e.velocity.xyz * d.offset.w;
    }
    p.age = 0.0;
    p.lifetime = max(lerp(d.speedLife.z, d.speedLife.w, random01(seed, 2u)), 1e-3);
    p.size = lerp(d.sizeRot.x, d.sizeRot.y, random01(seed, 3u)) * e.previous.w;
    p.rotation = lerp(d.sizeRot.z, d.sizeRot.w, random01(seed, 4u));
    p.spin = lerp(d.motion.x, d.motion.y, random01(seed, 5u));
    p.emitter = slot;
    p.seed = seed;
    p.startFrame = random01(seed, 6u);
    p.lightRG = 0u;
    p.lightBA = packHalf2(0.0, 1.0);
    if (d.lighting.x != 0.0 && t < 1.0) storeLight(p, particleLight(p.position));
    return p;
}

// Reserves room for one more particle of `slot` within its budget.
bool reserveBudget(uint slot, uint budget)
{
    uint prev;
    InterlockedAdd(counters[kCounterSlotAlive + slot], 1u, prev);
    if (prev < budget) return true;
    InterlockedAdd(counters[kCounterSlotAlive + slot], 0xFFFFFFFFu);
    return false;
}

// Pops a free particle index; false when the pool is exhausted.
bool popDead(out uint index)
{
    uint old;
    InterlockedAdd(counters[kCounterDead], 0xFFFFFFFFu, old);
    if (old == 0u || old > pool())
    {
        InterlockedAdd(counters[kCounterDead], 1u);
        index = 0u;
        return false;
    }
    index = indices[deadBase() + old - 1u];
    return true;
}

void appendAlive(uint list, uint index)
{
    uint pos;
    InterlockedAdd(counters[kCounterAlive0 + list], 1u, pos);
    indices[aliveBase(list) + pos] = index;
}

// ---- Kernels --------------------------------------------------------------------------------------
#if !PARTICLE_EMIT_MESH
[shader("compute")]
[numthreads(64, 1, 1)]
void particleInit(uint3 id : SV_DispatchThreadID)
{
    uint i = id.x;
    if (i < pool()) indices[deadBase() + i] = pool() - 1u - i;  // pops take low indices first
    if (i < kCounterArgs + 5u * kMaxEmitterSlots) counters[i] = 0u;
    if (i == kCounterDead) counters[i] = pool();
    if (i < kMaxRibbons * kRibbonPoints) ribbons[i].lifetime = -1.0;
}
#endif

[shader("compute")]
[numthreads(64, 1, 1)]
void particleBegin(uint3 id : SV_DispatchThreadID)
{
    uint i = id.x;
    if (i < sim.counts.z) counters[kCounterSlotDraw + i] = 0u;
    if (i == 0u)
    {
        counters[kCounterAlive0 + listOut()] = 0u;
        counters[kCounterSpawned] = 0u;
        counters[kCounterDropped] = 0u;
        counters[kCounterSplash] = 0u;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void particleEmit(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID)
{
    uint slot = lists[kListSpawn + group.y];
    EmitterRecord e = emitters[slot];
    uint i = group.x * 64u + local.x;
    uint count = e.info.y;
    if (i >= count) return;
    if (!reserveBudget(slot, e.info2.x))
    {
        InterlockedAdd(counters[kCounterDropped], 1u);
        return;
    }
    uint index;
    if (!popDead(index))
    {
        InterlockedAdd(counters[kCounterSlotAlive + slot], 0xFFFFFFFFu);
        InterlockedAdd(counters[kCounterDropped], 1u);
        return;
    }
    EmitterDesc d = loadDesc(table, e.info.x);
    uint seed = pcgHash((e.info.z + i) * 0x2545F491u ^ pcgHash(slot * 0x68E31DA4u + 1u));
    float t = (float(i) + 0.5) / float(count);
    particles[index] = newParticle(e, d, slot, seed, t);
    appendAlive(listIn(), index);
    InterlockedAdd(counters[kCounterSpawned], 1u);
}

#if PARTICLE_EMIT_MESH
// ---- Mesh emission (rendering/ParticleMesh.h: the same search as fx::sample_emission_triangle) ----
uint sampleTriangle(uint first, uint count, float u)
{
    float before = first > 0u ? asfloat(emissionTable[first - 1u].w) : 0.0;
    float area = asfloat(emissionTable[first + count - 1u].w) - before;
    float last = asfloat(emissionTable[first + count - 1u].w);
    float target = min(before + saturate(u) * area, asfloat(asuint(last) - 1u));  // below the total (fx::sample_emission_triangle)
    uint lo = first, hi = first + count - 1u;
    [loop]
    while (lo < hi)
    {
        uint mid = lo + (hi - lo) / 2u;
        if (asfloat(emissionTable[mid].w) > target) hi = mid; else lo = mid + 1u;
    }
    return lo;
}

// Model-space position and normal of vertex v: MeshVertex (pos, normal, tangent, uv) or the
// skinning pass's posed vertex (pos + previous x, previous yz + normal xy, normal z + tangent).
void meshVertex(uint v, bool skinned, out float3 position, out float3 normal)
{
    uint base = skinned ? (meshEmit.skin.x + v) * 3u : v * 3u;
    float4 a = meshVertices[base];
    float4 b = meshVertices[base + 1u];
    float4 c = meshVertices[base + 2u];
    position = a.xyz;
    normal = skinned ? float3(b.zw, c.x) : float3(a.w, b.xy);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void particleEmitMesh(uint3 id : SV_DispatchThreadID)
{
    uint slot = meshEmit.info.x;
    EmitterRecord e = emitters[slot];
    uint i = id.x;
    uint count = e.info.y;
    if (i >= count || meshEmit.info.z == 0u) return;
    if (!reserveBudget(slot, e.info2.x))
    {
        InterlockedAdd(counters[kCounterDropped], 1u);
        return;
    }
    uint index;
    if (!popDead(index))
    {
        InterlockedAdd(counters[kCounterSlotAlive + slot], 0xFFFFFFFFu);
        InterlockedAdd(counters[kCounterDropped], 1u);
        return;
    }
    EmitterDesc d = loadDesc(table, e.info.x);
    uint seed = pcgHash((e.info.z + i) * 0x2545F491u ^ pcgHash(slot * 0x68E31DA4u + 1u));
    Particle p = newParticle(e, d, slot, seed, 1.0);
    uint4 tri = emissionTable[sampleTriangle(meshEmit.info.y, meshEmit.info.z, random01(seed, 30u))];
    bool skinned = (meshEmit.info.w & 1u) != 0u;
    float3 p0, p1, p2, n0, n1, n2;
    meshVertex(tri.x, skinned, p0, n0);
    meshVertex(tri.y, skinned, p1, n1);
    meshVertex(tri.z, skinned, p2, n2);
    // Uniform point in the triangle (fx::sample_barycentric).
    float r = sqrt(random01(seed, 31u));
    float u2 = random01(seed, 32u);
    float3 bary = float3(1.0 - r, r * (1.0 - u2), r * u2);
    float3 local = p0 * bary.x + p1 * bary.y + p2 * bary.z;
    float3 nLocal = n0 * bary.x + n1 * bary.y + n2 * bary.z;
    if (dot(nLocal, nLocal) < 1e-8) nLocal = cross(p1 - p0, p2 - p0);
    float3 world = mul(meshEmit.world, float4(local, 1.0)).xyz;
    // Normals with the inverse transpose (non-uniform scale): for the 3x3 part, cofactors.
    float3x3 m = (float3x3)meshEmit.world;
    float3 c0 = cross(m[1], m[2]), c1 = cross(m[2], m[0]), c2 = cross(m[0], m[1]);
    float3 n = float3(dot(c0, nLocal), dot(c1, nLocal), dot(c2, nLocal));
    n = dot(n, n) > 1e-12 ? normalize(n) : float3(0.0, 1.0, 0.0);
    if (determinant(m) < 0.0) n = -n;
    float speed = lerp(d.speedLife.x, d.speedLife.y, random01(seed, 1u));
    p.position = world + n * d.shape.z;
    p.velocity = n * speed + mul(e.world, float4(d.velocity.xyz, 0.0)).xyz + e.velocity.xyz * d.offset.w;
    if (d.lighting.x != 0.0) storeLight(p, particleLight(p.position));
    particles[index] = p;
    appendAlive(listIn(), index);
    InterlockedAdd(counters[kCounterSpawned], 1u);
}
#endif

[shader("compute")]
[numthreads(1, 1, 1)]
void particleArgs(uint3 id : SV_DispatchThreadID)
{
    uint n = counters[kCounterAlive0 + listIn()];
    counters[kCounterDispatch + 0u] = (n + 63u) / 64u;
    counters[kCounterDispatch + 1u] = 1u;
    counters[kCounterDispatch + 2u] = 1u;
}

// Octahedral normal in 16 bits (8 + 8).
uint packNormal16(float3 n)
{
    n /= abs(n.x) + abs(n.y) + abs(n.z);
    float2 p = n.xy;
    if (n.z < 0.0) p = (1.0 - abs(n.yx)) * select(n.xy >= 0.0, 1.0, -1.0);
    uint2 q = uint2(saturate(p * 0.5 + 0.5) * 255.0 + 0.5);
    return q.x | (q.y << 8u);
}

float3 unpackNormal16(uint v)
{
    float2 p = float2(float(v & 0xFFu), float((v >> 8u) & 0xFFu)) / 255.0 * 2.0 - 1.0;
    float3 n = float3(p, 1.0 - abs(p.x) - abs(p.y));
    float t = saturate(-n.z);
    n.xy += select(n.xy >= 0.0, -t, t);
    return normalize(n);
}

float3 reconstructWorld(int2 pixel, float depth)
{
    float2 uv = (float2(pixel) + 0.5) * frame.renderSize.zw;
    float4 ndc = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    float4 w = mul(frame.invViewProj, ndc);
    return w.xyz / w.w;
}

// Screen-space collision against the scene depth. Returns true on a hit with the surface
// point and normal.
bool depthCollision(float3 position, float3 velocity, float size, float dt, out float3 hit, out float3 normal)
{
    hit = position;
    normal = float3(0.0, 1.0, 0.0);
    float4 clip = mul(frame.viewProj, float4(position, 1.0));
    if (clip.w <= 0.05) return false;
    float2 ndc = clip.xy / clip.w;
    if (any(abs(ndc) >= 1.0)) return false;
    float2 uv = ndc * float2(0.5, -0.5) + 0.5;
    int2 px = int2(uv * sim.depth.xy);
    float d = sceneDepth.Load(int3(px, 0));
    if (d <= 0.0) return false;  // sky
    float sceneDist = sim.depth.w / (d + sim.depth.z);
    float thickness = max(max(0.25, size * 2.0), length(velocity) * dt * 2.0);
    if (clip.w < sceneDist || clip.w > sceneDist + thickness) return false;
    float3 p0 = reconstructWorld(px, d);
    int2 maxPx = int2(sim.depth.xy) - 1;
    int2 px1 = int2(min(px.x + 1, maxPx.x), px.y);
    int2 py1 = int2(px.x, min(px.y + 1, maxPx.y));
    if (px1.x == px.x) px1.x = px.x - 1;
    if (py1.y == px.y) py1.y = px.y - 1;
    float3 p1 = reconstructWorld(px1, sceneDepth.Load(int3(px1, 0)));
    float3 p2 = reconstructWorld(py1, sceneDepth.Load(int3(py1, 0)));
    float3 n = cross(p1 - p0, p2 - p0);
    float len = length(n);
    n = len > 1e-8 ? n / len : float3(0.0, 1.0, 0.0);
    if (dot(n, frame.cameraPosition.xyz - p0) < 0.0) n = -n;
    hit = p0;
    normal = n;
    return true;
}

// Height of the top-down occlusion map (highest surface) at a world position; false outside it.
bool occlusionHeight(float3 position, out float height)
{
    height = -1e30;
    if ((sim.counts2.w & 1u) == 0u) return false;
    float4 clip = mul(sim.occlusionViewProj, float4(position, 1.0));
    float2 uv = clip.xy * float2(0.5, -0.5) + 0.5;
    if (any(uv <= 0.0) || any(uv >= 1.0)) return false;
    int2 px = int2(uv * sim.occlusion.z);
    float d = occlusionMap.Load(int3(px, 0));  // reverse Z: 1 = top of the map, 0 = nothing
    if (d <= 0.0) return false;
    height = lerp(sim.occlusion.x, sim.occlusion.y, d);
    return true;
}

void queueSplash(float3 position, float3 normal, uint target, uint count)
{
    uint q;
    InterlockedAdd(counters[kCounterSplash], 1u, q);
    if (q >= kMaxSplashes) return;
    uint b = splashBase() + q * 4u;
    indices[b + 0u] = asuint(position.x);
    indices[b + 1u] = asuint(position.y);
    indices[b + 2u] = asuint(position.z);
    indices[b + 3u] = target | (min(count, 63u) << 10u) | (packNormal16(normal) << 16u);
}

// ---- Physics shapes ----------------------------------------------------------------------------------
float3 rotateByQuat(float4 q, float3 v)
{
    float3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

// Signed distance from p to the shape (negative inside) and the outward normal.
float colliderDistance(ColliderShape s, float3 p, out float3 normal)
{
    float3 rel = p - s.position;
    if (s.type == kColliderSphere)
    {
        float len = length(rel);
        normal = len > 1e-6 ? rel / len : float3(0.0, 1.0, 0.0);
        return len - s.size.x;
    }
    float4 inv = float4(-s.rotation.xyz, s.rotation.w);
    float3 local = rotateByQuat(inv, rel);
    float3 nLocal;
    float dist;
    if (s.type == kColliderBox)
    {
        float3 q = abs(local) - s.size;
        float outside = length(max(q, 0.0));
        float inside = min(max(q.x, max(q.y, q.z)), 0.0);
        dist = outside + inside;
        if (outside > 0.0)
        {
            nLocal = normalize(max(q, 0.0) * sign(local + 1e-9));
        }
        else
        {
            nLocal = q.x > q.y && q.x > q.z ? float3(sign(local.x), 0.0, 0.0)
                   : (q.y > q.z ? float3(0.0, sign(local.y), 0.0) : float3(0.0, 0.0, sign(local.z)));
        }
    }
    else  // capsule along local Y
    {
        float3 closest = float3(0.0, clamp(local.y, -s.size.y, s.size.y), 0.0);
        float3 d = local - closest;
        float len = length(d);
        nLocal = len > 1e-6 ? d / len : float3(1.0, 0.0, 0.0);
        dist = len - s.size.x;
    }
    normal = rotateByQuat(s.rotation, nLocal);
    return dist;
}

// The collider shapes follow the frame lists (ParticleSystemFrame.cpp kListColliders), 16 uints each.
static const uint kListColliders = kListRibbon + 4u * kMaxRibbons + 64u;
ColliderShape loadCollider(uint i)
{
    uint b = kListColliders + i * 16u;
    ColliderShape c;
    c.position = asfloat(uint3(lists[b], lists[b + 1u], lists[b + 2u]));
    c.type = lists[b + 3u];
    c.rotation = asfloat(uint4(lists[b + 4u], lists[b + 5u], lists[b + 6u], lists[b + 7u]));
    c.size = asfloat(uint3(lists[b + 8u], lists[b + 9u], lists[b + 10u]));
    c.bound = asfloat(lists[b + 11u]);
    c.velocity = asfloat(uint3(lists[b + 12u], lists[b + 13u], lists[b + 14u]));
    c.pad = 0.0;
    return c;
}

// The first shape the particle (radius r) is inside of: pushes it out, returns the contact
// point, normal and the shape's velocity.
bool shapeCollision(inout float3 position, float r, out float3 hit, out float3 normal, out float3 shapeVelocity)
{
    hit = position;
    normal = float3(0.0, 1.0, 0.0);
    shapeVelocity = 0.0;
    uint count = min(uint(sim.occlusion.w), 64u);
    for (uint i = 0u; i < count; ++i)
    {
        ColliderShape s = loadCollider(i);
        float3 toShape = position - s.position;
        float reach = s.bound + r;
        if (dot(toShape, toShape) > reach * reach) continue;
        float3 n;
        float dist = colliderDistance(s, position, n);
        if (dist >= r) continue;
        hit = position - n * dist;
        normal = n;
        shapeVelocity = s.velocity;
        position = hit + n * (r + 0.005);
        return true;
    }
    return false;
}

void appendDraw(uint slot, EmitterRecord e, uint index)
{
    uint k;
    InterlockedAdd(counters[kCounterSlotDraw + slot], 1u, k);
    if (k < e.info2.x) indices[drawBase() + e.info.w + k] = index;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void particleSimulate(uint3 id : SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= counters[kCounterAlive0 + listIn()]) return;
    uint index = indices[aliveBase(listIn()) + i];
    Particle p = particles[index];
    uint slot = p.emitter;
    EmitterRecord e = emitters[slot];
    float dt = sim.camera.w;
    // Spawned this frame (age 0): already placed under this frame's transform.
    bool spawnedNow = p.age == 0.0;
    p.age += dt;
    bool dead = p.age >= p.lifetime || (e.info2.w & kEmitterActive) == 0u;
    EmitterDesc d = loadDesc(table, e.info.x);
    if (!dead && d.box.w != 0.0 && !spawnedNow)
    {
        // Local space: carry the particle with the instance transform (move, rotate, scale).
        p.position = applyFollow(e, float4(p.position, 1.0));
        p.velocity = applyFollow(e, float4(p.velocity, 0.0));
        p.size *= e.followSize.x;
    }
    if (!dead)
    {
        // Forces.
        float3 accel = d.accel.xyz - float3(0.0, d.motion.z, 0.0);
        if (d.turbulence.x > 0.0)
        {
            float3 q = p.position * d.turbulence.y + float3(0.0, sim.wind.w * d.turbulence.z, 0.0) +
                       float3(float(p.seed & 7u) * 0.37, 0.0, 0.0);
            accel += curlNoise(q) * d.turbulence.x;
        }
        float3 v = (p.velocity + accel * dt) * exp(-d.motion.w * dt);
        // The wind carries the particle by its influence (on top of its own velocity).
        float3 position = p.position + (v + sim.wind.xyz * d.accel.w) * dt;
        // Weather volume: wrap horizontally around the camera, die below it.
        if (d.volume.x > 0.0)
        {
            float3 c = sim.camera.xyz + float3(0.0, d.volume.w, 0.0);
            float3 rel = position - c;
            float2 span = 2.0 * d.volume.xz;
            rel.xz -= span * floor(rel.xz / span + 0.5);
            position = c + rel;
            if (rel.y < -d.volume.y) dead = true;
        }
        // Collision.
        uint mode = uint(d.collision.x) & 3u;
        bool shapes = (uint(d.collision.x) & 4u) != 0u;
        bool hit = false;
        float3 hitPoint = position, normal = float3(0.0, 1.0, 0.0);
        if (!dead && mode == kCollisionDepth)
        {
            hit = depthCollision(position, v, p.size, dt, hitPoint, normal);
        }
        else if (!dead && mode == kCollisionHeightMap)
        {
            float h;
            if (occlusionHeight(position, h) && position.y < h)
            {
                hit = true;
                hitPoint = float3(position.x, h, position.z);
            }
        }
        float3 surfaceVelocity = 0.0;
        if (!dead && !hit && shapes)
        {
            float3 pushed = position;
            if (shapeCollision(pushed, max(p.size * 0.25, 0.01), hitPoint, normal, surfaceVelocity))
            {
                hit = true;
                position = pushed;
                hitPoint = pushed - normal * 0.01;  // the response below puts it 1 cm above the contact
            }
        }
        if (hit)
        {
            if (e.info2.y != 0xFFFFFFFFu && e.info2.z > 0u) queueSplash(hitPoint, normal, e.info2.y, e.info2.z);
            if (d.collision.w != 0.0)
            {
                dead = true;
            }
            else
            {
                // Response relative to the surface (moving bodies carry what they hit).
                float3 rel = v - surfaceVelocity;
                float vn = dot(rel, normal);
                if (vn < 0.0)
                {
                    float3 vt = rel - vn * normal;
                    v = vt * (1.0 - d.collision.z) - vn * normal * d.collision.y + surfaceVelocity;
                }
                position = hitPoint + normal * 0.01;
            }
        }
        p.position = position;
        p.velocity = v;
        p.rotation += p.spin * dt;
        if (!dead && d.lighting.x != 0.0) storeLight(p, particleLight(position));
    }
    if (dead)
    {
        uint pos;
        InterlockedAdd(counters[kCounterDead], 1u, pos);
        indices[deadBase() + pos] = index;
        return;
    }
    particles[index] = p;
    appendAlive(listOut(), index);
    appendDraw(slot, e, index);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void particleSplash(uint3 id : SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= min(counters[kCounterSplash], kMaxSplashes)) return;
    uint b = splashBase() + i * 4u;
    float3 position = float3(asfloat(indices[b]), asfloat(indices[b + 1u]), asfloat(indices[b + 2u]));
    uint w = indices[b + 3u];
    uint slot = w & 0x3FFu;
    uint count = (w >> 10u) & 63u;
    float3 normal = unpackNormal16(w >> 16u);
    EmitterRecord e = emitters[slot];
    if ((e.info2.w & kEmitterActive) == 0u) return;
    EmitterDesc d = loadDesc(table, e.info.x);
    float3 t, bt;
    basis(normal, t, bt);
    for (uint k = 0; k < count; ++k)
    {
        if (!reserveBudget(slot, e.info2.x)) return;
        uint index;
        if (!popDead(index))
        {
            InterlockedAdd(counters[kCounterSlotAlive + slot], 0xFFFFFFFFu);
            return;
        }
        uint seed = pcgHash((sim.counts2.z * kMaxSplashes + i) * 0x9E3779B9u + k * 0x85EBCA6Bu);
        Particle p = newParticle(e, d, slot, seed, 1.0);
        // Up from the surface in a cone, plus the shape's local spread.
        float3 dir;
        float3 local;
        sampleShape(d, seed, local, dir);
        float3 dirWorld = normalize(t * dir.x + bt * dir.z + normal * dir.y);
        float speed = lerp(d.speedLife.x, d.speedLife.y, random01(seed, 1u));
        p.position = position + normal * 0.02 + (t * local.x + bt * local.z) * e.previous.w;
        p.velocity = dirWorld * speed;
        if (d.lighting.x != 0.0) storeLight(p, particleLight(p.position));
        particles[index] = p;
        appendAlive(listOut(), index);
        appendDraw(slot, e, index);
    }
}

#if !PARTICLE_EMIT_MESH
[shader("compute")]
[numthreads(64, 1, 1)]
void particleFinish(uint3 id : SV_DispatchThreadID)
{
    uint slot = id.x;
    if (slot < sim.counts.z)
    {
        EmitterRecord e = emitters[slot];
        uint n = min(counters[kCounterSlotDraw + slot], e.info2.x);
        counters[kCounterSlotAlive + slot] = n;
        uint a = kCounterArgs + slot * 5u;
        counters[a + 0u] = 6u;
        counters[a + 1u] = n;
        counters[a + 2u] = 0u;
        counters[a + 3u] = 0u;
        counters[a + 4u] = e.info.w;
        stats[16u + slot] = n;
    }
    if (slot == 0u)
    {
        stats[0] = counters[kCounterAlive0 + listOut()];
        stats[1] = counters[kCounterDead];
        stats[2] = counters[kCounterSpawned];
        stats[3] = counters[kCounterDropped];
        stats[4] = counters[kCounterSplash];
    }
}
#endif

// ---- Sorting: bitonic sort of up to kSortCapacity draw entries in threadgroup memory -------------
groupshared uint sortKeys[kSortCapacity];

[shader("compute")]
[numthreads(512, 1, 1)]
void particleSort(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID)
{
    uint slot = lists[kListSort + group.x];
    EmitterRecord e = emitters[slot];
    uint n = min(min(counters[kCounterSlotDraw + slot], e.info2.x), kSortCapacity);
    if (n < 2u) return;
    uint size = 2u;
    while (size < n) size <<= 1u;
    uint base = drawBase() + e.info.w;
    float range = max(sim.forward.w, 1.0);
    for (uint i = local.x; i < size; i += 512u)
    {
        uint key = 0u;
        if (i < n)
        {
            float3 p = particles[indices[base + i]].position;
            float dist = length(p - sim.camera.xyz);
            key = (uint(saturate(dist / range) * 1048575.0) << 12u) | i;
        }
        sortKeys[i] = key;
    }
    GroupMemoryBarrierWithGroupSync();
    // Descending: farthest first (drawn first).
    for (uint k = 2u; k <= size; k <<= 1u)
    {
        for (uint j = k >> 1u; j > 0u; j >>= 1u)
        {
            for (uint i = local.x; i < size; i += 512u)
            {
                uint ixj = i ^ j;
                if (ixj > i)
                {
                    uint a = sortKeys[i];
                    uint b = sortKeys[ixj];
                    bool descending = (i & k) == 0u;
                    if (descending ? (a < b) : (a > b))
                    {
                        sortKeys[i] = b;
                        sortKeys[ixj] = a;
                    }
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }
    // Every thread reads the entries it will write before anyone writes (in-place permutation).
    uint gathered[kSortCapacity / 512u];
    for (uint m = 0u; m < kSortCapacity / 512u; ++m)
    {
        uint i = local.x + m * 512u;
        gathered[m] = i < n ? indices[base + (sortKeys[i] & 0xFFFu)] : 0u;
    }
    AllMemoryBarrierWithGroupSync();
    for (uint m = 0u; m < kSortCapacity / 512u; ++m)
    {
        uint i = local.x + m * 512u;
        if (i < n) indices[base + i] = gathered[m];
    }
}

#if !PARTICLE_EMIT_MESH
// ---- Ribbons: one thread group per ribbon, one thread per ring point ------------------------------
[shader("compute")]
[numthreads(64, 1, 1)]
void particleRibbon(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID)
{
    uint b = kListRibbon + group.x * 4u;
    uint slot = lists[b + 0u];
    uint ribbon = lists[b + 1u];
    uint head = lists[b + 2u];
    uint w = lists[b + 3u];
    uint added = w & 0xFFFFu;
    bool reset = (w & 0x80000000u) != 0u;
    uint r = local.x;
    uint index = ribbon * kRibbonPoints + r;
    EmitterRecord e = emitters[slot];
    EmitterDesc d = loadDesc(table, e.info.x);
    float dt = sim.camera.w;
    RibbonPoint pt = ribbons[index];
    if (reset) pt.lifetime = -1.0;
    // The newest sequence number stored at ring index r.
    bool fresh = false;
    uint j = 0u;
    if (head > r)
    {
        uint seq = head - 1u - ((head - 1u - r) % kRibbonPoints);
        if (seq + added >= head)
        {
            fresh = true;
            j = seq + added - head;  // 0 = oldest new point
        }
    }
    if (fresh)
    {
        float t = (float(j) + 1.0) / float(added);
        float3 origin = mul(e.world, float4(d.offset.xyz, 1.0)).xyz;
        float3 previous = e.previous.xyz + (origin - emitterOrigin(e));
        pt.position = lerp(previous, origin, t);
        pt.age = (1.0 - t) * dt;
        pt.velocity = e.velocity.xyz * d.offset.w + mul(e.world, float4(d.velocity.xyz, 0.0)).xyz;
        pt.lifetime = d.misc.w;
    }
    else if (pt.lifetime >= 0.0)
    {
        pt.age += dt;
        float3 accel = d.accel.xyz - float3(0.0, d.motion.z, 0.0);
        if (d.turbulence.x > 0.0)
            accel += curlNoise(pt.position * d.turbulence.y + sim.wind.w * d.turbulence.z) * d.turbulence.x;
        float3 v = (pt.velocity + accel * dt) * exp(-d.motion.w * dt);
        pt.velocity = v;
        pt.position += (v + sim.wind.xyz * d.accel.w) * dt;
    }
    ribbons[index] = pt;
}
#endif
