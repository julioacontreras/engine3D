// Shared particle definitions (Phase 6c; README "Particles"): the GPU structs mirrored in
// rendering/ShaderTypes.h, the buffer layouts of rendering/ParticleSystem.h, random
// numbers, curve sampling and flipbook math (the same formulas as rendering/ParticleEffect.h).
#pragma once

static const uint kMaxEmitterSlots = 1024;  // ParticleSystem::kMaxEmitterSlots
static const uint kMaxDescSlots = 256;      // ParticleSystem::kMaxDescSlots
static const uint kCurveSamples = 32;       // fx::kCurveSamples
static const uint kRibbonPoints = 64;       // ParticleSystem::kRibbonPoints
static const uint kMaxRibbons = 64;         // ParticleSystem::kMaxRibbons
static const uint kMaxSplashes = 8192;      // ParticleSystem::kMaxSplashes
static const uint kSortCapacity = 4096;     // particles sorted per emitter (shared memory)

// Counters buffer (uint): dispatch args, global counts, per-slot counts, draw arguments.
static const uint kCounterDispatch = 0u;  // 3 uints: simulate dispatch (x, 1, 1)
static const uint kCounterDead = 3u;
static const uint kCounterAlive0 = 4u;    // + list index (0/1)
static const uint kCounterSpawned = 6u;
static const uint kCounterDropped = 7u;
static const uint kCounterSplash = 8u;
static const uint kCounterSlotAlive = 16u;                                // + slot
static const uint kCounterSlotDraw = kCounterSlotAlive + kMaxEmitterSlots;  // + slot
static const uint kCounterArgs = kCounterSlotDraw + kMaxEmitterSlots;      // + 5 * slot

// Frame lists buffer (uint): spawn slots, sort slots, ribbon entries (4 uints each).
static const uint kListSpawn = 0u;
static const uint kListSort = kMaxEmitterSlots;
static const uint kListRibbon = 2u * kMaxEmitterSlots;

// Emitter instance flags (ParticleEmitter.info2.w).
static const uint kEmitterActive = 1u;
static const uint kEmitterRibbon = 2u;

// Render modes, blend modes, shapes, collision modes (fx:: enums).
static const uint kModeBillboard = 0u;
static const uint kModeStretched = 1u;
static const uint kModeRibbon = 2u;
static const uint kBlendAdditive = 0u;
static const uint kBlendAlpha = 1u;
static const uint kBlendPremultiplied = 2u;
static const uint kCollisionNone = 0u;
static const uint kCollisionDepth = 1u;
static const uint kCollisionHeightMap = 2u;

struct EmitterDesc
{
    float4 shape;       // x type, y radius, z thickness, w cone half angle (rad)
    float4 box;         // xyz half extents, w local space
    float4 offset;      // xyz local offset, w inherit velocity
    float4 velocity;    // xyz local start velocity
    float4 speedLife;   // x speed min, y max, z lifetime min, w max
    float4 sizeRot;     // x size min, y max, z rotation min, w max (rad)
    float4 motion;      // x spin min, y spin max (rad/s), z gravity (m/s^2 down), w drag
    float4 accel;       // xyz acceleration, w wind influence
    float4 turbulence;  // x strength, y frequency, z speed, w color variation
    float4 render;      // x mode, y blend, z texture, w soft fade (m)
    float4 flipbook;    // x columns, y rows, z frames, w frame rate (0 = over lifetime)
    float4 flipbook2;   // x random start, y blend frames, z stretch, w camera fade
    float4 lighting;    // x lit, y wrap, z translucency, w emissive intensity
    float4 collision;   // x mode, y bounce, z friction, w kill
    float4 volume;      // xyz camera volume half extents (0 = none), w height offset
    float4 misc;        // x distortion, y texture rgb = normals, z ribbon width, w ribbon lifetime
};

struct EmitterRecord
{
    float4x4 world;     // mul(world, v) = world * v; the origin is a column: emitterOrigin()
    float4 follow[3];   // rows of the 3x4 local-space follow (last frame -> this frame)
    float4 followSize;  // x size ratio of the follow
    float4 previous;    // xyz last frame's origin, w size scale
    float4 velocity;    // xyz emitter velocity, w intensity
    float4 tint;        // rgb color, a opacity
    uint4 info;         // x desc slot, y spawn count, z spawn sequence base, w draw offset
    uint4 info2;        // x budget, y splash slot (~0 none), z splash count, w flags
};

// The emitter's origin (translation of `world`). Note: world[3] would be the fourth ROW.
float3 emitterOrigin(EmitterRecord e)
{
    return mul(e.world, float4(0.0, 0.0, 0.0, 1.0)).xyz;
}

// Last frame's world point (w = 1) or vector (w = 0) moved with a local-space emitter.
float3 applyFollow(EmitterRecord e, float4 v)
{
    return float3(dot(e.follow[0], v), dot(e.follow[1], v), dot(e.follow[2], v));
}

// 64 bytes. `light`: half rgb ambient + punctual radiance, half sun visibility (lit emitters).
struct Particle
{
    float3 position;
    float age;
    float3 velocity;
    float lifetime;
    float size;
    float rotation;
    float spin;
    uint emitter;       // emitter slot
    uint seed;
    uint lightRG;
    uint lightBA;
    float startFrame;   // random flipbook start in [0, 1)
};

// A simple physics shape (fx::ColliderShape, 64 bytes): particles with collision "shapes".
static const uint kColliderSphere = 0u;
static const uint kColliderBox = 1u;
static const uint kColliderCapsule = 2u;
struct ColliderShape
{
    float3 position;
    uint type;
    float4 rotation;  // quaternion xyzw
    float3 size;      // box half extents; sphere x radius; capsule x radius, y half segment
    float bound;
    float3 velocity;
    float pad;
};

struct RibbonPoint
{
    float3 position;
    float age;
    float3 velocity;
    float lifetime;     // < 0: never written
};

// ---- Random numbers ----------------------------------------------------------------------
uint pcgHash(uint v)
{
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// Uniform in [0, 1) from a seed and a stream index.
float random01(uint seed, uint stream)
{
    return float(pcgHash(seed ^ (stream * 0x9E3779B9u)) >> 8) * (1.0 / 16777216.0);
}

// ---- Curves ----------------------------------------------------------------------------------
// Table buffer (float4): kMaxDescSlots descriptions of 16 float4, then per description
// 2 x kCurveSamples curve samples: (color rgb, opacity), then (size, rotation, emissive, -).
static const uint kTableCurves = kMaxDescSlots * 16u;

float4 sampleCurve(StructuredBuffer<float4> table, uint desc, uint curve, float t)
{
    float x = saturate(t) * float(kCurveSamples - 1u);
    uint i = min(uint(x), kCurveSamples - 2u);
    float f = x - float(i);
    uint base = kTableCurves + (desc * 2u + curve) * kCurveSamples + i;
    return lerp(table[base], table[base + 1u], f);
}

EmitterDesc loadDesc(StructuredBuffer<float4> table, uint slot)
{
    uint b = slot * 16u;
    EmitterDesc d;
    d.shape = table[b + 0u];
    d.box = table[b + 1u];
    d.offset = table[b + 2u];
    d.velocity = table[b + 3u];
    d.speedLife = table[b + 4u];
    d.sizeRot = table[b + 5u];
    d.motion = table[b + 6u];
    d.accel = table[b + 7u];
    d.turbulence = table[b + 8u];
    d.render = table[b + 9u];
    d.flipbook = table[b + 10u];
    d.flipbook2 = table[b + 11u];
    d.lighting = table[b + 12u];
    d.collision = table[b + 13u];
    d.volume = table[b + 14u];
    d.misc = table[b + 15u];
    return d;
}

// ---- Light packing ------------------------------------------------------------------------------
uint packHalf2(float a, float b) { return f32tof16(a) | (f32tof16(b) << 16u); }
float2 unpackHalf2(uint v) { return float2(f16tof32(v & 0xFFFFu), f16tof32(v >> 16u)); }

// ---- Flipbooks (fx::flipbook_frame) --------------------------------------------------------------
// Returns frame0, frame1 and the blend weight of frame1.
float3 flipbookFrame(EmitterDesc d, float ageSeconds, float age01, float start)
{
    uint cols = max(uint(d.flipbook.x), 1u);
    uint rows = max(uint(d.flipbook.y), 1u);
    uint n = max(1u, min(uint(d.flipbook.z), cols * rows));
    if (n == 1u) return float3(0.0, 0.0, 0.0);
    float nf = float(n);
    float x;
    bool loop = true;
    if (d.flipbook.w > 0.0)
    {
        x = ageSeconds * d.flipbook.w;
    }
    else
    {
        x = saturate(age01) * (nf - 1.0);
        loop = false;
    }
    if (d.flipbook2.x != 0.0)
    {
        x += floor(start * nf);
        loop = true;
    }
    if (loop) x = x - nf * floor(x / nf);
    float base = floor(x);
    uint f0 = uint(base) % n;
    uint f1 = loop ? (f0 + 1u) % n : min(f0 + 1u, n - 1u);
    float blend = d.flipbook2.y != 0.0 ? x - base : 0.0;
    return float3(float(f0), float(f1), blend);
}

// UV of `uv` (0..1 in the quad) inside frame `frame` of the layer; v down.
float2 flipbookUv(EmitterDesc d, float frame, float2 uv)
{
    float cols = max(d.flipbook.x, 1.0);
    float rows = max(d.flipbook.y, 1.0);
    uint f = uint(frame);
    float2 cell = float2(float(f % uint(cols)), float((f / uint(cols)) % uint(rows)));
    return (cell + uv) / float2(cols, rows);
}
