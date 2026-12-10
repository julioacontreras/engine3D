#pragma once

// Particle effects: the engine-side data model (Phase 6c). Plain data and pure functions:
// no GPU, RHI, JSON, Lua or ECS types, so the effect file loader and the Lua API
// (engine-tooling) fill these structs without touching GPU code, and tests run them
// without a device. The GPU simulation and rendering live in rendering/ParticleSystem.*;
// see engine/rendering/README.md "Particles".
//
// An effect (EffectDesc) is one or more emitters (EmitterDesc). Each emitter spawns
// particles from a shape, at a rate and/or in bursts, and describes their motion, their
// look over their lifetime (curves) and how they are drawn. Units: metres, seconds,
// degrees for angles in the description (converted for the GPU), colors in linear Rec.709.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <glm/glm.hpp>

namespace engine::fx {

// ---- Curves -------------------------------------------------------------------------------
// A piecewise-linear function of normalized particle age t in [0, 1] (0 = spawn, 1 = death).
// Keys are sorted by t; t outside the keys clamps to the first / last value. No keys = the
// constant `kDefault` the owning field documents (1 for multipliers). Baked into
// kCurveSamples samples for the GPU (bake()).
inline constexpr std::size_t kMaxCurveKeys = 8;
inline constexpr std::uint32_t kCurveSamples = 32;

struct CurveKey {
    float t = 0.0f;
    float value = 1.0f;
};

struct Curve {
    std::array<CurveKey, kMaxCurveKeys> keys{};
    std::uint32_t count = 0;

    static Curve constant(float v) {
        Curve c;
        c.keys[0] = {0.0f, v};
        c.count = 1;
        return c;
    }
    // Up to kMaxCurveKeys keys; extra keys are ignored. Sorts by t.
    static Curve from(std::initializer_list<CurveKey> list) {
        Curve c;
        for (const CurveKey& k : list) {
            if (c.count == kMaxCurveKeys) break;
            c.keys[c.count++] = k;
        }
        std::sort(c.keys.begin(), c.keys.begin() + c.count, [](const CurveKey& a, const CurveKey& b) { return a.t < b.t; });
        return c;
    }
    float evaluate(float t, float fallback = 1.0f) const {
        if (count == 0) return fallback;
        if (!(t > keys[0].t)) return keys[0].value;  // also NaN
        for (std::uint32_t i = 1; i < count; ++i) {
            if (t <= keys[i].t) {
                const float span = keys[i].t - keys[i - 1].t;
                const float f = span > 0.0f ? (t - keys[i - 1].t) / span : 1.0f;
                return keys[i - 1].value + (keys[i].value - keys[i - 1].value) * f;
            }
        }
        return keys[count - 1].value;
    }
};

struct GradientKey {
    float t = 0.0f;
    glm::vec3 color{1.0f};  // linear
};

// Color over lifetime (linear RGB, may exceed 1 for HDR colors).
struct Gradient {
    std::array<GradientKey, kMaxCurveKeys> keys{};
    std::uint32_t count = 0;

    static Gradient constant(const glm::vec3& c) {
        Gradient g;
        g.keys[0] = {0.0f, c};
        g.count = 1;
        return g;
    }
    static Gradient from(std::initializer_list<GradientKey> list) {
        Gradient g;
        for (const GradientKey& k : list) {
            if (g.count == kMaxCurveKeys) break;
            g.keys[g.count++] = k;
        }
        std::sort(g.keys.begin(), g.keys.begin() + g.count,
                  [](const GradientKey& a, const GradientKey& b) { return a.t < b.t; });
        return g;
    }
    glm::vec3 evaluate(float t) const {
        if (count == 0) return glm::vec3(1.0f);
        if (!(t > keys[0].t)) return keys[0].color;
        for (std::uint32_t i = 1; i < count; ++i) {
            if (t <= keys[i].t) {
                const float span = keys[i].t - keys[i - 1].t;
                const float f = span > 0.0f ? (t - keys[i - 1].t) / span : 1.0f;
                return keys[i - 1].color + (keys[i].color - keys[i - 1].color) * f;
            }
        }
        return keys[count - 1].color;
    }
};

// kCurveSamples samples at t = i / (kCurveSamples - 1). The GPU interpolates linearly
// between samples, so keys closer than 1/31 apart are smoothed.
inline std::array<float, kCurveSamples> bake(const Curve& c, float fallback = 1.0f) {
    std::array<float, kCurveSamples> out{};
    for (std::uint32_t i = 0; i < kCurveSamples; ++i) {
        out[i] = c.evaluate(static_cast<float>(i) / static_cast<float>(kCurveSamples - 1), fallback);
    }
    return out;
}

// What the GPU computes from baked samples (the same formula as particle_common.slang).
inline float sample_baked(const std::array<float, kCurveSamples>& s, float t) {
    const float x = std::clamp(t, 0.0f, 1.0f) * static_cast<float>(kCurveSamples - 1);
    const auto i = std::min(static_cast<std::uint32_t>(x), kCurveSamples - 2);
    const float f = x - static_cast<float>(i);
    return s[i] + (s[i + 1] - s[i]) * f;
}

// ---- Emitter description -------------------------------------------------------------------
enum class EmitterShape : std::uint8_t {
    Point,   // the emitter's origin
    Sphere,  // radius; `thickness` 0 = surface only, 1 = whole volume; direction outward
    Hemisphere,  // upper half (+Y local) of the sphere
    Cone,    // apex at the origin, axis +Y local, half angle `angle`; base disk of `radius`
    Box,     // half extents; direction +Y local
    Disc,    // radius in the local XZ plane; direction +Y local
    // The surface of a mesh drawn by a mesh_renderer (the effect's own entity, an ancestor, or
    // the entity named by `emit_from`): area-weighted triangles, direction = surface normal.
    // Skinned meshes emit from this frame's posed vertices. See ShapeDesc::mesh_name.
    Mesh,
};

enum class RenderMode : std::uint8_t {
    Billboard,  // camera-facing quad, rotated by the particle's rotation
    Stretched,  // quad along the screen-space velocity (sparks, rain streaks)
    Ribbon,     // a trail through the emitter's past positions (magic trails); see RibbonDesc
};

// All three blend into the HDR scene color with one blend state (One, OneMinusSrcAlpha):
//   Additive: color * alpha is added (fire, sparks, glows; order independent, never sorted).
//   Alpha: straight alpha (smoke, dust); sorted back to front when `sort` is on.
//   Premultiplied: the texture's color is premultiplied; color adds, alpha occludes.
enum class BlendMode : std::uint8_t { Additive, Alpha, Premultiplied };

enum class LightingMode : std::uint8_t {
    Unlit,  // color = curve color x texture x emissive
    Lit,    // albedo lit by the sun (cascaded shadows), sky (IBL) and punctual lights
};

enum class CollisionMode : std::uint8_t {
    None,
    Depth,     // screen-space collision with the scene depth buffer (on-screen particles only)
    HeightMap, // the top-down occlusion map around the camera (rain, snow: roofs and ground,
               // also off screen)
};

// Built-in textures, generated at renderer init (ParticleTextures.h). Each is a layer of
// one texture array; flipbooks pack their frames in a grid inside the layer.
enum class BuiltinTexture : std::uint8_t {
    SoftCircle,  // round soft sprite (1x1)
    Smoke,       // smoke puff flipbook (4x4, 16 frames of 256^2, evolving)
    Fire,        // flame flipbook (4x4, 16 frames of 256^2, looping)
    Spark,       // bright core with falloff, for stretched sparks (1x1)
    RainStreak,  // thin vertical streak (1x1)
    Snowflake,   // soft six-armed flake (1x1)
    MagicGlow,   // glow with a bright core and soft halo (1x1)
    MagicStar,   // four-pointed star sparkle (1x1)
    Trail,       // ribbon cross-section: soft across, constant along (1x1)
    Count,
};

// A texture from the game folder (PNG or KTX2), decoded when the effect file loads
// (fx::load_effect). Uploaded into the particle system's custom texture array at the scene
// commit; a hot-reloaded file gives the effect a new version. RGBA8, sRGB color, top row first.
struct TextureImage {
    std::string path;  // game-relative, as the effect file wrote it
    std::uint32_t width = 0, height = 0;
    std::vector<std::uint8_t> rgba;  // width * height * 4
};

struct FlipbookDesc {
    std::uint32_t columns = 1;
    std::uint32_t rows = 1;
    std::uint32_t frame_count = 1;  // <= columns * rows; frames run row by row
    // Frames per second; 0 = the whole flipbook plays once over the particle's lifetime.
    float frame_rate = 0.0f;
    bool random_start = false;  // each particle starts at a random frame (looping playback)
    bool blend_frames = true;   // cross-fade between consecutive frames
};

struct BurstDesc {
    float time = 0.0f;          // seconds after the effect starts playing
    std::uint32_t count = 10;
    std::uint32_t cycles = 1;   // repetitions (0 = every `interval` forever)
    float interval = 1.0f;      // seconds between repetitions
};

struct SpawnDesc {
    float rate = 10.0f;      // particles per second while playing
    std::vector<BurstDesc> bursts;  // load time only (the CPU copy is not touched per frame)
    float duration = 5.0f;   // seconds of one cycle (bursts and rate)
    bool loop = true;        // repeat the cycle; false = one-shot (rate stops after duration)
    float start_delay = 0.0f;
    // Most particles of this emitter alive at once, per effect instance. Spawns past it are
    // dropped. The sum over active emitters is limited by the global pool (ParticleSystem).
    std::uint32_t max_particles = 1000;
};

struct ShapeDesc {
    EmitterShape type = EmitterShape::Point;
    float radius = 0.5f;
    float thickness = 1.0f;          // sphere/hemisphere/disc: 0 surface .. 1 volume
    float angle_degrees = 25.0f;     // cone half angle
    glm::vec3 box_half_extents{0.5f};
    glm::vec3 offset{0.0f};          // local
    // Mesh: the glTF mesh to emit from (empty = what the mesh_renderer draws), and how far
    // above the surface particles start (m, along the normal).
    std::string mesh_name;
    float normal_offset = 0.01f;
};

struct MotionDesc {
    float lifetime_min = 1.0f, lifetime_max = 2.0f;  // seconds
    float speed_min = 1.0f, speed_max = 2.0f;        // m/s along the shape's direction
    glm::vec3 velocity{0.0f};        // extra constant start velocity (emitter local space)
    float inherit_velocity = 0.0f;   // fraction of the emitter's own velocity
    float gravity = 0.0f;            // multiples of 9.81 m/s^2 downward (negative rises)
    glm::vec3 acceleration{0.0f};    // world space, m/s^2 (buoyancy, constant forces)
    float drag = 0.0f;               // 1/s: velocity *= exp(-drag dt), toward the wind
    float wind = 0.0f;               // 0..1: how much the particle is carried by the wind
    // Curl-noise turbulence: a divergence-free velocity field (swirls, no clumping).
    float turbulence = 0.0f;           // m/s^2
    float turbulence_frequency = 1.0f; // 1/m
    float turbulence_speed = 0.5f;     // how fast the field evolves (1/s)
};

struct AppearanceDesc {
    float size_min = 0.1f, size_max = 0.2f;       // start diameter (m)
    float rotation_min = 0.0f, rotation_max = 360.0f;     // degrees
    float spin_min = 0.0f, spin_max = 0.0f;               // degrees per second
    Gradient color = Gradient::constant(glm::vec3(1.0f));  // over lifetime (linear)
    Curve opacity = Curve::constant(1.0f);
    Curve size = Curve::constant(1.0f);       // multiplier on the start size
    Curve rotation = Curve::constant(0.0f);   // extra angle (degrees) over lifetime
    Curve emissive = Curve::constant(1.0f);   // multiplier on `emissive_intensity` / `emission`
    float emissive_intensity = 1.0f;  // unlit: color scale (HDR values > 1 feed bloom)
    float emission = 0.0f;            // lit: self-emission (x color) added to the lighting
    float color_variation = 0.0f;     // 0..1: random brightness spread per particle
};

struct RibbonDesc {
    float points_per_second = 60.0f;  // trail samples added while the emitter moves
    float width = 0.1f;               // m, multiplied by the size curve over the point's age
    float lifetime = 0.5f;            // seconds a trail point lives (trail length in time)
    float min_distance = 0.01f;       // no new point while the emitter moved less than this
};

struct RenderDesc {
    RenderMode mode = RenderMode::Billboard;
    BlendMode blend = BlendMode::Additive;
    BuiltinTexture texture = BuiltinTexture::SoftCircle;
    // A custom texture (flipbook atlas) from the game folder replaces `texture` when set; its
    // grid is `flipbook` (columns, rows, frames, frame_rate). Null after a failed load (the
    // built-in texture is drawn and the loader reported the error).
    std::shared_ptr<const TextureImage> custom_texture;
    FlipbookDesc flipbook;
    float stretch = 0.05f;       // Stretched: extra length per m/s of screen-space velocity (s)
    float soft_fade = 0.3f;      // m: fade against scene depth (soft particles); 0 = off
    float camera_fade = 0.3f;    // m: fade near the camera
    LightingMode lighting = LightingMode::Unlit;
    float lit_wrap = 0.5f;       // lit: 0 hard terminator .. 1 fully wrapped (soft volumes)
    float lit_translucency = 0.3f;  // lit: forward scattering toward the sun
    float distortion = 0.0f;     // heat haze strength (screen offset in % of the screen)
    bool sort = true;            // Alpha / Premultiplied: back-to-front within the emitter
    std::uint32_t draw_order = 0;  // among the emitters of one effect: lower draws first
};

struct CollisionDesc {
    CollisionMode mode = CollisionMode::None;
    float bounce = 0.3f;    // restitution along the surface normal
    float friction = 0.2f;  // fraction of tangential velocity lost per hit
    bool kill = false;      // die on the first hit (rain)
    // Spawn particles of emitter `splash_emitter` (index in the same effect, its own rate
    // usually 0) at the hit point: `splash_count` each hit.
    std::int32_t splash_emitter = -1;
    std::uint32_t splash_count = 1;
    // Also collide with the simple physics shapes near the camera (spheres, boxes, capsules
    // of rigid bodies and characters; RenderWorld::effect_colliders), any mode. Bounce,
    // friction, kill and the splash emitter apply as for the depth buffer.
    bool shapes = false;
};

// A simple physics shape particles collide with (RenderWorld::effect_colliders), world space.
// 64 bytes, mirrored in particle_common.slang (ColliderShape).
enum class ColliderType : std::uint32_t { Sphere = 0, Box = 1, Capsule = 2 };
struct ColliderShape {
    glm::vec3 position{0.0f};
    ColliderType type = ColliderType::Sphere;
    glm::vec4 rotation{0.0f, 0.0f, 0.0f, 1.0f};  // quaternion xyzw (box, capsule axis = local Y)
    glm::vec3 size{0.5f};  // box: half extents; sphere: x radius; capsule: x radius, y half segment length
    float bound = 0.5f;    // bounding sphere radius
    glm::vec3 velocity{0.0f};  // m/s (bounces off moving bodies)
    float pad = 0.0f;
};
static_assert(sizeof(ColliderShape) == 64);
inline constexpr std::size_t kMaxColliderShapes = 64;  // per frame (fixed budget)

// Picks the `budget` shapes nearest to `center` (by the distance to their bounding sphere)
// among `candidates`, within `radius`, into `out` (capacity >= budget). Returns how many.
// Partial selection in place on `candidates` (no allocation). The session's per-frame export.
inline std::size_t select_colliders(ColliderShape* candidates, std::size_t count, const glm::vec3& center, float radius,
                                    std::size_t budget, ColliderShape* out) {
    auto distance = [&](const ColliderShape& s) { return glm::length(s.position - center) - s.bound; };
    std::size_t n = 0;
    for (std::size_t i = 0; i < count; ++i) {
        if (distance(candidates[i]) <= radius) candidates[n++] = candidates[i];
    }
    const std::size_t k = std::min(n, budget);
    std::partial_sort(candidates, candidates + k, candidates + n,
                      [&](const ColliderShape& a, const ColliderShape& b) { return distance(a) < distance(b); });
    std::copy(candidates, candidates + k, out);
    return k;
}

// Weather: a volume that follows the camera. Particles spawn at its top (at the shape's
// random XZ position inside the box) and wrap around horizontally when the camera moves,
// so the density around the viewer stays constant. Roofs are handled with
// CollisionMode::HeightMap (particles die where they meet the top-down occlusion map).
struct CameraVolumeDesc {
    bool enabled = false;
    glm::vec3 half_extents{12.0f, 8.0f, 12.0f};  // around the camera
    float height_offset = 4.0f;                   // volume centre above the camera (m)
};

// A light the effect carries (fire). Added to the frame's punctual lights (the renderer
// has a fixed number of light slots: nearest effects first).
struct LightDesc {
    bool enabled = false;
    glm::vec3 color{1.0f, 0.55f, 0.25f};
    float intensity = 20.0f;  // candela
    float radius = 6.0f;      // range (m)
    float flicker = 0.25f;    // 0..1 intensity variation
    float flicker_speed = 8.0f;
    glm::vec3 offset{0.0f, 0.4f, 0.0f};  // emitter local
};

struct EmitterDesc {
    std::string name;
    ShapeDesc shape;
    SpawnDesc spawn;
    MotionDesc motion;
    AppearanceDesc appearance;
    RenderDesc render;
    RibbonDesc ribbon;      // RenderMode::Ribbon only
    CollisionDesc collision;
    CameraVolumeDesc camera_volume;
    // Local space (orb cores, sparkles around a moving object): live particles follow the
    // instance transform every frame - translation, rotation and scale (fx::local_space_follow).
    // Positions and velocities are carried by the full transform; sizes are multiplied by the
    // instance's largest axis scale at spawn (as for every emitter) and then follow changes of
    // that scale. World-space emitters (the default) leave particles where they spawned.
    bool local_space = false;
};

struct EffectDesc {
    std::string name;
    std::vector<EmitterDesc> emitters;  // at most kMaxEmittersPerEffect
    LightDesc light;
};

inline constexpr std::size_t kMaxEmittersPerEffect = 8;

// ---- Per-frame instances (RenderWorld::effects) -----------------------------------------------
// Index of an effect in SceneRenderAssets::effects (the asset handle, like RenderModelId).
using EffectId = std::uint32_t;
inline constexpr EffectId kInvalidEffect = ~0u;

// ---- Pure helpers (CPU spawn accounting; mirrored by the GPU where noted) ---------------------

// Seconds after which a non-looping effect has no particles left (its last spawn plus the
// longest lifetime); infinity for looping effects. The scene runtime removes finished
// one-shot instances with this (no GPU readback needed).
inline float effect_total_duration(const EffectDesc& e) {
    float t = 0.0f;
    for (const EmitterDesc& em : e.emitters) {
        if (em.spawn.loop) return std::numeric_limits<float>::infinity();
        float last = em.spawn.rate > 0.0f ? em.spawn.duration : 0.0f;
        for (const BurstDesc& b : em.spawn.bursts) {
            if (b.cycles == 0) return std::numeric_limits<float>::infinity();
            last = std::max(last, b.time + b.interval * static_cast<float>(b.cycles - 1));
        }
        const float life = em.render.mode == RenderMode::Ribbon ? em.ribbon.lifetime : em.motion.lifetime_max;
        t = std::max(t, em.spawn.start_delay + last + life);
    }
    return t;
}

// Spawn bookkeeping of one emitter of one instance. Deterministic: the same dt sequence
// gives the same counts.
struct SpawnState {
    float time = 0.0f;         // seconds since the instance started playing
    float fraction = 0.0f;     // carried-over fractional particle of the rate
    std::uint64_t spawned = 0;  // particles requested so far (random seed base)
};

// Particles to spawn this frame: rate x dt x rate_scale (with the fraction carried) plus
// the bursts whose time falls in (time, time + dt], plus `extra` (Lua burst requests).
// Advances `s`. `playing` false: nothing from the rate or bursts (the clock still runs).
inline std::uint32_t advance_spawn(const SpawnDesc& d, SpawnState& s, float dt, float rate_scale, bool playing,
                                   std::uint32_t extra = 0) {
    dt = std::max(dt, 0.0f);
    const float t0 = s.time - d.start_delay;
    const float t1 = t0 + dt;
    s.time += dt;
    std::uint64_t n = extra;
    if (playing && t1 > 0.0f) {
        // Rate: active during [0, duration) of the first cycle, or always when looping.
        const float from = std::max(t0, 0.0f);
        const float to = d.loop ? t1 : std::min(t1, d.duration);
        if (to > from && d.rate > 0.0f && rate_scale > 0.0f) {
            const float exact = d.rate * rate_scale * (to - from) + s.fraction;
            const float whole = std::floor(exact);
            s.fraction = exact - whole;
            n += static_cast<std::uint64_t>(whole);
        }
        // Bursts: events at b.time + k * interval (k < cycles), repeated every `duration`
        // when looping; an event counts in the frame whose [t0, t1) contains it.
        const float period = d.loop && d.duration > 0.0f ? d.duration : 0.0f;
        for (const BurstDesc& b : d.bursts) {
            const std::uint32_t reps = b.cycles == 0 ? std::numeric_limits<std::uint32_t>::max() : b.cycles;
            const float interval = std::max(b.interval, 1e-3f);
            const float c_first = period > 0.0f ? std::floor(std::max(t0, 0.0f) / period) : 0.0f;
            const float c_last = period > 0.0f ? std::floor(t1 / period) : 0.0f;
            for (float c = c_first; c <= c_last; c += 1.0f) {
                const float base = c * period + b.time;
                const float k_first = std::max(0.0f, std::ceil((t0 - base) / interval));
                for (std::uint32_t i = 0; i < 4096; ++i) {
                    const float k = k_first + static_cast<float>(i);
                    if (k >= static_cast<float>(reps)) break;
                    const float te = base + k * interval;
                    if (te >= t1 || (period > 0.0f && te >= (c + 1.0f) * period)) break;
                    if (te >= t0) n += b.count;
                }
            }
        }
    }
    n = std::min<std::uint64_t>(n, 1u << 20);
    s.spawned += n;
    return static_cast<std::uint32_t>(n);
}

// Flipbook frame of a particle: the two frames to blend and the weight of the second.
struct FlipbookFrame {
    std::uint32_t frame0 = 0;
    std::uint32_t frame1 = 0;
    float blend = 0.0f;
};

// Same math as particle_render.slang (flipbookFrame). `age01` = normalized age,
// `start` = random start in [0, 1) (used when random_start is on).
inline FlipbookFrame flipbook_frame(const FlipbookDesc& f, float age_seconds, float age01, float start) {
    FlipbookFrame out;
    const std::uint32_t n = std::max(1u, std::min(f.frame_count, f.columns * f.rows));
    if (n == 1) return out;
    const float nf = static_cast<float>(n);
    float x = 0.0f;
    bool loop = true;
    if (f.frame_rate > 0.0f) {
        x = age_seconds * f.frame_rate;
    } else {
        // Over the lifetime: frame 0 at birth, the last frame at death (no wrap).
        x = std::clamp(age01, 0.0f, 1.0f) * (nf - 1.0f);
        loop = false;
    }
    if (f.random_start) {
        x += std::floor(start * nf);
        loop = true;
    }
    if (loop) {
        x = std::fmod(x, nf);
        if (x < 0.0f) x += nf;
    }
    const float base = std::floor(x);
    out.frame0 = static_cast<std::uint32_t>(base) % n;
    out.frame1 = loop ? (out.frame0 + 1) % n : std::min(out.frame0 + 1, n - 1);
    out.blend = f.blend_frames ? x - base : 0.0f;
    return out;
}

// UV rectangle (offset, scale) of a flipbook frame inside the texture layer; v down.
inline glm::vec4 flipbook_rect(const FlipbookDesc& f, std::uint32_t frame) {
    const std::uint32_t cols = std::max(1u, f.columns), rows = std::max(1u, f.rows);
    const float sx = 1.0f / static_cast<float>(cols), sy = 1.0f / static_cast<float>(rows);
    return {static_cast<float>(frame % cols) * sx, static_cast<float>((frame / cols) % rows) * sy, sx, sy};
}

// How a local-space emitter's live particles move from one frame to the next: `transform`
// maps last frame's world position to this frame's (current * inverse(previous)) and applies
// to velocities with w = 0; `size_ratio` multiplies particle sizes (ratio of the largest axis
// scales). A degenerate previous transform (zero scale) falls back to following the
// translation only.
struct LocalFollow {
    glm::mat4 transform{1.0f};
    float size_ratio = 1.0f;
};

inline float largest_axis_scale(const glm::mat4& m) {
    return std::max({glm::length(glm::vec3(m[0])), glm::length(glm::vec3(m[1])), glm::length(glm::vec3(m[2])),
                     1e-4f});
}

inline LocalFollow local_space_follow(const glm::mat4& previous, const glm::mat4& current) {
    LocalFollow f;
    const float det = glm::determinant(glm::mat3(previous));
    if (std::abs(det) > 1e-9f) {
        f.transform = current * glm::inverse(previous);
        f.size_ratio = largest_axis_scale(current) / largest_axis_scale(previous);
    } else {
        f.transform[3] = glm::vec4(glm::vec3(current[3]) - glm::vec3(previous[3]), 1.0f);
    }
    return f;
}

// Splits a pool of `pool` particles among emitter instances that ask for `requested[i]`.
// Every request is granted when they fit; otherwise each gets a share proportional to its
// request (rounded down, at least min(request, 1)). Writes the draw-list offset and size
// of each, returns the total granted (<= pool).
inline std::uint32_t allocate_budgets(const std::uint32_t* requested, std::size_t count, std::uint32_t pool,
                                      std::uint32_t* out_offset, std::uint32_t* out_budget) {
    std::uint64_t total = 0;
    for (std::size_t i = 0; i < count; ++i) total += requested[i];
    std::uint32_t offset = 0;
    for (std::size_t i = 0; i < count; ++i) {
        std::uint32_t b = requested[i];
        if (total > pool) {
            b = static_cast<std::uint32_t>(std::uint64_t{requested[i]} * pool / total);
            if (b == 0 && requested[i] > 0) b = 1;
        }
        b = std::min(b, pool - offset);
        out_offset[i] = offset;
        out_budget[i] = b;
        offset += b;
    }
    return offset;
}

}  // namespace engine::fx
