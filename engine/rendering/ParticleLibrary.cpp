#include "rendering/ParticleLibrary.h"

#include <array>

namespace engine::fx {
namespace {

EffectDesc fire() {
    EffectDesc e;
    e.name = "fire";
    {
        EmitterDesc f;
        f.name = "flames";
        f.shape.type = EmitterShape::Disc;
        f.shape.radius = 0.2f;
        f.spawn.rate = 70.0f;
        f.spawn.max_particles = 220;
        f.motion.lifetime_min = 0.6f;
        f.motion.lifetime_max = 0.95f;
        f.motion.speed_min = 0.3f;
        f.motion.speed_max = 0.6f;
        f.motion.acceleration = {0.0f, 1.6f, 0.0f};  // buoyancy
        f.motion.drag = 0.8f;
        f.motion.turbulence = 1.2f;
        f.motion.turbulence_frequency = 2.0f;
        f.motion.turbulence_speed = 1.5f;
        f.appearance.size_min = 0.6f;
        f.appearance.size_max = 0.85f;
        f.appearance.rotation_min = -12.0f;
        f.appearance.rotation_max = 12.0f;
        f.appearance.size = Curve::from({{0.0f, 0.7f}, {0.3f, 1.0f}, {1.0f, 0.55f}});
        f.appearance.color = Gradient::from({{0.0f, {1.0f, 0.78f, 0.5f}}, {0.5f, {1.0f, 0.45f, 0.16f}},
                                             {1.0f, {0.55f, 0.12f, 0.04f}}});
        f.appearance.opacity = Curve::from({{0.0f, 0.0f}, {0.15f, 0.75f}, {0.6f, 0.6f}, {1.0f, 0.0f}});
        f.appearance.emissive_intensity = 3.5f;
        f.appearance.emissive = Curve::from({{0.0f, 1.2f}, {1.0f, 0.5f}});
        f.render.texture = BuiltinTexture::Fire;
        f.render.flipbook.frame_rate = 18.0f;
        f.render.flipbook.random_start = true;
        f.render.blend = BlendMode::Additive;
        f.render.soft_fade = 0.2f;
        f.render.draw_order = 1;
        e.emitters.push_back(f);
    }
    {
        // A soft glow at the base that ties the flames together.
        EmitterDesc g;
        g.name = "glow";
        g.shape.type = EmitterShape::Disc;
        g.shape.radius = 0.1f;
        g.shape.offset = {0.0f, 0.2f, 0.0f};
        g.spawn.rate = 12.0f;
        g.spawn.max_particles = 24;
        g.motion.lifetime_min = 0.4f;
        g.motion.lifetime_max = 0.6f;
        g.motion.speed_min = 0.05f;
        g.motion.speed_max = 0.15f;
        g.appearance.size_min = 0.9f;
        g.appearance.size_max = 1.1f;
        g.appearance.color = Gradient::constant({1.0f, 0.42f, 0.12f});
        g.appearance.opacity = Curve::from({{0.0f, 0.0f}, {0.3f, 0.35f}, {1.0f, 0.0f}});
        g.appearance.emissive_intensity = 1.5f;
        g.render.texture = BuiltinTexture::MagicGlow;
        g.render.soft_fade = 0.3f;
        g.render.draw_order = 0;
        e.emitters.push_back(g);
    }
    {
        EmitterDesc m;
        m.name = "embers";
        m.shape.type = EmitterShape::Disc;
        m.shape.radius = 0.15f;
        m.spawn.rate = 7.0f;
        m.spawn.max_particles = 80;
        m.motion.lifetime_min = 1.2f;
        m.motion.lifetime_max = 2.4f;
        m.motion.speed_min = 0.6f;
        m.motion.speed_max = 1.4f;
        m.motion.acceleration = {0.0f, 0.6f, 0.0f};
        m.motion.drag = 0.6f;
        m.motion.wind = 0.6f;
        m.motion.turbulence = 3.0f;
        m.motion.turbulence_frequency = 1.6f;
        m.appearance.size_min = 0.012f;
        m.appearance.size_max = 0.022f;
        m.appearance.color = Gradient::from({{0.0f, {1.0f, 0.7f, 0.3f}}, {1.0f, {1.0f, 0.3f, 0.08f}}});
        m.appearance.opacity = Curve::from({{0.0f, 1.0f}, {0.7f, 0.9f}, {1.0f, 0.0f}});
        m.appearance.emissive_intensity = 14.0f;
        m.render.mode = RenderMode::Stretched;
        m.render.stretch = 0.03f;
        m.render.texture = BuiltinTexture::Spark;
        m.render.soft_fade = 0.0f;
        m.render.draw_order = 2;
        e.emitters.push_back(m);
    }
    {
        EmitterDesc s;
        s.name = "smoke";
        s.shape.type = EmitterShape::Disc;
        s.shape.radius = 0.12f;
        s.shape.offset = {0.0f, 0.65f, 0.0f};
        s.spawn.rate = 7.0f;
        s.spawn.max_particles = 120;
        s.motion.lifetime_min = 2.8f;
        s.motion.lifetime_max = 4.0f;
        s.motion.speed_min = 0.5f;
        s.motion.speed_max = 0.8f;
        s.motion.acceleration = {0.0f, 0.25f, 0.0f};
        s.motion.drag = 0.35f;
        s.motion.wind = 0.8f;
        s.motion.turbulence = 0.5f;
        s.motion.turbulence_frequency = 0.8f;
        s.appearance.size_min = 0.35f;
        s.appearance.size_max = 0.55f;
        s.appearance.spin_min = -25.0f;
        s.appearance.spin_max = 25.0f;
        s.appearance.size = Curve::from({{0.0f, 0.8f}, {1.0f, 3.2f}});
        s.appearance.color = Gradient::constant({0.14f, 0.13f, 0.12f});
        s.appearance.opacity = Curve::from({{0.0f, 0.0f}, {0.25f, 0.32f}, {0.6f, 0.18f}, {1.0f, 0.0f}});
        s.render.texture = BuiltinTexture::Smoke;
        s.render.blend = BlendMode::Alpha;
        s.render.lighting = LightingMode::Lit;
        s.render.lit_wrap = 0.6f;
        s.render.lit_translucency = 0.3f;
        s.render.soft_fade = 0.5f;
        s.render.draw_order = 0;
        e.emitters.push_back(s);
    }
    {
        EmitterDesc h;
        h.name = "heat haze";
        h.shape.type = EmitterShape::Disc;
        h.shape.radius = 0.15f;
        h.shape.offset = {0.0f, 0.45f, 0.0f};
        h.spawn.rate = 10.0f;
        h.spawn.max_particles = 40;
        h.motion.lifetime_min = 0.8f;
        h.motion.lifetime_max = 1.2f;
        h.motion.speed_min = 0.7f;
        h.motion.speed_max = 1.0f;
        h.appearance.size_min = 0.5f;
        h.appearance.size_max = 0.7f;
        h.appearance.opacity = Curve::from({{0.0f, 0.0f}, {0.3f, 0.7f}, {1.0f, 0.0f}});
        h.render.texture = BuiltinTexture::Smoke;
        h.render.distortion = 1.2f;
        h.render.soft_fade = 0.3f;
        e.emitters.push_back(h);
    }
    e.light.enabled = true;
    e.light.color = {1.0f, 0.5f, 0.2f};
    e.light.intensity = 25.0f;
    e.light.radius = 7.0f;
    e.light.flicker = 0.3f;
    e.light.flicker_speed = 11.0f;
    e.light.offset = {0.0f, 0.45f, 0.0f};
    return e;
}

EffectDesc smoke() {
    EffectDesc e;
    e.name = "smoke";
    EmitterDesc s;
    s.name = "smoke";
    s.shape.type = EmitterShape::Disc;
    s.shape.radius = 0.3f;
    s.spawn.rate = 10.0f;
    s.spawn.max_particles = 200;
    s.motion.lifetime_min = 5.0f;
    s.motion.lifetime_max = 7.0f;
    s.motion.speed_min = 0.4f;
    s.motion.speed_max = 0.7f;
    s.motion.acceleration = {0.0f, 0.2f, 0.0f};
    s.motion.drag = 0.25f;
    s.motion.wind = 1.0f;
    s.motion.turbulence = 0.45f;
    s.motion.turbulence_frequency = 0.5f;
    s.motion.turbulence_speed = 0.3f;
    s.appearance.size_min = 0.6f;
    s.appearance.size_max = 0.9f;
    s.appearance.spin_min = -20.0f;
    s.appearance.spin_max = 20.0f;
    s.appearance.size = Curve::from({{0.0f, 0.7f}, {1.0f, 3.5f}});
    s.appearance.color = Gradient::constant({0.38f, 0.38f, 0.4f});
    s.appearance.opacity = Curve::from({{0.0f, 0.0f}, {0.12f, 0.42f}, {0.6f, 0.22f}, {1.0f, 0.0f}});
    s.render.texture = BuiltinTexture::Smoke;
    s.render.blend = BlendMode::Alpha;
    s.render.lighting = LightingMode::Lit;
    s.render.lit_wrap = 0.6f;
    s.render.lit_translucency = 0.4f;
    s.render.soft_fade = 0.6f;
    e.emitters.push_back(s);
    return e;
}

EffectDesc rain() {
    EffectDesc e;
    e.name = "rain";
    {
        EmitterDesc r;
        r.name = "drops";
        r.camera_volume.enabled = true;
        r.camera_volume.half_extents = {14.0f, 8.0f, 14.0f};
        r.camera_volume.height_offset = 4.0f;
        r.spawn.rate = 7000.0f;
        r.spawn.max_particles = 20000;
        r.motion.lifetime_min = 2.0f;
        r.motion.lifetime_max = 2.4f;
        r.motion.speed_min = 0.0f;
        r.motion.speed_max = 0.4f;
        r.motion.velocity = {0.0f, -9.0f, 0.0f};
        r.motion.wind = 1.0f;
        r.appearance.size_min = 0.022f;
        r.appearance.size_max = 0.03f;
        r.appearance.color = Gradient::constant({0.85f, 0.9f, 1.0f});
        r.appearance.opacity = Curve::from({{0.0f, 0.0f}, {0.05f, 0.6f}, {1.0f, 0.6f}});
        r.render.mode = RenderMode::Stretched;
        r.render.stretch = 0.045f;
        r.render.texture = BuiltinTexture::RainStreak;
        r.render.blend = BlendMode::Additive;
        r.render.lighting = LightingMode::Lit;
        r.render.lit_wrap = 1.0f;
        r.render.soft_fade = 0.1f;
        r.render.camera_fade = 0.5f;
        r.collision.mode = CollisionMode::HeightMap;
        r.collision.kill = true;
        r.collision.splash_emitter = 1;
        r.collision.splash_count = 2;
        e.emitters.push_back(r);
    }
    {
        EmitterDesc s;
        s.name = "splashes";
        s.spawn.rate = 0.0f;
        s.spawn.max_particles = 8000;
        s.shape.type = EmitterShape::Cone;
        s.shape.angle_degrees = 35.0f;
        s.shape.radius = 0.02f;
        s.motion.lifetime_min = 0.12f;
        s.motion.lifetime_max = 0.25f;
        s.motion.speed_min = 0.8f;
        s.motion.speed_max = 1.6f;
        s.motion.gravity = 1.0f;
        s.appearance.size_min = 0.012f;
        s.appearance.size_max = 0.02f;
        s.appearance.color = Gradient::constant({0.85f, 0.9f, 1.0f});
        s.appearance.opacity = Curve::from({{0.0f, 0.9f}, {1.0f, 0.0f}});
        s.render.mode = RenderMode::Stretched;
        s.render.stretch = 0.03f;
        s.render.texture = BuiltinTexture::Spark;
        s.render.blend = BlendMode::Additive;
        s.render.lighting = LightingMode::Lit;
        s.render.lit_wrap = 1.0f;
        s.render.soft_fade = 0.0f;
        e.emitters.push_back(s);
    }
    return e;
}

EffectDesc snow() {
    EffectDesc e;
    e.name = "snow";
    EmitterDesc s;
    s.name = "flakes";
    s.camera_volume.enabled = true;
    s.camera_volume.half_extents = {12.0f, 7.0f, 12.0f};
    s.camera_volume.height_offset = 3.0f;
    s.spawn.rate = 1500.0f;
    s.spawn.max_particles = 14000;
    s.motion.lifetime_min = 7.0f;
    s.motion.lifetime_max = 9.0f;
    s.motion.velocity = {0.0f, -0.9f, 0.0f};
    s.motion.speed_min = 0.0f;
    s.motion.speed_max = 0.2f;
    s.motion.wind = 1.0f;
    s.motion.turbulence = 0.6f;
    s.motion.turbulence_frequency = 0.6f;
    s.motion.turbulence_speed = 0.4f;
    s.appearance.size_min = 0.045f;
    s.appearance.size_max = 0.075f;
    s.appearance.emission = 0.5f;  // reads white in shade too
    s.appearance.spin_min = -90.0f;
    s.appearance.spin_max = 90.0f;
    s.appearance.color = Gradient::constant({0.9f, 0.92f, 0.95f});
    s.appearance.opacity = Curve::from({{0.0f, 0.0f}, {0.05f, 0.9f}, {0.85f, 0.9f}, {1.0f, 0.0f}});
    s.render.texture = BuiltinTexture::Snowflake;
    s.render.blend = BlendMode::Alpha;
    s.render.sort = false;
    s.render.lighting = LightingMode::Lit;
    s.render.lit_wrap = 1.0f;
    s.render.soft_fade = 0.05f;
    s.render.camera_fade = 0.4f;
    s.collision.mode = CollisionMode::HeightMap;
    s.collision.bounce = 0.0f;
    s.collision.friction = 1.0f;
    e.emitters.push_back(s);
    return e;
}

EffectDesc sparks() {
    EffectDesc e;
    e.name = "sparks";
    EmitterDesc s;
    s.name = "sparks";
    s.shape.type = EmitterShape::Hemisphere;
    s.shape.radius = 0.03f;
    s.spawn.rate = 0.0f;
    s.spawn.bursts = {BurstDesc{0.0f, 60, 0, 0.9f}};
    s.spawn.duration = 0.9f;
    s.spawn.max_particles = 600;
    s.motion.lifetime_min = 0.6f;
    s.motion.lifetime_max = 1.3f;
    s.motion.speed_min = 2.5f;
    s.motion.speed_max = 5.5f;
    s.motion.gravity = 1.0f;
    s.motion.drag = 0.6f;
    s.appearance.size_min = 0.01f;
    s.appearance.size_max = 0.018f;
    s.appearance.color = Gradient::from({{0.0f, {1.0f, 0.8f, 0.45f}}, {1.0f, {1.0f, 0.35f, 0.08f}}});
    s.appearance.opacity = Curve::from({{0.0f, 1.0f}, {0.6f, 1.0f}, {1.0f, 0.0f}});
    s.appearance.emissive_intensity = 16.0f;
    s.appearance.emissive = Curve::from({{0.0f, 1.0f}, {1.0f, 0.3f}});
    s.render.mode = RenderMode::Stretched;
    s.render.stretch = 0.035f;
    s.render.texture = BuiltinTexture::Spark;
    s.render.soft_fade = 0.0f;
    s.collision.mode = CollisionMode::Depth;
    s.collision.bounce = 0.35f;
    s.collision.friction = 0.3f;
    e.emitters.push_back(s);
    return e;
}

EffectDesc dust_motes() {
    EffectDesc e;
    e.name = "dust_motes";
    EmitterDesc d;
    d.name = "motes";
    d.shape.type = EmitterShape::Box;
    d.shape.box_half_extents = {4.0f, 2.5f, 4.0f};
    d.spawn.rate = 200.0f;
    d.spawn.max_particles = 2500;
    d.motion.lifetime_min = 7.0f;
    d.motion.lifetime_max = 11.0f;
    d.motion.speed_min = 0.0f;
    d.motion.speed_max = 0.04f;
    d.motion.drag = 0.5f;
    d.motion.turbulence = 0.06f;
    d.motion.turbulence_frequency = 0.4f;
    d.motion.turbulence_speed = 0.15f;
    d.motion.wind = 0.2f;
    d.appearance.size_min = 0.012f;
    d.appearance.size_max = 0.022f;
    d.appearance.color = Gradient::constant({0.35f, 0.33f, 0.3f});  // sky light barely shows them
    d.appearance.opacity = Curve::from({{0.0f, 0.0f}, {0.2f, 0.9f}, {0.8f, 0.9f}, {1.0f, 0.0f}});
    d.render.texture = BuiltinTexture::SoftCircle;
    d.render.blend = BlendMode::Additive;
    d.render.lighting = LightingMode::Lit;
    d.render.lit_wrap = 1.0f;
    d.render.lit_translucency = 4.0f;  // glints when looking toward the sun
    d.render.soft_fade = 0.0f;
    d.render.camera_fade = 0.2f;
    e.emitters.push_back(d);
    return e;
}

EffectDesc magic_orb() {
    EffectDesc e;
    e.name = "magic_orb";
    {
        EmitterDesc c;
        c.name = "core";
        c.local_space = true;
        c.spawn.rate = 40.0f;
        c.spawn.max_particles = 40;
        c.motion.lifetime_min = 0.25f;
        c.motion.lifetime_max = 0.35f;
        c.motion.speed_min = c.motion.speed_max = 0.0f;
        c.appearance.size_min = 0.26f;
        c.appearance.size_max = 0.3f;
        c.appearance.size = Curve::from({{0.0f, 1.0f}, {1.0f, 0.7f}});
        c.appearance.color = Gradient::constant({0.15f, 0.4f, 1.0f});
        c.appearance.opacity = Curve::from({{0.0f, 0.8f}, {1.0f, 0.0f}});
        c.appearance.emissive_intensity = 3.0f;
        c.render.texture = BuiltinTexture::MagicGlow;
        c.render.soft_fade = 0.1f;
        c.render.draw_order = 2;
        e.emitters.push_back(c);
    }
    {
        EmitterDesc s;
        s.name = "sparkles";
        s.shape.type = EmitterShape::Sphere;
        s.shape.radius = 0.12f;
        s.spawn.rate = 45.0f;
        s.spawn.max_particles = 120;
        s.motion.lifetime_min = 0.5f;
        s.motion.lifetime_max = 0.9f;
        s.motion.speed_min = 0.2f;
        s.motion.speed_max = 0.5f;
        s.motion.inherit_velocity = 0.2f;
        s.motion.drag = 1.5f;
        s.motion.turbulence = 3.0f;
        s.motion.turbulence_frequency = 3.0f;
        s.motion.turbulence_speed = 1.0f;
        s.appearance.size_min = 0.035f;
        s.appearance.size_max = 0.065f;
        s.appearance.spin_min = -180.0f;
        s.appearance.spin_max = 180.0f;
        s.appearance.color = Gradient::from({{0.0f, {0.4f, 0.75f, 1.0f}}, {1.0f, {0.5f, 0.2f, 1.0f}}});
        s.appearance.opacity = Curve::from({{0.0f, 1.0f}, {1.0f, 0.0f}});
        s.appearance.emissive_intensity = 5.0f;
        s.render.texture = BuiltinTexture::MagicStar;
        s.render.soft_fade = 0.0f;
        s.render.draw_order = 3;
        e.emitters.push_back(s);
    }
    {
        EmitterDesc t;
        t.name = "trail";
        t.render.mode = RenderMode::Ribbon;
        t.ribbon.width = 0.12f;
        t.ribbon.lifetime = 0.45f;
        t.ribbon.points_per_second = 60.0f;
        t.appearance.size = Curve::from({{0.0f, 1.0f}, {1.0f, 0.15f}});
        t.appearance.color = Gradient::from({{0.0f, {0.2f, 0.45f, 1.0f}}, {1.0f, {0.45f, 0.15f, 1.0f}}});
        t.appearance.opacity = Curve::from({{0.0f, 0.8f}, {1.0f, 0.0f}});
        t.appearance.emissive_intensity = 2.0f;
        t.render.texture = BuiltinTexture::Trail;
        t.render.soft_fade = 0.0f;
        t.render.draw_order = 1;
        e.emitters.push_back(t);
    }
    e.light.enabled = true;
    e.light.color = {0.4f, 0.6f, 1.0f};
    e.light.intensity = 6.0f;
    e.light.radius = 4.0f;
    e.light.flicker = 0.1f;
    e.light.offset = {0.0f, 0.0f, 0.0f};
    return e;
}

EffectDesc magic_impact() {
    EffectDesc e;
    e.name = "magic_impact";
    {
        EmitterDesc f;
        f.name = "flash";
        f.spawn.rate = 0.0f;
        f.spawn.loop = false;
        f.spawn.duration = 0.1f;
        f.spawn.bursts = {BurstDesc{0.0f, 1, 1, 1.0f}};
        f.spawn.max_particles = 4;
        f.motion.lifetime_min = f.motion.lifetime_max = 0.3f;
        f.motion.speed_min = f.motion.speed_max = 0.0f;
        f.appearance.size_min = f.appearance.size_max = 1.3f;
        f.appearance.size = Curve::from({{0.0f, 0.3f}, {0.3f, 1.0f}, {1.0f, 1.2f}});
        f.appearance.color = Gradient::constant({0.25f, 0.5f, 1.0f});
        f.appearance.opacity = Curve::from({{0.0f, 1.0f}, {1.0f, 0.0f}});
        f.appearance.emissive_intensity = 4.0f;
        f.render.texture = BuiltinTexture::MagicGlow;
        f.render.soft_fade = 0.3f;
        e.emitters.push_back(f);
    }
    {
        EmitterDesc b;
        b.name = "burst";
        b.shape.type = EmitterShape::Sphere;
        b.shape.radius = 0.05f;
        b.spawn.rate = 0.0f;
        b.spawn.loop = false;
        b.spawn.duration = 0.1f;
        b.spawn.bursts = {BurstDesc{0.0f, 90, 1, 1.0f}};
        b.spawn.max_particles = 200;
        b.motion.lifetime_min = 0.4f;
        b.motion.lifetime_max = 0.8f;
        b.motion.speed_min = 3.0f;
        b.motion.speed_max = 6.5f;
        b.motion.drag = 3.0f;
        b.motion.gravity = 0.3f;
        b.appearance.size_min = 0.012f;
        b.appearance.size_max = 0.022f;
        b.appearance.color = Gradient::from({{0.0f, {0.7f, 0.85f, 1.0f}}, {1.0f, {0.6f, 0.3f, 1.0f}}});
        b.appearance.opacity = Curve::from({{0.0f, 1.0f}, {1.0f, 0.0f}});
        b.appearance.emissive_intensity = 12.0f;
        b.render.mode = RenderMode::Stretched;
        b.render.stretch = 0.04f;
        b.render.texture = BuiltinTexture::Spark;
        b.render.soft_fade = 0.0f;
        b.collision.mode = CollisionMode::Depth;
        b.collision.bounce = 0.3f;
        e.emitters.push_back(b);
    }
    {
        EmitterDesc m;
        m.name = "motes";
        m.shape.type = EmitterShape::Sphere;
        m.shape.radius = 0.15f;
        m.spawn.rate = 0.0f;
        m.spawn.loop = false;
        m.spawn.duration = 0.1f;
        m.spawn.bursts = {BurstDesc{0.0f, 30, 1, 1.0f}};
        m.spawn.max_particles = 60;
        m.motion.lifetime_min = 1.0f;
        m.motion.lifetime_max = 1.6f;
        m.motion.speed_min = 0.5f;
        m.motion.speed_max = 1.5f;
        m.motion.drag = 2.0f;
        m.motion.turbulence = 2.5f;
        m.motion.turbulence_frequency = 2.0f;
        m.motion.acceleration = {0.0f, 0.3f, 0.0f};
        m.appearance.size_min = 0.04f;
        m.appearance.size_max = 0.07f;
        m.appearance.spin_min = -120.0f;
        m.appearance.spin_max = 120.0f;
        m.appearance.color = Gradient::from({{0.0f, {0.6f, 0.85f, 1.0f}}, {1.0f, {0.7f, 0.4f, 1.0f}}});
        m.appearance.opacity = Curve::from({{0.0f, 1.0f}, {1.0f, 0.0f}});
        m.appearance.emissive_intensity = 8.0f;
        m.render.texture = BuiltinTexture::MagicStar;
        m.render.soft_fade = 0.0f;
        e.emitters.push_back(m);
    }
    return e;
}

// A breaking object (Phase 11): a lit dust cloud that billows out and settles, chips that fly,
// fall and bounce off the scene, and fine grit. Colours and sizes for stone; the wood variant
// below swaps the chips for splinters. One-shot, about 4 s. Effect scale = the object's size
// (1 = about a metre across).
struct FractureLook {
    glm::vec3 dust{0.36f, 0.34f, 0.31f};
    glm::vec3 chips{0.12f, 0.115f, 0.11f};
    float dust_opacity = 0.55f;
    std::uint32_t dust_count = 48;
    std::uint32_t chip_count = 70;
    bool splinters = false;
};

EffectDesc fracture_effect(const char* name, const FractureLook& look) {
    EffectDesc e;
    e.name = name;
    {
        EmitterDesc d;
        d.name = "dust";
        d.shape.type = EmitterShape::Sphere;
        d.shape.radius = 0.45f;
        d.shape.thickness = 1.0f;
        d.spawn.rate = 0.0f;
        d.spawn.loop = false;
        d.spawn.duration = 0.2f;
        d.spawn.bursts = {BurstDesc{0.0f, look.dust_count, 1, 1.0f}};
        d.spawn.max_particles = look.dust_count + 8;
        d.motion.lifetime_min = 2.6f;
        d.motion.lifetime_max = 4.2f;
        d.motion.speed_min = 0.6f;
        d.motion.speed_max = 2.0f;
        d.motion.drag = 1.8f;
        d.motion.gravity = 0.015f;  // heavy dust sinks slowly once it stops billowing
        d.motion.wind = 0.7f;
        d.motion.turbulence = 0.5f;
        d.motion.turbulence_frequency = 0.7f;
        d.motion.turbulence_speed = 0.3f;
        d.appearance.size_min = 0.55f;
        d.appearance.size_max = 1.0f;
        d.appearance.spin_min = -25.0f;
        d.appearance.spin_max = 25.0f;
        d.appearance.size = Curve::from({{0.0f, 0.5f}, {0.15f, 1.3f}, {1.0f, 2.8f}});
        d.appearance.color = Gradient::constant(look.dust);
        d.appearance.color_variation = 0.15f;
        d.appearance.opacity =
            Curve::from({{0.0f, 0.0f}, {0.04f, look.dust_opacity}, {0.35f, look.dust_opacity * 0.55f}, {1.0f, 0.0f}});
        d.render.texture = BuiltinTexture::Smoke;
        d.render.blend = BlendMode::Alpha;
        d.render.lighting = LightingMode::Lit;
        d.render.lit_wrap = 0.6f;
        d.render.lit_translucency = 0.35f;
        d.render.soft_fade = 0.5f;
        d.render.draw_order = 1;  // over the chips
        e.emitters.push_back(d);
    }
    {
        EmitterDesc c;
        c.name = look.splinters ? "splinters" : "chips";
        c.shape.type = EmitterShape::Sphere;
        c.shape.radius = 0.35f;
        c.shape.thickness = 1.0f;
        c.spawn.rate = 0.0f;
        c.spawn.loop = false;
        c.spawn.duration = 0.2f;
        c.spawn.bursts = {BurstDesc{0.0f, look.chip_count, 1, 1.0f}};
        c.spawn.max_particles = look.chip_count + 10;
        c.motion.lifetime_min = 1.4f;
        c.motion.lifetime_max = 2.4f;
        c.motion.speed_min = 2.0f;
        c.motion.speed_max = 5.0f;
        c.motion.velocity = {0.0f, 1.5f, 0.0f};  // thrown up a little before they fall
        c.motion.gravity = 1.0f;
        c.motion.drag = 0.3f;
        c.appearance.size_min = look.splinters ? 0.04f : 0.035f;
        c.appearance.size_max = look.splinters ? 0.08f : 0.08f;
        c.appearance.spin_min = -540.0f;
        c.appearance.spin_max = 540.0f;
        c.appearance.color = Gradient::constant(look.chips);
        c.appearance.color_variation = 0.35f;
        c.appearance.opacity = Curve::from({{0.0f, 1.0f}, {0.85f, 1.0f}, {1.0f, 0.0f}});
        c.render.mode = look.splinters ? RenderMode::Stretched : RenderMode::Billboard;
        c.render.stretch = 0.02f;
        c.render.texture = look.splinters ? BuiltinTexture::RainStreak : BuiltinTexture::SoftCircle;
        c.render.blend = BlendMode::Alpha;
        c.render.lighting = LightingMode::Lit;
        c.render.lit_wrap = 0.3f;
        c.render.lit_translucency = 0.0f;
        c.render.soft_fade = 0.0f;
        c.render.sort = false;  // small and opaque-looking: order does not show
        c.collision.mode = CollisionMode::Depth;
        c.collision.bounce = 0.25f;
        c.collision.friction = 0.6f;
        e.emitters.push_back(c);
    }
    {
        EmitterDesc g;
        g.name = "grit";
        g.shape.type = EmitterShape::Sphere;
        g.shape.radius = 0.3f;
        g.spawn.rate = 0.0f;
        g.spawn.loop = false;
        g.spawn.duration = 0.2f;
        g.spawn.bursts = {BurstDesc{0.0f, 90, 1, 1.0f}};
        g.spawn.max_particles = 100;
        g.motion.lifetime_min = 0.5f;
        g.motion.lifetime_max = 1.1f;
        g.motion.speed_min = 3.0f;
        g.motion.speed_max = 7.0f;
        g.motion.gravity = 1.0f;
        g.motion.drag = 1.0f;
        g.appearance.size_min = 0.008f;
        g.appearance.size_max = 0.016f;
        g.appearance.color = Gradient::constant(look.chips * 1.2f);
        g.appearance.color_variation = 0.3f;
        g.appearance.opacity = Curve::from({{0.0f, 0.9f}, {1.0f, 0.0f}});
        g.render.mode = RenderMode::Stretched;
        g.render.stretch = 0.03f;
        g.render.texture = BuiltinTexture::SoftCircle;
        g.render.blend = BlendMode::Alpha;
        g.render.lighting = LightingMode::Lit;
        g.render.soft_fade = 0.0f;
        g.render.sort = false;
        e.emitters.push_back(g);
    }
    return e;
}

EffectDesc fracture() { return fracture_effect("fracture", FractureLook{}); }

EffectDesc fracture_wood() {
    FractureLook wood;
    wood.dust = {0.34f, 0.29f, 0.22f};
    wood.chips = {0.2f, 0.12f, 0.06f};
    wood.dust_opacity = 0.45f;  // wood breaks with less dust
    wood.dust_count = 26;
    wood.chip_count = 60;
    wood.splinters = true;
    return fracture_effect("fracture_wood", wood);
}

constexpr std::array<std::string_view, 10> kNames = {"fire",       "smoke",     "rain",         "snow",
                                                     "sparks",     "dust_motes", "magic_orb",   "magic_impact",
                                                     "fracture",   "fracture_wood"};

}  // namespace

std::span<const std::string_view> builtin_effect_names() { return kNames; }

std::optional<EffectDesc> builtin_effect(std::string_view name) {
    if (name == "fire") return fire();
    if (name == "smoke") return smoke();
    if (name == "rain") return rain();
    if (name == "snow") return snow();
    if (name == "sparks") return sparks();
    if (name == "dust_motes") return dust_motes();
    if (name == "magic_orb") return magic_orb();
    if (name == "magic_impact") return magic_impact();
    if (name == "fracture") return fracture();
    if (name == "fracture_wood") return fracture_wood();
    return std::nullopt;
}

}  // namespace engine::fx
