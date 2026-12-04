// Phase 6c: the pure parts of the particle system (rendering/ParticleEffect.h,
// rendering/ParticleLibrary.h): curves, spawn accounting, flipbook frames, pool budgets,
// the local-space follow transform.

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>

#include <cmath>

#include "rendering/ParticleEffect.h"
#include "rendering/ParticleLibrary.h"

using namespace engine;
using Catch::Approx;

TEST_CASE("Curves interpolate linearly and clamp outside their keys", "[particles]") {
    const fx::Curve c = fx::Curve::from({{0.5f, 2.0f}, {0.0f, 0.0f}, {1.0f, 1.0f}});  // unsorted input
    CHECK(c.evaluate(-1.0f) == Approx(0.0f));
    CHECK(c.evaluate(0.25f) == Approx(1.0f));
    CHECK(c.evaluate(0.5f) == Approx(2.0f));
    CHECK(c.evaluate(0.75f) == Approx(1.5f));
    CHECK(c.evaluate(2.0f) == Approx(1.0f));
    CHECK(fx::Curve{}.evaluate(0.3f, 7.0f) == Approx(7.0f));  // no keys: the field's default
    const fx::Gradient g = fx::Gradient::from({{0.0f, {1, 0, 0}}, {1.0f, {0, 0, 1}}});
    CHECK(g.evaluate(0.5f).r == Approx(0.5f));
    CHECK(g.evaluate(0.5f).b == Approx(0.5f));
}

TEST_CASE("Baked curves reproduce the curve at the GPU's sample points", "[particles]") {
    const fx::Curve c = fx::Curve::from({{0.0f, 0.0f}, {0.2f, 1.0f}, {1.0f, 0.0f}});
    const auto baked = fx::bake(c);
    for (int i = 0; i <= 100; ++i) {
        const float t = static_cast<float>(i) / 100.0f;
        CHECK(fx::sample_baked(baked, t) == Approx(c.evaluate(t)).margin(0.04f));
    }
    CHECK(fx::sample_baked(baked, 0.0f) == Approx(0.0f));
    CHECK(fx::sample_baked(baked, 1.0f) == Approx(0.0f));
}

TEST_CASE("Spawn rate accumulates fractions exactly over many frames", "[particles]") {
    fx::SpawnDesc d;
    d.rate = 37.0f;
    fx::SpawnState s;
    std::uint64_t total = 0;
    for (int i = 0; i < 600; ++i) total += fx::advance_spawn(d, s, 1.0f / 60.0f, 1.0f, true);
    CHECK(total >= 369);  // 10 s at 37/s (float rounding may lose one)
    CHECK(total <= 370);
    CHECK(s.spawned == total);
    // Rate scale (rain intensity) and stopping.
    fx::SpawnState half;
    std::uint64_t h = 0;
    for (int i = 0; i < 600; ++i) h += fx::advance_spawn(d, half, 1.0f / 60.0f, 0.5f, true);
    CHECK(h >= 184);
    CHECK(h <= 185);
    fx::SpawnState stopped;
    CHECK(fx::advance_spawn(d, stopped, 1.0f, 1.0f, false) == 0u);
    CHECK(fx::advance_spawn(d, stopped, 0.0f, 1.0f, false, 12) == 12u);  // Lua emit(n) still works
}

TEST_CASE("Bursts fire once per event, also across loops, independent of frame rate", "[particles]") {
    fx::SpawnDesc d;
    d.rate = 0.0f;
    d.duration = 1.0f;
    d.loop = true;
    d.bursts = {fx::BurstDesc{0.0f, 10, 2, 0.25f}};  // t = 0 and 0.25 in every second
    for (const float dt : {1.0f / 30.0f, 1.0f / 60.0f, 1.0f / 144.0f, 0.1f}) {
        fx::SpawnState s;
        std::uint64_t total = 0;
        const int frames = static_cast<int>(std::round(2.9f / dt));  // no event near the end
        for (int i = 0; i < frames; ++i) total += fx::advance_spawn(d, s, dt, 1.0f, true);
        CHECK(total == 60u);  // 3 cycles x 2 events x 10
    }
    // One-shot: a single cycle.
    d.loop = false;
    fx::SpawnState s;
    std::uint64_t total = 0;
    for (int i = 0; i < 300; ++i) total += fx::advance_spawn(d, s, 1.0f / 60.0f, 1.0f, true);
    CHECK(total == 20u);
    // Start delay.
    fx::SpawnDesc late = d;
    late.start_delay = 0.5f;
    fx::SpawnState ls;
    CHECK(fx::advance_spawn(late, ls, 0.4f, 1.0f, true) == 0u);
    CHECK(fx::advance_spawn(late, ls, 0.2f, 1.0f, true) == 10u);
}

TEST_CASE("Effect duration: one-shot effects end, looping ones do not", "[particles]") {
    const auto impact = fx::builtin_effect("magic_impact");
    REQUIRE(impact.has_value());
    const float t = fx::effect_total_duration(*impact);
    CHECK(std::isfinite(t));
    CHECK(t == Approx(1.6f));  // the motes' longest lifetime after the burst at 0
    const auto fire = fx::builtin_effect("fire");
    REQUIRE(fire.has_value());
    CHECK(std::isinf(fx::effect_total_duration(*fire)));
}

TEST_CASE("Flipbook frames: rate, lifetime, looping and blending", "[particles]") {
    fx::FlipbookDesc f;
    f.columns = 4;
    f.rows = 4;
    f.frame_count = 16;
    // Over the lifetime: first frame at birth, last at death, no wrap.
    fx::FlipbookFrame a = fx::flipbook_frame(f, 0.0f, 0.0f, 0.0f);
    CHECK(a.frame0 == 0u);
    CHECK(a.frame1 == 1u);
    a = fx::flipbook_frame(f, 0.0f, 1.0f, 0.0f);
    CHECK(a.frame0 == 15u);
    CHECK(a.frame1 == 15u);
    a = fx::flipbook_frame(f, 0.0f, 0.5f, 0.0f);  // x = 7.5
    CHECK(a.frame0 == 7u);
    CHECK(a.frame1 == 8u);
    CHECK(a.blend == Approx(0.5f));
    // Frame rate: loops.
    f.frame_rate = 10.0f;
    a = fx::flipbook_frame(f, 1.65f, 0.0f, 0.0f);  // x = 16.5 -> 0.5
    CHECK(a.frame0 == 0u);
    CHECK(a.blend == Approx(0.5f).margin(1e-4f));
    a = fx::flipbook_frame(f, 1.55f, 0.0f, 0.0f);  // x = 15.5: blends into frame 0
    CHECK(a.frame0 == 15u);
    CHECK(a.frame1 == 0u);
    // Random start offsets by whole frames.
    f.random_start = true;
    a = fx::flipbook_frame(f, 0.0f, 0.0f, 0.5f);
    CHECK(a.frame0 == 8u);
    f.blend_frames = false;
    a = fx::flipbook_frame(f, 0.05f, 0.0f, 0.0f);
    CHECK(a.blend == 0.0f);
    const glm::vec4 r = fx::flipbook_rect(f, 6);  // column 2, row 1
    CHECK(r.x == Approx(0.5f));
    CHECK(r.y == Approx(0.25f));
    CHECK(r.z == Approx(0.25f));
}

TEST_CASE("Pool budgets: all granted when they fit, shared proportionally when not", "[particles]") {
    const std::uint32_t req[3] = {1000, 3000, 0};
    std::uint32_t off[3], got[3];
    CHECK(fx::allocate_budgets(req, 3, 10000, off, got) == 4000u);
    CHECK(got[0] == 1000u);
    CHECK(got[1] == 3000u);
    CHECK(got[2] == 0u);
    CHECK(off[1] == 1000u);
    CHECK(off[2] == 4000u);
    const std::uint32_t big[3] = {6000, 6000, 3};
    const std::uint32_t total = fx::allocate_budgets(big, 3, 8000, off, got);
    CHECK(total <= 8000u);
    CHECK(got[0] == 3999u);
    CHECK(got[1] == 3999u);
    CHECK(got[2] == 1u);  // small requests keep at least one
    CHECK(off[2] + got[2] <= 8000u);
}

TEST_CASE("Every built-in effect exists and is self-consistent", "[particles]") {
    for (const std::string_view name : fx::builtin_effect_names()) {
        const auto e = fx::builtin_effect(name);
        REQUIRE(e.has_value());
        CHECK(!e->emitters.empty());
        CHECK(e->emitters.size() <= fx::kMaxEmittersPerEffect);
        for (const fx::EmitterDesc& em : e->emitters) {
            CHECK(em.motion.lifetime_max >= em.motion.lifetime_min);
            if (em.collision.splash_emitter >= 0) {
                CHECK(static_cast<std::size_t>(em.collision.splash_emitter) < e->emitters.size());
            }
        }
    }
    CHECK(!fx::builtin_effect("nope").has_value());
}

namespace {

glm::mat4 trs(const glm::vec3& t, float yaw_degrees, float scale) {
    const float a = glm::radians(yaw_degrees);
    glm::mat4 m(1.0f);
    m[0] = glm::vec4(std::cos(a), 0.0f, -std::sin(a), 0.0f) * scale;
    m[1] = glm::vec4(0.0f, 1.0f, 0.0f, 0.0f) * scale;
    m[2] = glm::vec4(std::sin(a), 0.0f, std::cos(a), 0.0f) * scale;
    m[3] = glm::vec4(t, 1.0f);
    return m;
}

// What particle_sim.slang's applyFollow does with the rows ParticleSystem::prepare writes
// (the transposed follow matrix: one dot product per row).
glm::vec3 apply_rows(const glm::mat4& follow, const glm::vec4& v) {
    const glm::mat4 rows = glm::transpose(follow);
    return {glm::dot(rows[0], v), glm::dot(rows[1], v), glm::dot(rows[2], v)};
}

bool near(const glm::vec3& a, const glm::vec3& b) { return glm::length(a - b) < 1e-4f; }

}  // namespace

TEST_CASE("Local-space follow: a static instance leaves particles in place", "[particles]") {
    const glm::mat4 w = trs({-3.0f, 1.0f, 0.0f}, 30.0f, 2.5f);
    const fx::LocalFollow f = fx::local_space_follow(w, w);
    const glm::vec3 p(-2.7f, 1.4f, 0.2f);
    CHECK(near(apply_rows(f.transform, glm::vec4(p, 1.0f)), p));
    CHECK(near(apply_rows(f.transform, glm::vec4(0.0f, 2.0f, 0.0f, 0.0f)), {0.0f, 2.0f, 0.0f}));
    CHECK(f.size_ratio == Approx(1.0f));
}

TEST_CASE("Local-space follow: particles keep their local position under move, rotation and scale",
          "[particles]") {
    const glm::mat4 before = trs({2.0f, 1.0f, 0.0f}, 0.0f, 1.0f);
    const glm::mat4 after = trs({2.5f, 1.2f, -0.3f}, 40.0f, 1.5f);
    const fx::LocalFollow f = fx::local_space_follow(before, after);
    const glm::vec3 local(0.4f, -0.1f, 0.3f);
    const glm::vec3 was = glm::vec3(before * glm::vec4(local, 1.0f));
    CHECK(near(apply_rows(f.transform, glm::vec4(was, 1.0f)), glm::vec3(after * glm::vec4(local, 1.0f))));
    // Velocities rotate and scale but do not translate.
    const glm::vec3 v(0.0f, 0.0f, 1.0f);
    CHECK(near(apply_rows(f.transform, glm::vec4(v, 0.0f)), glm::vec3(after * glm::vec4(v, 0.0f))));
    CHECK(f.size_ratio == Approx(1.5f));
    CHECK(fx::largest_axis_scale(after) == Approx(1.5f));
}

TEST_CASE("Local-space follow: a zero-scale previous transform follows the translation only", "[particles]") {
    const glm::mat4 before = trs({1.0f, 0.0f, 0.0f}, 0.0f, 0.0f);
    const glm::mat4 after = trs({1.0f, 2.0f, 0.0f}, 0.0f, 1.0f);
    const fx::LocalFollow f = fx::local_space_follow(before, after);
    CHECK(near(apply_rows(f.transform, glm::vec4(1.0f, 0.5f, 0.0f, 1.0f)), {1.0f, 2.5f, 0.0f}));
    CHECK(f.size_ratio == Approx(1.0f));
}

TEST_CASE("Fracture effects are one-shot dust and debris bursts", "[particles][fracture]") {
    for (const char* name : {"fracture", "fracture_wood"}) {
        const auto e = fx::builtin_effect(name);
        REQUIRE(e.has_value());
        CHECK(e->name == name);
        REQUIRE(e->emitters.size() == 3);
        CHECK(e->emitters[0].name == "dust");
        CHECK(e->emitters[2].name == "grit");
        const float t = fx::effect_total_duration(*e);
        CHECK(std::isfinite(t));
        CHECK(t <= 5.0f);  // a spawn removes itself after the dust settles
        std::uint32_t particles = 0;
        for (const fx::EmitterDesc& em : e->emitters) {
            CHECK_FALSE(em.spawn.loop);
            CHECK(em.render.lighting == fx::LightingMode::Lit);  // reads with the scene's light
            CHECK(em.render.blend == fx::BlendMode::Alpha);      // dust and chips, not glows
            particles += em.spawn.max_particles;
        }
        CHECK(particles <= 300u);  // cheap enough for several breaks at once
    }
    const auto names = fx::builtin_effect_names();
    CHECK(std::find(names.begin(), names.end(), "fracture") != names.end());
    CHECK(std::find(names.begin(), names.end(), "fracture_wood") != names.end());
}
