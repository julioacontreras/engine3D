// Fluid (Phase 9d) on the CPU: the description's derived values (grid, emitter discs, block
// lattices), the kernels and their rest-lattice normalization, the collision shapes' distances,
// and the reference solver (rendering/shaders/fluid_simulate.slang runs the same steps): a dam
// break settles into a layer at rest density without losing particles or leaving the tank,
// water rests on a sphere and a box, drains remove particles, an open domain loses what leaves it.

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cmath>

#include "simulation/FluidController.h"
#include "simulation/FluidDesc.h"
#include "simulation/FluidSolver.h"

using namespace engine;
using namespace engine::fluid;

namespace {

FluidDesc tank() {
    FluidDesc d;
    d.bounds_min = glm::vec3(0.0f);
    d.bounds_max = glm::vec3(0.8f, 0.8f, 0.4f);
    d.particle_radius = 0.025f;
    d.max_particles = 8192;
    d.blocks.push_back({glm::vec3(0.0f), glm::vec3(0.3f, 0.4f, 0.4f), glm::vec3(0.0f)});
    return d;
}

struct Stats {
    float min_y = 1e9f, max_y = -1e9f, max_speed = 0.0f, mean_density = 0.0f, max_density = 0.0f;
    float min_pair = 1e9f;
    bool inside = true, finite = true;
};

Stats stats(const Solver& s) {
    Stats st;
    const auto ps = s.particles();
    const glm::vec3 lo = s.domain_min(), hi = s.domain_max();
    std::size_t interior = 0;
    for (const auto& p : ps) {
        st.finite = st.finite && std::isfinite(p.x.x) && std::isfinite(p.x.y) && std::isfinite(p.x.z);
        st.inside = st.inside && glm::all(glm::greaterThanEqual(p.x, lo - 1e-4f)) &&
                    glm::all(glm::lessThanEqual(p.x, hi + 1e-4f));
        st.min_y = std::min(st.min_y, p.x.y);
        st.max_y = std::max(st.max_y, p.x.y);
        st.max_speed = std::max(st.max_speed, glm::length(p.v));
        st.max_density = std::max(st.max_density, p.density);
    }
    // Mean density of particles away from the surface (the bottom half of the layer).
    float sum = 0.0f;
    for (const auto& p : ps) {
        if (p.x.y < st.min_y + (st.max_y - st.min_y) * 0.4f) {
            sum += p.density;
            ++interior;
        }
    }
    st.mean_density = interior > 0 ? sum / static_cast<float>(interior) : 0.0f;
    for (std::size_t i = 0; i < ps.size(); i += 7) {
        for (std::size_t j = 0; j < ps.size(); ++j) {
            if (j != i) st.min_pair = std::min(st.min_pair, glm::length(ps[i].x - ps[j].x));
        }
    }
    return st;
}

}  // namespace

TEST_CASE("Fluid: grid layout, emitter discs and block lattices", "[fluid]") {
    FluidDesc d = tank();
    const GridLayout g = grid_layout(d);
    CHECK(g.cell == Catch::Approx(kernel_radius(d)));
    CHECK(g.dims == glm::uvec3(8, 8, 4));
    CHECK(g.cells == 256u);
    // A domain too large for the particle size gets larger cells.
    d.bounds_max = glm::vec3(100.0f, 20.0f, 100.0f);
    const GridLayout big = grid_layout(d);
    CHECK(big.cells <= kMaxCells);
    CHECK(big.cell > kernel_radius(d));
    CHECK(glm::all(glm::greaterThanEqual(glm::vec3(big.dims) * big.cell, d.bounds_max - d.bounds_min)));

    CHECK(disc_points(0.05f, 0.05f) == 3u);
    CHECK(disc_points(0.001f, 0.05f) == 1u);
    Emitter e;
    e.radius = 0.1f;
    e.speed = 2.0f;
    CHECK(full_rate(e, 0.05f) == Catch::Approx(13.0f * 2.0f / 0.05f));
    for (std::uint32_t i = 0; i < 50; ++i) CHECK(glm::length(disc_point(i, 50)) <= 1.0f);
    CHECK(block_lattice(Block{glm::vec3(0.0f), glm::vec3(0.31f, 0.2f, 0.05f), {}}, 0.05f) == glm::uvec3(6, 4, 1));

    std::string error;
    CHECK(validate(tank(), error));
    FluidDesc bad = tank();
    bad.bounds_max.y = -1.0f;
    CHECK_FALSE(validate(bad, error));
    bad = tank();
    bad.max_particles = 10;
    CHECK_FALSE(validate(bad, error));
}

TEST_CASE("Fluid: kernels and the rest lattice", "[fluid]") {
    const float h = 0.1f;
    CHECK(poly6(h * h, h) == 0.0f);
    CHECK(poly6(0.0f, h) > poly6(0.25f * h * h, h));
    // Gradient points from the neighbour toward the particle, negative factor (repulsive spiky).
    const glm::vec3 g = spiky_gradient(glm::vec3(0.05f, 0.0f, 0.0f), 0.05f, h);
    CHECK(g.x < 0.0f);
    CHECK(spiky_gradient(glm::vec3(0.2f, 0.0f, 0.0f), 0.2f, h) == glm::vec3(0.0f));
    const RestLattice r = rest_lattice(0.05f, h);
    CHECK(r.density_sum > poly6(0.0f, h));
    CHECK(r.gradient_sum > 0.0f);
    // Scale invariance: the normalized gradient sum scales with 1 / spacing^2.
    const RestLattice r2 = rest_lattice(0.1f, 0.2f);
    CHECK(r.gradient_sum / r2.gradient_sum == Catch::Approx(4.0f).epsilon(1e-3));
}

TEST_CASE("Fluid: collision shape distances", "[fluid]") {
    glm::vec3 n;
    CollisionShape s;
    s.type = ShapeType::Sphere;
    s.position = glm::vec3(1.0f, 0.0f, 0.0f);
    s.size = glm::vec3(0.5f);
    CHECK(shape_distance(s, glm::vec3(1.0f, 1.0f, 0.0f), n) == Catch::Approx(0.5f));
    CHECK(n.y == Catch::Approx(1.0f));
    s.type = ShapeType::Box;
    s.size = glm::vec3(0.5f, 0.25f, 0.5f);
    CHECK(shape_distance(s, glm::vec3(1.0f, 1.0f, 0.0f), n) == Catch::Approx(0.75f));
    CHECK(n.y == Catch::Approx(1.0f));
    CHECK(shape_distance(s, glm::vec3(1.0f, 0.2f, 0.0f), n) == Catch::Approx(-0.05f));
    CHECK(n.y == Catch::Approx(1.0f));
    // Rotated 90 degrees about z: the long axis is now y.
    s.rotation = glm::angleAxis(glm::radians(90.0f), glm::vec3(0.0f, 0.0f, 1.0f));
    CHECK(shape_distance(s, glm::vec3(1.0f, 1.0f, 0.0f), n) == Catch::Approx(0.5f).margin(1e-5));
    s.type = ShapeType::Capsule;
    s.rotation = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
    s.size = glm::vec3(0.2f, 0.5f, 0.0f);
    CHECK(shape_distance(s, glm::vec3(1.0f, 1.0f, 0.0f), n) == Catch::Approx(0.3f));
    CHECK(shape_distance(s, glm::vec3(1.5f, 0.3f, 0.0f), n) == Catch::Approx(0.3f));
    CHECK(n.x == Catch::Approx(1.0f));
}

TEST_CASE("Fluid: a dam break settles at rest density inside the tank", "[fluid]") {
    Solver s;
    s.init(tank(), glm::vec3(0.0f));
    const std::uint32_t n0 = s.count();
    REQUIRE(n0 == 6u * 8u * 8u);
    float early_max = 0.0f;
    for (int f = 0; f < 240; ++f) {
        s.step(1.0f / 60.0f);
        if (f < 60) early_max = std::max(early_max, stats(s).max_speed);
        const Stats st = stats(s);
        REQUIRE(st.finite);
        REQUIRE(st.inside);
    }
    const Stats st = stats(s);
    INFO("mean density " << st.mean_density << " max " << st.max_density << " top " << st.max_y << " speed "
                         << st.max_speed << " min pair " << st.min_pair << " early max speed " << early_max);
    CHECK(s.count() == n0);  // conservation: nothing is lost in a closed tank
    CHECK(early_max > 1.0f);  // it really broke
    CHECK(early_max < 6.0f);  // and did not explode
    // Settled: the column spread over the floor: 0.3 x 0.4 m of water over 0.8 m -> 0.15 m deep.
    CHECK(st.max_y < 0.3f);
    CHECK(st.max_speed < 0.5f);
    CHECK(st.mean_density == Catch::Approx(1.0f).margin(0.06f));
    CHECK(st.min_pair > 0.5f * spacing(tank()));  // no clumping
}

namespace {

// Columns of a flat pool: water up to `level` (the highest particle's centre) everywhere in a
// 2 m x 2 m patch of 20 x 20 columns, dry outside the pool's x < 1.5 m part.
FluidFeedback pool_columns(float level) {
    FluidFeedback fb;
    fb.valid = true;
    fb.columns_x = fb.columns_z = 20;
    fb.column_cell = 0.1f;
    fb.column_origin = glm::vec2(0.0f);
    fb.column_floor = 0.0f;
    fb.columns.assign(400, WaterColumn{});
    for (std::uint32_t z = 0; z < 20; ++z) {
        for (std::uint32_t x = 0; x < 15; ++x) {
            WaterColumn& c = fb.columns[z * 20 + x];
            c.top = level;
            c.count = 30;
            c.velocity = glm::vec3(0.2f, 0.0f, 0.0f);
        }
    }
    return fb;
}

}  // namespace

TEST_CASE("Fluid: the water surface is the highest particle plus half a spacing, dry past the water's edge",
          "[fluid][surface]") {
    WaterSurface surface;
    CHECK_FALSE(surface.valid());
    CHECK_FALSE(surface.sample(0.5f, 0.5f).wet);
    const FluidFeedback fb = pool_columns(0.375f);
    surface.update(fb, 0.05f, {});
    REQUIRE(surface.valid());
    const WaterSurface::Sample mid = surface.sample(0.7f, 1.0f);
    REQUIRE(mid.wet);
    CHECK(mid.height == Catch::Approx(0.4f).margin(1e-4f));
    CHECK(mid.velocity.x == Catch::Approx(0.2f).margin(1e-4f));
    CHECK(surface.mean_height() == Catch::Approx(0.4f).margin(1e-4f));
    // The edge: columns 0..14 are wet (to x = 1.5 m); a point a column beyond is not.
    CHECK(surface.sample(1.45f, 1.0f).wet);
    CHECK_FALSE(surface.sample(1.8f, 1.0f).wet);
    CHECK_FALSE(surface.sample(-0.5f, 1.0f).wet);
}

TEST_CASE("Fluid: columns under a body at the surface are filled in from the open water", "[fluid][surface]") {
    FluidFeedback fb = pool_columns(0.375f);
    // A floating ball: under it the highest particle is on its hull (0.30 m), 5 x 5 columns wide.
    BodyBounds ball;
    ball.min = glm::vec3(0.5f, 0.28f, 0.5f);
    ball.max = glm::vec3(0.9f, 0.58f, 0.9f);
    for (std::uint32_t z = 5; z < 9; ++z) {
        for (std::uint32_t x = 5; x < 9; ++x) fb.columns[z * 20 + x].top = 0.30f;
    }
    WaterSurface with, without;
    const std::array<BodyBounds, 1> bodies{ball};
    with.update(fb, 0.05f, bodies);
    without.update(fb, 0.05f, {});
    // Without the mask the hull is taken for the surface; with it the open water's height.
    CHECK(without.sample(0.7f, 0.7f).height < 0.36f);
    CHECK(with.sample(0.7f, 0.7f).height == Catch::Approx(0.4f).margin(0.01f));
    // A body well above the water changes nothing.
    BodyBounds high;
    high.min = glm::vec3(0.5f, 1.0f, 0.5f);
    high.max = glm::vec3(0.9f, 1.3f, 0.9f);
    const std::array<BodyBounds, 1> above{high};
    WaterSurface clear;
    clear.update(fb, 0.05f, above);
    CHECK(clear.sample(0.7f, 0.7f).height == without.sample(0.7f, 0.7f).height);
}

// Particles at one point have no direction between them (a zero kernel gradient): before
// FluidSolver.cpp pair_gradient a cluster of them never separated, and a box domain clamps
// everything that runs into a corner to one point, so a dam break's corners collected ever more.
TEST_CASE("Fluid: particles at the same point are pushed apart", "[fluid]") {
    FluidDesc d;
    d.bounds_min = glm::vec3(0.0f);
    d.bounds_max = glm::vec3(1.0f);
    d.particle_radius = 0.02f;
    d.max_particles = 64;
    d.gravity = glm::vec3(0.0f);
    Solver s;
    s.init(d, glm::vec3(0.0f));
    for (int i = 0; i < 40; ++i) s.add_particle(glm::vec3(0.5f), glm::vec3(0.0f));
    for (int f = 0; f < 30; ++f) s.step(1.0f / 60.0f);
    const auto p = s.particles();
    REQUIRE(p.size() == 40u);
    std::size_t coincident = 0;
    float spread = 0.0f;
    for (std::size_t i = 0; i < p.size(); ++i) {
        spread = std::max(spread, glm::length(p[i].x - glm::vec3(0.5f)));
        for (std::size_t j = i + 1; j < p.size(); ++j) {
            if (glm::length(p[i].x - p[j].x) < 1e-3f * spacing(d)) ++coincident;
        }
    }
    INFO(coincident << " coincident pairs, spread " << spread << " m");
    CHECK(coincident == 0u);
    CHECK(spread > spacing(d));
}
