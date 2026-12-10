// Light probe math (Phase 10a): grid placement and indexing, the atlas layout, the octahedral
// mapping and its border rule, ray directions, the update schedule and the reflection probes'
// box projection and blend (rendering/ProbeGrid.h, mirrored by shaders/include/probe_common.slang).

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <set>
#include <vector>

#include "rendering/ProbeGrid.h"
#include "rendering/RayTracedOutdoor.h"

using namespace engine;
using namespace engine::probes;
using Catch::Approx;

TEST_CASE("probe grid: covers the box with at most the spacing, corners included", "[probes]") {
    const GridLayout g = make_grid(glm::vec3(-10.0f, 0.0f, -5.0f), glm::vec3(10.0f, 6.0f, 5.0f), glm::vec3(1.5f), 8192);
    CHECK(g.counts == glm::uvec3(15u, 5u, 8u));  // ceil(20 / 1.5) + 1, ceil(6 / 1.5) + 1, ceil(10 / 1.5) + 1
    CHECK(g.count() == 15u * 5u * 8u);
    CHECK(g.spacing.x <= 1.5f + 1e-5f);
    CHECK(g.spacing.y <= 1.5f + 1e-5f);
    CHECK(g.extent_min() == glm::vec3(-10.0f, 0.0f, -5.0f));
    CHECK(g.extent_max().x == Approx(10.0f));
    CHECK(g.extent_max().y == Approx(6.0f));
    CHECK(g.extent_max().z == Approx(5.0f));
}

TEST_CASE("probe grid: grows the spacing to stay within max_probes", "[probes]") {
    const GridLayout g = make_grid(glm::vec3(0.0f), glm::vec3(100.0f, 20.0f, 100.0f), glm::vec3(0.5f), 4096);
    REQUIRE(g.count() > 0);
    CHECK(g.count() <= 4096u);
    CHECK(g.spacing.x > 0.5f);
    // A tiny or inverted box has no probes; a thin one still gets two layers.
    CHECK(make_grid(glm::vec3(0.0f), glm::vec3(0.0f), glm::vec3(1.0f), 100).count() == 0);
    CHECK(make_grid(glm::vec3(1.0f), glm::vec3(0.0f), glm::vec3(1.0f), 100).count() == 0);
    CHECK(make_grid(glm::vec3(0.0f), glm::vec3(0.1f), glm::vec3(1.0f), 100).counts == glm::uvec3(2u));
}

TEST_CASE("probe grid: index and coordinate round trip", "[probes]") {
    const GridLayout g = make_grid(glm::vec3(0.0f), glm::vec3(7.0f, 3.0f, 5.0f), glm::vec3(1.0f), 8192);
    REQUIRE(g.counts == glm::uvec3(8u, 4u, 6u));
    std::set<std::uint32_t> seen;
    for (std::uint32_t z = 0; z < g.counts.z; ++z) {
        for (std::uint32_t y = 0; y < g.counts.y; ++y) {
            for (std::uint32_t x = 0; x < g.counts.x; ++x) {
                const std::uint32_t i = probe_index(g, {x, y, z});
                CHECK(probe_coord(g, i) == glm::uvec3(x, y, z));
                seen.insert(i);
            }
        }
    }
    CHECK(seen.size() == g.count());
    CHECK(*seen.rbegin() == g.count() - 1);
    CHECK(probe_position(g, {2u, 1u, 3u}) == glm::vec3(2.0f, 1.0f, 3.0f));
}

TEST_CASE("probe grid: the cell around a point and its trilinear weights", "[probes]") {
    const GridLayout g = make_grid(glm::vec3(0.0f), glm::vec3(4.0f), glm::vec3(1.0f), 8192);
    Cell c = cell_of(g, glm::vec3(1.25f, 2.5f, 3.75f));
    CHECK(c.base == glm::uvec3(1u, 2u, 3u));
    CHECK(c.alpha.x == Approx(0.25f));
    CHECK(c.alpha.y == Approx(0.5f));
    CHECK(c.alpha.z == Approx(0.75f));
    // On and past the far edge: base stays one below the last probe, alpha clamps.
    c = cell_of(g, glm::vec3(4.0f, 9.0f, -2.0f));
    CHECK(c.base == glm::uvec3(3u, 3u, 0u));
    CHECK(c.alpha == glm::vec3(1.0f, 1.0f, 0.0f));
}

TEST_CASE("probe grid: the volume is whole inside its extent and fades outside it", "[probes]") {
    const GridLayout g = make_grid(glm::vec3(0.0f), glm::vec3(10.0f), glm::vec3(1.0f), 8192);
    CHECK(volume_weight(g, glm::vec3(5.0f), 1.0f) == Approx(1.0f));
    CHECK(volume_weight(g, glm::vec3(0.0f, 5.0f, 5.0f), 1.0f) == Approx(1.0f));  // on the floor of the box
    CHECK(volume_weight(g, glm::vec3(-0.5f, 5.0f, 5.0f), 1.0f) == Approx(0.5f));
    CHECK(volume_weight(g, glm::vec3(-1.5f, 5.0f, 5.0f), 1.0f) == 0.0f);
    CHECK(volume_weight(g, glm::vec3(5.0f, 10.75f, 5.0f), 1.0f) == Approx(0.25f));
}

TEST_CASE("probe atlas: tiles and data texels do not overlap and fit the texture", "[probes]") {
    for (std::uint32_t n : {1u, 7u, 100u, 2940u, 16384u}) {
        const AtlasLayout a = make_atlas(n);
        REQUIRE(a.columns * a.rows >= n);
        std::set<std::pair<std::uint32_t, std::uint32_t>> irradiance, depth, data;
        for (std::uint32_t p = 0; p < n; ++p) {
            const glm::uvec2 i = irradiance_tile(a, p), d = depth_tile(a, p), t = data_texel(a, p);
            CHECK(i.x + kIrradianceTile <= a.width);
            CHECK(i.y + kIrradianceTile <= a.depth_y);
            CHECK(d.x + kDepthTile <= a.width);
            CHECK(d.y >= a.depth_y);
            CHECK(d.y + kDepthTile <= a.data_y);
            CHECK(t.y >= a.data_y);
            CHECK(t.y < a.height);
            CHECK(t.x < a.width);
            irradiance.insert({i.x, i.y});
            depth.insert({d.x, d.y});
            data.insert({t.x, t.y});
        }
        CHECK(irradiance.size() == n);
        CHECK(depth.size() == n);
        CHECK(data.size() == n);
    }
}

TEST_CASE("probe octahedral mapping: encode and decode round trip", "[probes]") {
    for (int i = 0; i < 2000; ++i) {
        const glm::vec3 d = spherical_fibonacci(static_cast<std::uint32_t>(i), 2000);
        const glm::vec2 e = oct_encode(d);
        CHECK(std::abs(e.x) <= 1.0f + 1e-5f);
        CHECK(std::abs(e.y) <= 1.0f + 1e-5f);
        const glm::vec3 back = oct_decode(e);
        CHECK(glm::dot(back, d) > 0.99999f);
    }
    CHECK(oct_encode(glm::vec3(0.0f, 0.0f, 1.0f)) == glm::vec2(0.0f));
    CHECK(glm::length(oct_decode(glm::vec2(1.0f, 1.0f)) - glm::vec3(0.0f, 0.0f, -1.0f)) < 1e-5f);
}

TEST_CASE("probe octahedral mapping: border texels repeat their neighbour across the fold", "[probes]") {
    // Each border texel's copy must be the interior texel whose direction is next to it across
    // the octahedron's edge: the border texel centre (just outside the tile) decodes to a
    // direction close to its source's.
    for (std::uint32_t n : {kIrradianceTexels, kDepthTexels}) {
        std::set<std::pair<std::uint32_t, std::uint32_t>> covered;
        const float texel = 2.0f / static_cast<float>(n);
        for (std::uint32_t j = 0; j < n; ++j) {
            for (std::uint32_t i = 0; i < n; ++i) {
                std::array<glm::uvec2, 3> out{};
                const std::uint32_t k = border_copies(i, j, n, out);
                const glm::vec3 src = oct_texel_direction(i, j, n);
                for (std::uint32_t c = 0; c < k; ++c) {
                    covered.insert({out[c].x, out[c].y});
                    // Where the border texel would sit (tile coordinates -> [-1, 1]^2, outside).
                    const glm::vec2 p = (glm::vec2(out[c]) - 0.5f) * texel - 1.0f;
                    // Wrap it across the fold: mirror the coordinate that is outside.
                    glm::vec2 q = p;
                    if (q.x < -1.0f || q.x > 1.0f) q = glm::vec2(glm::sign(q.x) * 2.0f - q.x, -q.y);
                    if (q.y < -1.0f || q.y > 1.0f) q = glm::vec2(-q.x, glm::sign(q.y) * 2.0f - q.y);
                    CHECK(glm::dot(oct_decode(glm::clamp(q, -1.0f, 1.0f)), src) > 0.95f);
                }
            }
        }
        // Every border texel (4n edges + 4 corners) is written exactly by some interior texel.
        CHECK(covered.size() == 4 * n + 4);
    }
}

TEST_CASE("probe rays: spherical Fibonacci directions are unit and spread over the sphere", "[probes]") {
    const std::uint32_t n = 128;
    glm::vec3 mean(0.0f);
    float closest = 2.0f;
    for (std::uint32_t i = 0; i < n; ++i) {
        const glm::vec3 d = spherical_fibonacci(i, n);
        CHECK(glm::length(d) == Approx(1.0f).margin(1e-5));
        mean += d;
        for (std::uint32_t k = 0; k < i; ++k) closest = std::min(closest, glm::distance(d, spherical_fibonacci(k, n)));
    }
    CHECK(glm::length(mean / static_cast<float>(n)) < 0.02f);
    CHECK(closest > 0.15f);  // no two rays bunched up (mean spacing ~0.31)
    const glm::mat3 r = random_rotation(0.3f, 0.7f, 0.1f);
    CHECK(std::abs(glm::determinant(r) - 1.0f) < 1e-4f);
    CHECK(glm::length(r * glm::vec3(0.0f, 1.0f, 0.0f)) == Approx(1.0f).margin(1e-5));
}

TEST_CASE("probe update schedule: round robin covers every probe once per sweep", "[probes]") {
    UpdateSchedule s;
    s.reset(10);
    std::vector<int> hits(10, 0);
    for (int f = 0; f < 5; ++f) {
        const UpdateRange r = s.next(4);  // 4 per frame: a sweep every 3 frames (wrapping)
        for (std::uint32_t k = 0; k < r.count; ++k) ++hits[(r.first + k) % 10];
    }
    for (int h : hits) CHECK(h == 2);  // 20 updates over 10 probes
    CHECK(s.frames_per_sweep(4) == 3);
    CHECK(s.next(50).count == 10);  // never more than there are
    CHECK(automatic_budget(2940, 128) >= 64);
    CHECK(automatic_budget(2940, 128) <= 2940);
    CHECK(automatic_budget(10, 128) == 10);
}

TEST_CASE("reflection probes: box influence fades in from the faces", "[probes]") {
    const glm::vec3 lo(-5.0f), hi(5.0f);
    CHECK(box_influence(glm::vec3(0.0f), lo, hi, 1.0f) == 1.0f);
    CHECK(box_influence(glm::vec3(4.5f, 0.0f, 0.0f), lo, hi, 1.0f) == Approx(0.5f));
    CHECK(box_influence(glm::vec3(6.0f, 0.0f, 0.0f), lo, hi, 1.0f) == 0.0f);
    CHECK(box_influence(glm::vec3(4.9f, 0.0f, 0.0f), lo, hi, 0.0f) == 1.0f);
}

TEST_CASE("reflection probes: box projection looks at where the ray leaves the box", "[probes]") {
    const glm::vec3 lo(-5.0f, 0.0f, -5.0f), hi(5.0f, 10.0f, 5.0f);
    const glm::vec3 capture(0.0f, 5.0f, 0.0f);
    // From the capture point the projection changes nothing.
    const glm::vec3 r = glm::normalize(glm::vec3(1.0f, 0.2f, 0.3f));
    CHECK(glm::dot(box_project(capture, r, lo, hi, capture), r) > 0.9999f);
    // From a point near the +x wall, a ray toward +x hits the wall right in front: the capture
    // point sees that spot along +x as well (same height).
    const glm::vec3 p(4.0f, 5.0f, 0.0f);
    const glm::vec3 d = box_project(p, glm::vec3(1.0f, 0.0f, 0.0f), lo, hi, capture);
    CHECK(glm::length(d - glm::vec3(1.0f, 0.0f, 0.0f)) < 1e-5f);
    // A ray going up from near the wall reaches the ceiling above that point: seen from the
    // capture point it leans toward +x.
    const glm::vec3 up = box_project(p, glm::vec3(0.0f, 1.0f, 0.0f), lo, hi, capture);
    CHECK(up.x > 0.5f);
    CHECK(up.y > 0.5f);
    // Outside the box: no projection.
    CHECK(box_project(glm::vec3(20.0f), r, lo, hi, capture) == r);
}

TEST_CASE("reflection probes: blend order and weights (priority, then the smaller box)", "[probes]") {
    const std::array<BlendProbe, 3> probes = {
        BlendProbe{glm::vec3(-10.0f), glm::vec3(10.0f), 1.0f, 0},   // big room
        BlendProbe{glm::vec3(-2.0f), glm::vec3(2.0f), 1.0f, 0},     // alcove inside it
        BlendProbe{glm::vec3(-20.0f), glm::vec3(20.0f), 1.0f, 5},   // high priority
    };
    std::array<std::uint32_t, 3> order{};
    blend_order(probes, order);
    CHECK(order == std::array<std::uint32_t, 3>{2u, 1u, 0u});
    std::array<float, 3> w{};
    // Deep in all three: the priority probe takes everything.
    float sky = blend_weights(probes, order, glm::vec3(0.0f), w);
    CHECK(w[0] == Approx(1.0f));
    CHECK(sky == Approx(0.0f));
    // Without the priority probe: the alcove first, the room gets the rest.
    const std::array<BlendProbe, 2> two = {probes[0], probes[1]};
    std::array<std::uint32_t, 2> o2{};
    blend_order(two, o2);
    CHECK(o2 == std::array<std::uint32_t, 2>{1u, 0u});
    std::array<float, 2> w2{};
    sky = blend_weights(two, o2, glm::vec3(1.5f, 0.0f, 0.0f), w2);  // half into the alcove's fade
    CHECK(w2[0] == Approx(0.5f));
    CHECK(w2[1] == Approx(0.5f));
    CHECK(sky == Approx(0.0f));
    sky = blend_weights(two, o2, glm::vec3(50.0f), w2);
    CHECK(sky == Approx(1.0f));
}

TEST_CASE("probe volumes: blend order and weights (priority, the smaller grid, unusable volumes)", "[probes]") {
    // A big outdoor volume 0..40 m, a house 10..14 m inside it, a priority volume 30..40 m.
    const GridLayout outdoor = make_grid(glm::vec3(0.0f), glm::vec3(40.0f), glm::vec3(4.0f), 4096);
    const GridLayout house = make_grid(glm::vec3(10.0f), glm::vec3(14.0f), glm::vec3(1.0f), 4096);
    const GridLayout priority = make_grid(glm::vec3(30.0f), glm::vec3(40.0f), glm::vec3(2.0f), 4096);
    std::array<BlendVolume, 3> volumes = {
        BlendVolume{outdoor, 2.0f, 0, true},
        BlendVolume{house, 1.0f, 0, true},
        BlendVolume{priority, 1.0f, 3, true},
    };
    std::array<std::uint32_t, 3> order{};
    volume_blend_order(volumes, order);
    CHECK(order == std::array<std::uint32_t, 3>{2u, 1u, 0u});
    std::array<float, 3> w{};
    // In the house: the house takes everything.
    float sky = volume_blend_weights(volumes, order, glm::vec3(12.0f), w);
    CHECK(w[0] == 0.0f);
    CHECK(w[1] == Approx(1.0f));
    CHECK(w[2] == Approx(0.0f));
    CHECK(sky == Approx(0.0f));
    // Half a metre outside the house's probes (fade 1 m): half the house, the rest outdoor.
    sky = volume_blend_weights(volumes, order, glm::vec3(14.5f, 12.0f, 12.0f), w);
    CHECK(w[1] == Approx(0.5f));
    CHECK(w[2] == Approx(0.5f));
    CHECK(sky == Approx(0.0f));
    // Where the priority volume overlaps the outdoor one it wins.
    sky = volume_blend_weights(volumes, order, glm::vec3(35.0f), w);
    CHECK(w[0] == Approx(1.0f));
    CHECK(w[2] == Approx(0.0f));
    // Past the outdoor volume's fade: the sky.
    sky = volume_blend_weights(volumes, order, glm::vec3(43.0f, 20.0f, 20.0f), w);
    CHECK(sky == Approx(1.0f));
    // A volume without usable probes (fresh, or inside a wall) leaves the point to the next one.
    volumes[1].usable = false;
    sky = volume_blend_weights(volumes, order, glm::vec3(12.0f), w);
    CHECK(w[1] == 0.0f);
    CHECK(w[2] == Approx(1.0f));
    CHECK(sky == Approx(0.0f));
    // The weights always sum to one with the sky's share.
    volumes[1].usable = true;
    for (float x = -3.0f; x <= 44.0f; x += 0.37f) {
        sky = volume_blend_weights(volumes, order, glm::vec3(x, 12.2f, 13.9f), w);
        CHECK(w[0] + w[1] + w[2] + sky == Approx(1.0f));
        CHECK(sky >= -1e-6f);
    }
}

TEST_CASE("ray tracing scene: vegetation instances get the vegetation shader's transform", "[probes]") {
    vegetation::Instance i;
    i.position = glm::vec3(10.0f, 2.0f, -3.0f);
    i.scale = 2.0f;
    i.yaw = 0.7f;
    // No tilt: a yaw about +Y (vegRotate: x' = c x + s z, z' = -s x + c z), scaled, translated.
    glm::mat4 m = vegetation_instance_world(i);
    const glm::vec3 x = glm::vec3(m * glm::vec4(1.0f, 0.0f, 0.0f, 0.0f));
    CHECK(x.x == Approx(2.0f * std::cos(0.7f)));
    CHECK(x.y == Approx(0.0f).margin(1e-6));
    CHECK(x.z == Approx(-2.0f * std::sin(0.7f)));
    CHECK(glm::vec3(m[3]) == i.position);
    // Tilted: +Y goes to the up axis; the axes stay orthogonal and keep the scale.
    i.tilt_x = 0.3f;
    i.tilt_z = -0.2f;
    m = vegetation_instance_world(i);
    const glm::vec3 up = glm::normalize(glm::vec3(0.3f, 1.0f, -0.2f));
    const glm::vec3 y = glm::vec3(m[1]) / 2.0f;
    CHECK(glm::length(y - up) == Approx(0.0f).margin(1e-5));
    CHECK(glm::length(glm::vec3(m[0])) == Approx(2.0f));
    CHECK(glm::length(glm::vec3(m[2])) == Approx(2.0f));
    CHECK(glm::dot(glm::vec3(m[0]), glm::vec3(m[1])) == Approx(0.0f).margin(1e-5));
    CHECK(glm::dot(glm::vec3(m[0]), glm::vec3(m[2])) == Approx(0.0f).margin(1e-5));
    // Right-handed (no mirror: front faces stay front faces for the rays).
    CHECK(glm::determinant(glm::mat3(m)) == Approx(8.0f));
}

// ---- Volumes that follow (README "Light probes", "Volumes that follow") ---------------------------

TEST_CASE("following volume: the anchor centres the grid on the target, with hysteresis", "[probes]") {
    const glm::vec3 spacing(2.0f, 1.0f, 2.0f);
    const glm::uvec3 counts(9u, 5u, 8u);
    const glm::vec3 target(31.0f, 4.2f, -7.0f);
    const glm::ivec3 a = follow_anchor(target, spacing, counts, glm::ivec3(0), false);
    // The grid's centre (anchor + (counts - 1) / 2) x spacing lies within half a cell of the target.
    const glm::vec3 centre = (glm::vec3(a) + 0.5f * glm::vec3(counts - 1u)) * spacing;
    for (int k = 0; k < 3; ++k) CHECK(std::abs(centre[k] - target[k]) <= 0.5f * spacing[k] + 1e-4f);
    // A small move (under 0.75 of a cell from the centre) keeps the anchor; a larger one moves it.
    CHECK(follow_anchor(centre + glm::vec3(1.4f, 0.0f, 0.0f), spacing, counts, a, true) == a);
    const glm::ivec3 b = follow_anchor(centre + glm::vec3(1.7f, 0.0f, 0.0f), spacing, counts, a, true);
    CHECK(b == a + glm::ivec3(1, 0, 0));
    // Back across the cell boundary (but not by 0.75 of a cell) does not move it back.
    CHECK(follow_anchor(centre + glm::vec3(0.6f, 0.0f, 0.0f), spacing, counts, b, true) == b);
    // Negative coordinates: the same rule.
    const glm::ivec3 n = follow_anchor(-target, spacing, counts, glm::ivec3(0), false);
    const glm::vec3 nc = (glm::vec3(n) + 0.5f * glm::vec3(counts - 1u)) * spacing;
    for (int k = 0; k < 3; ++k) CHECK(std::abs(nc[k] + target[k]) <= 0.5f * spacing[k] + 1e-4f);
}

TEST_CASE("following volume: a lattice cell keeps its slot while the grid scrolls", "[probes]") {
    const glm::uvec3 counts(5u, 3u, 4u);
    for (const glm::ivec3 anchor : {glm::ivec3(0), glm::ivec3(7, -2, 3), glm::ivec3(-11, 5, -9)}) {
        const glm::uvec3 scroll = scroll_of(anchor, counts);
        std::set<std::uint32_t> slots;
        for (std::uint32_t z = 0; z < counts.z; ++z) {
            for (std::uint32_t y = 0; y < counts.y; ++y) {
                for (std::uint32_t x = 0; x < counts.x; ++x) {
                    const glm::uvec3 c(x, y, z);
                    const glm::uvec3 s = storage_coord(scroll, counts, c);
                    CHECK(logical_coord(scroll, counts, s) == c);
                    // The slot depends on the lattice cell only: (anchor + c) mod counts.
                    const glm::ivec3 w = anchor + glm::ivec3(c);
                    const glm::ivec3 m = ((w % glm::ivec3(counts)) + glm::ivec3(counts)) % glm::ivec3(counts);
                    CHECK(glm::ivec3(s) == m);
                    slots.insert(s.x + counts.x * (s.y + counts.y * s.z));
                }
            }
        }
        CHECK(slots.size() == std::size_t{counts.x} * counts.y * counts.z);  // a permutation
    }
}

TEST_CASE("following volume: the entering layers are exactly the lattice cells that are new", "[probes]") {
    const glm::uvec3 counts(6u, 4u, 5u);
    const glm::ivec3 from(3, -1, 10);
    const auto inside = [&](const glm::ivec3& a, const glm::ivec3& w) {
        return glm::all(glm::greaterThanEqual(w, a)) && glm::all(glm::lessThan(w, a + glm::ivec3(counts)));
    };
    for (const glm::ivec3 d : {glm::ivec3(1, 0, 0), glm::ivec3(-2, 0, 0), glm::ivec3(0, 3, 0), glm::ivec3(1, -1, 2),
                               glm::ivec3(-5, 0, 4), glm::ivec3(0, 0, 0)}) {
        const glm::ivec3 to = from + d;
        const EnteringLayers e = entering_layers(from, to, counts);
        REQUIRE_FALSE(e.everything);
        // Every probe of every slab is new; every new cell is in some slab.
        std::set<std::uint32_t> covered;
        for (std::uint32_t k = 0; k < e.count; ++k) {
            const std::uint32_t n = slab_probes(e.slabs[k], to, counts);
            CHECK(n == e.slabs[k].layers * (counts.x * counts.y * counts.z / counts[e.slabs[k].axis]));
            for (std::uint32_t i = 0; i < n; ++i) {
                const glm::uvec3 c = slab_probe(e.slabs[k], to, counts, i);
                REQUIRE(glm::all(glm::lessThan(c, counts)));
                CHECK_FALSE(inside(from, to + glm::ivec3(c)));
                covered.insert(c.x + counts.x * (c.y + counts.y * c.z));
            }
        }
        std::size_t fresh = 0;
        for (std::uint32_t z = 0; z < counts.z; ++z) {
            for (std::uint32_t y = 0; y < counts.y; ++y) {
                for (std::uint32_t x = 0; x < counts.x; ++x) {
                    if (inside(from, to + glm::ivec3(x, y, z))) continue;
                    ++fresh;
                    CHECK(covered.count(x + counts.x * (y + counts.y * z)) == 1);
                }
            }
        }
        CHECK(covered.size() == fresh);
    }
    // A move by the grid's size or more on some axis: nothing stays.
    CHECK(entering_layers(from, from + glm::ivec3(0, 4, 0), counts).everything);
    CHECK(entering_layers(from, from + glm::ivec3(-9, 1, 0), counts).everything);
    // A slab that has since left the grid holds no probe.
    const EnteringLayers e = entering_layers(from, from + glm::ivec3(1, 0, 0), counts);
    REQUIRE(e.count == 1);
    CHECK(slab_probes(e.slabs[0], from + glm::ivec3(1, 0, 0), counts) == counts.y * counts.z);
    CHECK(slab_probes(e.slabs[0], from + glm::ivec3(1 - 6, 0, 0), counts) == 0);
}

TEST_CASE("ray tracing scene: vegetation is chosen again around a volume that moves", "[probes]") {
    // A row of 100 trees along x, one every 10 m; 10 are traced.
    auto trees = std::make_shared<std::vector<vegetation::Instance>>();
    for (int i = 0; i < 100; ++i) {
        vegetation::Instance t;
        t.position = glm::vec3(10.0f * static_cast<float>(i), 0.0f, 0.0f);
        t.scale = 1.0f;
        trees->push_back(t);
    }
    RenderVegetation veg;
    veg.enabled = true;
    RenderVegetationLayer& layer = veg.layers.emplace_back();
    layer.model = 3;
    layer.instances = trees;
    RayTracedOutdoor outdoor;
    const auto model_index = [](RenderModelId id) { return id == 3 ? 0u : ~0u; };
    outdoor.select_vegetation(veg, model_index, {}, 10);
    REQUIRE(outdoor.vegetation().size() == 10);
    const auto xs = [&] {
        std::vector<float> v;
        for (const RayTracedScene::Instance& i : outdoor.vegetation()) v.push_back(i.world[3].x);
        std::sort(v.begin(), v.end());
        return v;
    };
    // A volume around x = 200: the ten nearest trees.
    std::array<RayTracedOutdoor::Box, 1> box = {
        RayTracedOutdoor::Box{glm::vec3(190.0f, -5.0f, -20.0f), glm::vec3(210.0f, 5.0f, 20.0f)}};
    CHECK(outdoor.refocus(box));
    std::vector<float> got = xs();
    REQUIRE(got.size() == 10);
    CHECK(got.front() >= 150.0f);
    CHECK(got.back() <= 250.0f);
    CHECK(std::find(got.begin(), got.end(), 200.0f) != got.end());
    // A small move (under a quarter of the box) keeps the choice; a large one moves it.
    box[0].min.x += 4.0f;
    box[0].max.x += 4.0f;
    CHECK_FALSE(outdoor.refocus(box));
    box[0].min.x += 600.0f;
    box[0].max.x += 600.0f;
    CHECK(outdoor.refocus(box));
    got = xs();
    CHECK(got.front() >= 750.0f);
    CHECK(outdoor.refocus_count() == 2);
}
