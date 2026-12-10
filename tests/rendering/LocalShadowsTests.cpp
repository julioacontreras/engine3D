#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cstring>
#include <set>
#include <vector>

#include "rendering/LocalShadows.h"

using namespace engine;

namespace {

// A frustum that contains everything.
FrustumPlanes everything() {
    FrustumPlanes p{};
    for (glm::vec4& plane : p) plane = glm::vec4(0.0f, 0.0f, 0.0f, 1.0f);
    return p;
}

LocalShadowLight point(std::uint32_t id, glm::vec3 position, float range = 8.0f) {
    LocalShadowLight l;
    l.id = id;
    l.gpu_index = id;
    l.position = position;
    l.range = range;
    return l;
}

LocalShadowLight spot(std::uint32_t id, glm::vec3 position) {
    LocalShadowLight l = point(id, position);
    l.spot = true;
    l.direction = glm::vec3(0.0f, -1.0f, 0.0f);
    l.outer_cone = glm::radians(30.0f);
    return l;
}

LocalShadowCaster box(glm::vec3 center, std::uint64_t key) {
    return {center - glm::vec3(0.5f), center + glm::vec3(0.5f), key};
}

std::set<std::uint32_t> layers_of(const LocalShadowPlanner& p) {
    std::set<std::uint32_t> out;
    for (const LocalShadowView& v : p.views()) out.insert(v.layer);
    return out;
}

float fade_of(const gpu::LocalShadowData& d, std::uint32_t light) {
    float f = 0.0f;
    std::memcpy(&f, &d.lights[light].z, sizeof(float));
    return f;
}

}  // namespace

TEST_CASE("a point light takes six layers and a spot light one", "[local_shadows]") {
    LocalShadowPlanner planner;
    LocalShadowSettings settings;
    const std::vector<LocalShadowLight> lights = {point(0, {0, 2, 0}), spot(1, {10, 4, 0})};
    planner.plan(lights, everything(), glm::vec3(0, 2, 5), {}, settings, 1.0f / 60.0f);
    REQUIRE(planner.shadowed_lights() == 2);
    REQUIRE(planner.used_layers() == 7);
    REQUIRE(planner.views().size() == 7);
    REQUIRE(layers_of(planner).size() == 7);
}

TEST_CASE("the light and layer budgets keep the most important lights", "[local_shadows]") {
    LocalShadowPlanner planner;
    LocalShadowSettings settings;
    settings.max_lights = 2;
    // Four point lights at growing distance from the camera at the origin.
    std::vector<LocalShadowLight> lights;
    for (std::uint32_t i = 0; i < 4; ++i) lights.push_back(point(i, {0, 0, -3.0f - 6.0f * i}));
    planner.plan(lights, everything(), glm::vec3(0.0f), {}, settings, 1.0f / 60.0f);
    REQUIRE(planner.shadowed_lights() == 2);

    gpu::LocalShadowData data{};
    planner.fill(data, 1.5f, true);
    // The two nearest have their layers (fade still 0 until rendered views count as complete).
    REQUIRE((data.lights[0].y >> 16) == 6);
    REQUIRE((data.lights[1].y >> 16) == 6);
    REQUIRE((data.lights[2].y >> 16) == 0);
    REQUIRE((data.lights[3].y >> 16) == 0);

    // Layer budget: 24 layers fit four point lights, 13 fit two.
    LocalShadowPlanner small;
    settings.max_lights = 8;
    settings.layers = 13;
    small.plan(lights, everything(), glm::vec3(0.0f), {}, settings, 1.0f / 60.0f);
    REQUIRE(small.shadowed_lights() == 2);
    REQUIRE(small.used_layers() <= 13);
}

TEST_CASE("assignment is stable: similar lights do not swap and keep their layers", "[local_shadows]") {
    LocalShadowPlanner planner;
    LocalShadowSettings settings;
    settings.max_lights = 1;
    std::vector<LocalShadowLight> lights = {point(0, {-1, 0, -5}), point(1, {1, 0, -5})};
    glm::vec3 camera(-0.1f, 0.0f, 0.0f);  // light 0 slightly closer
    planner.plan(lights, everything(), camera, {}, settings, 1.0f / 60.0f);
    gpu::LocalShadowData first{};
    planner.fill(first, 1.5f, true);
    REQUIRE((first.lights[0].y >> 16) == 6);

    // The camera drifts so that light 1 becomes a little closer: within the keep bonus.
    camera = glm::vec3(0.3f, 0.0f, 0.0f);
    for (int frame = 0; frame < 10; ++frame) planner.plan(lights, everything(), camera, {}, settings, 1.0f / 60.0f);
    gpu::LocalShadowData later{};
    planner.fill(later, 1.5f, true);
    REQUIRE((later.lights[0].y >> 16) == 6);
    REQUIRE((later.lights[1].y >> 16) == 0);
    REQUIRE(later.lights[0].x == first.lights[0].x);
    REQUIRE(later.lights[0].y == first.lights[0].y);
}

TEST_CASE("static shadows are cached; a moving caster re-renders only the views it touches", "[local_shadows]") {
    LocalShadowPlanner planner;
    LocalShadowSettings settings;
    const std::vector<LocalShadowLight> lights = {point(0, {0, 2, 0})};
    std::vector<LocalShadowCaster> casters = {box({0, 0, 0}, 11), box({3, 2, 0}, 22)};
    const float dt = 1.0f / 60.0f;

    planner.plan(lights, everything(), glm::vec3(0, 2, 5), casters, settings, dt);
    REQUIRE(planner.views().size() == 6);
    planner.plan(lights, everything(), glm::vec3(0, 2, 5), casters, settings, dt);
    REQUIRE(planner.views().empty());

    // The caster on the +X side moves (new key): only the +X face re-renders.
    casters[1].key = 23;
    planner.plan(lights, everything(), glm::vec3(0, 2, 5), casters, settings, dt);
    REQUIRE(planner.views().size() == 1);

    // Moving the light re-renders all of its faces.
    std::vector<LocalShadowLight> moved = lights;
    moved[0].position.x += 0.1f;
    planner.plan(moved, everything(), glm::vec3(0, 2, 5), casters, settings, dt);
    REQUIRE(planner.views().size() == 6);

    // Without the cache every view renders every frame.
    settings.cache = false;
    planner.plan(moved, everything(), glm::vec3(0, 2, 5), casters, settings, dt);
    REQUIRE(planner.views().size() == 6);
}

TEST_CASE("the per-frame view budget spreads the first render over frames", "[local_shadows]") {
    LocalShadowPlanner planner;
    LocalShadowSettings settings;
    settings.views_per_frame = 4;
    const std::vector<LocalShadowLight> lights = {point(0, {0, 2, 0}), point(1, {6, 2, 0})};
    std::uint32_t total = 0;
    for (int frame = 0; frame < 3; ++frame) {
        planner.plan(lights, everything(), glm::vec3(0, 2, 5), {}, settings, 1.0f / 60.0f);
        REQUIRE(planner.views().size() <= 4);
        total += static_cast<std::uint32_t>(planner.views().size());
    }
    REQUIRE(total == 12);
    planner.plan(lights, everything(), glm::vec3(0, 2, 5), {}, settings, 1.0f / 60.0f);
    REQUIRE(planner.views().empty());
}

TEST_CASE("shadows fade in once rendered and fade out before their layers are released", "[local_shadows]") {
    LocalShadowPlanner planner;
    LocalShadowSettings settings;
    settings.fade_seconds = 0.25f;
    settings.max_lights = 1;
    const float dt = 0.1f;
    std::vector<LocalShadowLight> lights = {point(0, {0, 0, -4})};
    planner.plan(lights, everything(), glm::vec3(0.0f), {}, settings, dt);
    gpu::LocalShadowData d{};
    planner.fill(d, 1.5f, true);
    const float f1 = fade_of(d, 0);
    REQUIRE(f1 > 0.0f);
    REQUIRE(f1 < 1.0f);
    for (int i = 0; i < 5; ++i) planner.plan(lights, everything(), glm::vec3(0.0f), {}, settings, dt);
    planner.fill(d, 1.5f, true);
    REQUIRE(fade_of(d, 0) == Catch::Approx(1.0f));

    // A much more important light appears: they crossfade (light 0 keeps its layers while it
    // fades out), then light 0's layers are released.
    lights.push_back(point(1, {0, 0, -1.0f}, 20.0f));
    planner.plan(lights, everything(), glm::vec3(0.0f), {}, settings, dt);
    planner.fill(d, 1.5f, true);
    REQUIRE(fade_of(d, 0) < 1.0f);
    REQUIRE((d.lights[0].y >> 16) == 6);
    REQUIRE(planner.used_layers() == 12);
    for (int i = 0; i < 10; ++i) planner.plan(lights, everything(), glm::vec3(0.0f), {}, settings, dt);
    planner.fill(d, 1.5f, true);
    REQUIRE((d.lights[0].y >> 16) == 0);
    REQUIRE((d.lights[1].y >> 16) == 6);
    REQUIRE(planner.used_layers() == 6);
}

TEST_CASE("disabled shadows give no shader data", "[local_shadows]") {
    LocalShadowPlanner planner;
    const std::vector<LocalShadowLight> lights = {spot(0, {0, 4, 0})};
    planner.plan(lights, everything(), glm::vec3(0.0f), {}, LocalShadowSettings{}, 1.0f);
    gpu::LocalShadowData d{};
    planner.fill(d, 1.5f, false);
    REQUIRE(d.params.w == 0.0f);
    REQUIRE((d.lights[0].y >> 16) == 0);
}

TEST_CASE("a cube face projects points in front of it inside the guard band", "[local_shadows]") {
    const LocalShadowLight l = point(0, {0, 0, 0});
    float texel = 0.0f, near_plane = 0.0f;
    // Face +X looks down +X; a point 45 degrees off axis lands just inside the edge.
    const glm::mat4 m = local_shadow_view_proj(l, 0, 1024, 3, texel, near_plane);
    const glm::vec4 c = m * glm::vec4(2.0f, 1.99f, 0.0f, 1.0f);
    REQUIRE(c.w > 0.0f);
    const glm::vec3 ndc = glm::vec3(c) / c.w;
    REQUIRE(std::abs(ndc.x) < 1.0f);
    REQUIRE(std::abs(ndc.y) < 1.0f);
    REQUIRE(std::abs(ndc.y) > 0.98f);
    REQUIRE(ndc.z > 0.0f);
    REQUIRE(ndc.z < 1.0f);
    REQUIRE(texel > 0.0f);
    REQUIRE(near_plane > 0.0f);
}
