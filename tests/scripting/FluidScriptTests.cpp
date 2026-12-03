// Lua API for the particle fluid (Phase 9d; engine/scripting/bindings/Fluid.cpp) against a
// FluidController without a renderer: what scripts queue reaches the frame the renderer takes.

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "TempGameFolder.h"
#include "scene/Scene.h"
#include "scripting/ScriptHost.h"
#include "simulation/FluidController.h"

using namespace engine;
using Catch::Matchers::ContainsSubstring;

namespace {

fluid::FluidDesc pool() {
    fluid::FluidDesc d;
    d.bounds_min = glm::vec3(-1.0f, 0.0f, -1.0f);
    d.bounds_max = glm::vec3(1.0f, 1.0f, 1.0f);
    d.particle_radius = 0.05f;  // spacing 0.1 m
    d.max_particles = 8192;
    fluid::Emitter tap;
    tap.name = "tap";
    tap.position = glm::vec3(0.0f, 0.9f, 0.0f);
    tap.radius = 0.1f;
    tap.speed = 2.0f;
    d.emitters.push_back(tap);
    fluid::Emitter jet;
    jet.position = glm::vec3(0.5f, 0.5f, 0.0f);
    jet.direction = glm::vec3(1.0f, 0.0f, 0.0f);
    jet.enabled = false;
    d.emitters.push_back(jet);
    d.drains.push_back({glm::vec3(-0.1f, 0.0f, -0.1f), glm::vec3(0.1f, 0.1f, 0.1f), true});
    return d;
}

struct Api {
    test::TempGameFolder game;
    std::unique_ptr<Scene> scene = std::make_unique<Scene>();
    ScriptTime time;
    ScriptHost host;
    fluid::FluidController fluid;

    explicit Api(bool with_fluid = true) {
        if (with_fluid) fluid.start(pool(), glm::vec3(10.0f, 0.0f, 0.0f), 1);
        ScriptContext ctx;
        ctx.game_folder = game.path();
        ctx.time = &time;
        if (with_fluid) ctx.fluid = &fluid;
        ctx.instruction_budget = 5'000'000;
        REQUIRE(host.init(*scene, std::move(ctx)));
    }
    void run(std::string_view code) {
        std::string error;
        const bool ok = host.run_string(code, "=test", &error);
        INFO(error);
        REQUIRE(ok);
    }
    std::string run_error(std::string_view code) {
        std::string error;
        REQUIRE_FALSE(host.run_string(code, "=test", &error));
        return error;
    }
};

}  // namespace

TEST_CASE("fluid.*: queries and the domain", "[scripting][fluid]") {
    Api a;
    a.run(R"(
        assert(fluid.exists())
        assert(fluid.capacity() == 8192)
        assert(fluid.count() == 0)
        assert(fluid.volume() == 0)
        local lo, hi = fluid.bounds()
        assert(lo.x == 9 and lo.y == 0 and lo.z == -1)
        assert(hi.x == 11 and hi.y == 1 and hi.z == 1)
        assert(fluid.fill_level() == 0)
        assert(fluid.emitter_count() == 2)
    )");
}

TEST_CASE("fluid.spawn_block queues a lattice clipped to the domain", "[scripting][fluid]") {
    Api a;
    // 0.45 x 0.35 x 0.25 m at 0.1 m spacing: 4 x 3 x 2 = 24 particles. The second block reaches
    // past the domain's top (y = 1) and is clipped to 0.25 m on every axis: 2 x 2 x 2.
    a.run(R"(
        local n = fluid.spawn_block(vec3(9.5, 0, 0), vec3(9.95, 0.35, 0.25), vec3(1, 0, 0))
        assert(n == 24, n)
        assert(fluid.spawn_block(vec3(10, 0.75, 0), vec3(10.25, 1.5, 0.25)) == 8)
        assert(fluid.count() == 32)
    )");
    a.fluid.set_emitter_enabled(0, false);
    a.fluid.fixed_step(1.0f / 60.0f);
    const fluid::FluidFrame f = a.fluid.take_frame();
    CHECK(f.steps == 1u);
    REQUIRE(f.spawns.size() == 2);
    CHECK(f.spawn_particles == 32u);
    CHECK(f.spawns[0].d.x == 24u);
    CHECK(f.spawns[0].b.x == 1.0f);
    CHECK(f.spawns[1].c.w == 24u);
    const std::string e = a.run_error("fluid.spawn_block(vec3(20, 0, 0), vec3(21, 1, 1))");
    CHECK_THAT(e, ContainsSubstring("no particles"));
}

TEST_CASE("fluid.impulse and fluid.clear reach the frame", "[scripting][fluid]") {
    Api a;
    a.run("fluid.impulse(vec3(10, 0.5, 0), 0.3, vec3(0, 4, 0))");
    a.fluid.fixed_step(1.0f / 60.0f);
    fluid::FluidFrame f = a.fluid.take_frame();
    REQUIRE(f.impulses.size() == 1);
    CHECK(f.impulses[0].center_radius == glm::vec4(10.0f, 0.5f, 0.0f, 0.3f));
    CHECK(f.impulses[0].velocity.y == 4.0f);
    CHECK_FALSE(f.clear);
    a.run("fluid.clear()");
    a.fluid.fixed_step(1.0f / 60.0f);
    f = a.fluid.take_frame();
    CHECK(f.clear);
    CHECK_THAT(a.run_error("fluid.impulse(vec3(0, 0, 0), -1, vec3(0, 1, 0))"), ContainsSubstring("positive"));
}

TEST_CASE("fluid emitters by name and index", "[scripting][fluid]") {
    Api a;
    const float full = fluid::full_rate(a.fluid.emitter(0), 0.1f);
    a.run(R"(
        assert(fluid.emitter_enabled("tap"))
        assert(not fluid.emitter_enabled(2))
        assert(fluid.emitter_rate(2) == 0)
        local full = fluid.full_rate("tap")
        assert(math.abs(fluid.emitter_rate(1) - full) < 1e-3)
        fluid.set_emitter_rate("tap", 120)
        assert(fluid.emitter_rate(1) == 120)
        fluid.set_emitter_enabled(2, true)
        assert(fluid.emitter_enabled(2))
        fluid.set_emitter_rate(1, "full")
        fluid.set_drain_enabled(1, false)
    )");
    CHECK(a.fluid.emitter_rate(0) == Catch::Approx(full));
    CHECK(a.fluid.desc().emitters[1].enabled);
    CHECK_FALSE(a.fluid.desc().drains[0].enabled);
    // One step of the full stream: a layer every spacing / speed = 0.05 s, so one layer (at t = 0).
    a.run("fluid.set_emitter_enabled(2, false)");
    a.fluid.fixed_step(1.0f / 60.0f);
    const fluid::FluidFrame f = a.fluid.take_frame();
    REQUIRE(f.spawns.size() == 1);
    CHECK(f.spawns[0].b.w == static_cast<float>(fluid::SpawnBatch::DiscLayer));
    CHECK(f.spawns[0].d.x == fluid::disc_points(0.1f, 0.1f));
    CHECK_THAT(a.run_error("fluid.set_emitter_rate('nozzle', 5)"), ContainsSubstring("no emitter named"));
    CHECK_THAT(a.run_error("fluid.set_emitter_rate(3, 5)"), ContainsSubstring("[1, 2]"));
    CHECK_THAT(a.run_error("fluid.set_emitter_rate(1, -5)"), ContainsSubstring("negative"));
    CHECK_THAT(a.run_error("fluid.set_drain_enabled(2, true)"), ContainsSubstring("[1, 1]"));
}

TEST_CASE("fluid counts come from the GPU feedback", "[scripting][fluid]") {
    Api a;
    fluid::FluidFeedback& fb = a.fluid.feedback();
    fb.valid = true;
    fb.generation = 1;
    fb.count = 4000;
    fb.dropped = 7;
    // 4000 particles x 0.001 m^3 = 4 m^3 over a 2 x 2 m floor: 1 m deep, capped at the domain's height.
    a.run(R"(
        assert(fluid.count() == 4000)
        assert(fluid.dropped() == 7)
        assert(math.abs(fluid.volume() - 4) < 1e-4)
        assert(math.abs(fluid.fill_level() - 1) < 1e-4)
    )");
    fb.count = 2000;
    a.run("assert(math.abs(fluid.fill_level() - 0.5) < 1e-4)");
    // A feedback of an older fluid is ignored.
    fb.generation = 0;
    a.run("assert(fluid.count() == 0)");
}

TEST_CASE("fluid.* without a fluid", "[scripting][fluid]") {
    Api a(false);
    a.run(R"(
        assert(not fluid.exists())
        assert(fluid.count() == 0)
        assert(fluid.capacity() == 0)
        assert(fluid.volume() == 0)
        assert(fluid.fill_level() == nil)
        assert(fluid.bounds() == nil)
        assert(fluid.emitter_count() == 0)
    )");
    CHECK_THAT(a.run_error("fluid.spawn_block(vec3(0, 0, 0), vec3(1, 1, 1))"),
               ContainsSubstring("the scene has no fluid"));
    CHECK_THAT(a.run_error("fluid.clear()"), ContainsSubstring("fluid.clear"));
    CHECK_THAT(a.run_error("fluid.set_emitter_rate(1, 3)"), ContainsSubstring("no fluid"));
}
