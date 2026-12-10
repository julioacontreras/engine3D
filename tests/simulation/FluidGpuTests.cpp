// Fluid (Phase 9d): the GPU simulation (fluid_simulate.slang, run by FluidRenderer) against the
// CPU reference solver (simulation/FluidSolver.cpp), and its conservation over a long run.
// Runs the real compute shaders on the GPU (no window); skipped when no GPU device can be
// created.

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "TempGameFolder.h"
#include "ecs/Components.h"
#include "physics/ScenePhysics.h"
#include "rendering/FluidRenderer.h"
#include "rendering/ShaderHotReload.h"
#include "rendering/UniformRing.h"
#include "rendering/rhi/Device.h"
#include "simulation/FluidController.h"
#include "runtime/GameSession.h"
#include "simulation/FluidSolver.h"

using namespace engine;

namespace {

struct GpuParticle {
    glm::vec3 x{0.0f};
    float foam = 0.0f;
    glm::vec3 v{0.0f};
    float density = 0.0f;
};

fluid::FluidDesc tank() {
    fluid::FluidDesc d;
    d.bounds_min = glm::vec3(0.0f);
    d.bounds_max = glm::vec3(0.8f, 0.8f, 0.4f);
    d.particle_radius = 0.025f;
    d.max_particles = 8192;
    d.blocks.push_back({glm::vec3(0.0f), glm::vec3(0.3f, 0.4f, 0.4f), glm::vec3(0.0f)});
    return d;
}

// Drives FluidRenderer's simulation outside the frame loop: one fixed step per call.
struct GpuFluid {
    rhi::Device& device;
    PipelineRegistry pipelines;
    FluidRenderer renderer;
    UniformRing ring;
    fluid::FluidController controller;
    rhi::BufferHandle readback;

    explicit GpuFluid(rhi::Device& d) : device(d) {}
    ~GpuFluid() {
        if (readback.valid()) device.destroy(readback);
        ring.shutdown(device);
        renderer.shutdown(device);
        pipelines.destroy_all(device);
    }

    bool start(const fluid::FluidDesc& desc) {
        if (!renderer.init(device, pipelines, FluidRenderer::Formats{}) || !ring.init(device, 64 * 1024)) return false;
        RenderFluidAsset a;
        a.enabled = true;
        a.desc = desc;
        renderer.commit(a);
        controller.start(desc, glm::vec3(0.0f), 1);
        rhi::BufferDesc bd;
        bd.size = renderer.export_bytes();
        bd.usage = rhi::BufferUsage::Storage;
        bd.memory = rhi::MemoryType::Readback;
        readback = device.create_buffer(bd);
        return renderer.active() && readback.valid();
    }

    void step(float dt) {
        controller.fixed_step(dt);
        RenderFluid f;
        f.enabled = true;
        f.generation = 1;
        f.desc = &controller.desc();
        f.frame = controller.take_frame();
        f.feedback = &controller.feedback();
        renderer.set(f);
        ring.begin_frame(0);
        FluidRenderer::FrameInputs in;
        renderer.prepare(ring, in);
        rhi::CommandList& cmd = device.begin_immediate();
        renderer.record_simulation(cmd, rhi::kNoTiming);
        device.submit_immediate();
    }

    std::vector<GpuParticle> particles() {
        rhi::CommandList& cmd = device.begin_immediate();
        renderer.record_export(cmd, readback);
        device.submit_immediate();
        const auto* data = static_cast<const std::uint8_t*>(device.mapped_data(readback));
        std::uint32_t n = 0;
        std::memcpy(&n, data, 4);
        std::vector<GpuParticle> out(n);
        std::memcpy(out.data(), data + 16, std::size_t{n} * sizeof(GpuParticle));
        return out;
    }
};

}  // namespace

TEST_CASE("fluid: one GPU step equals the CPU reference solver", "[fluid][gpu]") {
    rhi::DeviceDesc dd;
    dd.shader_dir = ENGINE_SHADER_DIR;
    dd.frames_in_flight = 1;
    std::unique_ptr<rhi::Device> device = rhi::create_device(dd);
    if (!device) SKIP("no GPU device");
    const fluid::FluidDesc desc = tank();
    GpuFluid gpu(*device);
    REQUIRE(gpu.start(desc));
    fluid::Solver cpu;
    cpu.init(desc, glm::vec3(0.0f));

    for (int frame = 0; frame < 3; ++frame) {
        gpu.step(1.0f / 60.0f);
        cpu.step(1.0f / 60.0f);
    }
    const std::vector<GpuParticle> g = gpu.particles();
    REQUIRE(g.size() == cpu.count());
    // The GPU keeps its particles in cell order: match each to the nearest CPU particle.
    float worst = 0.0f, worst_v = 0.0f, worst_density = 0.0f;
    for (const GpuParticle& p : g) {
        float best = 1e9f;
        const fluid::Solver::Particle* match = nullptr;
        for (const auto& q : cpu.particles()) {
            const float d = glm::length(q.x - p.x);
            if (d < best) {
                best = d;
                match = &q;
            }
        }
        worst = std::max(worst, best);
        worst_v = std::max(worst_v, glm::length(match->v - p.v));
        worst_density = std::max(worst_density, std::abs(match->density - p.density));
    }
    INFO("worst position " << worst << " m, velocity " << worst_v << " m/s, density " << worst_density);
    // Float differences between GPU and CPU math (FMA contraction, fast reciprocals): 2e-4 m
    // and 1e-3 on Apple GPUs, up to 3.2e-4 m and 1.3e-3 on Mesa's llvmpipe (Linux CI).
    CHECK(worst < 5e-4f);
    CHECK(worst_v < 2e-2f);
    CHECK(worst_density < 2e-3f);
}

TEST_CASE("fluid: the GPU dam break conserves its particles and settles", "[fluid][gpu]") {
    rhi::DeviceDesc dd;
    dd.shader_dir = ENGINE_SHADER_DIR;
    dd.frames_in_flight = 1;
    std::unique_ptr<rhi::Device> device = rhi::create_device(dd);
    if (!device) SKIP("no GPU device");
    fluid::FluidDesc desc = tank();
    // Larger: 4 x the CPU test's water. Both the default solver settings and two substeps.
    desc.bounds_max = glm::vec3(1.6f, 1.0f, 0.8f);
    desc.blocks[0].max = glm::vec3(0.6f, 0.6f, 0.8f);
    desc.max_particles = 16384;
    const auto [substeps, iterations] = GENERATE(std::pair{1u, 4u}, std::pair{2u, 3u});
    desc.substeps = substeps;
    desc.iterations = iterations;
    INFO("substeps " << substeps << ", iterations " << iterations);
    GpuFluid gpu(*device);
    REQUIRE(gpu.start(desc));
    gpu.step(1.0f / 60.0f);
    const std::size_t n0 = gpu.particles().size();
    REQUIRE(n0 == 12u * 12u * 16u);
    // The GPU solver's atomics (cell counts, scatter order) make the particle order, and so
    // the float sums, differ from run to run: a single splashing particle can be anywhere.
    // The checks are on percentiles of the whole body of water (robust to the odd particle),
    // with loose bounds on the extremes, after enough frames to settle on any run.
    float early = 0.0f;
    for (int frame = 1; frame < 420; ++frame) {
        gpu.step(1.0f / 60.0f);
        if (frame < 60 && frame % 5 == 0) {
            for (const GpuParticle& p : gpu.particles()) early = std::max(early, glm::length(p.v));
        }
    }
    const std::vector<GpuParticle> g = gpu.particles();
    CHECK(g.size() == n0);
    std::vector<float> heights, speeds;
    float density = 0.0f;
    bool inside = true, finite = true;
    std::size_t low = 0;
    for (const GpuParticle& p : g) {
        finite = finite && std::isfinite(p.x.x) && std::isfinite(p.x.y) && std::isfinite(p.x.z);
        inside = inside && glm::all(glm::greaterThanEqual(p.x, desc.bounds_min - 1e-4f)) &&
                 glm::all(glm::lessThanEqual(p.x, desc.bounds_max + 1e-4f));
        heights.push_back(p.x.y);
        speeds.push_back(glm::length(p.v));
        if (p.x.y < 0.06f) {
            density += p.density;
            ++low;
        }
    }
    REQUIRE(!heights.empty());
    std::sort(heights.begin(), heights.end());
    std::sort(speeds.begin(), speeds.end());
    const auto pct = [](const std::vector<float>& v, double q) { return v[static_cast<std::size_t>(q * (v.size() - 1))]; };
    const float top99 = pct(heights, 0.99), top = heights.back();
    const float speed99 = pct(speeds, 0.99), speed50 = pct(speeds, 0.5), speed = speeds.back();
    density /= static_cast<float>(std::max<std::size_t>(low, 1));
    INFO("top p99 " << top99 << " max " << top << "; speed median " << speed50 << " p99 " << speed99 << " max "
                    << speed << "; early max speed " << early << "; bottom density " << density);
    CHECK(finite);
    CHECK(inside);
    CHECK(early > 1.0f);
    CHECK(early < 6.0f);
    // 0.6 x 0.6 x 0.8 m of water over 1.6 x 0.8 m: 0.225 m deep at rest.
    CHECK(top99 < 0.3f);
    CHECK(top < 0.6f);
    CHECK(speed50 < 0.15f);
    CHECK(speed99 < 0.5f);
    CHECK(speed < 2.0f);
    CHECK(std::abs(density - 1.0f) < 0.08f);
}

// The whole path headless, on the GPU: a session with a tank of water and two bodies, its render
// frame into the renderer's compute passes, the statistics readback (the water columns and the
// occupancy) back into the session, and the physics floating the light body by the volume of
// particle water it displaces (Buoyancy::Volume).
TEST_CASE("fluid: a light body floats on the GPU water at its waterline and a heavy one sinks",
          "[fluid][gpu][buoyancy][session]") {
    rhi::DeviceDesc dd;
    dd.shader_dir = ENGINE_SHADER_DIR;
    dd.frames_in_flight = 1;
    std::unique_ptr<rhi::Device> device = rhi::create_device(dd);
    if (!device) SKIP("no GPU device");

    test::TempGameFolder game;
    // A closed tank 1.2 x 0.8 x 1.2 m; water 0.3 m deep (a block of particles), a 0.3 m cube of
    // 400 kg/m^3 (floats 12 cm deep) and one of 2000 kg/m^3 (sinks) dropped from above.
    game.write("scenes/main.json", R"({ "format_version": 1, "entities": [
        { "id": "camera", "transform": { "position": [0, 3, 6] }, "camera": {} },
        { "id": "water", "fluid": { "bounds": { "min": [-0.6, 0, -0.6], "max": [0.6, 0.8, 0.6] },
            "particle_radius": 0.025, "max_particles": 8192,
            "blocks": [ { "min": [-0.6, 0, -0.6], "max": [0.6, 0.3, 0.6] } ] } },
        { "id": "wood", "transform": { "position": [-0.25, 0.55, 0] }, "rigid_body": { "mass": 10.8 },
          "collider": { "shape": "box", "size": [0.3, 0.3, 0.3] } },
        { "id": "stone", "transform": { "position": [0.25, 0.55, 0] }, "rigid_body": { "mass": 54 },
          "collider": { "shape": "box", "size": [0.3, 0.3, 0.3] } },
        { "id": "tank_floor", "transform": { "position": [0, -0.1, 0] }, "collider": { "shape": "box", "size": [3, 0.2, 3] } }
    ] })");
    GameSessionDesc sd;
    sd.game_folder = game.path();
    sd.start_scene = "scenes/main.json";
    sd.hot_reload = false;
    GameSession session;
    REQUIRE(session.init(sd));
    fluid::FluidController* controller = session.fluid();
    REQUIRE(controller != nullptr);
    ScenePhysics* physics = session.physics();
    REQUIRE(physics != nullptr);

    PipelineRegistry pipelines;
    FluidRenderer renderer;
    UniformRing ring;
    REQUIRE(renderer.init(*device, pipelines, FluidRenderer::Formats{}));
    REQUIRE(ring.init(*device, 256 * 1024));
    renderer.commit(session.render_assets().fluid);
    REQUIRE(renderer.active());

    const entt::entity wood = session.scene().find("wood"), stone = session.scene().find("stone");
    auto pos = [&](entt::entity e) { return session.scene().registry().get<Transform>(e).world_position(); };
    RenderWorld world;
    constexpr double kDt = 1.0 / 60.0;
    for (int frame = 0; frame < 960; ++frame) {
        session.fixed_update(kDt);
        session.update(kDt, 1.0);
        session.build_render_world(world);
        renderer.set(world.fluid);
        ring.begin_frame(0);
        FluidRenderer::FrameInputs in;
        renderer.prepare(ring, in);
        rhi::CommandList& cmd = device->begin_immediate();
        renderer.record_simulation(cmd, rhi::kNoTiming);
        device->submit_immediate();
    }
    const fluid::FluidFeedback& fb = controller->feedback();
    REQUIRE(fb.valid);
    REQUIRE(fb.columns.size() == std::size_t{fb.columns_x} * fb.columns_z);
    const SceneFluid& scene_fluid = session.scene_fluid();
    const float level = scene_fluid.surface().mean_height();
    INFO("surface " << level << " m, wood at " << pos(wood).y << ", stone at " << pos(stone).y << ", particles "
                    << fb.count);
    // 1.2 x 1.2 x 0.3 m of water settles near 0.3 m (the block's own height, give or take the
    // cube's displacement: 0.011 m^3 / 1.44 m^2 under 1 cm).
    CHECK(level == Catch::Approx(0.31f).margin(0.04f));
    // The wood floats with 40% of it under: its centre 3 cm over the waterline; the stone sits
    // on the tank's floor under the water.
    CHECK(pos(wood).y == Catch::Approx(level + 0.03f).margin(0.04f));
    CHECK(pos(stone).y < 0.2f);
    // Buoyancy::Volume (the default): the wood displaces 40% of its volume.
    REQUIRE(scene_fluid.volume_buoyancy());
    INFO("wood submerged " << scene_fluid.submerged(wood));
    CHECK(scene_fluid.submerged(wood) == Catch::Approx(0.4f).margin(0.08f));
    const PhysicsBody* wb = physics->find(wood);
    REQUIRE(wb != nullptr);
    CHECK(glm::length(physics->world().linear_velocity(wb->body)) < 0.3f);
    CHECK(fb.dropped == 0u);

    renderer.shutdown(*device);
    ring.shutdown(*device);
    pipelines.destroy_all(*device);
}

// Not run by default (hidden tag): the simulation's GPU time per fixed step at 126k particles,
// the 2.9 m^3 dam break of the README's measurements (box 3 x 1.6 x 2.4 m, radius 1.4 cm).
// `engine_tests "[fluid-bench]"`; FLUID_WARM=N sets the steps before measuring (default 240, the
// wave still running). Even steps: the GPU time of the whole step's submission; odd steps: every
// pass submitted on its own (FluidRenderer::pass_hook), summed per pass label. Also the
// neighbour search's load: candidates per particle (the particles of the 27 cells around it) and
// the densest cell, on the CPU from the exported state.
TEST_CASE("fluid: simulation time at 126k particles", "[.][fluid-bench]") {
    rhi::DeviceDesc dd;
    dd.shader_dir = ENGINE_SHADER_DIR;
    dd.frames_in_flight = 1;
    std::unique_ptr<rhi::Device> device = rhi::create_device(dd);
    if (!device) SKIP("no GPU device");
    fluid::FluidDesc desc;
    desc.bounds_min = glm::vec3(0.0f);
    desc.bounds_max = glm::vec3(3.0f, 1.6f, 2.4f);
    desc.particle_radius = 0.014f;
    desc.max_particles = 131072;
    desc.blocks.push_back({glm::vec3(0.0f), glm::vec3(1.5f, 0.8f, 2.4f), glm::vec3(0.0f)});
    GpuFluid gpu(*device);
    REQUIRE(gpu.start(desc));
    const int warm = std::getenv("FLUID_WARM") ? std::atoi(std::getenv("FLUID_WARM")) : 240;
    for (int frame = 0; frame < warm; ++frame) gpu.step(1.0f / 60.0f);

    const std::vector<GpuParticle> g = gpu.particles();
    const fluid::GridLayout gl = fluid::grid_layout(desc);
    std::vector<std::uint32_t> count(gl.cells, 0);
    auto cell_of = [&](const glm::vec3& x) {
        return glm::clamp(glm::ivec3(glm::floor((x - gl.origin) / gl.cell)), glm::ivec3(0), glm::ivec3(gl.dims) - 1);
    };
    std::uint32_t densest = 0;
    for (const GpuParticle& p : g) {
        const glm::ivec3 c = cell_of(p.x);
        densest = std::max(densest, ++count[(c.z * gl.dims.y + c.y) * gl.dims.x + c.x]);
    }
    double candidates = 0.0;
    for (const GpuParticle& p : g) {
        const glm::ivec3 c = cell_of(p.x);
        for (int dz = -1; dz <= 1; ++dz)
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    const glm::ivec3 q = c + glm::ivec3(dx, dy, dz);
                    if (glm::any(glm::lessThan(q, glm::ivec3(0))) || glm::any(glm::greaterThanEqual(q, glm::ivec3(gl.dims)))) continue;
                    candidates += count[(q.z * gl.dims.y + q.y) * gl.dims.x + q.x];
                }
    }

    std::vector<double> whole;
    std::map<std::string, std::vector<double>> per_pass;
    std::map<std::string, double> sums;
    for (int step = 0; step < 240; ++step) {
        const bool split = (step & 1) != 0;
        gpu.controller.fixed_step(1.0f / 60.0f);
        RenderFluid f;
        f.enabled = true;
        f.generation = 1;
        f.desc = &gpu.controller.desc();
        f.frame = gpu.controller.take_frame();
        f.feedback = &gpu.controller.feedback();
        gpu.renderer.set(f);
        gpu.ring.begin_frame(0);
        FluidRenderer::FrameInputs in;
        gpu.renderer.prepare(gpu.ring, in);
        sums.clear();
        if (split) {
            gpu.renderer.pass_hook = [&](std::string_view label) {
                double ms = 0.0;
                device->submit_immediate(&ms);
                sums[std::string(label)] += ms;
                device->begin_immediate();
            };
        }
        rhi::CommandList& cmd = device->begin_immediate();
        gpu.renderer.record_simulation(cmd, rhi::kNoTiming);
        double ms = 0.0;
        device->submit_immediate(&ms);
        gpu.renderer.pass_hook = nullptr;
        if (split) {
            for (const auto& [label, t] : sums) per_pass[label].push_back(t);
        } else {
            whole.push_back(ms);
        }
    }
    auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    std::string text;
    for (const auto& [label, t] : per_pass) {
        if (median(t) >= 0.01) text += "  " + label + " " + std::to_string(median(t)) + " ms\n";
    }
    WARN("126k dam break: " << g.size() << " particles, step GPU median " << median(whole) << " ms; candidates per particle "
                            << candidates / static_cast<double>(std::max<std::size_t>(g.size(), 1)) << ", densest cell "
                            << densest << "\nper pass (each submitted alone):\n"
                            << text);
    CHECK(g.size() > 120000u);
}

// The GPU side of FluidTests' corner case (fluid_common.slang pairGradient): a dam break
// (0.4 x 0.4 x 0.64 m of water, 12800 particles, in a 0.8 x 0.8 x 0.64 m box) after its wave has
// run into the far corners. Before, 24000 pairs of particles sat on the same points there, up to
// 197 particles in one spacing cube (the 126k dam break: a quarter of its particles on one point,
// and a neighbour search of several milliseconds per step).
TEST_CASE("fluid: GPU particles thrown into a corner do not collapse onto one point", "[fluid][gpu]") {
    rhi::DeviceDesc dd;
    dd.shader_dir = ENGINE_SHADER_DIR;
    dd.frames_in_flight = 1;
    std::unique_ptr<rhi::Device> device = rhi::create_device(dd);
    if (!device) SKIP("no GPU device");
    fluid::FluidDesc desc;
    desc.bounds_min = glm::vec3(0.0f);
    desc.bounds_max = glm::vec3(0.8f, 0.8f, 0.64f);
    desc.particle_radius = 0.01f;
    desc.max_particles = 16384;
    desc.blocks.push_back({glm::vec3(0.0f), glm::vec3(0.4f, 0.4f, 0.64f), glm::vec3(0.0f)});
    GpuFluid gpu(*device);
    REQUIRE(gpu.start(desc));
    for (int frame = 0; frame < 400; ++frame) gpu.step(1.0f / 60.0f);
    const std::vector<GpuParticle> g = gpu.particles();
    REQUIRE(!g.empty());
    // Pairs at (nearly) the same point, over a grid of spacing-sized cells.
    const float sp = 2.0f * desc.particle_radius;
    std::vector<std::pair<std::uint64_t, std::size_t>> keyed;
    keyed.reserve(g.size());
    for (std::size_t i = 0; i < g.size(); ++i) {
        const glm::uvec3 c = glm::uvec3(glm::clamp(g[i].x / sp, glm::vec3(0.0f), glm::vec3(1023.0f)));
        keyed.push_back({(std::uint64_t{c.z} << 20) | (std::uint64_t{c.y} << 10) | c.x, i});
    }
    std::sort(keyed.begin(), keyed.end());
    std::size_t coincident = 0, densest = 0;
    for (std::size_t a = 0; a < keyed.size();) {
        std::size_t b = a;
        while (b < keyed.size() && keyed[b].first == keyed[a].first) ++b;
        densest = std::max(densest, b - a);
        for (std::size_t i = a; i < b; ++i) {
            for (std::size_t j = i + 1; j < b; ++j) {
                if (glm::length(g[keyed[i].second].x - g[keyed[j].second].x) < 1e-3f * sp) ++coincident;
            }
        }
        a = b;
    }
    INFO(g.size() << " particles, " << coincident << " coincident pairs, at most " << densest << " in a spacing cube");
    CHECK(coincident < 50u);
    CHECK(densest < 16u);
}

// FluidRenderer::prepare passes the solver only the shapes that reach into the domain (the
// session exports by bounding sphere, which keeps long boxes beside it).
TEST_CASE("fluid: shapes that cannot reach the domain are left out of the simulation", "[fluid][gpu]") {
    rhi::DeviceDesc dd;
    dd.shader_dir = ENGINE_SHADER_DIR;
    dd.frames_in_flight = 1;
    std::unique_ptr<rhi::Device> device = rhi::create_device(dd);
    if (!device) SKIP("no GPU device");
    const fluid::FluidDesc desc = tank();  // 0.8 x 0.8 x 0.4 m from the origin
    GpuFluid gpu(*device);
    REQUIRE(gpu.start(desc));
    std::vector<fluid::CollisionShape> shapes(3);
    shapes[0].position = glm::vec3(0.4f, 0.2f, 0.2f);  // inside
    shapes[0].size = glm::vec3(0.05f);
    shapes[1].position = glm::vec3(0.4f, -0.1f, 4.0f);  // a long ground box beside the tank: its bounding sphere
    shapes[1].size = glm::vec3(8.0f, 0.1f, 3.5f);       // reaches the domain, its box does not
    shapes[2].type = fluid::ShapeType::Sphere;           // touching the wall from outside, within a radius
    shapes[2].position = glm::vec3(1.0f, 0.2f, 0.2f);
    shapes[2].size = glm::vec3(0.21f);
    gpu.controller.fixed_step(1.0f / 60.0f);
    RenderFluid f;
    f.enabled = true;
    f.generation = 1;
    f.desc = &gpu.controller.desc();
    f.frame = gpu.controller.take_frame();
    f.shapes = shapes;
    gpu.renderer.set(f);
    gpu.ring.begin_frame(0);
    FluidRenderer::FrameInputs in;
    gpu.renderer.prepare(gpu.ring, in);
    CHECK(gpu.renderer.stats().shapes == 2u);
}
