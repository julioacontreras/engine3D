// Fluid (Phase 9d): the GPU simulation (fluid_simulate.slang, run by FluidRenderer) against the
// CPU reference solver (simulation/FluidSolver.cpp), and its conservation over a long run.
// Runs the real compute shaders on the GPU (no window); skipped when no GPU device can be
// created.

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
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
// Wall time of each step's submission and wait, median over steps 240-480 (the wave still
// running). `engine_tests "[fluid-bench]"`.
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
    std::vector<double> ms;
    for (int frame = 0; frame < 960; ++frame) {
        const auto t0 = std::chrono::steady_clock::now();
        gpu.step(1.0f / 60.0f);
        const double t = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (frame >= 240) ms.push_back(t);
    }
    std::sort(ms.begin(), ms.end());
    const std::size_t n = gpu.particles().size();
    WARN("126k dam break: " << n << " particles, step median " << ms[ms.size() / 2] << " ms, p10 " << ms[ms.size() / 10]
                            << " ms, p90 " << ms[ms.size() * 9 / 10] << " ms");
    CHECK(n > 120000u);
}
