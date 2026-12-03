// Fluid (Phase 9d): the GPU simulation (fluid_simulate.slang, run by FluidRenderer) against the
// CPU reference solver (simulation/FluidSolver.cpp), and its conservation over a long run.
// Runs the real compute shaders on the GPU (no window); skipped when no GPU device can be
// created.

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

#include "rendering/FluidRenderer.h"
#include "rendering/ShaderHotReload.h"
#include "rendering/UniformRing.h"
#include "rendering/rhi/Device.h"
#include "simulation/FluidController.h"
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
    CHECK(worst < 2e-4f);
    CHECK(worst_v < 2e-2f);
    CHECK(worst_density < 1e-3f);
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
    float early = 0.0f;
    for (int frame = 1; frame < 300; ++frame) {
        gpu.step(1.0f / 60.0f);
        if (frame < 60 && frame % 5 == 0) {
            for (const GpuParticle& p : gpu.particles()) early = std::max(early, glm::length(p.v));
        }
    }
    const std::vector<GpuParticle> g = gpu.particles();
    CHECK(g.size() == n0);
    float top = 0.0f, speed = 0.0f, density = 0.0f;
    bool inside = true, finite = true;
    std::size_t low = 0;
    for (const GpuParticle& p : g) {
        finite = finite && std::isfinite(p.x.x) && std::isfinite(p.x.y) && std::isfinite(p.x.z);
        inside = inside && glm::all(glm::greaterThanEqual(p.x, desc.bounds_min - 1e-4f)) &&
                 glm::all(glm::lessThanEqual(p.x, desc.bounds_max + 1e-4f));
        top = std::max(top, p.x.y);
        speed = std::max(speed, glm::length(p.v));
        if (p.x.y < 0.06f) {
            density += p.density;
            ++low;
        }
    }
    density /= static_cast<float>(std::max<std::size_t>(low, 1));
    INFO("top " << top << " max speed " << speed << " early max speed " << early << " bottom density " << density);
    CHECK(finite);
    CHECK(inside);
    CHECK(early > 1.0f);
    CHECK(early < 6.0f);
    // 0.6 x 0.6 x 0.8 m of water over 1.6 x 0.8 m: 0.225 m deep at rest.
    CHECK(top < 0.33f);
    CHECK(speed < 0.6f);
    CHECK(std::abs(density - 1.0f) < 0.08f);
}
