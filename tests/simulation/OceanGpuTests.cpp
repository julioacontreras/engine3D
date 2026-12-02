// Ocean (Phase 9b): the GPU simulation (ocean_simulate.slang, run by OceanRenderer) and the CPU
// waves (simulation/OceanWaves.cpp with every mode of every cascade) give the same surface.
// Runs the real compute shaders on the GPU (no window); skipped when no GPU device can be
// created.

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>

#include "rendering/OceanRenderer.h"
#include "rendering/ShaderHotReload.h"
#include "rendering/UniformRing.h"
#include "rendering/rhi/Device.h"
#include "simulation/OceanWaves.h"

using namespace engine;

namespace {

float half_to_float(std::uint16_t h) {
    const std::uint32_t sign = (h >> 15) & 1u, exponent = (h >> 10) & 0x1Fu, mantissa = h & 0x3FFu;
    float v = 0.0f;
    if (exponent == 0) {
        v = std::ldexp(static_cast<float>(mantissa), -24);
    } else if (exponent == 31) {
        v = mantissa == 0 ? INFINITY : NAN;
    } else {
        v = std::ldexp(static_cast<float>(mantissa + 1024), static_cast<int>(exponent) - 25);
    }
    return sign != 0 ? -v : v;
}

}  // namespace

TEST_CASE("ocean: GPU waves match the CPU waves", "[ocean][gpu]") {
    rhi::DeviceDesc dd;
    dd.shader_dir = ENGINE_SHADER_DIR;
    dd.frames_in_flight = 1;
    std::unique_ptr<rhi::Device> device = rhi::create_device(dd);
    if (!device) {
        SKIP("no GPU device");
    }
    for (const ocean::WaveModel model : {ocean::WaveModel::Fft, ocean::WaveModel::Gerstner}) {
        PipelineRegistry pipelines;
        OceanRenderer renderer;
        REQUIRE(renderer.init(*device, pipelines, OceanRenderer::Formats{}));
        UniformRing ring;
        REQUIRE(ring.init(*device, 64 * 1024));
        RenderOcean o;
        o.enabled = true;
        o.desc.waves.wind_speed = 9.0f;
        o.desc.waves.wind_direction = 30.0f;
        o.desc.waves.fetch = 120000.0f;
        o.desc.waves.seed = 7;
        o.desc.waves.model = model;
        o.time = 37.25;
        o.generation = 1;
        renderer.set(o);
        ring.begin_frame(0);
        OceanRenderer::FrameInputs in;
        renderer.prepare(ring, in);

        constexpr std::uint32_t n = ocean::kGpuResolution;
        const std::size_t pitch = std::size_t{n} * 8;  // RGBA16F, a multiple of 256
        rhi::BufferDesc bd;
        bd.size = pitch * n;
        bd.usage = rhi::BufferUsage::CopyDst;
        bd.memory = rhi::MemoryType::Readback;
        std::array<rhi::BufferHandle, ocean::kCascades> readback{};
        std::array<rhi::TextureHandle, ocean::kCascades> layers{};
        const rhi::TextureHandle displacement = renderer.displacement_texture();
        for (std::uint32_t c = 0; c < ocean::kCascades; ++c) {
            readback[c] = device->create_buffer(bd, nullptr);
            rhi::TextureViewDesc v;
            v.texture = displacement;
            v.base_layer = c;
            layers[c] = device->create_texture_view(v);
            REQUIRE(readback[c].valid());
            REQUIRE(layers[c].valid());
        }
        using S = rhi::ResourceState;
        rhi::CommandList& cmd = device->begin_immediate();
        renderer.record_simulation(cmd, rhi::kNoTiming);
        cmd.barrier(displacement, S::ShaderRead, S::CopySrc);
        for (std::uint32_t c = 0; c < ocean::kCascades; ++c) cmd.copy_texture_to_buffer(layers[c], readback[c], 0, pitch);
        cmd.barrier(displacement, S::CopySrc, S::ShaderRead);
        REQUIRE(device->submit_immediate());

        ocean::OceanWaves cpu;
        ocean::OceanWaves::Config full;
        full.grid = {256, 256, 256};
        full.modes = {128, 128, 128};
        cpu.configure(o.desc.waves, 0.0f, full);
        cpu.set_time(o.time);
        double max_diff = 0.0, max_value = 0.0;
        for (std::uint32_t c = 0; c < ocean::kCascades; ++c) {
            const auto* data = static_cast<const std::uint8_t*>(device->mapped_data(readback[c]));
            REQUIRE(data != nullptr);
            for (std::uint32_t j = 0; j < n; j += 5) {
                for (std::uint32_t i = 0; i < n; i += 3) {
                    std::uint16_t texel[4];
                    std::memcpy(texel, data + j * pitch + i * 8, sizeof(texel));
                    const glm::vec3 gpu(half_to_float(texel[0]), half_to_float(texel[1]), half_to_float(texel[2]));
                    glm::vec3 ref(0.0f);
                    if (model == ocean::WaveModel::Fft) {
                        ref = cpu.grid_displacement(c, i, j);
                    } else {
                        // Gerstner: the CPU sums the waves of every cascade at once; compare the
                        // sum of the three layers at matching positions instead (below).
                        continue;
                    }
                    const glm::vec3 d = glm::abs(gpu - ref);
                    // Half precision: about 1e-3 relative.
                    const double tol = 2e-3 + 2e-3 * glm::length(ref);
                    max_diff = std::max(max_diff, static_cast<double>(std::max({d.x, d.y, d.z})) / tol);
                    max_value = std::max(max_value, static_cast<double>(glm::length(ref)));
                }
            }
        }
        if (model == ocean::WaveModel::Gerstner) {
            // Texel (0, 0) of every cascade is the world origin: the sum of the layers there is
            // the CPU's displacement of the point at rest at the origin.
            glm::vec3 sum(0.0f);
            for (std::uint32_t c = 0; c < ocean::kCascades; ++c) {
                const auto* data = static_cast<const std::uint8_t*>(device->mapped_data(readback[c]));
                std::uint16_t texel[4];
                std::memcpy(texel, data, sizeof(texel));
                sum += glm::vec3(half_to_float(texel[0]), half_to_float(texel[1]), half_to_float(texel[2]));
            }
            ocean::OceanWaves g;
            g.configure(o.desc.waves, 0.0f);
            g.set_time(o.time);
            const glm::vec3 ref = g.displacement(0.0f, 0.0f);
            INFO("Gerstner at the origin: GPU " << sum.x << ", " << sum.y << ", " << sum.z << " CPU " << ref.x << ", "
                                               << ref.y << ", " << ref.z);
            CHECK(glm::length(sum - ref) < 0.01f);
            CHECK(glm::length(ref) > 0.01f);
        } else {
            INFO("largest displacement " << max_value << " m; worst difference " << max_diff << " x the tolerance");
            CHECK(max_value > 0.1);
            CHECK(max_diff <= 1.0);
        }

        device->wait_idle();
        for (std::uint32_t c = 0; c < ocean::kCascades; ++c) {
            device->destroy(layers[c]);
            device->destroy(readback[c]);
        }
        ring.shutdown(*device);
        renderer.shutdown(*device);
        pipelines.destroy_all(*device);
    }
}
