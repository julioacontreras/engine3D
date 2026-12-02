// Terrain (Phase 9a): the GPU generator (terrain_generate.slang, terrain_normals.slang) and
// the CPU height function (simulation/TerrainNoise.cpp) give the same terrain. Runs the real
// compute shaders on the GPU (no window); skipped when no GPU device can be created.

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>

#include "rendering/rhi/Device.h"
#include "simulation/TerrainHeightfield.h"
#include "simulation/TerrainNoise.h"

using namespace engine;
using namespace engine::terrain;

namespace {

// TerrainGenParams in include/terrain_noise.slang.
struct GenParams {
    float shape0[4];
    float shape1[4];
    float grid[4];
    std::uint32_t counts[4];
    std::uint32_t band[4];
};

}  // namespace

TEST_CASE("terrain: GPU heights and normals match the CPU", "[terrain][gpu]") {
    rhi::DeviceDesc dd;
    dd.shader_dir = ENGINE_SHADER_DIR;
    dd.frames_in_flight = 1;
    std::unique_ptr<rhi::Device> device = rhi::create_device(dd);
    if (!device) {
        SKIP("no GPU device");
    }
    TerrainShape shape;
    shape.size = 1000.0f;
    shape.resolution = 512;
    shape.height = 350.0f;
    shape.seed = 1234;
    shape.feature_size = 700.0f;
    shape.border = 0.15f;
    shape.island = 0.5f;  // not meant to be combined with a border, but both must match
    std::string error;
    const auto cpu = build_heightfield(shape, nullptr, error);
    REQUIRE(cpu != nullptr);
    const std::uint32_t n = cpu->samples;
    const NoiseParams p = make_noise_params(shape);

    const rhi::ShaderLibraryHandle gen = device->load_shader_library("terrain_generate");
    const rhi::ShaderLibraryHandle nrm = device->load_shader_library("terrain_normals");
    REQUIRE(gen.valid());
    REQUIRE(nrm.valid());
    rhi::ComputePipelineDesc cd;
    cd.compute = {gen, "generateHeights"};
    const rhi::ComputePipelineHandle gen_pipeline = device->create_compute_pipeline(cd);
    cd.compute = {nrm, "generateNormals"};
    const rhi::ComputePipelineHandle nrm_pipeline = device->create_compute_pipeline(cd);
    REQUIRE(gen_pipeline.valid());
    REQUIRE(nrm_pipeline.valid());

    rhi::TextureDesc td;
    td.width = td.height = n;
    td.format = rhi::Format::R32Float;
    td.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled;
    const rhi::TextureHandle heights = device->create_texture(td);
    td.format = rhi::Format::RGBA8Unorm;
    const rhi::TextureHandle normals = device->create_texture(td);
    REQUIRE(heights.valid());
    REQUIRE(normals.valid());

    GenParams g{};
    g.shape0[0] = p.inv_feature;
    g.shape0[1] = p.lacunarity;
    g.shape0[2] = p.gain;
    g.shape0[3] = p.ridges;
    g.shape1[0] = p.warp;
    g.shape1[1] = p.erosion;
    g.shape1[2] = p.valley_shape;
    g.shape1[3] = p.height;
    g.grid[0] = p.spacing;
    g.grid[1] = p.size;
    g.grid[2] = p.border;
    g.grid[3] = p.island;
    g.counts[0] = p.octaves;
    g.counts[1] = p.ridge_octaves;
    g.counts[2] = p.seed;
    g.counts[3] = n;
    g.band[0] = 0;
    g.band[1] = n;
    rhi::BufferDesc bd;
    bd.size = 256;
    bd.usage = rhi::BufferUsage::Uniform;
    bd.memory = rhi::MemoryType::Upload;
    const rhi::BufferHandle params = device->create_buffer(bd, nullptr);
    REQUIRE(params.valid());
    std::memcpy(device->mapped_data(params), &g, sizeof(g));
    const std::size_t pitch = (std::size_t{n} * 4 + 255) / 256 * 256;
    bd.size = pitch * n;
    bd.usage = rhi::BufferUsage::CopyDst;
    bd.memory = rhi::MemoryType::Readback;
    const rhi::BufferHandle height_readback = device->create_buffer(bd, nullptr);
    const rhi::BufferHandle normal_readback = device->create_buffer(bd, nullptr);
    REQUIRE(height_readback.valid());
    REQUIRE(normal_readback.valid());

    using S = rhi::ResourceState;
    rhi::CommandList& cmd = device->begin_immediate();
    cmd.barrier(heights, S::Undefined, S::ShaderWrite);
    cmd.begin_compute_pass("Terrain heights (test)");
    cmd.set_compute_pipeline(gen_pipeline);
    cmd.set_uniform_buffer(0, params, 0);
    cmd.set_storage_texture(0, heights);
    cmd.dispatch((n + 7) / 8, (n + 7) / 8);
    cmd.end_compute_pass();
    cmd.barrier(heights, S::ShaderWrite, S::ShaderRead);
    cmd.barrier(normals, S::Undefined, S::ShaderWrite);
    cmd.begin_compute_pass("Terrain normals (test)");
    cmd.set_compute_pipeline(nrm_pipeline);
    cmd.set_uniform_buffer(0, params, 0);
    cmd.set_texture(0, heights);
    cmd.set_storage_texture(1, normals);
    cmd.dispatch((n + 7) / 8, (n + 7) / 8);
    cmd.end_compute_pass();
    cmd.barrier(heights, S::ShaderRead, S::CopySrc);
    cmd.barrier(normals, S::ShaderWrite, S::CopySrc);
    cmd.copy_texture_to_buffer(heights, height_readback, 0, pitch);
    cmd.copy_texture_to_buffer(normals, normal_readback, 0, pitch);
    REQUIRE(device->submit_immediate());

    const auto* hb = static_cast<const std::uint8_t*>(device->mapped_data(height_readback));
    const auto* nb = static_cast<const std::uint8_t*>(device->mapped_data(normal_readback));
    double max_diff = 0.0, sum_diff = 0.0, max_normal = 0.0;
    for (std::uint32_t j = 0; j < n; ++j) {
        const auto* row = reinterpret_cast<const float*>(hb + j * pitch);
        for (std::uint32_t i = 0; i < n; ++i) {
            const double d = std::abs(static_cast<double>(row[i]) - cpu->sample(i, j));
            max_diff = std::max(max_diff, d);
            sum_diff += d;
            const std::uint8_t* t = nb + j * pitch + i * 4;
            const glm::vec3 gpu_n = glm::vec3(t[0], t[1], t[2]) / 255.0f * 2.0f - 1.0f;
            max_normal = std::max(max_normal, static_cast<double>(glm::length(gpu_n - cpu->sample_normal(i, j))));
        }
    }
    const double mean = sum_diff / (static_cast<double>(n) * n);
    INFO("max height difference " << max_diff << " m, mean " << mean << " m, max normal difference " << max_normal);
    CHECK(max_diff < 0.02);   // 2 cm of 350 m: float rounding and fast math only
    CHECK(mean < 0.002);
    CHECK(max_normal < 0.02);  // 8-bit normal map quantization

    device->wait_idle();
    device->destroy(height_readback);
    device->destroy(normal_readback);
    device->destroy(params);
    device->destroy(heights);
    device->destroy(normals);
    device->destroy(gen_pipeline);
    device->destroy(nrm_pipeline);
    device->destroy(gen);
    device->destroy(nrm);
}
