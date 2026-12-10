// Lightmap bake helpers on the GPU (no window): BC6H pages as the GPU samples them against the CPU
// decoder (the bit layout of every mode the encoder writes), and the GPU a-trous denoiser on a
// synthetic noisy page (noise reduced, edges between charts kept, the same result as the CPU
// filter). Skipped when no GPU device can be created (and the BC6H test when the GPU lacks BC).

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <memory>
#include <random>
#include <vector>

#include "assets/Bc6h.h"
#include "rendering/LightmapBake.h"
#include "rendering/LightmapDenoiser.h"
#include "rendering/ShaderHotReload.h"
#include "rendering/rhi/Device.h"

using namespace engine;

namespace {

std::unique_ptr<rhi::Device> make_device() {
    rhi::DeviceDesc dd;
    dd.shader_dir = ENGINE_SHADER_DIR;
    dd.frames_in_flight = 1;
    return rhi::create_device(dd);
}

}  // namespace

TEST_CASE("lightmap BC6H: the GPU samples what the CPU decoder reads", "[lightmap][bc6h][gpu]") {
    std::unique_ptr<rhi::Device> device = make_device();
    if (!device) SKIP("no GPU device");
    if (!device->supports_format(rhi::Format::BC6HUfloat)) SKIP("no BC6H on this GPU");
    PipelineRegistry pipelines;
    LightmapDenoiser denoiser;
    REQUIRE(denoiser.init(*device, pipelines));

    constexpr std::uint32_t S = 64;
    std::vector<glm::vec3> img(S * S);
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> noise(0.9f, 1.1f);
    for (std::uint32_t y = 0; y < S; ++y) {
        for (std::uint32_t x = 0; x < S; ++x) {
            // Rows of blocks with different ranges, so all four one-region modes appear.
            const float range = std::exp2(-static_cast<float>(y / 4) * 0.8f);
            const float e = 0.05f * std::exp2(10.0f * static_cast<float>(x) / S);
            img[y * S + x] = glm::vec3(e, e * (1.0f + range * noise(rng)), e * (1.0f + range * static_cast<float>(x % 4)));
        }
    }
    std::vector<std::uint8_t> blocks(bc6h::encoded_size(S, S));
    bc6h::encode_image(img, S, S, blocks);
    std::vector<glm::vec3> cpu(S * S);
    bc6h::decode_image(blocks, S, S, cpu);

    rhi::TextureDesc td;
    td.type = rhi::TextureType::Texture2DArray;
    td.width = td.height = S;
    td.array_layers = 1;
    td.format = rhi::Format::BC6HUfloat;
    td.usage = rhi::TextureUsage::Sampled;
    const rhi::TextureMipData mip{blocks.data(), 0};
    const rhi::TextureHandle tex = device->create_texture(td, std::span(&mip, 1));
    REQUIRE(tex.valid());
    std::vector<glm::vec4> gpu;
    REQUIRE(denoiser.read_page(tex, S, 0, gpu));
    int modes[32] = {};
    for (std::size_t b = 0; b < blocks.size(); b += 16) modes[blocks[b] & 0x1F] += 1;
    CHECK(modes[0x03] > 0);
    CHECK(modes[0x07] + modes[0x0B] + modes[0x0F] > 0);
    std::size_t mismatches = 0;
    for (std::size_t i = 0; i < cpu.size(); ++i) {
        for (int c = 0; c < 3; ++c) {
            if (std::abs(gpu[i][c] - cpu[i][c]) > 1e-3f * cpu[i][c] + 1e-6f) ++mismatches;
        }
    }
    CHECK(mismatches == 0);
    device->destroy(tex);
    denoiser.shutdown();
    pipelines.destroy_all(*device);
}

TEST_CASE("lightmap denoiser: the GPU filter removes noise, keeps chart edges and matches the CPU", "[lightmap][gpu]") {
    std::unique_ptr<rhi::Device> device = make_device();
    if (!device) SKIP("no GPU device");
    PipelineRegistry pipelines;
    LightmapDenoiser denoiser;
    REQUIRE(denoiser.init(*device, pipelines));

    // A 64 x 64 page, two charts: the left half a floor (normal +Z) lit at 1.0, the right half a
    // wall elsewhere in the world (normal +Y) lit at 0.25; 10 cm texels; noise of 64-sample means.
    constexpr std::uint32_t S = 64;
    constexpr float kTexel = 0.1f;
    std::vector<lightmap::Texel> gbuffer(S * S);
    std::vector<lightmap::FilterTexel> noisy(S * S);
    std::vector<float> truth(S * S);
    std::mt19937 rng(9);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    for (std::uint32_t y = 0; y < S; ++y) {
        for (std::uint32_t x = 0; x < S; ++x) {
            const std::size_t i = y * S + x;
            const bool left = x < S / 2;
            lightmap::Texel& t = gbuffer[i];
            t.position = left ? glm::vec4(x * kTexel, y * kTexel, 0.0f, 1.0f)
                              : glm::vec4(50.0f + x * kTexel, 0.0f, y * kTexel, 1.0f);
            t.normal = glm::vec4(left ? glm::vec3(0, 0, 1) : glm::vec3(0, 1, 0), kTexel);
            t.geometric = glm::vec4(glm::vec3(t.normal), 0.0f);
            truth[i] = left ? 1.0f : 0.25f;
            const float sigma = 0.35f * truth[i];  // per-texel standard deviation of the mean
            const float v = std::max(truth[i] + sigma * gauss(rng), 0.0f);
            noisy[i].color = glm::vec4(glm::vec3(v), sigma);
            noisy[i].direction = glm::vec4(0.0f, 0.0f, 1.0f, 1.0f);
        }
    }
    std::vector<lightmap::FilterTexel> gpu = noisy, cpu = noisy;
    double ms = 0.0;
    REQUIRE(denoiser.filter(gbuffer, S, gpu, &ms));
    lightmap::atrous_filter(gbuffer, S, cpu, 1);

    auto rmse = [&](const std::vector<lightmap::FilterTexel>& img) {
        double s = 0.0;
        for (std::size_t i = 0; i < img.size(); ++i) {
            const double e = (img[i].color.r - truth[i]) / truth[i];
            s += e * e;
        }
        return std::sqrt(s / static_cast<double>(img.size()));
    };
    const double before = rmse(noisy), after = rmse(gpu);
    INFO("relative RMSE " << before << " -> " << after << ", " << ms << " ms");
    CHECK(after < before / 3.0);
    // The texels on either side of the chart edge keep their own chart's light.
    for (std::uint32_t y = 8; y < S - 8; ++y) {
        CHECK(std::abs(gpu[y * S + S / 2 - 1].color.r - 1.0f) < 0.2f);
        CHECK(std::abs(gpu[y * S + S / 2].color.r - 0.25f) < 0.05f);
    }
    // The same filter as the CPU reference.
    float worst = 0.0f;
    for (std::size_t i = 0; i < gpu.size(); ++i) {
        worst = std::max(worst, std::abs(gpu[i].color.r - cpu[i].color.r) / truth[i]);
    }
    INFO("worst GPU / CPU difference " << worst);
    CHECK(worst < 2e-3f);
    denoiser.shutdown();
    pipelines.destroy_all(*device);
}
