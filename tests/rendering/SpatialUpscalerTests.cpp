// FSR 1-style spatial upscaling (README "Spatial upscaling (FSR 1)"; SpatialUpscaler.h,
// shaders/fsr_upscale.slang): the constants on the CPU, and the real EASU + RCAS shaders on every
// backend this build has (Metal and Vulkan on macOS, where Vulkan runs on MoltenVK), on an
// analytic test image with a known ground truth (no window). GPU parts are skipped when no
// device can be created.

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

#include "rendering/SpatialUpscaler.h"
#include "rendering/ShaderHotReload.h"
#include "rendering/UniformRing.h"
#include "rendering/rhi/Device.h"

using namespace engine;

TEST_CASE("FSR: render size follows the scale, clamped to the supported range", "[rendering][fsr]") {
    CHECK(fsr::render_size(2560, 1440, 0.67f) == glm::uvec2(1715, 965));
    CHECK(fsr::render_size(2560, 1440, 0.5f) == glm::uvec2(1280, 720));
    CHECK(fsr::render_size(2560, 1440, 0.1f) == glm::uvec2(1280, 720));   // below kMinScale
    CHECK(fsr::render_size(2560, 1440, 2.0f) == glm::uvec2(2560, 1440));  // above 1
    CHECK(fsr::render_size(1, 1, 0.5f) == glm::uvec2(1, 1));
    CHECK(fsr::render_size(1920, 1080, std::nanf("")) == glm::uvec2(1920, 1080));
}

TEST_CASE("FSR: pass constants", "[rendering][fsr]") {
    const gpu::FsrParams p = fsr::make_params(1715, 965, 2560, 1440, 0.25f, true, 0.2f);
    CHECK(p.input.x == 1715.0f);
    CHECK(p.input.w == 1.0f / 965.0f);
    CHECK(p.output.y == 1440.0f);
    CHECK(p.output.z == 1.0f / 2560.0f);
    CHECK(p.params.x == 0.25f);
    CHECK(p.params.y == 1.0f);
    CHECK(p.params.z == 0.2f);
    const gpu::FsrParams q = fsr::make_params(0, 0, 4, 4, -1.0f, false, 7.0f);
    CHECK(q.input.x == 1.0f);   // never a division by zero
    CHECK(q.params.x == 1.0f);  // invalid exposure -> 1
    CHECK(q.params.y == 0.0f);
    CHECK(q.params.z == 1.0f);  // sharpness clamped
    CHECK(fsr::make_params(4, 4, 4, 4, 1.0f, false, -3.0f).params.z == 0.0f);
}

namespace {

// HDR test scene on [0, 1]^2: a smooth gradient, a rotated bright rectangle (hard edges at an
// angle), a disc, and thin dark lines (detail near the input's Nyquist limit).
float scene(float x, float y) {
    float v = 0.15f + 0.35f * x + 0.1f * std::sin(9.0f * y);
    const float c = std::cos(0.35f), s = std::sin(0.35f);
    const float rx = (x - 0.35f) * c + (y - 0.45f) * s, ry = -(x - 0.35f) * s + (y - 0.45f) * c;
    if (std::abs(rx) < 0.18f && std::abs(ry) < 0.11f) v = 3.0f;
    if ((x - 0.75f) * (x - 0.75f) + (y - 0.3f) * (y - 0.3f) < 0.012f) v = 0.6f;
    for (int i = 0; i < 4; ++i) {
        const float lx = 0.62f + 0.07f * static_cast<float>(i);
        if (std::abs(x - lx - 0.2f * (y - 0.6f)) < 0.004f && y > 0.55f) v = 0.02f;
    }
    return v;
}

// The scene averaged over each pixel (8 x 8 samples): what an anti-aliased render would hold.
std::vector<float> render(std::uint32_t w, std::uint32_t h) {
    std::vector<float> out(std::size_t{w} * h);
    constexpr int kSub = 8;
    for (std::uint32_t y = 0; y < h; ++y) {
        for (std::uint32_t x = 0; x < w; ++x) {
            float sum = 0.0f;
            for (int j = 0; j < kSub; ++j) {
                for (int i = 0; i < kSub; ++i) {
                    sum += scene((static_cast<float>(x) + (static_cast<float>(i) + 0.5f) / kSub) / static_cast<float>(w),
                                 (static_cast<float>(y) + (static_cast<float>(j) + 0.5f) / kSub) / static_cast<float>(h));
                }
            }
            out[std::size_t{y} * w + x] = sum / (kSub * kSub);
        }
    }
    return out;
}

std::vector<float> bilinear(const std::vector<float>& in, std::uint32_t iw, std::uint32_t ih, std::uint32_t ow,
                            std::uint32_t oh) {
    std::vector<float> out(std::size_t{ow} * oh);
    for (std::uint32_t y = 0; y < oh; ++y) {
        for (std::uint32_t x = 0; x < ow; ++x) {
            const float px = (static_cast<float>(x) + 0.5f) * static_cast<float>(iw) / static_cast<float>(ow) - 0.5f;
            const float py = (static_cast<float>(y) + 0.5f) * static_cast<float>(ih) / static_cast<float>(oh) - 0.5f;
            const float fx = std::floor(px), fy = std::floor(py);
            const float tx = px - fx, ty = py - fy;
            auto at = [&](float sx, float sy) {
                const auto cx = static_cast<std::uint32_t>(std::clamp(sx, 0.0f, static_cast<float>(iw - 1)));
                const auto cy = static_cast<std::uint32_t>(std::clamp(sy, 0.0f, static_cast<float>(ih - 1)));
                return in[std::size_t{cy} * iw + cx];
            };
            out[std::size_t{y} * ow + x] = (at(fx, fy) * (1 - tx) + at(fx + 1, fy) * tx) * (1 - ty) +
                                           (at(fx, fy + 1) * (1 - tx) + at(fx + 1, fy + 1) * tx) * ty;
        }
    }
    return out;
}

// PSNR of two HDR images after a simple tone map (x / (1 + x)): the error as displayed.
double psnr(const std::vector<float>& a, const std::vector<float>& b) {
    double se = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = a[i] / (1.0 + a[i]) - b[i] / (1.0 + b[i]);
        se += d * d;
    }
    const double mse = se / static_cast<double>(a.size());
    return mse > 0.0 ? 10.0 * std::log10(1.0 / mse) : 200.0;
}

struct Fsr {
    rhi::Device& device;
    PipelineRegistry pipelines;
    SpatialUpscaler upscaler;
    UniformRing uniforms;
    rhi::BufferHandle exposure_state;

    explicit Fsr(rhi::Device& d) : device(d) {
        REQUIRE(upscaler.init(device, pipelines));
        REQUIRE(uniforms.init(device, 64 * 1024));
        const glm::vec4 state(0.0f);  // adaptation 0 EV
        rhi::BufferDesc bd;
        bd.size = sizeof(state);
        bd.usage = rhi::BufferUsage::Storage;
        exposure_state = device.create_buffer(bd, &state);
        REQUIRE(exposure_state.valid());
    }
    ~Fsr() {
        device.wait_idle();
        device.destroy(exposure_state);
        uniforms.shutdown(device);
        upscaler.shutdown(device);
        pipelines.destroy_all(device);
    }

    // Grey HDR image `in` (iw x ih) -> EASU + RCAS -> grey image at ow x oh (the red channel).
    std::vector<float> run(const std::vector<float>& in, std::uint32_t iw, std::uint32_t ih, std::uint32_t ow,
                           std::uint32_t oh, float sharpness) {
        std::vector<float> texels(in.size() * 4);
        for (std::size_t i = 0; i < in.size(); ++i) {
            texels[i * 4 + 0] = texels[i * 4 + 1] = texels[i * 4 + 2] = in[i];
            texels[i * 4 + 3] = 1.0f;
        }
        rhi::TextureDesc td;
        td.width = iw;
        td.height = ih;
        td.format = rhi::Format::RGBA32Float;
        td.usage = rhi::TextureUsage::Sampled;
        const rhi::TextureMipData mip{texels.data(), 0};
        const rhi::TextureHandle input = device.create_texture(td, std::span(&mip, 1));
        td.width = ow;
        td.height = oh;
        td.format = SpatialUpscaler::kIntermediateFormat;
        td.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::Storage;
        const rhi::TextureHandle intermediate = device.create_texture(td);
        td.format = rhi::Format::RGBA32Float;
        const rhi::TextureHandle output = device.create_texture(td);
        const std::size_t pitch = (std::size_t{ow} * 16 + 255) / 256 * 256;
        rhi::BufferDesc bd;
        bd.size = pitch * oh;
        bd.usage = rhi::BufferUsage::CopyDst;
        bd.memory = rhi::MemoryType::Readback;
        const rhi::BufferHandle readback = device.create_buffer(bd);
        REQUIRE(input.valid());
        REQUIRE(intermediate.valid());
        REQUIRE(output.valid());
        REQUIRE(readback.valid());

        uniforms.begin_frame(0);
        upscaler.prepare(uniforms, fsr::make_params(iw, ih, ow, oh, 1.0f, false, sharpness));
        using S = rhi::ResourceState;
        rhi::CommandList& cmd = device.begin_immediate();
        cmd.barrier(intermediate, S::Undefined, S::ShaderWrite);
        upscaler.record_easu(cmd, input, intermediate, exposure_state);
        cmd.barrier(intermediate, S::ShaderWrite, S::ShaderRead);
        cmd.barrier(output, S::Undefined, S::ShaderWrite);
        upscaler.record_rcas(cmd, intermediate, output, exposure_state);
        cmd.barrier(output, S::ShaderWrite, S::CopySrc);
        cmd.copy_texture_to_buffer(output, readback, 0, pitch);
        REQUIRE(device.submit_immediate());

        std::vector<float> out(std::size_t{ow} * oh);
        const auto* bytes = static_cast<const std::uint8_t*>(device.mapped_data(readback));
        for (std::uint32_t y = 0; y < oh; ++y) {
            const auto* row = reinterpret_cast<const float*>(bytes + y * pitch);
            for (std::uint32_t x = 0; x < ow; ++x) out[std::size_t{y} * ow + x] = row[x * 4];
        }
        device.wait_idle();
        device.destroy(input);
        device.destroy(intermediate);
        device.destroy(output);
        device.destroy(readback);
        return out;
    }
};

std::unique_ptr<rhi::Device> make_device(rhi::Backend backend) {
    if (!rhi::backend_available(backend)) return nullptr;
    rhi::DeviceDesc dd;
    dd.shader_dir = ENGINE_SHADER_DIR;
    dd.backend = backend;
    dd.frames_in_flight = 1;
    return rhi::create_device(dd);
}

}  // namespace

TEST_CASE("FSR: EASU + RCAS on the GPU beat bilinear upscaling, never overshoot, agree across backends",
          "[rendering][fsr][gpu]") {
    constexpr std::uint32_t kOutW = 384, kOutH = 216;
    const std::vector<float> truth = render(kOutW, kOutH);
    std::vector<std::vector<float>> per_backend;
    for (const rhi::Backend backend : {rhi::Backend::Metal, rhi::Backend::Vulkan}) {
        std::unique_ptr<rhi::Device> device = make_device(backend);
        if (!device) continue;
        INFO("backend " << rhi::backend_name(backend));
        Fsr fsr(*device);
        for (const float scale : {0.67f, 0.5f}) {
            const glm::uvec2 in = fsr::render_size(kOutW, kOutH, scale);
            const std::vector<float> low = render(in.x, in.y);
            const std::vector<float> easu = fsr.run(low, in.x, in.y, kOutW, kOutH, 0.0f);
            const std::vector<float> sharpened = fsr.run(low, in.x, in.y, kOutW, kOutH, fsr::kDefaultSharpness);
            const double p_bilinear = psnr(truth, bilinear(low, in.x, in.y, kOutW, kOutH));
            const double p_easu = psnr(truth, easu);
            const double p_rcas = psnr(truth, sharpened);
            INFO("scale " << scale << ": bilinear " << p_bilinear << " dB, EASU " << p_easu << " dB, EASU + RCAS "
                          << p_rcas << " dB");
            CHECK(p_easu > p_bilinear + 0.3);
            CHECK(p_rcas > p_bilinear + 0.3);
            // EASU deringing: nothing outside the input's range. RCAS may sharpen past the
            // neighbourhood (that is what sharpening is) but its lobe is limited so that it
            // never leaves [0, 1) in the compressed space: small, finite, never negative.
            const auto [lo, hi] = std::minmax_element(low.begin(), low.end());
            for (const float v : easu) {
                REQUIRE(std::isfinite(v));
                REQUIRE(v >= *lo - 1e-3f);
                REQUIRE(v <= *hi * 1.002f + 1e-3f);
            }
            const float hi_c = *hi / (1.0f + *hi);
            for (const float v : sharpened) {
                REQUIRE(std::isfinite(v));
                REQUIRE(v >= 0.0f);
                REQUIRE(v / (1.0f + v) <= hi_c + 0.03f);
            }
            if (scale == 0.67f) per_backend.push_back(sharpened);
        }
        // A flat image stays flat (exactly, up to half-float rounding of the intermediate).
        const std::vector<float> flat(std::size_t{256} * 144, 0.7f);
        for (const float v : fsr.run(flat, 256, 144, kOutW, kOutH, 1.0f)) REQUIRE(std::abs(v - 0.7f) < 2e-3f);
    }
    if (per_backend.empty()) SKIP("no GPU device");
    if (per_backend.size() == 2) {
        const double agreement = psnr(per_backend[0], per_backend[1]);
        INFO("Metal vs Vulkan " << agreement << " dB");
        CHECK(agreement > 60.0);
    }
}
