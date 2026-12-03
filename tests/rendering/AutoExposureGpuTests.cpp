// Automatic exposure on the GPU (README "Automatic exposure"; shaders/auto_exposure.slang): the
// real metering and adaptation shader on images of known luminance (no window). Skipped when no
// GPU device can be created.

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <memory>
#include <vector>

#include "rendering/AutoExposure.h"
#include "rendering/ShaderHotReload.h"
#include "rendering/UniformRing.h"
#include "rendering/rhi/Device.h"

using namespace engine;
using Catch::Approx;

namespace {

constexpr std::uint32_t kWidth = 320, kHeight = 180;

std::unique_ptr<rhi::Device> make_device() {
    rhi::DeviceDesc dd;
    dd.shader_dir = ENGINE_SHADER_DIR;
    dd.frames_in_flight = 1;
    return rhi::create_device(dd);
}

struct Meter {
    rhi::Device& device;
    PipelineRegistry pipelines;
    AutoExposure exposure;
    UniformRing uniforms;
    rhi::SamplerHandle sampler;

    explicit Meter(rhi::Device& d) : device(d) {
        REQUIRE(exposure.init(device, pipelines));
        REQUIRE(uniforms.init(device, 64 * 1024));
        rhi::SamplerDesc sd;
        sd.address_u = sd.address_v = sd.address_w = rhi::AddressMode::ClampToEdge;
        sampler = device.create_sampler(sd);
        REQUIRE(sampler.valid());
    }
    ~Meter() {
        device.destroy(sampler);
        uniforms.shutdown(device);
        exposure.shutdown(device);
        pipelines.destroy_all(device);
    }

    // An RGBA32F image: grey of luminance `lum`, with an optional bright block in the top-left
    // corner (`spot` pixels square).
    rhi::TextureHandle image(float lum, std::uint32_t spot = 0, float spot_lum = 0.0f) {
        std::vector<float> texels(std::size_t{kWidth} * kHeight * 4);
        for (std::uint32_t y = 0; y < kHeight; ++y) {
            for (std::uint32_t x = 0; x < kWidth; ++x) {
                const float l = x < spot && y < spot ? spot_lum : lum;
                float* t = &texels[(std::size_t{y} * kWidth + x) * 4];
                t[0] = t[1] = t[2] = l;  // grey: luminance = the value
                t[3] = 1.0f;
            }
        }
        rhi::TextureDesc td;
        td.width = kWidth;
        td.height = kHeight;
        td.format = rhi::Format::RGBA32Float;
        td.usage = rhi::TextureUsage::Sampled;
        const rhi::TextureMipData mip{texels.data(), 0};
        const rhi::TextureHandle t = device.create_texture(td, std::span(&mip, 1));
        REQUIRE(t.valid());
        return t;
    }

    // One "frame": meter `image` and adapt; returns the adaptation the GPU wrote (read back).
    float frame(rhi::TextureHandle img, const exposure::AutoExposureDesc& desc, float dt, bool reset,
                float fixed_ev = 0.0f) {
        AutoExposure::FrameInputs in;
        in.desc = desc;
        in.fixed_ev = fixed_ev;
        in.dt = dt;
        in.reset = reset;
        in.frame_index = 0;
        in.input_width = kWidth;
        in.input_height = kHeight;
        uniforms.begin_frame(0);
        exposure.prepare(uniforms, in);
        rhi::CommandList& cmd = device.begin_immediate();
        exposure.record(cmd, img, sampler, rhi::kNoTiming);
        REQUIRE(device.submit_immediate());
        // The next prepare reads what this frame wrote (its slot has finished).
        uniforms.begin_frame(0);
        exposure.prepare(uniforms, in);
        REQUIRE(exposure.feedback().valid);
        return exposure.feedback().adaptation_ev;
    }
};

}  // namespace

TEST_CASE("auto exposure: a uniform image is brought to the target, within the limits", "[exposure][gpu]") {
    std::unique_ptr<rhi::Device> device = make_device();
    if (!device) SKIP("no GPU device");
    Meter m(*device);
    const rhi::TextureHandle dark = m.image(0.01f);
    exposure::AutoExposureDesc d;
    d.min_ev = -8.0f;
    d.max_ev = 8.0f;
    d.target = 0.08f;
    // log2(0.08 / 0.01) = 3 stops (bins are 1/6.4 stop wide).
    CHECK(m.frame(dark, d, 1.0f / 60.0f, true) == Approx(3.0f).margin(0.1f));
    CHECK(m.exposure.feedback().metered == Approx(0.01f).epsilon(0.08f));
    // The fixed part of the exposure (calibration + compensation) counts before metering.
    CHECK(m.frame(dark, d, 1.0f / 60.0f, true, 1.0f) == Approx(2.0f).margin(0.1f));
    // Clamped to [min, max].
    d.max_ev = 1.5f;
    CHECK(m.frame(dark, d, 1.0f / 60.0f, true) == Approx(1.5f).margin(1e-4f));
    const rhi::TextureHandle bright = m.image(2.0f);
    d.min_ev = 0.0f;
    CHECK(m.frame(bright, d, 1.0f / 60.0f, true) == Approx(0.0f).margin(1e-4f));
    device->destroy(dark);
    device->destroy(bright);
}

TEST_CASE("auto exposure: adapts over time at the up and down rates", "[exposure][gpu]") {
    std::unique_ptr<rhi::Device> device = make_device();
    if (!device) SKIP("no GPU device");
    Meter m(*device);
    const rhi::TextureHandle mid = m.image(0.08f);   // goal 0 EV
    const rhi::TextureHandle dark = m.image(0.01f);  // goal +3 EV
    exposure::AutoExposureDesc d;
    d.min_ev = -8.0f;
    d.max_ev = 8.0f;
    d.target = 0.08f;
    d.speed_up = 1.0f;
    d.speed_down = 4.0f;
    const float start = m.frame(mid, d, 0.2f, true);
    CHECK(start == Approx(0.0f).margin(0.1f));
    // Opening up: 1 - e^(-0.2 x 1) of the way in 0.2 s (frame times are clamped to 0.25 s).
    const float up = m.frame(dark, d, 0.2f, false);
    const float goal = 3.0f;
    CHECK(up == Approx(start + (goal - start) * (1.0f - std::exp(-0.2f))).margin(0.08f));
    // Closing down is faster: 1 - e^(-0.2 x 4).
    const float down = m.frame(mid, d, 0.2f, false);
    CHECK(down == Approx(up + (start - up) * (1.0f - std::exp(-0.8f))).margin(0.08f));
    device->destroy(mid);
    device->destroy(dark);
}

TEST_CASE("auto exposure: a small very bright spot does not pull the exposure", "[exposure][gpu]") {
    std::unique_ptr<rhi::Device> device = make_device();
    if (!device) SKIP("no GPU device");
    Meter m(*device);
    // A 30 x 30 block (1.6% of the frame, in a corner) 10000 times brighter: the brightest 5% are
    // left out of the average.
    const rhi::TextureHandle img = m.image(0.01f, 30, 100.0f);
    exposure::AutoExposureDesc d;
    d.min_ev = -8.0f;
    d.max_ev = 8.0f;
    d.target = 0.08f;
    CHECK(m.frame(img, d, 1.0f / 60.0f, true) == Approx(3.0f).margin(0.1f));
    device->destroy(img);
}
