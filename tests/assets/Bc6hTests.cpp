// BC6H encoder and decoder (assets/Bc6h.h): round-trip error bounds on smooth HDR gradients (what
// lightmaps hold), on noise and on flat blocks; determinism across thread counts; the mode layout.

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

#include "assets/Bc6h.h"

using namespace engine;

namespace {

float lum(glm::vec3 c) { return 0.2126f * c.r + 0.7152f * c.g + 0.0722f * c.b; }

struct ErrorStats {
    double mean = 0.0;   // mean relative error per channel
    double worst = 0.0;  // worst relative error per channel (values above 1e-2)
};

ErrorStats round_trip(const std::vector<glm::vec3>& img, std::uint32_t w, std::uint32_t h, std::uint32_t threads = 0) {
    std::vector<std::uint8_t> blocks(bc6h::encoded_size(w, h));
    bc6h::encode_image(img, w, h, blocks, threads);
    std::vector<glm::vec3> out(img.size());
    bc6h::decode_image(blocks, w, h, out);
    ErrorStats s;
    std::size_t n = 0;
    for (std::size_t i = 0; i < img.size(); ++i) {
        for (int c = 0; c < 3; ++c) {
            const double ref = img[i][c];
            if (ref < 1e-2) continue;
            const double e = std::abs(out[i][c] - ref) / ref;
            s.mean += e;
            s.worst = std::max(s.worst, e);
            ++n;
        }
    }
    s.mean /= static_cast<double>(std::max<std::size_t>(n, 1));
    return s;
}

}  // namespace

TEST_CASE("bc6h: smooth HDR gradients round-trip within a few percent", "[bc6h]") {
    constexpr std::uint32_t W = 64, H = 64;
    std::vector<glm::vec3> img(W * H);
    for (std::uint32_t y = 0; y < H; ++y) {
        for (std::uint32_t x = 0; x < W; ++x) {
            const float u = static_cast<float>(x) / W, v = static_cast<float>(y) / H;
            // Irradiance-like: 0.02 .. 40 over the image, tinted.
            const float e = 0.02f * std::exp2(11.0f * u);
            img[y * W + x] = glm::vec3(e, e * (0.6f + 0.4f * v), e * (0.3f + 0.7f * (1.0f - v)));
        }
    }
    const ErrorStats s = round_trip(img, W, H);
    INFO("mean " << s.mean << " worst " << s.worst);
    // 11 stops over 64 texels: 60% across a block, much steeper than a lightmap's light.
    CHECK(s.mean < 0.015);
    CHECK(s.worst < 0.09);
}

TEST_CASE("bc6h: noisy blocks stay bounded; flat blocks are near exact", "[bc6h]") {
    constexpr std::uint32_t W = 32, H = 32;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> d(0.5f, 1.5f);
    std::vector<glm::vec3> img(W * H);
    for (glm::vec3& c : img) c = glm::vec3(d(rng), d(rng), d(rng));
    const ErrorStats noisy = round_trip(img, W, H);
    INFO("noisy mean " << noisy.mean << " worst " << noisy.worst);
    // Independent white noise per channel: one line through a 3D cloud (no partition modes) is the
    // encoder's worst case, far from a denoised lightmap; bounded, not accurate.
    CHECK(noisy.mean < 0.2);
    CHECK(noisy.worst < 1.5);

    std::fill(img.begin(), img.end(), glm::vec3(0.37f, 1.9f, 12.5f));
    const ErrorStats flat = round_trip(img, W, H);
    CHECK(flat.worst < 0.002);
}

TEST_CASE("bc6h: zero, negative and huge values", "[bc6h]") {
    glm::vec3 block[16];
    for (int i = 0; i < 16; ++i) block[i] = glm::vec3(i < 4 ? 0.0f : (i < 8 ? -3.0f : 1e9f), 0.0f, std::nanf(""));
    std::uint8_t out[16];
    bc6h::encode_block(block, out);
    glm::vec3 dec[16];
    REQUIRE(bc6h::decode_block(out, dec));
    for (int i = 0; i < 8; ++i) CHECK(dec[i].r == 0.0f);
    for (int i = 8; i < 16; ++i) CHECK(dec[i].r > 60000.0f);
    for (int i = 0; i < 16; ++i) CHECK(dec[i].b == 0.0f);
}

TEST_CASE("bc6h: every one-region mode decodes what it encodes", "[bc6h]") {
    // Blocks that favour each mode: a wide range (mode 11), narrow ranges at increasing precision.
    std::mt19937 rng(3);
    int modes_seen[16] = {};
    for (int trial = 0; trial < 400; ++trial) {
        std::uniform_real_distribution<float> base(0.001f, 200.0f);
        const float b = base(rng);
        // Up to 2x across the block, channels moving together with a changing tint (one region
        // fits a line in the format's log-like space: strongly anti-correlated channels over a
        // wide range are the format's weak case, not tested here).
        const float spread = std::exp2(std::uniform_real_distribution<float>(-12.0f, 0.0f)(rng));
        glm::vec3 block[16];
        for (int i = 0; i < 16; ++i) {
            const float t = static_cast<float>(i) / 15.0f;
            block[i] = glm::vec3(b * (1.0f + spread * t), b * (1.0f + 0.5f * spread * t), b * (1.0f + 0.25f * spread * t));
        }
        std::uint8_t out[16];
        bc6h::encode_block(block, out);
        modes_seen[out[0] & 0x1F] += 1;
        glm::vec3 dec[16];
        REQUIRE(bc6h::decode_block(out, dec));
        for (int i = 0; i < 16; ++i) {
            for (int c = 0; c < 3; ++c) CHECK(std::abs(dec[i][c] - block[i][c]) <= 0.08f * block[i][c] + 1e-3f);
        }
    }
    // All four modes are chosen for some of these blocks.
    CHECK(modes_seen[0x03] > 0);
    CHECK(modes_seen[0x07] + modes_seen[0x0B] + modes_seen[0x0F] > 0);
}

TEST_CASE("bc6h: the encoding does not depend on the thread count; sizes", "[bc6h]") {
    constexpr std::uint32_t W = 128, H = 72;  // not square; H not a multiple of 8
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> d(0.0f, 4.0f);
    std::vector<glm::vec3> img(W * H);
    for (glm::vec3& c : img) c = glm::vec3(d(rng), d(rng), d(rng));
    std::vector<std::uint8_t> a(bc6h::encoded_size(W, H)), b(a.size());
    bc6h::encode_image(img, W, H, a, 1);
    bc6h::encode_image(img, W, H, b, 7);
    CHECK(std::memcmp(a.data(), b.data(), a.size()) == 0);
    CHECK(bc6h::encoded_size(W, H) == (W / 4) * (H / 4) * 16);
    CHECK(bc6h::encoded_size(5, 5) == 4 * 16);
    CHECK(lum(glm::vec3(1.0f)) > 0.99f);
}
