#include "assets/EnvironmentImage.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <span>
#include <vector>

#include "core/Profiler.h"
#include "platform/FileSystem.h"

namespace engine {
namespace {

constexpr float kPi = 3.14159265358979f;

// Sun detection: the peak must be this many times brighter than the mean sky; pixels
// within kSunConeDegrees of the peak are clamped to the mean of the ring around it.
constexpr float kSunPeakRatio = 50.0f;
constexpr float kSunConeDegrees = 6.0f;
constexpr float kSunRingDegrees = 12.0f;

float luminance(const float* c) { return 0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2]; }

}  // namespace

glm::vec3 equirect_direction(float u, float v) {
    const float phi = (u - 0.5f) * 2.0f * kPi;
    const float theta = v * kPi;
    return {std::sin(theta) * std::sin(phi), std::cos(theta), -std::sin(theta) * std::cos(phi)};
}

void rotate_environment(ImageRgbF& image, float degrees) {
    const std::uint32_t w = image.width;
    if (w == 0) return;
    const long shift = std::lround(static_cast<double>(degrees) / 360.0 * w);
    const std::uint32_t s = static_cast<std::uint32_t>(((shift % static_cast<long>(w)) + static_cast<long>(w)) % static_cast<long>(w));
    if (s == 0) return;
    // Rotating directions by R about +Y adds R to the azimuth atan2(x, z). The image's
    // longitude is atan2(x, -z) = 180 deg - azimuth, so content moves from u to
    // u - R / 360: a left rotation of every row by s columns.
    for (std::uint32_t y = 0; y < image.height; ++y) {
        float* row = &image.pixels[std::size_t{y} * w * 3];
        std::rotate(row, row + std::size_t{s} * 3, row + std::size_t{w} * 3);
    }
}

SunEstimate extract_sun(ImageRgbF& image) {
    ENGINE_PROFILE_FUNCTION();
    SunEstimate sun;
    const std::uint32_t w = image.width, h = image.height;
    if (w == 0 || h == 0 || image.pixels.size() < std::size_t{w} * h * 3) return sun;

    auto solid_angle = [&](std::uint32_t y) {
        const float theta = (static_cast<float>(y) + 0.5f) / static_cast<float>(h) * kPi;
        return (2.0f * kPi / static_cast<float>(w)) * (kPi / static_cast<float>(h)) * std::sin(theta);
    };
    auto direction = [&](std::uint32_t x, std::uint32_t y) {
        return equirect_direction((static_cast<float>(x) + 0.5f) / static_cast<float>(w),
                                  (static_cast<float>(y) + 0.5f) / static_cast<float>(h));
    };

    double weighted = 0.0;
    float peak = 0.0f;
    std::uint32_t px = 0, py = 0;
    for (std::uint32_t y = 0; y < h; ++y) {
        const float d_omega = solid_angle(y);
        for (std::uint32_t x = 0; x < w; ++x) {
            const float l = luminance(&image.pixels[(std::size_t{y} * w + x) * 3]);
            weighted += static_cast<double>(l) * d_omega;
            if (l > peak) {
                peak = l;
                px = x;
                py = y;
            }
        }
    }
    const float mean = static_cast<float>(weighted / (4.0 * kPi));
    sun.peak_luminance = peak;
    sun.sky_luminance = mean;
    if (!(peak > kSunPeakRatio * mean) || !std::isfinite(peak)) return sun;

    const glm::vec3 peak_dir = direction(px, py);
    const float cos_cone = std::cos(kSunConeDegrees * kPi / 180.0f);
    const float cos_ring = std::cos(kSunRingDegrees * kPi / 180.0f);

    // Mean luminance of the ring around the sun: the level the sun region is clamped to.
    double ring_sum = 0.0, ring_weight = 0.0;
    for (std::uint32_t y = 0; y < h; ++y) {
        const float d_omega = solid_angle(y);
        for (std::uint32_t x = 0; x < w; ++x) {
            const float c = glm::dot(direction(x, y), peak_dir);
            if (c < cos_ring || c >= cos_cone) continue;
            ring_sum += static_cast<double>(luminance(&image.pixels[(std::size_t{y} * w + x) * 3])) * d_omega;
            ring_weight += d_omega;
        }
    }
    // (Not the global mean: that includes the sun's own energy.)
    const float clamp_level = ring_weight > 0.0 ? static_cast<float>(ring_sum / ring_weight) : mean;

    glm::dvec3 energy(0.0), dir_sum(0.0);
    double remaining = weighted;
    for (std::uint32_t y = 0; y < h; ++y) {
        const float d_omega = solid_angle(y);
        for (std::uint32_t x = 0; x < w; ++x) {
            const glm::vec3 d = direction(x, y);
            if (glm::dot(d, peak_dir) < cos_cone) continue;
            float* c = &image.pixels[(std::size_t{y} * w + x) * 3];
            const float l = luminance(c);
            if (l <= clamp_level) continue;
            const float keep = clamp_level / l;
            const glm::vec3 removed = glm::vec3(c[0], c[1], c[2]) * (1.0f - keep);
            for (int i = 0; i < 3; ++i) c[i] *= keep;
            energy += glm::dvec3(removed) * static_cast<double>(d_omega);
            const double removed_l = static_cast<double>(l - clamp_level) * d_omega;
            dir_sum += glm::dvec3(d) * removed_l;
            remaining -= removed_l;
        }
    }
    if (glm::length(dir_sum) <= 0.0) return sun;
    sun.found = true;
    sun.direction = -glm::normalize(glm::vec3(dir_sum));
    sun.illuminance = glm::vec3(energy);
    sun.clamp_luminance = clamp_level;
    sun.sky_luminance = static_cast<float>(remaining / (4.0 * kPi));
    return sun;
}

ImageRgbF make_default_sky(std::uint32_t width, std::uint32_t height) {
    ImageRgbF img;
    img.width = width;
    img.height = height;
    img.pixels.resize(std::size_t{width} * height * 3);
    const glm::vec3 zenith(0.32f, 0.46f, 0.75f), horizon(0.80f, 0.85f, 0.92f), ground(0.16f, 0.14f, 0.12f);
    for (std::uint32_t y = 0; y < height; ++y) {
        const float elevation = 0.5f - (static_cast<float>(y) + 0.5f) / static_cast<float>(height);  // +0.5 up
        glm::vec3 c;
        if (elevation >= 0.0f) {
            c = glm::mix(horizon, zenith, std::pow(elevation * 2.0f, 0.6f));
        } else {
            c = glm::mix(horizon * 0.5f, ground, std::min(1.0f, -elevation * 8.0f));
        }
        for (std::uint32_t x = 0; x < width; ++x) {
            float* p = &img.pixels[(std::size_t{y} * width + x) * 3];
            p[0] = c.r;
            p[1] = c.g;
            p[2] = c.b;
        }
    }
    return img;
}

void prepare_environment(const std::filesystem::path& hdri, float rotation_degrees, EnvironmentData& out,
                         std::string& warning) {
    ENGINE_PROFILE_FUNCTION();
    out = EnvironmentData{};
    if (!hdri.empty()) {
        std::string error;
        auto bytes = fs::read_text_file(hdri, error);  // reads in binary mode
        if (bytes && decode_image_hdr(std::span(reinterpret_cast<const std::byte*>(bytes->data()), bytes->size()),
                                      out.image, error)) {
            out.label = hdri.filename().string();
        } else {
            warning = std::format("environment {}: {}; using the built-in sky", hdri.string(), error);
            out.image = ImageRgbF{};
        }
    }
    if (out.image.pixels.empty()) {
        out.image = make_default_sky();
        out.label = "built-in sky";
    }
    rotate_environment(out.image, rotation_degrees);
    out.sun = extract_sun(out.image);
}

}  // namespace engine
