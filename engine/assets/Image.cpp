#include "assets/Image.h"

#include <algorithm>
#include <array>
#include <cmath>

// The single translation unit with the stb implementations.
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO  // decode from memory only
#define STB_IMAGE_WRITE_IMPLEMENTATION
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wmissing-field-initializers"
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wsign-compare"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#endif
#include <stb_image.h>
#include <stb_image_write.h>
#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

namespace engine {
namespace {

// sRGB <-> linear for 8-bit values. Decoding uses a 256-entry table; encoding inverts it
// with a binary search so that round trips are exact.
struct SrgbTables {
    std::array<float, 256> to_linear{};
    SrgbTables() {
        for (int i = 0; i < 256; ++i) {
            const float c = static_cast<float>(i) / 255.0f;
            to_linear[static_cast<std::size_t>(i)] =
                c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
        }
    }
    std::uint8_t encode(float linear) const {
        const float c = std::clamp(linear, 0.0f, 1.0f);
        const float s = c <= 0.0031308f ? c * 12.92f : 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f;
        return static_cast<std::uint8_t>(std::lround(std::clamp(s, 0.0f, 1.0f) * 255.0f));
    }
};

const SrgbTables& srgb_tables() {
    static const SrgbTables tables;
    return tables;
}

}  // namespace

std::uint32_t mip_level_count(std::uint32_t width, std::uint32_t height) {
    std::uint32_t levels = 1;
    std::uint32_t size = std::max(width, height);
    while (size > 1) {
        size >>= 1;
        ++levels;
    }
    return levels;
}

bool decode_image_rgba8(std::span<const std::byte> encoded, ImageRgba8& out, std::string& error) {
    int w = 0, h = 0, channels = 0;
    stbi_uc* pixels = stbi_load_from_memory(reinterpret_cast<const stbi_uc*>(encoded.data()),
                                            static_cast<int>(encoded.size()), &w, &h, &channels, 4);
    if (pixels == nullptr) {
        error = stbi_failure_reason();
        return false;
    }
    out.width = static_cast<std::uint32_t>(w);
    out.height = static_cast<std::uint32_t>(h);
    out.mips.clear();
    out.mips.emplace_back(pixels, pixels + static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 4);
    stbi_image_free(pixels);
    return true;
}

bool decode_image_hdr(std::span<const std::byte> encoded, ImageRgbF& out, std::string& error) {
    const auto* data = reinterpret_cast<const stbi_uc*>(encoded.data());
    const int size = static_cast<int>(encoded.size());
    if (!stbi_is_hdr_from_memory(data, size)) {
        error = "not a Radiance HDR image";
        return false;
    }
    int w = 0, h = 0, channels = 0;
    float* pixels = stbi_loadf_from_memory(data, size, &w, &h, &channels, 3);
    if (pixels == nullptr) {
        error = stbi_failure_reason();
        return false;
    }
    out.width = static_cast<std::uint32_t>(w);
    out.height = static_cast<std::uint32_t>(h);
    out.pixels.assign(pixels, pixels + static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 3);
    stbi_image_free(pixels);
    return true;
}

bool decode_image_gray16(std::span<const std::byte> encoded, ImageGray16& out, std::string& error) {
    const auto* data = reinterpret_cast<const stbi_uc*>(encoded.data());
    const int size = static_cast<int>(encoded.size());
    int w = 0, h = 0, channels = 0;
    out.from_8bit = !stbi_is_16_bit_from_memory(data, size);
    stbi_us* pixels = stbi_load_16_from_memory(data, size, &w, &h, &channels, 1);
    if (pixels == nullptr) {
        error = stbi_failure_reason();
        return false;
    }
    out.width = static_cast<std::uint32_t>(w);
    out.height = static_cast<std::uint32_t>(h);
    out.pixels.assign(pixels, pixels + static_cast<std::size_t>(w) * static_cast<std::size_t>(h));
    stbi_image_free(pixels);
    return true;
}

void generate_mips(ImageRgba8& image, bool srgb) {
    if (image.mips.empty()) return;
    image.mips.resize(1);
    const SrgbTables& t = srgb_tables();
    const std::uint32_t levels = mip_level_count(image.width, image.height);
    for (std::uint32_t level = 1; level < levels; ++level) {
        const std::vector<std::uint8_t>& src = image.mips[level - 1];
        const std::uint32_t sw = image.mip_width(level - 1), sh = image.mip_height(level - 1);
        const std::uint32_t dw = image.mip_width(level), dh = image.mip_height(level);
        std::vector<std::uint8_t> dst(static_cast<std::size_t>(dw) * dh * 4);
        for (std::uint32_t y = 0; y < dh; ++y) {
            const std::uint32_t y0 = std::min(2 * y, sh - 1), y1 = std::min(2 * y + 1, sh - 1);
            for (std::uint32_t x = 0; x < dw; ++x) {
                const std::uint32_t x0 = std::min(2 * x, sw - 1), x1 = std::min(2 * x + 1, sw - 1);
                const std::array<std::size_t, 4> idx = {(std::size_t{y0} * sw + x0) * 4, (std::size_t{y0} * sw + x1) * 4,
                                                        (std::size_t{y1} * sw + x0) * 4, (std::size_t{y1} * sw + x1) * 4};
                std::uint8_t* out = &dst[(std::size_t{y} * dw + x) * 4];
                for (std::size_t c = 0; c < 4; ++c) {
                    if (srgb && c < 3) {
                        float sum = 0.0f;
                        for (std::size_t i : idx) sum += t.to_linear[src[i + c]];
                        out[c] = t.encode(sum * 0.25f);
                    } else {
                        unsigned sum = 0;
                        for (std::size_t i : idx) sum += src[i + c];
                        out[c] = static_cast<std::uint8_t>((sum + 2) / 4);
                    }
                }
            }
        }
        image.mips.push_back(std::move(dst));
    }
}

bool write_png_rgba8(const std::filesystem::path& path, std::uint32_t width, std::uint32_t height,
                     const std::uint8_t* pixels, std::size_t row_pitch, std::string& error) {
    const int ok = stbi_write_png(path.string().c_str(), static_cast<int>(width), static_cast<int>(height), 4,
                                  pixels, static_cast<int>(row_pitch));
    if (ok == 0) {
        error = "could not write " + path.string();
        return false;
    }
    return true;
}

bool write_jpg_rgba8(const std::filesystem::path& path, std::uint32_t width, std::uint32_t height,
                     const std::uint8_t* pixels, int quality, std::string& error) {
    const int ok = stbi_write_jpg(path.string().c_str(), static_cast<int>(width), static_cast<int>(height), 4, pixels,
                                  std::clamp(quality, 1, 100));
    if (ok == 0) {
        error = "could not write " + path.string();
        return false;
    }
    return true;
}

}  // namespace engine
