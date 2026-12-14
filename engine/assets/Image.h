#pragma once

// CPU-side images for load-time texture creation: decoding (stb_image), mip chain
// generation and PNG writing (screenshots). Load time / debug only; these allocate.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace engine {

// RGBA8 image with its mip chain. mips[0] is the full-size image; each mip is tightly
// packed (width * 4 bytes per row), top row first.
struct ImageRgba8 {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::vector<std::vector<std::uint8_t>> mips;

    std::uint32_t mip_width(std::size_t level) const { return width >> level ? width >> level : 1; }
    std::uint32_t mip_height(std::size_t level) const { return height >> level ? height >> level : 1; }
};

// Number of levels in a full mip chain down to 1x1.
std::uint32_t mip_level_count(std::uint32_t width, std::uint32_t height);

// Decodes a PNG/JPEG/... from memory into RGBA8 (mip 0 only). Returns false and sets
// `error` on failure.
bool decode_image_rgba8(std::span<const std::byte> encoded, ImageRgba8& out, std::string& error);

// Floating-point RGB image (Radiance .hdr environment maps), top row first.
struct ImageRgbF {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::vector<float> pixels;  // width * height * 3, linear
};

// Decodes a Radiance HDR (.hdr / RGBE) image from memory. Returns false and sets `error`
// on failure (including non-HDR input).
bool decode_image_hdr(std::span<const std::byte> encoded, ImageRgbF& out, std::string& error);

// 16-bit grayscale image (terrain heightmaps), top row first.
struct ImageGray16 {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::vector<std::uint16_t> pixels;  // width * height
    bool from_8bit = false;             // the file had 8 bits per channel (values were scaled up)
};

// Decodes a PNG (16- or 8-bit, any channel count: the first channel, or the luminance of
// color images) into 16-bit gray. Returns false and sets `error` on failure.
bool decode_image_gray16(std::span<const std::byte> encoded, ImageGray16& out, std::string& error);

// Appends the full mip chain to an image that has only mip 0, with a 2x2 box filter
// (edge texels repeated for odd sizes). `srgb` filters color channels in linear space,
// as is correct for sRGB-encoded color textures; alpha is always linear.
void generate_mips(ImageRgba8& image, bool srgb);

// Writes 8-bit RGBA pixels (top row first, `row_pitch` bytes per row) as a PNG.
bool write_png_rgba8(const std::filesystem::path& path, std::uint32_t width, std::uint32_t height,
                     const std::uint8_t* pixels, std::size_t row_pitch, std::string& error);

// Writes tightly packed 8-bit RGBA pixels (top row first) as a JPEG; alpha is dropped.
// `quality` 1..100.
bool write_jpg_rgba8(const std::filesystem::path& path, std::uint32_t width, std::uint32_t height,
                     const std::uint8_t* pixels, int quality, std::string& error);

}  // namespace engine
