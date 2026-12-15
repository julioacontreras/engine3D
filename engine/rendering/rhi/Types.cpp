#include "rendering/rhi/Types.h"

namespace engine::rhi {

FormatBlock format_block(Format format) {
    switch (format) {
        case Format::Undefined: return {1, 1, 0};
        case Format::R8Unorm: return {1, 1, 1};
        case Format::RG8Unorm:
        case Format::R16Float:
        case Format::D16Unorm: return {1, 1, 2};
        case Format::RGBA8Unorm:
        case Format::RGBA8Srgb:
        case Format::BGRA8Unorm:
        case Format::BGRA8Srgb:
        case Format::RG16Float:
        case Format::RG11B10Float:
        case Format::RGB9E5Float:
        case Format::R32Float:
        case Format::R32Uint:
        case Format::D32Float: return {1, 1, 4};
        case Format::RGBA16Float:
        case Format::RG32Float: return {1, 1, 8};
        case Format::RGB32Float: return {1, 1, 12};
        case Format::RGBA32Float: return {1, 1, 16};
        case Format::BC7Unorm:
        case Format::BC7Srgb:
        case Format::BC6HUfloat:
        case Format::ASTC4x4Unorm:
        case Format::ASTC4x4Srgb: return {4, 4, 16};
    }
    return {1, 1, 0};
}

std::uint32_t format_bytes_per_pixel(Format format) {
    const FormatBlock b = format_block(format);
    return (b.width == 1 && b.height == 1) ? b.bytes : 0;
}

bool format_is_depth(Format format) { return format == Format::D32Float || format == Format::D16Unorm; }

bool format_is_compressed(Format format) { return format_block(format).width > 1; }

bool format_is_srgb(Format format) {
    return format == Format::RGBA8Srgb || format == Format::BGRA8Srgb || format == Format::BC7Srgb ||
           format == Format::ASTC4x4Srgb;
}

std::size_t texture_level_bytes(Format format, std::uint32_t width, std::uint32_t height) {
    const FormatBlock b = format_block(format);
    const std::size_t blocks_x = (std::size_t{width} + b.width - 1) / b.width;
    const std::size_t blocks_y = (std::size_t{height} + b.height - 1) / b.height;
    return blocks_x * blocks_y * b.bytes;
}

std::string_view format_name(Format format) {
    switch (format) {
        case Format::Undefined: return "Undefined";
        case Format::R8Unorm: return "R8Unorm";
        case Format::RG8Unorm: return "RG8Unorm";
        case Format::RGBA8Unorm: return "RGBA8Unorm";
        case Format::RGBA8Srgb: return "RGBA8Srgb";
        case Format::BGRA8Unorm: return "BGRA8Unorm";
        case Format::BGRA8Srgb: return "BGRA8Srgb";
        case Format::R16Float: return "R16Float";
        case Format::RG16Float: return "RG16Float";
        case Format::RGBA16Float: return "RGBA16Float";
        case Format::RG11B10Float: return "RG11B10Float";
        case Format::R32Float: return "R32Float";
        case Format::R32Uint: return "R32Uint";
        case Format::RG32Float: return "RG32Float";
        case Format::RGB32Float: return "RGB32Float";
        case Format::RGBA32Float: return "RGBA32Float";
        case Format::D16Unorm: return "D16Unorm";
        case Format::D32Float: return "D32Float";
        case Format::BC7Unorm: return "BC7Unorm";
        case Format::BC7Srgb: return "BC7Srgb";
        case Format::ASTC4x4Unorm: return "ASTC4x4Unorm";
        case Format::ASTC4x4Srgb: return "ASTC4x4Srgb";
        case Format::RGB9E5Float: return "RGB9E5Float";
        case Format::BC6HUfloat: return "BC6HUfloat";
    }
    return "?";
}

}  // namespace engine::rhi
