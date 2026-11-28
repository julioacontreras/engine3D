#include "rendering/rhi/Types.h"

namespace engine::rhi {

std::uint32_t format_bytes_per_pixel(Format format) {
    switch (format) {
        case Format::Undefined: return 0;
        case Format::R8Unorm: return 1;
        case Format::RG8Unorm: return 2;
        case Format::RGBA8Unorm:
        case Format::RGBA8Srgb:
        case Format::BGRA8Unorm:
        case Format::BGRA8Srgb:
        case Format::R32Float:
        case Format::D32Float: return 4;
        case Format::RGBA16Float:
        case Format::RG32Float: return 8;
        case Format::RGB32Float: return 12;
        case Format::RGBA32Float: return 16;
    }
    return 0;
}

bool format_is_depth(Format format) { return format == Format::D32Float; }

std::string_view format_name(Format format) {
    switch (format) {
        case Format::Undefined: return "Undefined";
        case Format::R8Unorm: return "R8Unorm";
        case Format::RG8Unorm: return "RG8Unorm";
        case Format::RGBA8Unorm: return "RGBA8Unorm";
        case Format::RGBA8Srgb: return "RGBA8Srgb";
        case Format::BGRA8Unorm: return "BGRA8Unorm";
        case Format::BGRA8Srgb: return "BGRA8Srgb";
        case Format::RGBA16Float: return "RGBA16Float";
        case Format::R32Float: return "R32Float";
        case Format::RG32Float: return "RG32Float";
        case Format::RGB32Float: return "RGB32Float";
        case Format::RGBA32Float: return "RGBA32Float";
        case Format::D32Float: return "D32Float";
    }
    return "?";
}

}  // namespace engine::rhi
