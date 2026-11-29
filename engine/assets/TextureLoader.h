#pragma once

// CPU-side texture decoding for load-time texture creation. Two sources:
// - PNG/JPEG (stb_image): decoded to RGBA8 with a CPU-generated mip chain (sRGB-correct
//   for color textures).
// - KTX2 with Basis Universal (UASTC or ETC1S) payloads (Khronos libktx): transcoded to a
//   GPU block format chosen per device (ASTC 4x4 on Apple GPUs, BC7 on desktop GPUs, or
//   RGBA8 when neither is available). The file's own mip chain is used.
// Load time only; these allocate and block.

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "rendering/rhi/Types.h"

namespace engine {

struct TextureData {
    rhi::Format format = rhi::Format::Undefined;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::vector<std::vector<std::uint8_t>> mips;  // mips[0] = full size, rows tightly packed

    std::size_t byte_size() const;
};

// What Basis Universal payloads are transcoded to.
enum class TranscodeTarget : std::uint8_t { ASTC4x4, BC7, RGBA8 };

// Picks the best target the device supports (ASTC, then BC7, then RGBA8).
TranscodeTarget choose_transcode_target(bool astc_supported, bool bc7_supported);

bool is_ktx2(std::span<const std::byte> encoded);

// Decodes an encoded image (KTX2, PNG, JPEG, ...). `srgb` says how the texture is used
// (color vs data); it decides the sRGB-ness of the GPU format. Returns false and sets
// `error` on failure.
bool decode_texture(std::span<const std::byte> encoded, bool srgb, TranscodeTarget target, TextureData& out,
                    std::string& error);

}  // namespace engine
