// Builds a small UASTC KTX2 file in memory with libktx's encoder and decodes it through
// the engine's texture loader to every transcode target. Exercises the BC7 path, which
// the Apple GPU development machine never takes at runtime.

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cstdlib>
#include <vector>

#include <ktx.h>

#include "rendering/TextureLoader.h"

using namespace engine;

namespace {

constexpr std::uint32_t kSize = 16;
// The KTX2 file format stores its pixel format as a VkFormat number; 43 is
// VK_FORMAT_R8G8B8A8_SRGB. (A file-format constant, not a Vulkan API type.)
constexpr std::uint32_t kKtxRgba8Srgb = 43;

std::vector<std::uint8_t> gradient() {
    std::vector<std::uint8_t> px(kSize * kSize * 4);
    for (std::uint32_t y = 0; y < kSize; ++y) {
        for (std::uint32_t x = 0; x < kSize; ++x) {
            std::uint8_t* p = &px[(y * kSize + x) * 4];
            p[0] = static_cast<std::uint8_t>(64 + x * 6);
            p[1] = static_cast<std::uint8_t>(32 + y * 8);
            p[2] = 128;
            p[3] = 255;
        }
    }
    return px;
}

std::vector<std::byte> make_uastc_ktx2(const std::vector<std::uint8_t>& pixels) {
    ktxTextureCreateInfo info{};
    info.vkFormat = kKtxRgba8Srgb;
    info.baseWidth = kSize;
    info.baseHeight = kSize;
    info.baseDepth = 1;
    info.numDimensions = 2;
    info.numLevels = 1;
    info.numLayers = 1;
    info.numFaces = 1;
    ktxTexture2* tex = nullptr;
    REQUIRE(ktxTexture2_Create(&info, KTX_TEXTURE_CREATE_ALLOC_STORAGE, &tex) == KTX_SUCCESS);
    REQUIRE(ktxTexture_SetImageFromMemory(ktxTexture(tex), 0, 0, 0, pixels.data(), pixels.size()) == KTX_SUCCESS);
    ktxBasisParams params{};
    params.structSize = sizeof(params);
    params.uastc = KTX_TRUE;
    params.uastcFlags = KTX_PACK_UASTC_LEVEL_DEFAULT;
    params.threadCount = 1;
    REQUIRE(ktxTexture2_CompressBasisEx(tex, &params) == KTX_SUCCESS);
    ktx_uint8_t* bytes = nullptr;
    ktx_size_t size = 0;
    REQUIRE(ktxTexture_WriteToMemory(ktxTexture(tex), &bytes, &size) == KTX_SUCCESS);
    std::vector<std::byte> out(reinterpret_cast<std::byte*>(bytes), reinterpret_cast<std::byte*>(bytes) + size);
    std::free(bytes);
    ktxTexture_Destroy(ktxTexture(tex));
    return out;
}

}  // namespace

TEST_CASE("KTX2 UASTC transcodes to ASTC 4x4, BC7 and RGBA8", "[texture][ktx2]") {
    const std::vector<std::uint8_t> source = gradient();
    const std::vector<std::byte> file = make_uastc_ktx2(source);
    REQUIRE(is_ktx2(file));

    struct Case {
        TranscodeTarget target;
        rhi::Format srgb_format;
    };
    for (const Case c : {Case{TranscodeTarget::ASTC4x4, rhi::Format::ASTC4x4Srgb},
                         Case{TranscodeTarget::BC7, rhi::Format::BC7Srgb},
                         Case{TranscodeTarget::RGBA8, rhi::Format::RGBA8Srgb}}) {
        TextureData out;
        std::string error;
        REQUIRE(decode_texture(file, true, c.target, out, error));
        REQUIRE(out.format == c.srgb_format);
        REQUIRE(out.width == kSize);
        REQUIRE(out.height == kSize);
        REQUIRE(out.mips.size() == 1);
        REQUIRE(out.mips[0].size() == rhi::texture_level_bytes(out.format, kSize, kSize));
    }

    // Data textures get the UNORM variant.
    TextureData linear;
    std::string error;
    REQUIRE(decode_texture(file, false, TranscodeTarget::BC7, linear, error));
    REQUIRE(linear.format == rhi::Format::BC7Unorm);

    // UASTC is near-lossless: the RGBA8 transcode matches the source closely.
    TextureData rgba;
    REQUIRE(decode_texture(file, true, TranscodeTarget::RGBA8, rgba, error));
    // Block compression is lossy, so the worst-texel bound is loose; the mean catches
    // color-space or channel-order mistakes, which would be off by tens of levels.
    int worst = 0;
    double sum = 0.0;
    for (std::size_t i = 0; i < source.size(); ++i) {
        const int e = std::abs(int(rgba.mips[0][i]) - int(source[i]));
        worst = std::max(worst, e);
        sum += e;
    }
    const double mean = sum / static_cast<double>(source.size());
    INFO("worst channel error " << worst << ", mean " << mean);
    REQUIRE(mean < 2.0);
    REQUIRE(worst <= 16);
}
