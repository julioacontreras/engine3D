#include <catch2/catch_test_macros.hpp>

#include "rendering/TextureLoader.h"
#include "rendering/rhi/Types.h"

using namespace engine;
using namespace engine::rhi;

TEST_CASE("Block-compressed formats report 4x4 blocks of 16 bytes", "[rhi][format]") {
    for (Format f : {Format::BC7Unorm, Format::BC7Srgb, Format::ASTC4x4Unorm, Format::ASTC4x4Srgb}) {
        const FormatBlock b = format_block(f);
        REQUIRE(b.width == 4);
        REQUIRE(b.height == 4);
        REQUIRE(b.bytes == 16);
        REQUIRE(format_is_compressed(f));
        REQUIRE(format_bytes_per_pixel(f) == 0);
    }
    REQUIRE_FALSE(format_is_compressed(Format::RGBA8Srgb));
    REQUIRE(format_bytes_per_pixel(Format::RGBA16Float) == 8);
    REQUIRE(format_is_depth(Format::D16Unorm));
    REQUIRE(format_is_srgb(Format::ASTC4x4Srgb));
    REQUIRE_FALSE(format_is_srgb(Format::ASTC4x4Unorm));
}

TEST_CASE("texture_level_bytes rounds partial blocks up", "[rhi][format]") {
    REQUIRE(texture_level_bytes(Format::ASTC4x4Srgb, 1024, 1024) == 256u * 256u * 16u);
    REQUIRE(texture_level_bytes(Format::ASTC4x4Srgb, 1, 1) == 16u);  // smallest mips are one block
    REQUIRE(texture_level_bytes(Format::BC7Unorm, 6, 5) == 2u * 2u * 16u);
    REQUIRE(texture_level_bytes(Format::RGBA8Unorm, 3, 2) == 24u);
}

TEST_CASE("Transcode target prefers ASTC, then BC7, then RGBA8", "[texture]") {
    REQUIRE(choose_transcode_target(true, true) == TranscodeTarget::ASTC4x4);
    REQUIRE(choose_transcode_target(false, true) == TranscodeTarget::BC7);
    REQUIRE(choose_transcode_target(false, false) == TranscodeTarget::RGBA8);
}

TEST_CASE("KTX2 files are recognized by their identifier", "[texture]") {
    const unsigned char ktx2[12] = {0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A};
    const unsigned char png[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    REQUIRE(is_ktx2(std::as_bytes(std::span(ktx2))));
    REQUIRE_FALSE(is_ktx2(std::as_bytes(std::span(png))));

    TextureData out;
    std::string error;
    REQUIRE_FALSE(decode_texture(std::as_bytes(std::span(ktx2)), true, TranscodeTarget::ASTC4x4, out, error));
    REQUIRE_FALSE(error.empty());  // truncated file: a clean error, no crash
}
