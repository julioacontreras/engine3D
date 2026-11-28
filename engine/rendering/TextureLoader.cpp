#include "rendering/TextureLoader.h"

#include <algorithm>
#include <cstring>

#include <ktx.h>

#include "rendering/Image.h"

namespace engine {

std::size_t TextureData::byte_size() const {
    std::size_t total = 0;
    for (const auto& m : mips) total += m.size();
    return total;
}

TranscodeTarget choose_transcode_target(bool astc_supported, bool bc7_supported) {
    if (astc_supported) return TranscodeTarget::ASTC4x4;
    if (bc7_supported) return TranscodeTarget::BC7;
    return TranscodeTarget::RGBA8;
}

bool is_ktx2(std::span<const std::byte> encoded) {
    static constexpr std::uint8_t kMagic[12] = {0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A};
    return encoded.size() >= sizeof(kMagic) && std::memcmp(encoded.data(), kMagic, sizeof(kMagic)) == 0;
}

namespace {

bool decode_ktx2(std::span<const std::byte> encoded, bool srgb, TranscodeTarget target, TextureData& out,
                 std::string& error) {
    ktxTexture2* tex = nullptr;
    KTX_error_code rc = ktxTexture2_CreateFromMemory(reinterpret_cast<const ktx_uint8_t*>(encoded.data()),
                                                     encoded.size(), KTX_TEXTURE_CREATE_LOAD_IMAGE_DATA_BIT, &tex);
    if (rc != KTX_SUCCESS) {
        error = std::string("KTX2: ") + ktxErrorString(rc);
        return false;
    }
    struct Guard {
        ktxTexture2* t;
        ~Guard() { ktxTexture_Destroy(ktxTexture(t)); }
    } guard{tex};

    if (tex->numDimensions != 2 || tex->numFaces != 1 || tex->numLayers != 1 || tex->isArray) {
        error = "KTX2: only single 2D textures are supported";
        return false;
    }
    if (!ktxTexture2_NeedsTranscoding(tex)) {
        // Non-Basis KTX2 files would need a VkFormat -> rhi::Format table; the asset
        // pipeline only produces Basis Universal payloads.
        error = "KTX2: only Basis Universal (UASTC / ETC1S) payloads are supported";
        return false;
    }
    ktx_transcode_fmt_e fmt = KTX_TTF_RGBA32;
    switch (target) {
        case TranscodeTarget::ASTC4x4:
            fmt = KTX_TTF_ASTC_4x4_RGBA;
            out.format = srgb ? rhi::Format::ASTC4x4Srgb : rhi::Format::ASTC4x4Unorm;
            break;
        case TranscodeTarget::BC7:
            fmt = KTX_TTF_BC7_RGBA;
            out.format = srgb ? rhi::Format::BC7Srgb : rhi::Format::BC7Unorm;
            break;
        case TranscodeTarget::RGBA8:
            fmt = KTX_TTF_RGBA32;
            out.format = srgb ? rhi::Format::RGBA8Srgb : rhi::Format::RGBA8Unorm;
            break;
    }
    rc = ktxTexture2_TranscodeBasis(tex, fmt, KTX_TF_HIGH_QUALITY);
    if (rc != KTX_SUCCESS) {
        error = std::string("KTX2 transcode: ") + ktxErrorString(rc);
        return false;
    }
    out.width = tex->baseWidth;
    out.height = tex->baseHeight;
    out.mips.clear();
    const ktx_uint8_t* data = ktxTexture_GetData(ktxTexture(tex));
    for (ktx_uint32_t level = 0; level < tex->numLevels; ++level) {
        ktx_size_t offset = 0;
        if (ktxTexture_GetImageOffset(ktxTexture(tex), level, 0, 0, &offset) != KTX_SUCCESS) {
            error = "KTX2: missing mip level";
            return false;
        }
        const std::uint32_t w = std::max(1u, out.width >> level), h = std::max(1u, out.height >> level);
        const std::size_t expected = rhi::texture_level_bytes(out.format, w, h);
        const ktx_size_t size = ktxTexture_GetImageSize(ktxTexture(tex), level);
        if (size < expected) {
            error = "KTX2: mip level smaller than expected";
            return false;
        }
        out.mips.emplace_back(data + offset, data + offset + expected);
    }
    return true;
}

}  // namespace

bool decode_texture(std::span<const std::byte> encoded, bool srgb, TranscodeTarget target, TextureData& out,
                    std::string& error) {
    out = TextureData{};
    if (is_ktx2(encoded)) return decode_ktx2(encoded, srgb, target, out, error);

    ImageRgba8 image;
    if (!decode_image_rgba8(encoded, image, error)) return false;
    generate_mips(image, srgb);
    out.format = srgb ? rhi::Format::RGBA8Srgb : rhi::Format::RGBA8Unorm;
    out.width = image.width;
    out.height = image.height;
    out.mips = std::move(image.mips);
    return true;
}

}  // namespace engine
