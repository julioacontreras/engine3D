#pragma once

// A bake on disk (Phase 10b; engine/rendering/README.md "Baked lightmaps"): a folder in the game
// (`lightmaps.path`, default baked/<scene file name>/) with
//   lightmap.json     manifest: mode, page size and count, bake settings, the lightmapped instances
//                     (entity, model, mesh_renderer.mesh selection, geometry hash, transform, page, UV
//                     scale and offset), the main terrain (entity, placement, heights signature, page,
//                     UV scale and offset) and the probe grid when the volume was baked
//   irradiance.ktx2   texture array, VK_FORMAT_BC6H_UFLOAT_BLOCK (compressed HDR, 1 byte per texel), or
//                     VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 (shared-exponent HDR, 4 bytes) for bakes made
//                     with ENGINE_LIGHTMAP_BC6H=0; Zstd
//   direction.ktx2    texture array, VK_FORMAT_R8G8B8A8_UNORM (dominant direction), Zstd
//   probes.ktx2       the probe volume's DDGI atlas, VK_FORMAT_R16G16B16A16_SFLOAT, Zstd (optional)
//   reflections.ktx2  the reflection probes' prefiltered cubes, a cube array with mips, RGBA16F, Zstd
//                     (optional; loaded on GPUs without ray tracing instead of capturing)
// The lightmap UVs live next to the models' other derived data: <game>/baked/uv2/ (LightmapUv.h).
// Read on a worker while the scene loads (runtime/SceneLightmaps); written by the bake.

#include <cstdint>
#include <filesystem>
#include <string>

#include <glm/glm.hpp>

#include "rendering/LightmapDesc.h"

namespace engine::lightmap {

inline constexpr std::uint32_t kBundleFormatVersion = 1;

struct BakeInfo {  // recorded in the manifest (not needed to load)
    BakeSettings settings;
    std::string quality;
    double seconds = 0.0;
};

bool write_bundle(const std::filesystem::path& folder, const LightmapBundle& bundle, const BakeInfo& info,
                  std::string& error);
bool read_bundle(const std::filesystem::path& folder, LightmapBundle& out, std::string& error);

// Whether the GPU samples BC6H (the renderer sets it at init from Device::supports_format). When
// false, read_bundle decodes BC6H pages into RGB9E5 on the loading thread (the uncompressed
// fallback). ENGINE_LIGHTMAP_BC6H_DECODE=1 forces the fallback (tests, comparisons).
void set_bc6h_supported(bool supported);
bool bc6h_supported();

// Shared-exponent RGB (E5B9G9R9, as in Vulkan / Metal RGB9E5); negative and NaN become 0.
std::uint32_t pack_rgb9e5(glm::vec3 rgb);
glm::vec3 unpack_rgb9e5(std::uint32_t v);

}  // namespace engine::lightmap
