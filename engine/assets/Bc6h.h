#pragma once

// BC6H (unsigned half-float RGB, 4x4 blocks of 16 bytes) for baked lightmaps (Phase 10b; README
// "Baked lightmaps", "BC6H"). A CPU encoder for the bake step and a CPU decoder for GPUs without BC
// texture compression (the loader then falls back to RGB9E5) and for tests.
//
// The encoder writes the one-region modes only (11: 10-bit endpoints; 12, 13, 14: 11/12/16-bit
// base endpoint with a 9/8/4-bit delta), chosen per block by the smallest error. Lightmaps are
// smooth, so the two-region modes (partitions) would buy little here and cost most of an encoder's
// complexity. Endpoints are fitted along the block's principal axis in the format's interpolation
// space (half-float bits x 64 / 31), then refined twice by least squares over the chosen indices.
// The error measure is the squared difference of the half-float bit patterns, i.e. roughly the
// relative (logarithmic) error, which suits HDR irradiance. The decoder reads the modes the
// encoder writes; blocks in any other mode decode to black (and decode_block returns false).
//
// Pure CPU, deterministic (the same input gives the same bytes on any thread count).

#include <cstdint>
#include <span>

#include <glm/glm.hpp>

namespace engine::bc6h {

inline constexpr std::size_t kBlockBytes = 16;

// Bytes of a width x height image (whole 4x4 blocks).
std::size_t encoded_size(std::uint32_t width, std::uint32_t height);

// Encodes one block of 16 texels (row-major 4x4, linear RGB; negative and NaN become 0, values
// above 65504 are clamped).
void encode_block(const glm::vec3 texels[16], std::uint8_t out[kBlockBytes]);
// Decodes a block into 16 texels; false (and black texels) when the block is not in a mode this
// decoder reads (11-14).
bool decode_block(const std::uint8_t block[kBlockBytes], glm::vec3 out[16]);

// Whole images, rows of `width` texels (edges of sizes that are not multiples of 4 repeat the last
// row and column). `threads` 0 = the hardware's; the result does not depend on it.
void encode_image(std::span<const glm::vec3> texels, std::uint32_t width, std::uint32_t height,
                  std::span<std::uint8_t> out, std::uint32_t threads = 0);
void decode_image(std::span<const std::uint8_t> blocks, std::uint32_t width, std::uint32_t height,
                  std::span<glm::vec3> out);

}  // namespace engine::bc6h
