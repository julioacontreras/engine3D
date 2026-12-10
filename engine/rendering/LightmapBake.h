#pragma once

// The CPU half of a lightmap bake (Phase 10b; README "Baked lightmaps"): page packing, the texel
// G-buffer (every lightmap texel's world position and normals, by rasterizing the instances in
// lightmap UV space), and after the GPU path tracer (Renderer::bake_lightmap_page,
// probe_trace.slang bakeLightmap) the edge-aware denoise, the dilation into the charts' padding and
// the encoding into the bundle's texel formats. Pure CPU, deterministic (the same input gives the
// same bytes), unit tested.

#include <cstdint>
#include <span>
#include <vector>

#include <glm/glm.hpp>

namespace engine {
struct ModelData;
namespace terrain {
struct TerrainHeightfield;
}
}  // namespace engine

namespace engine::lightmap {

// ---- Packing ------------------------------------------------------------------------------------
struct PackRect {
    std::uint32_t width = 0, height = 0;   // in: texels (with the instance's own chart padding)
    std::uint32_t layer = 0, x = 0, y = 0;  // out
};
// Shelf packing, tallest first (ties: input order), into square pages (a multiple of 128 texels,
// <= max_size, sized for the rects); more pages when needed. Rects larger than
// max_size are shrunk to it first (their charts' padding shrinks with them). Deterministic.
void pack_rects(std::span<PackRect> rects, std::uint32_t max_size, std::uint32_t& page_size, std::uint32_t& layers);

// ---- Texel G-buffer -----------------------------------------------------------------------------
struct Texel {
    glm::vec4 position{0.0f};  // xyz world, w 1 = covered (2: only near a triangle's edge)
    glm::vec4 normal{0.0f};    // xyz shading normal (world), w texel size in metres
    glm::vec4 geometric{0.0f}; // xyz geometric normal (world), w instance index
};
static_assert(sizeof(Texel) == 48);

// Rasterizes `model`'s unskinned full-detail triangles (it must have lightmap UVs, ModelData::uv2)
// at `world` into a page of `size` x `size` texels, at lightmap UV = uv2 * scale_offset.xy +
// scale_offset.zw. A texel whose centre is inside a triangle takes that point; a texel the
// triangles only graze (within 0.75 texel of an edge) takes the closest point, so bilinear filtering
// at chart borders reads lit texels. `mesh` >= 0: only that glTF mesh's primitives of its first
// node (what mesh_renderer.mesh draws; `world` then includes the node transform's removal).
void rasterize_instance(const ModelData& model, const glm::mat4& world, glm::vec4 scale_offset, std::uint32_t size,
                        float texel_size, std::uint32_t instance, std::span<Texel> page, std::int32_t mesh = -1);
// The lightmap UV rectangle of `mesh`'s primitives (-1: every unskinned primitive). False when the
// model has no lightmap UVs or the mesh has no triangles.
bool mesh_uv2_bounds(const ModelData& model, std::int32_t mesh, glm::vec2& min, glm::vec2& max);

// ---- Terrain (README "Baked lightmaps", terrain) -------------------------------------------------
// The main terrain gets one rect: `texels` x `texels` over the heightfield plus kTerrainBorder
// texels on each side (filled by the dilation, so bilinear filtering at the edges reads lit
// texels). Terrain UV (local x, z over size) -> page UV = uv * scale_offset.xy + scale_offset.zw.
inline constexpr std::uint32_t kTerrainBorder = 2;
// Texels per side for a terrain at `texels_per_unit` (at least 16, at most a page minus the border).
std::uint32_t terrain_lightmap_texels(const terrain::TerrainHeightfield& h, float texels_per_unit,
                                      std::uint32_t max_size);
// Texel centres on the ray tracing scene's copy of the heightfield (`cells` per side, the same
// triangle split as RayTracedOutdoor; 0 = the heightfield's own cells), so the paths start on the
// surface the rays see; shading normal from the full heightfield.
void rasterize_terrain(const terrain::TerrainHeightfield& h, const glm::vec3& origin, std::uint32_t cells,
                       std::uint32_t texels, glm::vec4 scale_offset, std::uint32_t size, std::uint32_t instance,
                       std::span<Texel> page);
// Identifies a terrain's heights for a bake (TerrainRecord::signature): placement, extremes and a
// 65 x 65 grid of the heights.
std::uint64_t terrain_signature(const terrain::TerrainHeightfield& h);

// ---- After the path tracer ---------------------------------------------------------------------
// The GPU's sums per texel (3 x float4, Renderer::bake_lightmap_page): radiance sum + samples,
// luminance-weighted direction sum + luminance sum, luminance squared sum + paths that hit a back
// face (the texel is inside geometry).
struct Accumulated {
    glm::vec4 radiance{0.0f};
    glm::vec4 direction{0.0f};
    glm::vec4 moments{0.0f};
};
static_assert(sizeof(Accumulated) == 48);

struct Resolved {
    glm::vec3 irradiance{0.0f};  // E / pi
    glm::vec3 direction{0.0f};   // dominant direction x directionality (length <= 1)
    bool valid = false;
};

// Means, then an edge-aware a-trous filter (4 passes, steps 1, 2, 4, 8; weights by normal, by the
// distance off the texel's plane and between texels in world space, and by luminance against the
// estimated noise), then `dilate` passes into uncovered texels. Texels with more than half of their
// paths inside geometry count as uncovered (dilation fills them).
void resolve_page(std::span<const Texel> gbuffer, std::span<const Accumulated> sums, std::uint32_t size,
                  std::span<Resolved> out, std::uint32_t dilate = 4, std::uint32_t threads = 0);

// The steps of resolve_page, for the GPU denoiser (LightmapDenoiser.h) to replace the filter:
// per texel the mean (rgb) and its noise (w: standard deviation of the luminance mean), the
// dominant direction (xyz) and whether the texel is valid (w 1 / 0).
struct FilterTexel {
    glm::vec4 color{0.0f};
    glm::vec4 direction{0.0f};
};
static_assert(sizeof(FilterTexel) == 32);
inline constexpr int kAtrousSteps[4] = {1, 2, 4, 8};  // the noise estimate halves after each pass
void resolve_means(std::span<const Texel> gbuffer, std::span<const Accumulated> sums, std::uint32_t size,
                   std::span<FilterTexel> out);
void atrous_filter(std::span<const Texel> gbuffer, std::uint32_t size, std::span<FilterTexel> texels,
                   std::uint32_t threads = 0);
void finish_resolve(std::span<const FilterTexel> texels, std::uint32_t size, std::span<Resolved> out,
                    std::uint32_t dilate = 4);

// Encodes into the bundle's formats (LightmapBundle: RGB9E5 irradiance, RGBA8 direction).
void encode_page(std::span<const Resolved> page, std::span<std::uint32_t> irradiance, std::span<std::uint32_t> direction);

}  // namespace engine::lightmap
