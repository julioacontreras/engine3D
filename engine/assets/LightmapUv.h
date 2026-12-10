#pragma once

// Lightmap UVs (Phase 10b; engine/rendering/README.md "Baked lightmaps"): a second set of
// texture coordinates where every surface of a model has its own place in [0, 1]^2, so a
// lightmap can store light per surface point.
//
// - generate_uv2(): charts and packing by xatlas (MIT, third_party/xatlas) over the model's
//   unskinned full-detail primitives: each primitive charted in its own atlas on a thread of its
//   own (xatlas itself is built single-threaded), then the charts of all of them packed into one
//   atlas in primitive order, so the result is the same on every run and any thread count. Charts
//   split vertices along their seams, so the result is a remap: per primitive the original vertex
//   each new vertex copies (`xref`), its UV, and the primitive's triangles over the new vertices.
// - uv2_from_model(): the same remap for a model whose file has its own lightmap UVs (TEXCOORD_1,
//   ModelData::uv2): identity, after a check that the UVs stay in [0, 1] and do not overlap much.
// - apply_uv2(): rebuilds a model's vertices and full-detail indices from a remap (before its
//   LODs are generated: the asset pipeline does it when it loads a model that has a bake's UV
//   file, GltfLoadOptions::uv2_file).
// - The remap is saved with the bake (read_uv2_file / write_uv2_file: a small binary file) and
//   carries geometry_hash() of the model it was made for: a changed model is not remapped wrong.
//
// Pure CPU code, allocates; bake time and asset load time only.

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include <glm/glm.hpp>

namespace engine {
struct ModelData;
}

namespace engine::lightmap {

struct Uv2Primitive {
    std::vector<std::uint32_t> xref;     // per new vertex: the model vertex it copies
    std::vector<glm::vec2> uv;           // per new vertex: lightmap UV in [0, 1]
    std::vector<std::uint32_t> indices;  // the primitive's full-detail triangles, into xref / uv
};

struct Uv2Remap {
    std::uint64_t geometry_hash = 0;  // geometry_hash() of the model it was made for
    std::uint32_t resolution = 0;     // texels of the square atlas the charts were packed for
    float texels_per_unit = 0.0f;     // model units (the instance's scale changes it in the world)
    bool from_file = false;           // the model's own TEXCOORD_1 (identity remap)
    std::vector<Uv2Primitive> primitives;  // one per ModelData primitive (skinned ones: identity, UV 0)
};

struct Uv2Options {
    float texels_per_unit = 10.0f;      // lightmap texels per model unit (metre)
    std::uint32_t max_resolution = 2048;  // the atlas is scaled down to fit this
    std::uint32_t min_resolution = 32;
    std::uint32_t padding = 2;          // texels between charts (bilinear filtering and dilation)
    std::uint32_t threads = 0;          // primitives charted in parallel; 0 = the hardware's (same result)
};

// FNV-1a over the full-detail geometry: vertex positions, indices, primitive ranges.
std::uint64_t geometry_hash(const ModelData& model);

// xatlas charts over the unskinned primitives. False with `error` when nothing can be charted.
bool generate_uv2(const ModelData& model, const Uv2Options& options, Uv2Remap& out, std::string& error);
// The model's own lightmap UVs (ModelData::uv2 from TEXCOORD_1). False with `error` when it has
// none, or they leave [0, 1] or overlap (more than 5% of the texels at `resolution`).
bool uv2_from_model(const ModelData& model, std::uint32_t resolution, Uv2Remap& out, std::string& error);
// Rebuilds `model`'s vertices (and skinning attributes) and full-detail indices from `remap` and
// sets ModelData::uv2. Call before generate_model_lods (every primitive is left with one level).
bool apply_uv2(ModelData& model, const Uv2Remap& remap, std::string& error);

bool write_uv2_file(const std::filesystem::path& path, const Uv2Remap& remap, std::string& error);
bool read_uv2_file(const std::filesystem::path& path, Uv2Remap& out, std::string& error);

// Where a bake keeps a model's lightmap UVs: <game>/baked/uv2/<model path, '/' -> '_'>.uv2 (one per
// model and game, whatever scene uses it; the asset pipeline applies it when it loads the model).
std::filesystem::path uv2_file_path(const std::filesystem::path& game_folder, std::string_view model_key);

// Surface area of the unskinned full-detail triangles (model units squared).
double static_surface_area(const ModelData& model);

}  // namespace engine::lightmap
