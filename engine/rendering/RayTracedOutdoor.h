#pragma once

// Terrain and vegetation in the ray tracing scene (Phase 10a; README "Ray tracing scene",
// "Terrain and vegetation"). Probe rays, reflection captures and lightmap bakes then hit the
// ground and the trees instead of passing through to the sky.
//
//   - Terrain: a coarse copy of the heightfield (at most `terrain_cells` cells per side, the
//     same diagonal split as the renderer's finest level) as one bottom-level structure, with a
//     small albedo texture over the whole terrain from the material's layer rules (grass, dirt,
//     rock, snow and their tints; the generated layer textures stay on the GPU). One instance.
//   - Vegetation: instances of the layers' own models (their bottom-level structures exist:
//     every uploaded model has one), at most `vegetation_instances` of them, nearest first to the
//     places the probes look at (the volumes and reflection boxes; the terrain's centre without
//     them). No extra geometry memory: a top-level instance each.
//
// Built at the scene commit (an immediate bottom-level build of the terrain, a few milliseconds);
// per frame only the instances are appended to the ray tracing scene's list.

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include <glm/glm.hpp>

#include "rendering/RayTracedScene.h"
#include "rendering/RenderWorld.h"
#include "rendering/rhi/Device.h"

namespace engine {

namespace terrain {
struct TerrainHeightfield;
struct TerrainMaterial;
}  // namespace terrain

class RayTracedOutdoor {
public:
    struct Budget {
        std::uint32_t terrain_cells = 256;          // per side (the heightfield's own resolution when finer)
        std::uint32_t vegetation_instances = 2048;  // top-level instances (of RayTracedScene::kMaxInstances)
    };
    // Terrain cells per side during a lightmap bake (the terrain's lightmap texels lie on this
    // surface; LightmapBake.h rasterize_terrain).
    static constexpr std::uint32_t kBakeTerrainCells = 1024;
    struct Box {
        glm::vec3 min{0.0f}, max{0.0f};
    };

    // Reads ENGINE_RT_TERRAIN_CELLS and ENGINE_RT_VEGETATION (development overrides; 0 = off).
    static Budget budget_from_environment();

    // The terrain's mesh and bottom-level structure (`origin`: the heightfield's corner in the
    // world). Replaces the previous one. `white_srgb` / `white_linear`: the renderer's default
    // textures (the material's emissive and metallic-roughness maps). False (logged) when it
    // cannot be built.
    bool build_terrain(rhi::Device& device, const terrain::TerrainHeightfield& heights, const glm::vec3& origin,
                       const terrain::TerrainMaterial& material, std::uint32_t cells, rhi::TextureHandle white_srgb,
                       rhi::TextureHandle white_linear);
    // The vegetation instances to trace: `model_index` maps a layer's model to the index of its
    // ModelView in the ray tracing commit (~0u: not traced).
    void select_vegetation(const RenderVegetation& vegetation, const std::function<std::uint32_t(RenderModelId)>& model_index,
                           std::span<const Box> focus, std::uint32_t budget);
    // Volumes that follow the camera or an entity (README "Light probes", "Volumes that follow"):
    // the vegetation is chosen again, nearest first to the commit's focus boxes and `moving` (the
    // following volumes' current boxes), when one of them has moved by more than a quarter of its
    // smaller horizontal size (at least `min_move` metres) since the last choice, or their number
    // changed. From the commit's candidates (kept alive with the commit), into storage reserved at
    // the commit: no allocation. True when the instances changed.
    bool refocus(std::span<const Box> moving, float min_move = 2.0f);
    std::uint32_t refocus_count() const { return refocus_count_; }
    void clear(rhi::Device& device);

    bool has_terrain() const { return blas_.valid(); }
    // The terrain as a model of the ray tracing commit, and its instance's world matrix.
    RayTracedScene::ModelView terrain_view() const;
    glm::mat4 terrain_world() const;
    // Vegetation instances (model = ModelView index given by select_vegetation's mapping).
    std::span<const RayTracedScene::Instance> vegetation() const { return vegetation_; }
    std::uint64_t gpu_bytes() const { return gpu_bytes_; }
    std::uint32_t terrain_triangles() const { return index_count_ / 3; }
    std::uint32_t terrain_cells() const { return blas_.valid() ? cells_ : 0; }  // per side

private:
    rhi::BufferHandle vertices_, indices_;
    rhi::TextureHandle albedo_;
    rhi::AccelerationStructureHandle blas_;
    std::uint32_t vertex_count_ = 0, index_count_ = 0;
    std::uint32_t cells_ = 0;
    glm::vec3 origin_{0.0f};
    RayTracedScene::Geometry geometry_;
    RayTracedScene::Material material_;
    std::vector<RayTracedScene::Instance> vegetation_;
    std::uint64_t gpu_bytes_ = 0;

    // The commit's vegetation candidates and what choosing among them needs (refocus).
    struct Candidate {
        glm::vec3 position{0.0f};
        std::uint32_t model = 0;
        const vegetation::Instance* instance = nullptr;
    };
    static constexpr std::size_t kMaxMoving = 8;
    void choose(std::span<const Box> focus, bool log);
    std::vector<std::shared_ptr<const std::vector<vegetation::Instance>>> sources_;  // keeps the candidates alive
    std::vector<Candidate> candidates_;
    std::vector<std::pair<float, std::uint32_t>> order_;  // distance, candidate
    std::vector<Box> focus_;                              // the commit's boxes, then the moving ones
    std::size_t static_focus_ = 0;
    std::array<glm::vec3, kMaxMoving> moving_centres_{};
    std::size_t moving_count_ = 0;
    glm::vec3 centre_{0.0f};
    std::uint32_t budget_ = 0;
    std::uint32_t refocus_count_ = 0;
};

// Instance transform of a vegetation instance (VegetationRenderer's vegRotate: yaw about +Y, then
// the tilt that takes +Y to normalize(tilt_x, 1, tilt_z); uniform scale). Exposed for tests.
glm::mat4 vegetation_instance_world(const vegetation::Instance& i);

}  // namespace engine
