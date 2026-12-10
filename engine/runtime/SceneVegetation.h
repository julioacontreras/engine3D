#pragma once

// The CPU side of a scene's vegetation (Phase 9c): the model layers scattered over the terrain
// (simulation/VegetationScatter.h), on the job system while the scene loads, after the terrain's
// heights are built. Shared read-only with the renderer (SceneRenderAssets::vegetation).
// GameSession owns one.
//
//   prepare(scene, terrain)  the pending scene's scatter: reuses the current one when nothing it
//                            depends on changed (terrain heights, layer rules, sea level), else
//                            starts a build on a worker. True once it is ready (or the scene has
//                            no vegetation). The scene swap waits for it, like the terrain.
//   activate()               the prepared scatter becomes the running scene's (at the swap).
//
// Threading: main thread only; the job touches only its own Build.

#include <atomic>
#include <cstdint>
#include <memory>
#include <vector>

#include "physics/PhysicsTypes.h"
#include "simulation/TerrainDesc.h"
#include "simulation/VegetationDesc.h"
#include "simulation/VegetationScatter.h"

namespace engine {

class JobSystem;
class Scene;

class SceneVegetation {
public:
    static constexpr float kColliderTile = 128.0f;  // metres
    static constexpr float kPoolCell = 16.0f;       // metres (pooled trunks)
    // A terrain to scatter on (the main one is given to prepare() separately).
    struct Ground {
        std::shared_ptr<const terrain::TerrainHeightfield> heights;
        std::uint64_t version = 0;
        terrain::TerrainMaterial material;
        glm::vec3 origin{0.0f};
        float beach_height = 0.0f;
        friend bool operator==(const Ground&, const Ground&) = default;
    };
    // Static layers (README "Impostors", "mesh_renderer entities"): mesh_renderer entities with an
    // impostor, grouped by model and settings, drawn as vegetation layers after the scattered
    // ones (no terrain needed). Instances come from the entities' poses at load.
    struct StaticLayer {
        vegetation::ModelLayer layer;
        std::vector<vegetation::Instance> instances;
        std::vector<std::uint32_t> entities;  // entt ids, same order as `instances`
        friend bool operator==(const StaticLayer&, const StaticLayer&) = default;
    };
    struct Build {
        // Inputs (the key).
        std::vector<vegetation::ModelLayer> layers;
        std::uint32_t seed = 0;
        std::uint64_t terrain_version = 0;
        terrain::TerrainMaterial material;
        glm::vec3 origin{0.0f};
        vegetation::WaterLine water;
        std::shared_ptr<const terrain::TerrainHeightfield> heights;
        // Several terrains (README "Several terrains"): the other terrains the layers are also
        // scattered on, with the same rules (instances of every terrain in one list per layer).
        std::vector<Ground> more;
        vegetation::TrunkPool trunks;  // pooled near the player instead of static tiles
        std::vector<StaticLayer> statics;  // after `layers` in `instances`
        // Outputs.
        std::uint64_t version = 0;
        std::atomic<bool> done{false};
        std::vector<std::shared_ptr<const std::vector<vegetation::Instance>>> instances;  // per layer, then per static layer
        std::uint64_t total = 0;
        // Trunk colliders of the layers that have one: upright capsules grouped by square
        // tiles of kColliderTile metres, one static compound shape per tile placed at `origin`.
        struct ColliderTile {
            glm::vec3 origin{0.0f};
            CookedShapeRef shape;
        };
        std::vector<ColliderTile> colliders;
        std::uint64_t collider_capsules = 0;
        // Pooled trunks (trunks.enabled): every trunk's capsule, bucketed by square cells of
        // kPoolCell metres for the nearest-trunk queries (runtime/VegetationColliderPool.h).
        struct TrunkCells {
            glm::ivec2 first{0};  // cell coordinates of the first cell
            glm::ivec2 count{0};
            std::vector<std::uint32_t> starts;  // per cell (row-major), then one past the end
            std::vector<CapsulePlacement> trunks;
        };
        TrunkCells trunk_cells;
        double build_ms = 0.0;
        bool logged = false;
    };

    SceneVegetation() = default;
    ~SceneVegetation();
    SceneVegetation(const SceneVegetation&) = delete;
    SceneVegetation& operator=(const SceneVegetation&) = delete;

    // `heights`: the pending scene's terrain heights (null: no terrain, so no scattered layers),
    // `terrain_version` their build, `origin` their world placement; `water` the sea and beach.
    bool prepare(const Scene& scene, std::shared_ptr<const terrain::TerrainHeightfield> heights,
                 std::uint64_t terrain_version, const terrain::TerrainMaterial& material, const glm::vec3& origin,
                 const vegetation::WaterLine& water, JobSystem* jobs, std::vector<Ground> more = {},
                 std::vector<StaticLayer> statics = {});
    void wait();
    void activate();
    void clear();

    const Build* active() const { return active_ && active_->done ? active_.get() : nullptr; }
    const Build* prepared() const { return prepared_ && prepared_->done ? prepared_.get() : nullptr; }

private:
    static void run(Build& b);
    static void build_colliders(Build& b);

    std::shared_ptr<Build> active_;
    std::shared_ptr<Build> prepared_;
    std::shared_ptr<Build> building_;
    std::uint64_t next_version_ = 1;
};

}  // namespace engine
