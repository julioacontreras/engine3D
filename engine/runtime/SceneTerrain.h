#pragma once

// The CPU side of a scene's terrain (Phase 9a): its heights (simulation/TerrainHeightfield.h)
// and its physics height field, built on the job system while the scene loads and shared
// read-only by physics, Lua (terrain.height / terrain.normal) and the renderer (through
// SceneRenderAssets::terrain). GameSession owns one.
//
// Several terrains (README "Several terrains"): up to terrain::kMaxTerrains `terrain` entities,
// taken in file order; each has its own build (heights, holes, physics height field). active()
// and prepared() return the first (the "main" terrain: grass, ocean shore, fluid ground);
// active_all() / prepared_all() every one, in file order, with its entity id.
//
//   prepare(scene)  the pending scene's terrain: reuses the built one when the shape is
//                   unchanged (a hot reload that only changes the material or LOD costs
//                   nothing), else starts a build (heights, then the Jolt cook) on a worker.
//                   True once it is ready (or failed, or the scene has none). The scene swap
//                   waits for it, like the model colliders.
//   activate()      the prepared terrain becomes the running scene's (at the swap).
//
// Threading: main thread only; the jobs touch only their own Build.

#include <array>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>

#include <entt/entity/fwd.hpp>
#include <glm/glm.hpp>

#include "physics/PhysicsTypes.h"
#include "simulation/TerrainHeightfield.h"

namespace engine {

class JobSystem;
class Scene;
struct Terrain;

class SceneTerrain {
public:
    struct Build {
        terrain::TerrainShape shape;
        std::uint64_t version = 0;
        JobSystem* jobs = nullptr;
        bool collider = true;
        std::atomic<bool> done{false};
        std::shared_ptr<const terrain::TerrainHeightfield> heights;
        CookedShapeRef shape_ref;  // physics height field (null without a collider)
        std::string error;
        double cook_ms = 0.0;
        bool logged = false;
        std::string entity;  // the terrain entity's id (set by prepare)
    };
    using BuildList = std::array<const Build*, terrain::kMaxTerrains>;

    SceneTerrain() = default;
    ~SceneTerrain();
    SceneTerrain(const SceneTerrain&) = delete;
    SceneTerrain& operator=(const SceneTerrain&) = delete;

    // See above. `game_folder` resolves a heightmap path.
    bool prepare(const Scene& scene, const std::filesystem::path& game_folder, JobSystem* jobs);
    void wait();  // blocks until the build in flight finished (tests, tools, blocking loads)
    void activate();
    void clear();  // forgets the prepared terrain (a dropped pending scene)

    // The running scene's first terrain (after activate()); null when it has none or it failed.
    const Build* active() const { return usable(slots_[0].active); }
    // The prepared (pending) scene's first terrain.
    const Build* prepared() const { return usable(slots_[0].prepared); }
    // Every terrain (file order; null entries for missing or failed ones, then the rest null).
    BuildList active_all() const;
    BuildList prepared_all() const;
    // The terrain of `entity_id` among the active ones (null if none).
    const Build* active_of(std::string_view entity_id) const;
    // Run-time edits (README "Run-time erosion"): the active terrain of slot `k` (the index in
    // active_all()) takes `heights` (same grid) and a new version. Main thread. False if the slot
    // has no active terrain or the grid differs.
    bool replace_heights(std::size_t k, std::shared_ptr<const terrain::TerrainHeightfield> heights);

    // World position of local (0, 0, 0) for a terrain entity: its world position minus half
    // the size in x and z.
    static glm::vec3 origin_of(const Scene& scene, entt::entity e, float size);

private:
    struct Slot {
        std::shared_ptr<Build> active;
        std::shared_ptr<Build> prepared;
        std::shared_ptr<Build> building;  // in flight (may differ from prepared when replaced)
    };
    static void run(Build& b);
    static const Build* usable(const std::shared_ptr<Build>& b) { return b && b->heights ? b.get() : nullptr; }
    bool prepare_slot(Slot& slot, const Terrain& found, const std::string& id, const std::filesystem::path& game_folder,
                      JobSystem* jobs);

    std::array<Slot, terrain::kMaxTerrains> slots_;
    std::uint64_t next_version_ = 1;
};

}  // namespace engine
