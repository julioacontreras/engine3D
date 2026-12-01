#pragma once

// The CPU side of a scene's terrain (Phase 9a): its heights (simulation/TerrainHeightfield.h)
// and its physics height field, built on the job system while the scene loads and shared
// read-only by physics, Lua (terrain.height / terrain.normal) and the renderer (through
// SceneRenderAssets::terrain). GameSession owns one.
//
//   prepare(scene)  the pending scene's terrain: reuses the built one when the shape is
//                   unchanged (a hot reload that only changes the material or LOD costs
//                   nothing), else starts a build (heights, then the Jolt cook) on a worker.
//                   True once it is ready (or failed, or the scene has none). The scene swap
//                   waits for it, like the model colliders.
//   activate()      the prepared terrain becomes the running scene's (at the swap).
//
// Threading: main thread only; the jobs touch only their own Build.

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

#include <entt/entity/fwd.hpp>
#include <glm/glm.hpp>

#include "physics/PhysicsTypes.h"
#include "simulation/TerrainHeightfield.h"

namespace engine {

class JobSystem;
class Scene;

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
    };

    SceneTerrain() = default;
    ~SceneTerrain();
    SceneTerrain(const SceneTerrain&) = delete;
    SceneTerrain& operator=(const SceneTerrain&) = delete;

    // See above. `game_folder` resolves a heightmap path.
    bool prepare(const Scene& scene, const std::filesystem::path& game_folder, JobSystem* jobs);
    void wait();  // blocks until the build in flight finished (tests, tools, blocking loads)
    void activate();
    void clear();  // forgets the prepared terrain (a dropped pending scene)

    // The running scene's terrain (after activate()); null when it has none or it failed.
    const Build* active() const { return active_ && active_->heights ? active_.get() : nullptr; }
    // The prepared (pending) scene's terrain.
    const Build* prepared() const { return prepared_ && prepared_->heights ? prepared_.get() : nullptr; }

    // World position of local (0, 0, 0) for a terrain entity: its world position minus half
    // the size in x and z.
    static glm::vec3 origin_of(const Scene& scene, entt::entity e, float size);

private:
    static void run(Build& b);

    std::shared_ptr<Build> active_;
    std::shared_ptr<Build> prepared_;
    std::shared_ptr<Build> building_;  // in flight (may differ from prepared_ when replaced)
    std::uint64_t next_version_ = 1;
};

}  // namespace engine
