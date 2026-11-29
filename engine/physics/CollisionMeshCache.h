#pragma once

// Collision shapes cooked from glTF models ("collider": { "mesh": true }), shared across
// scenes. Cooking a level mesh (Sponza: ~260k triangles) builds Jolt's bounding-volume
// tree and takes tens to hundreds of milliseconds, so it runs on the job system
// (Background priority) while the scene loads, never on the main loop:
//
//   GameSession: assets of the pending scene settled -> prepare(scene) starts the cooks
//                -> once prepare() returns true, the scene is swapped in and ScenePhysics
//                   finds the shapes here (find()).
//
// Geometry comes from the model's decoded CPU data while the asset manager still holds
// it (a scene that is loading). If that data was already released (the model was
// uploaded for an earlier scene), the job reads the model's geometry from the file
// again (no textures).
//
// Key: model path + asset version (a hot-reloaded model gets a new shape at the next
// scene load) + glTF mesh selection + kind (triangle mesh or convex hull). Shapes stay
// cached while a scene uses them; collect_unused() forgets the others.
//
// Threading: main thread only (the jobs touch only their own task).

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "physics/PhysicsTypes.h"

namespace engine {

class AssetManager;
class JobSystem;
class Scene;
struct MeshRenderer;
struct ModelData;

class CollisionMeshCache {
public:
    CollisionMeshCache() = default;
    ~CollisionMeshCache();
    CollisionMeshCache(const CollisionMeshCache&) = delete;
    CollisionMeshCache& operator=(const CollisionMeshCache&) = delete;

    // Starts cooking every model collider of `scene` that is not cooked yet. Returns true
    // when all of them are done (ready or failed). Without a job system the cooks run
    // inline, so it returns true at once. Models that failed to load are skipped (the
    // collider reports the error when the scene starts).
    bool prepare(const Scene& scene, const AssetManager& assets, JobSystem* jobs);
    // Blocks until every cook in flight finished (tests and tools).
    void wait();

    // The cooked shape for a mesh renderer's model; null if there is none (not prepared,
    // or the cook failed: `error` says why).
    CookedShapeRef find(const MeshRenderer& mesh, const AssetManager& assets, bool convex_hull,
                        std::string& error) const;

    // Forgets shapes that no body uses any more (and finished failures).
    void collect_unused();
    std::size_t size() const { return entries_.size(); }

private:
    struct Task {
        std::shared_ptr<const ModelData> model;  // null: load geometry from `file`
        std::filesystem::path file;
        std::int32_t mesh_index = -1;  // -1 = whole model
        std::string mesh_name;
        bool convex_hull = false;
        std::atomic<bool> done{false};
        CookedShapeRef shape;
        std::string error;
        double ms = 0.0;
    };
    struct Entry {
        std::string model;  // normalized game path
        std::uint64_t version = 0;
        std::int32_t mesh_index = -1;
        std::string mesh_name;
        bool convex_hull = false;
        std::shared_ptr<Task> task;
        bool logged = false;
    };

    const Entry* find_entry(const std::string& model, std::uint64_t version, std::int32_t mesh_index,
                            const std::string& mesh_name, bool hull) const;
    static void run(Task& task);

    std::vector<Entry> entries_;
};

}  // namespace engine
