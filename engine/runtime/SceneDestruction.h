#pragma once

// The session's destruction system (Phase 11; simulation/FractureDesc.h is the contract). For every
// entity with a `destructible` component and a loaded mesh_renderer model:
//
//   load (prepare, workers)  the model's geometry is broken into desc.chunks Voronoi pieces
//                            (simulation/Fracture.h) and a convex hull is cooked per piece, on the
//                            job system while the scene loads (like the vegetation scatter); entities
//                            with the same model, mesh and fracture settings share one result. Once
//                            every build is done, still before the swap: one generated model per
//                            result (AssetManager::add_generated_model, one glTF mesh per piece, so
//                            the renderer uploads it with the scene) and, per destructible entity, a
//                            pool of hidden piece entities (Transform, MeshRenderer of one piece,
//                            RigidBody) plus one effect entity for desc.effect.
//   start (scene start)      a dynamic body per piece, out of the physics world
//                            (ScenePhysics::add_pooled_body).
//   fracture()               no allocation: hides the intact entity and takes its body out of the
//                            world, places the pieces where they were in the model and puts their
//                            bodies in the world, moving with the entity, plus the impulse spread over
//                            the pieces by distance from the point; replays the effect at the point;
//                            sets Destructible::fractured.
//   fixed_step()             after the physics step: collisions whose impulse reaches desc.strength
//                            break the entity; pieces that went to sleep start their
//                            debris_lifetime (pieces that never sleep expire after twice that plus
//                            10 s), then shrink.
//   update()                 per frame: shrinking pieces scale down over kShrinkSeconds and go back
//                            to the pool; hidden pieces follow their (moving) intact entity, so a
//                            piece never appears with a stale previous transform.
//   restore()                pieces back to the pool, the intact entity visible with its body.
//
// Threading: main thread only; build jobs touch only their own Template.

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include <entt/entity/entity.hpp>
#include <glm/glm.hpp>

#include "assets/AssetHandle.h"
#include "assets/GltfLoader.h"
#include "physics/PhysicsTypes.h"
#include "simulation/FractureDesc.h"

namespace engine {

class AssetManager;
class JobSystem;
namespace probes {
struct ProbeControl;
}
class Scene;
class ScenePhysics;

class SceneDestruction final : public fracture::DestructionControl {
public:
    static constexpr float kShrinkSeconds = 0.5f;
    static constexpr std::uint8_t kDebrisLayer = 4;  // "debris" (kPhysicsLayerNames)

    // One fracture result, shared by the entities that break the same way.
    struct Template {
        // Key.
        std::string model;  // normalized game path
        std::uint64_t model_version = 0;
        std::int32_t mesh_index = -1;
        std::string mesh_name;
        std::uint32_t chunks = 0;
        std::uint32_t seed = 0;
        std::string interior_material;
        // Job input.
        std::shared_ptr<const ModelData> source;  // null: read `file` again
        ModelHandle source_handle;                // the generated model shares its GPU textures
        std::filesystem::path file;
        // Job output.
        std::atomic<bool> done{false};
        bool ok = false;
        std::string error;
        std::string warning;
        double build_ms = 0.0;        // fracture + hulls on the worker
        double fracture_ms = 0.0;     // of which the Voronoi fracture
        std::uint32_t source_triangles = 0;
        std::uint32_t triangles = 0;  // of every piece
        ModelData generated;          // build_fracture_model; moved into the asset manager when materialized
        struct Piece {
            glm::vec3 centroid{0.0f};  // model space: the generated mesh's pivot
            float volume = 0.0f;
            CookedShapeRef shape;      // convex hull around the centroid
        };
        std::vector<Piece> pieces;
        float volume = 0.0f;
        glm::vec3 bounds_min{0.0f}, bounds_max{0.0f};
        // Main thread.
        std::string name;  // of the generated model
        ModelHandle handle;
        bool logged = false;
    };

    struct Stats {
        std::uint32_t instances = 0;
        std::uint32_t pieces = 0;          // pooled piece entities
        std::uint64_t fractures = 0;
        double last_fracture_ms = 0.0;     // main-thread cost of the last fracture() (children included)
        double max_fracture_ms = 0.0;
    };

    SceneDestruction() = default;
    ~SceneDestruction() override;
    SceneDestruction(const SceneDestruction&) = delete;
    SceneDestruction& operator=(const SceneDestruction&) = delete;

    // The pending scene (between frames): starts the builds of destructible entities whose model
    // has settled, and once all are done creates the generated models and the pools in `pending`.
    // True when ready (at once without destructible entities).
    bool prepare(Scene& pending, AssetManager& assets, JobSystem* jobs);
    void wait();  // blocks until every build in flight is done (tests, tools)
    // The prepared pools become the running scene's (at the swap; the old ones are dropped).
    void activate(AssetManager& assets);
    void clear_prepared(AssetManager& assets);  // the pending scene was dropped
    void shutdown(AssetManager& assets);
    // At the scene's start, after ScenePhysics::init: the pieces' bodies.
    void start(Scene& scene, ScenePhysics& physics);

    // Optional: a fracture of a static entity bumps changed_serial with its world box, so the
    // reflection probes recapture and the irradiance volume relearns there.
    void set_probe_control(probes::ProbeControl* probes) { probes_ = probes; }

    void fixed_step(float dt);
    void update(float dt);

    // fracture::DestructionControl
    bool fracture(entt::entity e, const glm::vec3& point, const glm::vec3& impulse) override;
    bool is_fractured(entt::entity e) const override;
    std::uint32_t chunk_count(entt::entity e) const override;
    bool restore(entt::entity e) override;

    // Changes whenever an entity fractures, is restored, or its last piece expires (for systems
    // that cache what is visible, such as the renderer's ray-traced scene).
    std::uint64_t generation() const { return generation_; }
    const Stats& stats() const { return stats_; }
    // The pieces of `e` (pool entities, alive or not), for tests and tools.
    std::vector<entt::entity> pieces_of(entt::entity e) const;

private:
    enum class PieceState : std::uint8_t { Pooled, Live, Shrinking };
    struct Piece {
        entt::entity entity = entt::null;
        std::uint32_t chunk = 0;
        PieceState state = PieceState::Pooled;
        bool slept = false;
        float rest_time = 0.0f;   // since it first slept
        float live_time = 0.0f;   // since the fracture
        float shrink_time = 0.0f;
        glm::vec3 scale{1.0f};    // full size
    };
    struct Instance {
        entt::entity owner = entt::null;
        std::shared_ptr<Template> tmpl;
        std::uint32_t first_piece = 0;
        std::uint32_t piece_count = 0;
        std::uint32_t alive = 0;
        entt::entity effect = entt::null;
        float mass = 1.0f;              // of all pieces
        bool owner_visible = true;      // to restore
        bool owner_had_body = false;    // its body was taken out of the world
        bool has_rest = false;
        glm::mat4 rest_world{1.0f};     // the owner's world matrix the pooled pieces follow
    };
    struct Pools {
        Scene* scene = nullptr;
        std::vector<std::shared_ptr<Template>> templates;
        std::vector<Instance> instances;
        std::vector<Piece> pieces;
        std::unordered_map<entt::entity, std::uint32_t> by_owner;
        bool materialized = false;
    };

    static void build(Template& t);
    void materialize(Pools& pools, AssetManager& assets);
    void release(Pools& pools, AssetManager& assets, const Pools* keep);
    Instance* find(entt::entity e);
    const Instance* find(entt::entity e) const;
    void place_pooled(Pools& pools, Instance& inst, const glm::mat4& world);
    bool reg_has_children(entt::entity e) const;  // destructible with fracture_children and children
    void fracture_descendants(entt::entity e, const glm::vec3& point, const glm::vec3& impulse);
    void restore_descendants(entt::entity e);
    bool fracture_one(entt::entity e, const glm::vec3& point, const glm::vec3& impulse);
    bool restore_one(entt::entity e);
    void return_to_pool(Instance& inst, Piece& p);

    Pools prepared_;
    Pools active_;
    ScenePhysics* physics_ = nullptr;
    probes::ProbeControl* probes_ = nullptr;
    std::vector<std::shared_ptr<Template>> building_;  // every template whose job may still run
    std::vector<float> weights_;                        // per piece of one fracture (preallocated)
    std::vector<std::string> warned_effects_;
    std::uint64_t generation_ = 0;
    std::uint64_t next_name_ = 1;
    Stats stats_;
};

}  // namespace engine
