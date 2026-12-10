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
//                            (ScenePhysics::add_pooled_body), its hull scaled by the owner's scale.
//   fracture()               no allocation: hides the intact entity and takes its body out of the
//                            world, hides its non-destructible descendants (MeshRenderer, body; the
//                            list is made at load, see below), places the pieces where they were in
//                            the model and puts their bodies in the world, moving with the entity,
//                            plus the impulse spread over the pieces by distance from the point;
//                            replays the effect at the point; sets Destructible::fractured.
//                            Pieces take the owner's world scale at this moment (visual scale and
//                            hull): if it changed since the hulls were last scaled (1e-4), the
//                            pooled hulls are scaled again (scale_cooked_shape: one small Jolt shape
//                            per piece; the only allocation of a fracture, and only after a scale
//                            change). Mass does not depend on scale: the pieces share the mass the
//                            scene gives (debris_mass, else the rigid body's mass, else 1 kg per
//                            piece) by their share of the volume, which a scale does not change.
//   impact fracture          (desc.impact_fracture) fracture() plays the effect at the point at once
//                            and starts a worker job that cuts the model again with the sites
//                            clustered at the point (VoronoiParams::has_impact) into the instance's
//                            run-time Template (made at load). The intact entity keeps colliding;
//                            further fracture() calls return false while it is pending. update()
//                            polls the job: registers its generated model (the one allocation),
//                            points the pooled pieces' MeshRenderer at it (still hidden), asks the
//                            session for an upload (take_upload_request) and, once the model is on
//                            the GPU (AssetManager::model_uploaded, or settled() without
//                            set_wait_for_upload), swaps the pieces' hulls (no allocation) and
//                            breaks the entity with the new pieces. If that has not happened within
//                            impact_deadline() fixed steps, or the job failed, the load-time pieces
//                            break it instead (no visible stall). restore() cancels a pending one
//                            (a job still running finishes and is ignored), puts the load-time hulls
//                            and model back on the pieces and releases the run-time model.
//   fixed_step()             after the physics step: collisions whose impulse reaches desc.strength
//                            break the entity; pieces that went to sleep start their
//                            debris_lifetime (pieces that never sleep expire after twice that plus
//                            10 s), then shrink; pending impact fractures count their deadline.
//   update()                 per frame: shrinking pieces scale down over kShrinkSeconds and go back
//                            to the pool; hidden pieces follow their (moving) intact entity, so a
//                            piece never appears with a stale previous transform; impact fractures
//                            are polled and swapped.
//   restore()                pieces back to the pool, the intact entity and its hidden descendants
//                            as they were (visibility, body in or out of the world).
//
// Descendants: when an entity breaks, every descendant (through the Hierarchy) that is not itself
// destructible disappears with it; a destructible descendant and its own subtree keep their own
// behaviour (break with the parent when desc.fracture_children, else stay). The list is made when
// the pools are made: entities parented later are not hidden.
//
// Logging: one line per impact fracture (swap or fallback), the only other allocation of the
// frame-loop paths besides the run-time model's registration.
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
namespace fracture {
struct SourceMesh;
}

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
    // Fixed steps (60 Hz: 100 ms of game time) an impact fracture may wait for its run-time pieces
    // before the load-time pieces break the entity instead. The wait is frame-bound, not
    // time-bound: worker cut (4-8 ms) -> registered, model finished on the job system -> models-only
    // upload -> resident one frame later: 4 frames from the hit at 45, 60 and 120 Hz (headless paced,
    // 2026-12-10; 5 on a 7-object detonation unpaced, 9 once at 120 Hz). That is 4 steps at 45 Hz,
    // 3 at 60 Hz and 1-2 at 120 Hz: the former 4 left no margin at 45 Hz and one step at 60 Hz (a
    // single late frame made the hit fall back). 6 keeps the run-time pieces down to ~40 fps and
    // still bounds the delay the dust has to hide (README rendering "Hitch around the detonation").
    static constexpr std::uint32_t kImpactDeadlineSteps = 6;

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
        bool keep_source = false;  // keeps source_mesh and materials (an entity has impact_fracture)
        // Job input.
        std::shared_ptr<const ModelData> source;  // null: read `file` again
        ModelHandle source_handle;                // the generated model shares its GPU textures
        std::filesystem::path file;
        // Run-time impact fracture (one Template per instance, made at load): the load-time
        // Template's source_mesh and materials, the point in model space and the hulls' scale.
        bool has_impact = false;
        glm::vec3 impact_point{0.0f};
        float impact_radius = 0.0f;  // model space; 0 = VoronoiParams default
        float impact_share = 0.6f;
        glm::vec3 hull_scale{1.0f};
        JobSystem* jobs = nullptr;  // run time: the Voronoi cells are cut in parallel on it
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
        // With keep_source: the mesh that was cut, and the generated model's materials (the
        // source's plus the interior, last), for run-time fractures (read-only once done).
        std::shared_ptr<const fracture::SourceMesh> source_mesh;
        std::shared_ptr<const std::vector<ModelMaterial>> materials;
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
        // Impact fractures (impact_fracture).
        std::uint64_t impact_fractures = 0;    // swapped to run-time pieces
        std::uint64_t impact_fallbacks = 0;    // deadline or failure: load-time pieces
        double last_impact_job_ms = 0.0;       // worker: Voronoi cut + hulls + model data
        double last_impact_register_ms = 0.0;  // main thread: add_generated_model + re-pointing
        double last_impact_swap_ms = 0.0;      // main thread: hull swap + fracture
        double last_impact_wait_ms = 0.0;      // fracture() to the swap, wall clock
        std::uint32_t last_impact_steps = 0;   // fixed steps from fracture() to the swap
        std::uint32_t last_impact_frames = 0;  // update() calls from fracture() to the swap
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

    // Impact fractures wait until their model is on the GPU (AssetManager::model_uploaded). The
    // session turns this on (it reports uploads); off (tests, tools without a renderer), a
    // settled model is enough.
    void set_wait_for_upload(bool on) { wait_for_upload_ = on; }
    // Tests: the impact fracture's deadline in fixed steps (default kImpactDeadlineSteps).
    void set_impact_deadline(std::uint32_t steps) { impact_deadline_ = steps; }
    std::uint32_t impact_deadline() const { return impact_deadline_; }
    // True once after a run-time fracture's model finished on the job system (it must be
    // uploaded) or after a run-time model was released (the renderer drops its copy): the session
    // then hands the renderer a models-only request (GameSession::apply_pending, README "Models
    // added while a scene runs"). Checks the registered models itself, so the request goes out
    // the frame the model finishes. No allocation.
    bool take_upload_request();
    // Room the renderer reserves at a scene's upload for the run-time models (one per instance
    // with impact_fracture, SceneRenderAssets::reserve_batches / reserve_objects), added to
    // `batches` and `objects`: of the prepared pools (`prepared`, the pending scene) or the
    // active ones.
    void render_reserve(bool prepared, std::uint32_t& batches, std::uint32_t& objects) const;
    // An impact fracture of `e` is waiting for its pieces.
    bool impact_pending(entt::entity e) const;
    // The load-time piece models of the prepared (pending scene) or active pools. The session
    // lists them in every upload request even while every piece shows a run-time model, so the
    // renderer keeps them for the restore.
    void load_time_models(bool prepared, std::vector<ModelHandle>& out) const;

    // Optional: a fracture of a static entity bumps changed_serial with its world box, so the
    // reflection probes recapture and the irradiance volume relearns there.
    void set_probe_control(probes::ProbeControl* probes) { probes_ = probes; }

    void fixed_step(float dt);
    void update(float dt);

    // fracture::DestructionControl
    bool fracture(entt::entity e, const glm::vec3& point, const glm::vec3& impulse) override;
    bool is_fractured(entt::entity e) const override;
    std::uint32_t chunk_count(entt::entity e) const override;
    // Also cancels a pending impact fracture (true then, though `e` was not broken yet).
    bool restore(entt::entity e) override;
    bool is_pending(entt::entity e) const override { return impact_pending(e); }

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
        CookedShapeRef shape;     // the load-time hull at Instance::body_scale (the body's shape when pooled)
    };
    enum class Impact : std::uint8_t { None, Building, Registered };
    // A non-destructible descendant hidden with its broken owner, and its state before.
    struct Hidden {
        entt::entity entity = entt::null;
        bool had_mesh = false;
        bool mesh_visible = true;
        bool had_body = false;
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
        std::uint32_t first_hidden = 0; // Pools::hidden
        std::uint32_t hidden_count = 0;
        glm::vec3 body_scale{1.0f};     // scale baked into Piece::shape
        // Impact fracture (desc.impact_fracture): the run-time Template (job slot), its state.
        std::shared_ptr<Template> runtime;
        Impact impact = Impact::None;
        bool upload_requested = false;
        bool failure_logged = false;
        bool runtime_pieces = false;    // the pieces use the run-time model and hulls (until restore)
        std::uint32_t runtime_count = 0;
        ModelHandle runtime_model;      // registered run-time model (this instance's reference)
        std::uint32_t impact_steps = 0;
        std::uint32_t impact_frames = 0;
        std::int64_t impact_start_ns = 0;
        glm::vec3 impact_point{0.0f};
        glm::vec3 impact_impulse{0.0f};
    };
    struct Pools {
        Scene* scene = nullptr;
        std::vector<std::shared_ptr<Template>> templates;
        std::vector<Instance> instances;
        std::vector<Piece> pieces;
        std::vector<Hidden> hidden;
        std::unordered_map<entt::entity, std::uint32_t> by_owner;
        bool materialized = false;
    };

    static void build(Template& t);
    void materialize(Pools& pools, AssetManager& assets);
    void release(Pools& pools, AssetManager& assets, const Pools* keep);
    Instance* find(entt::entity e);
    const Instance* find(entt::entity e) const;
    // The Template piece `i` of `inst` currently shows (run-time pieces after an impact swap).
    static const Template::Piece& piece_data(const Instance& inst, std::uint32_t i) {
        return inst.runtime_pieces && i < inst.runtime_count ? inst.runtime->pieces[i] : inst.tmpl->pieces[i];
    }
    static const Template& pieces_template(const Instance& inst) {
        return inst.runtime_pieces ? *inst.runtime : *inst.tmpl;
    }
    // Pieces a fracture shows: the run-time result's count after an impact swap, else all.
    static std::uint32_t live_count(const Instance& inst) {
        return inst.runtime_pieces ? inst.runtime_count : inst.piece_count;
    }
    void place_pooled(Pools& pools, Instance& inst, const glm::mat4& world);
    bool reg_has_children(entt::entity e) const;  // destructible with fracture_children and children
    void fracture_descendants(entt::entity e, const glm::vec3& point, const glm::vec3& impulse);
    void restore_descendants(entt::entity e);
    // Starts an impact fracture of `e`; false if it cannot (then fracture_one breaks it now).
    bool start_impact(Instance& inst, const glm::vec3& point, const glm::vec3& impulse);
    bool fracture_one(entt::entity e, const glm::vec3& point, const glm::vec3& impulse, bool play = true);
    bool restore_one(entt::entity e);
    void return_to_pool(Instance& inst, Piece& p);
    void play_effect(Instance& inst, const glm::vec3& point);
    void hide_descendants(Instance& inst);
    void show_descendants(Instance& inst);
    void collect_hidden(Pools& pools, entt::entity e);
    float load_mass(const Instance& inst, std::uint32_t i) const;
    // Pooled hulls at `scale` (only if it changed since the last time; allocates then).
    void rescale_pooled(Instance& inst, const glm::vec3& scale);
    // Impact fracture steps (main thread).
    void poll_impact(Instance& inst);
    void register_impact(Instance& inst);
    void swap_impact(Instance& inst);
    void fallback_impact(Instance& inst, const char* why);
    // The pieces back on the load-time model and hulls; the run-time model released.
    void drop_runtime(Instance& inst);
    void point_pieces(Instance& inst, ModelHandle model, const std::string& name, std::uint32_t count);

    Pools prepared_;
    Pools active_;
    ScenePhysics* physics_ = nullptr;
    probes::ProbeControl* probes_ = nullptr;
    AssetManager* assets_ = nullptr;  // set by prepare and activate
    JobSystem* jobs_ = nullptr;       // set by prepare
    bool wait_for_upload_ = false;
    bool upload_request_ = false;
    std::uint32_t impact_deadline_ = kImpactDeadlineSteps;
    std::vector<std::shared_ptr<Template>> building_;  // every template whose job may still run
    std::vector<float> weights_;                        // per piece of one fracture (preallocated)
    std::vector<std::string> warned_effects_;
    std::uint64_t generation_ = 0;
    std::uint64_t next_name_ = 1;
    Stats stats_;
};

}  // namespace engine
