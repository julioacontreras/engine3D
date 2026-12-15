#pragma once

// Asset registry, cache and asynchronous loading (Phase 5).
//
// Components reference assets by path; the manager resolves each path inside the game
// folder once and hands out a shared, reference-counted handle. The first reference
// starts a load on the job system (Background priority): a worker reads the file and
// decodes it on the CPU (glTF with fastgltf; its textures in parallel with stb / libktx;
// HDR environments with stb plus rotation and sun extraction). Nothing here blocks the
// main thread: update(), called once per frame on the main thread, collects finished
// loads (lock-free polling of each in-flight task, no allocation when nothing finished).
//
// Lifetime: an asset stays while something references it. A scene switch acquires the
// new scene's references before it releases the old one's, so assets both scenes use
// are neither reloaded nor re-uploaded. collect_unused() forgets assets without
// references (a load still in flight is cancelled and its slot freed when it stops).
//
// Decoded CPU data (ModelData, EnvironmentData) is handed to the renderer for GPU
// upload through SceneRenderAssets (rendering/RenderWorld.h). After the upload the
// session calls release_cpu_data() for what was uploaded: the GPU copy is the cache from then on, so unified
// memory does not hold every texture twice. `version` counts completed loads of a slot;
// the renderer keeps its GPU copy while (path, version) is unchanged and re-uploads when
// a hot reload produced a new version.
//
// Threading: every member function is main-thread only. Workers touch only their own
// LoadTask (shared ownership), never the manager, so the manager may be destroyed while
// loads are in flight.
//
// Path rules (all game files): relative to the game folder, '/' separators, no ".."
// that leaves the folder, no absolute paths.

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "assets/AssetHandle.h"
#include "assets/ClusterLod.h"
#include "assets/TextureLoader.h"
#include "rendering/ParticleEffect.h"  // plain data (effect descriptions)

namespace engine {

class JobSystem;
struct ModelData;
struct EnvironmentData;
namespace anim {
struct AnimationSet;
struct AnimationGraph;
}  // namespace anim

// Resolves `relative` inside `game_folder`. Returns false with a message if the path is
// empty, absolute, leaves the folder, or (with must_exist) does not name a regular file.
bool resolve_game_path(const std::filesystem::path& game_folder, std::string_view relative,
                       std::filesystem::path& out, std::string& error, bool must_exist = true);

// "assets/./a/../b.glb" -> "assets/b.glb": the key under which an asset is shared.
std::string normalize_game_path(std::string_view relative);

// Shared between the manager (main thread) and the worker running the load.
struct AssetLoadTask {
    std::filesystem::path absolute;
    std::filesystem::path game_folder;  // effects: resolves "extends"
    std::string key;                    // effects: "builtin:fire" or "effects/x.json"
    float rotation_degrees = 0.0f;  // environments
    TranscodeTarget transcode_target = TranscodeTarget::RGBA8;  // models
    VirtualGeometryOptions virtual_geometry;                    // models (assets/ClusterLod.h)
    JobSystem* jobs = nullptr;
    std::atomic<bool> cancel{false};
    std::atomic<std::uint32_t> steps_total{1};
    std::atomic<std::uint32_t> steps_done{0};
    std::atomic<bool> done{false};  // release: the fields below are final
    bool ok = false;
    std::string error;
    std::string warning;
    std::shared_ptr<const ModelData> model;
    std::shared_ptr<ModelData> generated;  // generated models: the data to finish (moved to `model`)
    std::shared_ptr<const EnvironmentData> environment;
    std::shared_ptr<const fx::EffectDesc> effect;
    std::shared_ptr<const anim::AnimationGraph> animation_graph;
    std::string soft_errors;  // effects, animation graphs: non-fatal errors of a loaded file, one per line
    std::int64_t start_ns = 0;
    std::int64_t end_ns = 0;

    float progress() const;
};

enum class AssetKind : std::uint8_t { Model, Environment, Effect, AnimationGraph };

struct AssetSlot {
    AssetKind kind = AssetKind::Model;
    std::string path;                 // normalized, relative to the game folder; empty = free slot
    std::filesystem::path absolute;   // resolved file (empty for the built-in sky)
    float rotation_degrees = 0.0f;    // environments: part of the key
    std::uint32_t references = 0;
    std::uint64_t version = 0;        // completed loads; 0 = never loaded
    bool failed = false;              // the last load failed (version may still be > 0: old data stays)
    std::string error;
    std::shared_ptr<const ModelData> model;              // until release_cpu_data()
    std::shared_ptr<const EnvironmentData> environment;  // until release_cpu_data()
    std::shared_ptr<const fx::EffectDesc> effect;        // effects: kept while the slot lives (small)
    // Models with skins: skeleton, palette and clips. Kept while the slot lives (the
    // animation runtime needs them after the mesh data was uploaded and released).
    std::shared_ptr<const anim::AnimationSet> animation;
    std::shared_ptr<const anim::AnimationGraph> animation_graph;  // animation graphs: kept while the slot lives
    std::shared_ptr<AssetLoadTask> task;                 // load in flight
    bool reload_after_task = false;   // a file change arrived during the load
    // Generated model (add_generated_model): no file (path "generated:<name>", never reloaded).
    // `texture_model` is the model whose textures it shares; the slot holds a reference to it.
    bool generated = false;
    ModelHandle texture_model;
    double last_load_ms = 0.0;
    // The version the renderer holds on the GPU (0 = none), reported by the session after each
    // upload (AssetManager::mark_uploaded; GameSession::render_assets_uploaded).
    std::uint64_t uploaded_version = 0;

    bool loading() const { return task != nullptr; }
    // Usable by a scene: loaded (or failed for good), not waiting for its first load.
    bool settled() const { return task == nullptr || version > 0; }
};

class AssetManager {
public:
    AssetManager() = default;
    ~AssetManager();
    AssetManager(const AssetManager&) = delete;
    AssetManager& operator=(const AssetManager&) = delete;

    void set_game_folder(const std::filesystem::path& folder) { game_folder_ = folder; }
    const std::filesystem::path& game_folder() const { return game_folder_; }
    // Loads run on `jobs` (Background priority). Null: loads run inline in acquire (tests).
    void set_job_system(JobSystem* jobs) { jobs_ = jobs; }
    // What KTX2 / Basis textures are transcoded to (the renderer's device decides).
    void set_transcode_target(TranscodeTarget target) { transcode_target_ = target; }
    // Virtual geometry of the models loaded from now on (README "Virtual geometry"): which primitives
    // get a cluster DAG (cached in <game>/baked/clusters/). Default: Auto, 8192 triangles.
    void set_virtual_geometry(const VirtualGeometryOptions& options) { virtual_geometry_ = options; }
    const VirtualGeometryOptions& virtual_geometry() const { return virtual_geometry_; }

    // ---- Models ---------------------------------------------------------------------
    // Returns the handle for the model at `relative` (registering it and starting its load
    // on first use) and adds a reference. Invalid handle + `error` if the path is bad or
    // the file is missing.
    ModelHandle acquire_model(std::string_view relative, std::string& error);
    void add_reference(ModelHandle h);
    void release_model(ModelHandle h);
    // Handle of an already registered model, or invalid; adds no reference.
    ModelHandle find_model(std::string_view relative) const;
    const AssetSlot* model(ModelHandle h) const;

    // ---- Generated models (Phase 11; assets/GeneratedModel.h) ----------------------------
    // Registers a model built from CPU mesh data (fracture chunks: build_fracture_model) under
    // the key "generated:<name>" (generated_model_key) and adds a reference. Main thread, at
    // load time. Like a glTF load, the data is finished on the job system (Background priority;
    // inline without a job system): checked, bounds, geometry hash, LODs and vertex order
    // (finish_generated_model), so the handle is not settled() at once; the renderer then uploads
    // it with the scene (SceneRenderAssets, background queue). Released with release_model() and
    // forgotten by collect_unused() like any model; never hot-reloaded.
    // When data.texture_model is set, the materials' texture indices refer to that model's
    // textures, which the renderer shares (it must be a loaded model; it gets a reference while
    // the generated model lives). Invalid handle + `error` if `name` is empty or already
    // registered (share one with find_generated_model + add_reference instead), or if the texture
    // model is not loaded. Each registration gets a version no other model had, so the renderer
    // never mistakes it for an earlier generated model of the same name.
    ModelHandle add_generated_model(std::string_view name, ModelData&& data, std::string& error);
    // Handle of a registered generated model, or invalid; adds no reference.
    ModelHandle find_generated_model(std::string_view name) const;
    static std::string generated_model_key(std::string_view name);
    std::size_t generated_model_count() const;  // live generated models (overlay, tests)

    // ---- Environments (equirectangular HDR + rotation; empty path = built-in sky) ---
    EnvironmentHandle acquire_environment(std::string_view relative, float rotation_degrees, std::string& error);
    void release_environment(EnvironmentHandle h);
    const AssetSlot* environment(EnvironmentHandle h) const;

    // ---- Effects ("builtin:<name>" or a JSON file such as "effects/campfire.json") --------
    // Same rules as models: a reference is added, the load runs on the job system (a
    // built-in is made at once). Invalid handle + `error` for a bad path or an unknown
    // built-in name. A file that parses with errors loads (the errors are logged); one that
    // cannot be read or whose "extends" fails leaves the slot failed (version 0).
    EffectHandle acquire_effect(std::string_view reference, std::string& error);
    void add_reference(EffectHandle h);
    void release_effect(EffectHandle h);
    // Handle of an already registered effect, or invalid; adds no reference.
    EffectHandle find_effect(std::string_view reference) const;
    const AssetSlot* effect(EffectHandle h) const;
    // Hot reload: reloads every effect in use (an effect file may extend another one).
    // Returns how many reloads started.
    std::size_t reload_effects();

    // ---- Animation state machines ("animations/locomotion.json", Phase 8) -----------------
    // Same rules as effects: a reference is added, the file is parsed on the job system. A
    // file that parses with errors loads (the errors are logged); one that cannot be read or
    // has no valid state fails (version 0, or the previous version stays on a hot reload).
    AnimationGraphHandle acquire_animation_graph(std::string_view relative, std::string& error);
    void add_reference(AnimationGraphHandle h);
    void release_animation_graph(AnimationGraphHandle h);
    AnimationGraphHandle find_animation_graph(std::string_view relative) const;
    const AssetSlot* animation_graph(AnimationGraphHandle h) const;
    // Hot reload: reloads every animation graph file in use. Returns how many reloads started.
    std::size_t reload_animation_graphs();

    // ---- Loading ----------------------------------------------------------------------
    // Main thread, once per frame: collects finished loads. Returns how many finished.
    std::size_t update();
    // Starts a new load of an asset that is in use (hot reload); the current data stays
    // until the new version is ready. Returns false if `path` is not a registered asset.
    bool reload(std::string_view relative);
    // Assets whose file lies in `folder` (game-relative, normalized), e.g. the glTF files
    // next to a changed texture.
    void find_in_folder(std::string_view folder, std::vector<std::string>& out) const;
    std::size_t loads_in_flight() const;
    // Blocks until every load in flight has finished and update() collected it (tests,
    // tools; never in the frame loop).
    void wait_all();
    // Progress of a set of assets in [0, 1] (1 when every one is settled).
    float progress(std::span<const ModelHandle> models, std::span<const EnvironmentHandle> environments,
                   std::span<const EffectHandle> effects = {},
                   std::span<const AnimationGraphHandle> graphs = {}) const;
    bool settled(std::span<const ModelHandle> models, std::span<const EnvironmentHandle> environments,
                 std::span<const EffectHandle> effects = {}, std::span<const AnimationGraphHandle> graphs = {}) const;

    // Drops the manager's reference to the decoded CPU data of one slot (after its GPU
    // upload). Data of assets still waiting for their upload (a pending scene) stays.
    // The memory is freed on a worker when a job system is set (see retire()).
    void release_cpu_data(std::uint32_t slot_index);
    // GPU residency, as the session reports it: the renderer finished uploading `version` of
    // the slot (GameSession::render_assets_uploaded, for every model of the request).
    // model_uploaded(h): the model's current version is on the GPU, so an entity can be pointed
    // at it mid-scene without a frame where it draws nothing (destruction's run-time fracture
    // waits for this). Main thread, no allocation.
    void mark_uploaded(std::uint32_t slot_index, std::uint64_t version);
    bool model_uploaded(ModelHandle h) const;

    // Slots by handle index (models and environments share the table).
    std::span<const AssetSlot> slots() const { return slots_; }
    std::size_t live_model_count() const;
    std::size_t live_count() const;
    // Bytes of decoded CPU data the manager still holds.
    std::size_t cpu_bytes() const;

    // Forgets assets without references, so their slots can be reused.
    void collect_unused();

private:
    std::uint32_t find_slot(AssetKind kind, std::string_view key, float rotation) const;
    std::uint32_t new_slot();
    void start_load(std::uint32_t index);
    void finish_load(std::uint32_t index);
    // Drops decoded CPU data. With a running job system the last reference is dropped on
    // a worker (freeing large decoded textures is slow); otherwise here.
    void retire_cpu_data(AssetSlot& s);
    void retire(std::shared_ptr<const ModelData> model, std::shared_ptr<const EnvironmentData> environment);
    // Empties a slot (no references left); a generated model releases its texture model.
    void free_slot(AssetSlot& s);

    std::filesystem::path game_folder_;
    JobSystem* jobs_ = nullptr;
    TranscodeTarget transcode_target_ = TranscodeTarget::RGBA8;
    VirtualGeometryOptions virtual_geometry_;
    std::vector<AssetSlot> slots_;
};

}  // namespace engine
