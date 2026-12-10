#pragma once

// GPU particle system (Phase 6c; README "Particles"): the simulation (particle_sim.slang)
// and the rendering (particle_render.slang) of the effects in RenderWorld::effects, the
// built-in textures (particle_textures.slang) and the top-down occlusion map used for rain
// and snow under roofs. Owned by the Renderer, which declares its passes in the frame graph.
//
// Frame-loop guarantees: everything (pool, lists, pipelines, textures, rings) is created in
// init(); set_effects() (scene commit) only rewrites table slots that no frame in flight
// reads; update() and prepare() do not allocate (fixed-size instance and slot tables,
// vectors reserved at init).
//
// Data flow per frame:
//   update()  (CPU, before the frame's GPU work is recorded): matches the world's effect
//             instances to persistent instance states by id, runs the spawn clocks
//             (fx::advance_spawn), allocates per emitter instance ("slot") a draw range of the
//             pool (fx::allocate_budgets), orders the draws (far to near), collects the
//             effects' lights and the debug gizmos.
//   prepare() (after the rings' begin_frame): reads last completed frame's statistics,
//             writes this frame's emitter records, spawn / sort / ribbon lists and parameters.
//   record_*  (graph pass bodies): occlusion map (by the Renderer), simulation, scene color
//             copy (distortion), particle draws.

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <glm/glm.hpp>

#include "physics/DebugLines.h"
#include "rendering/ParticleEffect.h"
#include "rendering/RenderWorld.h"
#include "rendering/ShaderTypes.h"
#include "rendering/UniformRing.h"
#include "rendering/rhi/Device.h"

namespace engine {

struct PipelineRegistry;

class ParticleSystem {
public:
    // Limits (mirrored in shaders/include/particle_common.slang).
    static constexpr std::uint32_t kMaxEmitterSlots = 1024;  // emitter instances alive at once
    static constexpr std::uint32_t kMaxDescSlots = 256;      // emitter descriptions registered
    static constexpr std::uint32_t kMaxInstances = 256;      // effect instances alive at once
    static constexpr std::uint32_t kRibbonPoints = 64;       // trail points per ribbon
    static constexpr std::uint32_t kMaxRibbons = 64;
    static constexpr std::uint32_t kMaxSplashes = 8192;      // splash requests per frame
    static constexpr std::uint32_t kSortCapacity = 4096;     // particles sorted per emitter
    static constexpr std::uint32_t kDefaultPoolSize = 262144;  // ENGINE_PARTICLE_POOL overrides
    static constexpr std::uint32_t kOcclusionResolution = 1024;
    static constexpr float kOcclusionExtent = 64.0f;  // m covered by the top-down map
    static constexpr rhi::Format kOcclusionFormat = rhi::Format::D16Unorm;
    static constexpr rhi::Format kReactiveFormat = rhi::Format::R8Unorm;  // TAA reactive mask
    static constexpr std::uint32_t kMaxMeshJobs = 64;            // mesh emitter instances spawning per frame
    static constexpr std::uint32_t kMaxCustomTextures = 16;      // custom texture layers (scene commit)
    static constexpr std::uint32_t kMaxCustomTextureSize = 2048;
    static constexpr std::uint32_t kProfileLines = 8;            // per-effect GPU times shown

    struct Stats {
        std::uint32_t alive = 0;       // particles (GPU count, 2-3 frames old)
        std::uint32_t pool = 0;
        std::uint32_t spawned = 0;     // last frame
        std::uint32_t dropped = 0;     // spawns refused (budget or pool full), last frame
        std::uint32_t splashes = 0;
        std::uint32_t instances = 0;   // effect instances (playing or draining)
        std::uint32_t emitters = 0;    // emitter slots in use
        std::uint32_t ribbons = 0;
        std::uint32_t effects = 0;     // registered effect descriptions
    };

    // A light carried by an effect this frame (fx::LightDesc), world space, candela.
    struct EffectLight {
        glm::vec3 position{0.0f};
        glm::vec3 color{1.0f};  // color * intensity (flicker applied)
        float range = 0.0f;
        float distance = 0.0f;  // to the camera (nearest first)
    };

    // Where a mesh emitter samples its triangles this frame (resolved by the Renderer from the
    // mesh instance an effect instance emits from: RenderEffectInstance::emit_mesh).
    struct MeshSource {
        rhi::BufferHandle vertices;  // MeshVertex (48 B) or, skinned, this frame's posed vertices (48 B)
        rhi::BufferHandle table;     // fx::EmissionTriangle per level-0 triangle (ParticleMesh.h)
        std::uint32_t first = 0, count = 0;  // triangle range (the mesh drawn, or a named mesh)
        bool skinned = false;
        std::uint32_t skin_offset = 0;  // posed vertex = skin_offset + vertex index
        glm::mat4 world{1.0f};          // model space -> world (with the mesh's unbake)
    };
    // A mesh emitter instance waiting for its MeshSource this frame.
    struct MeshRequest {
        std::uint32_t entity = 0;   // RenderMeshInstance::entity of the mesh it emits from
        std::string_view mesh_name;  // ShapeDesc::mesh_name (empty = what the instance draws)
    };

    struct ViewInfo {
        glm::vec3 position{0.0f};
        glm::vec3 forward{0.0f, 0.0f, -1.0f};
        glm::vec3 right{1.0f, 0.0f, 0.0f};
        glm::vec3 up{0.0f, 1.0f, 0.0f};
        float near_plane = 0.05f;
    };

    bool init(rhi::Device& device, PipelineRegistry& pipelines, rhi::Format hdr_format, std::uint32_t pool_size);
    void shutdown(rhi::Device& device);

    // Scene commit: the effects instances may reference (plus `extra`, e.g. built-ins).
    // Descriptions whose (name, version) are unchanged keep their table slots; changed or
    // removed ones are released after the frames in flight finished.
    void set_effects(std::span<const RenderEffectAsset> effects, std::span<const RenderEffectAsset> extra = {});
    bool has_effects() const { return !effects_.empty(); }
    bool uses_distortion() const { return uses_distortion_; }
    bool uses_occlusion_map() const { return uses_occlusion_; }

    // CPU part of the frame (see the header comment). `instances` may be empty.
    void update(std::span<const RenderEffectInstance> instances, std::span<const RenderEffectInstance> extra,
                const glm::vec3& wind, float dt, const ViewInfo& view, std::uint64_t frame,
                std::span<const RenderMeshInstance> meshes = {});
    // Mesh emitters spawning this frame (after update): the Renderer answers each with
    // set_mesh_source() before prepare(); unanswered requests spawn nothing this frame.
    std::span<const MeshRequest> mesh_requests() const { return {mesh_requests_.data(), mesh_request_count_}; }
    void set_mesh_source(std::uint32_t request, const MeshSource& source);
    // The simple physics shapes particles with collision.shapes collide with this frame
    // (RenderWorld::effect_colliders; at most fx::kMaxColliderShapes are used).
    void set_colliders(std::span<const fx::ColliderShape> shapes);
    bool uses_mesh_emitters() const { return uses_mesh_; }
    std::span<const EffectLight> lights() const { return {lights_.data(), lights_.size()}; }
    // Emitter gizmos (debug view): shapes and weather volumes as lines.
    std::span<const DebugLine> debug_lines() const { return {debug_lines_.data(), debug_lines_.size()}; }
    bool debug_view = false;  // builds debug_lines() in update()
    bool enabled = true;      // overlay: off = nothing spawns or draws (state is kept)
    // Per-effect GPU time (overlay "Particle GPU time per effect", ENGINE_PARTICLE_PROFILE=1):
    // every frame one effect instance's draws go to a render pass of their own, timed with
    // the profile slot (round robin over the instances); the simulation is shared by every
    // particle, so each instance gets the measured simulation time x its share of the alive
    // particles (per-slot GPU counts). Averaged per effect name; see README "Per-effect GPU time".
    bool profile = false;
    bool profile_forced() const { return profile_forced_; }  // ENGINE_PARTICLE_PROFILE=1
    // After the frame's pass timings were read: the probe pass and the simulation of the frame
    // they belong to (negative = not timed).
    void add_profile_sample(double probe_ms, double sim_ms);
    std::string_view profile_text() const { return {profile_text_.data(), profile_text_length_}; }

    // ---- GPU part ------------------------------------------------------------------------
    struct PrepareInfo {
        std::uint32_t frame_index = 0;
        std::uint64_t frame = 0;
        std::uint32_t render_width = 1, render_height = 1;
        glm::mat4 proj{1.0f};          // jittered projection (depth linearization)
        glm::vec2 scene_y{0.0f, 1.0f};  // scene bounds' y range (occlusion map depth range)
        float time = 0.0f;
    };
    void prepare(rhi::Device& device, UniformRing& uniforms, const PrepareInfo& info);

    // Top-down occlusion map: the Renderer draws the scene into occlusion_map() with
    // occlusion_view_proj() when occlusion_due() is true, then calls occlusion_rendered().
    bool occlusion_due() const { return occlusion_due_; }
    const glm::mat4& occlusion_view_proj() const { return occlusion_view_proj_; }
    rhi::TextureHandle occlusion_map() const { return occlusion_map_; }
    void occlusion_rendered() { occlusion_valid_ = true; occlusion_due_ = false; }
    void invalidate_occlusion() { occlusion_valid_ = false; }

    void record_simulate(rhi::CommandList& cmd, const UniformRing::Allocation& frame, rhi::TextureHandle depth,
                         rhi::TextureHandle shadow_map, rhi::TextureHandle irradiance, rhi::TextureHandle cloud_shadow,
                         rhi::SamplerHandle linear_clamp, rhi::SamplerHandle shadow_sampler, std::uint32_t timing_slot,
                         const UniformRing::Allocation& probes = {}, rhi::TextureHandle probe_atlas = {});
    // Copies the HDR scene color for the distortion pass (fullscreen pass into `copy`).
    void record_copy(rhi::CommandList& cmd, rhi::TextureHandle hdr, rhi::TextureHandle copy);
    // Draws every emitter instance into `hdr` (its own render pass, loads the target) and
    // the TAA reactive mask into `reactive` (cleared to 0).
    // With `profile`, the other instances' draws, the measured instance's draws and an empty
    // closing pass are separate render passes (timed with timing_slot, `probe_slot` and
    // `rest_slot`); the measured instance is drawn last while profiling.
    void record_draw(rhi::CommandList& cmd, const UniformRing::Allocation& frame, rhi::TextureHandle hdr,
                     rhi::TextureHandle reactive,
                     rhi::TextureHandle depth, rhi::TextureHandle fog_volume, rhi::TextureHandle scene_copy,
                     rhi::SamplerHandle linear_clamp, std::uint32_t timing_slot,
                     std::uint32_t probe_slot = rhi::kNoTiming, std::uint32_t rest_slot = rhi::kNoTiming);

    Stats stats() const { return stats_; }
    std::uint32_t pool_size() const { return pool_; }
    rhi::TextureHandle black_texture() const { return dummy_color_; }
    // Description of effect `id` (built-in effects registered as extras included), or null.
    const fx::EffectDesc* find_effect(fx::EffectId id) const;

private:
    struct EffectEntry {
        fx::EffectId id = fx::kInvalidEffect;
        std::string name;
        std::uint64_t version = 0;
        std::shared_ptr<const fx::EffectDesc> desc;
        std::array<std::uint16_t, fx::kMaxEmittersPerEffect> desc_slots{};
        std::uint32_t emitter_count = 0;
        float drain_seconds = 0.0f;  // longest particle lifetime (particles left after a stop)
    };

    struct InstanceState {
        std::uint64_t id = 0;  // 0 = free
        fx::EffectId effect = fx::kInvalidEffect;
        std::uint32_t entry = 0;       // index into effects_
        std::uint32_t effects_generation = 0;
        std::uint32_t emitter_count = 0;
        std::array<std::uint16_t, fx::kMaxEmittersPerEffect> slots{};
        std::array<std::int16_t, fx::kMaxEmittersPerEffect> ribbons{};
        std::array<fx::SpawnState, fx::kMaxEmittersPerEffect> spawn{};
        std::array<std::uint32_t, fx::kMaxEmittersPerEffect> ribbon_head{};
        std::array<float, fx::kMaxEmittersPerEffect> ribbon_fraction{};
        std::array<glm::vec3, fx::kMaxEmittersPerEffect> ribbon_last{};
        glm::mat4 world{1.0f};
        glm::vec3 previous_origin{0.0f};
        fx::LocalFollow follow;   // last frame's transform -> this frame's (local-space emitters)
        glm::vec3 velocity{0.0f};
        glm::vec4 tint{1.0f};
        float intensity = 1.0f;
        float rate_scale = 1.0f;
        float drain_left = 0.0f;  // seconds until the slots are freed once the instance is gone
        std::uint32_t play_generation = 0;
        bool playing = true;
        bool seen = false;        // in this frame's instance list
        bool fresh = true;        // first frame (no previous transform)
        std::uint32_t emit_entity = 0;  // mesh emitters: entity of the mesh instance (0 = none)
        std::uint32_t mesh_request = ~0u;  // this frame's MeshRequest index per instance (one per instance)
    };

    struct SlotState {
        std::uint16_t instance = 0;
        std::uint8_t emitter = 0;
        bool used = false;
        std::uint32_t spawn = 0;        // this frame
        std::uint32_t spawn_base = 0;   // sequence base (random seeds)
        std::uint32_t offset = 0, budget = 0;
        std::uint32_t added = 0;        // ribbon points this frame
        bool ribbon_reset = false;
    };

    static constexpr std::uint32_t kNone = ~0u;
    static constexpr std::size_t kMaxDebugLines = 16384;

    bool initialize_gpu();
    std::uint32_t find_entry(fx::EffectId id) const;
    std::uint32_t acquire_instance(const RenderEffectInstance& in);
    bool bind_instance(InstanceState& st, std::uint32_t entry);
    void release_instance(InstanceState& st);
    void step_instance(std::uint32_t index, const RenderEffectInstance* in, float dt);
    void build_draw_order(const ViewInfo& view);
    void add_debug_gizmos(const InstanceState& st);
    void write_desc(std::uint32_t slot, const fx::EmitterDesc& e);
    void update_custom_textures();
    std::uint32_t custom_layer(const std::shared_ptr<const fx::TextureImage>& image) const;
    void record_draws(rhi::CommandList& cmd, std::size_t first, std::size_t end, const UniformRing::Allocation& frame,
                      rhi::TextureHandle depth, rhi::TextureHandle fog_volume, rhi::TextureHandle scene_copy,
                      rhi::SamplerHandle linear_clamp, std::uint32_t instance = kNone, bool only = false);
    void release_desc_slots(EffectEntry& e);

    rhi::Device* device_ = nullptr;
    std::uint32_t pool_ = kDefaultPoolSize;
    std::uint32_t frames_in_flight_ = 3;

    // Pipelines.
    rhi::ComputePipelineHandle init_pipeline_, begin_pipeline_, emit_pipeline_, args_pipeline_, simulate_pipeline_,
        splash_pipeline_, finish_pipeline_, sort_pipeline_, ribbon_pipeline_, flipbook_pipeline_, sprite_pipeline_,
        emit_mesh_pipeline_;
    rhi::GraphicsPipelineHandle draw_pipeline_, ribbon_draw_pipeline_, distortion_pipeline_, copy_pipeline_;

    // Persistent GPU buffers.
    rhi::BufferHandle particles_, indices_, counters_, ribbons_, stats_buffer_, table_, quad_indices_;
    float* table_cpu_ = nullptr;  // mapped table (descriptions + curves)
    std::size_t stats_region_ = 0;
    UniformRing emitter_ring_;  // ParticleEmitter records, per frame
    UniformRing list_ring_;     // spawn / sort / ribbon lists, per frame
    UniformRing::Allocation emitters_alloc_, lists_alloc_, sim_alloc_, render_alloc_;
    std::uint32_t list_in_ = 0;  // alive list the simulation reads this frame

    // Textures.
    rhi::TextureHandle flipbook_atlas_, sprite_atlas_, occlusion_map_, dummy_color_;
    // Custom textures (README "Custom flipbooks"): one sRGB array layer per distinct file the
    // registered effects use, remade at the scene commit when that set changes.
    rhi::TextureHandle custom_atlas_;
    std::vector<std::shared_ptr<const fx::TextureImage>> custom_images_;  // layer i
    std::uint32_t custom_size_ = 1;
    rhi::SamplerHandle atlas_sampler_;

    // Effects and descriptions.
    std::vector<EffectEntry> effects_;
    std::uint32_t effects_generation_ = 1;
    std::array<bool, kMaxDescSlots> desc_used_{};
    std::array<std::uint64_t, kMaxDescSlots> desc_free_frame_{};  // reusable from this frame on
    std::array<std::uint8_t, kMaxDescSlots> desc_blend_{}, desc_mode_{};
    std::array<bool, kMaxDescSlots> desc_sorted_{}, desc_distortion_{};
    std::array<std::uint32_t, kMaxDescSlots> desc_budget_{}, desc_order_{};
    bool uses_distortion_ = false, uses_occlusion_ = false, uses_mesh_ = false;

    // Instances and slots.
    std::array<InstanceState, kMaxInstances> instances_{};
    std::array<SlotState, kMaxEmitterSlots> slots_{};
    std::array<bool, kMaxRibbons> ribbon_used_{};
    std::uint32_t slot_high_ = 0;  // slots below this are written each frame
    std::uint64_t frame_ = 0;
    float time_ = 0.0f, dt_ = 0.0f;
    glm::vec3 wind_{0.0f};
    ViewInfo view_{};

    // Per-frame lists (reserved at init).
    struct DrawItem {
        std::uint16_t slot = 0;
        bool ribbon = false;
        bool distortion = false;
        std::uint16_t ribbon_list = 0;  // index in this frame's ribbon list
        float key = 0.0f;
    };
    std::vector<DrawItem> draws_;
    std::vector<std::uint32_t> spawn_list_, sort_list_;
    std::vector<std::uint32_t> budget_request_, budget_offset_, budget_granted_, budget_slots_;
    std::vector<glm::uvec4> ribbon_list_;
    std::vector<EffectLight> lights_;
    std::vector<DebugLine> debug_lines_;
    std::uint32_t max_spawn_ = 0;

    // Mesh emitters (this frame).
    struct MeshJob {
        std::uint16_t slot = 0;
        std::uint32_t request = 0;
    };
    std::array<MeshRequest, kMaxInstances> mesh_requests_{};
    std::array<MeshSource, kMaxInstances> mesh_sources_{};
    std::array<bool, kMaxInstances> mesh_resolved_{};
    std::uint32_t mesh_request_count_ = 0;
    std::array<MeshJob, kMaxMeshJobs> mesh_jobs_{};
    std::uint32_t mesh_job_count_ = 0;
    std::array<UniformRing::Allocation, kMaxMeshJobs> mesh_job_params_{};
    bool warned_mesh_jobs_ = false;

    // Physics shapes (this frame).
    std::array<fx::ColliderShape, fx::kMaxColliderShapes> colliders_{};
    std::uint32_t collider_count_ = 0;
    UniformRing::Allocation colliders_alloc_;
    bool uses_shapes_ = false;

    // Per-effect GPU time.
    struct ProfileEntry {
        std::string name;
        double draw_ms = 0.0, sim_ms = 0.0;  // exponential averages per instance of the effect
        std::uint32_t instances = 0;         // instances alive with this effect (this frame)
        bool measured = false;
    };
    std::vector<ProfileEntry> profile_entries_;  // reserved at init (one per registered effect)
    std::uint32_t profile_cursor_ = 0;           // round robin over the instances
    std::uint32_t profile_instance_ = kNone;     // measured this frame (instance index)
    std::array<std::uint32_t, rhi::kMaxFramesInFlight + 2> profile_history_{};  // measured instance per frame
    std::array<std::uint32_t, kMaxInstances> profile_alive_{};  // GPU alive count per instance (frame of the stats)
    std::uint32_t profile_alive_total_ = 0;
    std::array<char, 1024> profile_text_{};
    std::size_t profile_text_length_ = 0;
    std::uint32_t profile_frames_ = 0;
    double profile_overhead_ms_ = 0.0;  // a measured render pass with no pixels (calibration window)
    static constexpr std::uint32_t kProfileCalibrate = kNone - 1;
    bool profile_forced_ = false;
    void build_profile_text();

    // Occlusion map.
    glm::mat4 occlusion_view_proj_{1.0f};
    glm::vec3 occlusion_center_{1e30f};
    glm::vec2 occlusion_y_{0.0f, 1.0f};
    std::uint64_t occlusion_frame_ = 0;
    bool occlusion_valid_ = false, occlusion_due_ = false;

    Stats stats_{};
    bool initialized_gpu_ = false;
    bool splash_active_ = false;  // an active emitter spawns splashes this frame
    bool warned_full_ = false, warned_missing_ = false;
    bool log_slots_ = false;  // ENGINE_PARTICLE_LOG=1: per-emitter GPU counts every 120 frames
};

}  // namespace engine
