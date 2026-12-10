#pragma once

// Vegetation's GPU side (Phase 9c; README "Vegetation" and "Impostors"): grass, scattered model
// layers and octahedral impostors. Owned by the Renderer, which calls it from the scene upload,
// the frame data and the passes.
//
//   Load time (init): every pipeline (meshes, impostors, grass, culling, the impostor bake), the
//     grass blade and impostor quad index buffers, the per-frame rings.
//   Scene upload: the scattered instances (SceneRenderAssets::vegetation, one buffer for every
//     layer) are copied through the staging ring; each layer's model gets an octahedral impostor
//     baked on the background queue once its GPU resources exist (record_bakes): the model's
//     finest LOD rendered from frames^2 directions into an albedo and a normal/depth atlas, then
//     dilated and mip-mapped. Impostors are kept per (model, version, settings) across scenes.
//   Per frame (prepare / record_cull): the CPU copies the draw table into the frame's argument
//     ring and zeroes the list counters (no allocation); on the GPU one thread per instance picks
//     the LOD (projected error), the cross-fade to the impostor and the shadow cascades, and
//     appends to per-(layer, level, view) lists; a second dispatch fills the indirect draws'
//     instance counts; the grass tiles around the camera are culled into three density bands.
//   Draws (record_depth / record_forward / record_shadow): one indexed indirect draw per (layer,
//     level, draw item) and view, the impostor quads per layer, and three grass draws.
//
// No Metal or Vulkan type appears here (RHI only); the Vulkan mapping is the terrain's (buffer
// barriers around the compute writes, vkCmdDrawIndexedIndirect per draw).

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <glm/glm.hpp>

#include "rendering/DrawCulling.h"
#include "rendering/RenderWorld.h"
#include "rendering/ShaderHotReload.h"
#include "rendering/TerrainRenderer.h"
#include "rendering/UniformRing.h"
#include "rendering/UploadQueue.h"
#include "rendering/rhi/Device.h"

namespace engine {

class VegetationRenderer {
public:
    using Formats = TerrainRenderer::Formats;
    using LightingBindings = TerrainRenderer::LightingBindings;

    static constexpr std::uint32_t kLevels = 5;  // mesh LODs 0..3, 4 = impostor
    static constexpr std::uint32_t kImpostorLevel = 4;
    static constexpr std::uint32_t kSets = 5;    // 0 main view, 1 + c shadow cascade c
    static constexpr std::uint32_t kGrassLods = 3;
    static constexpr std::uint32_t kMaxBladesPerTile = 2048;
    // Blade topology per grass LOD band (grass.slang): 3 segments, 2 segments, one triangle.
    static constexpr std::array<std::uint32_t, kGrassLods> kBladeVertices = {7, 5, 3};
    static constexpr std::array<std::uint32_t, kGrassLods> kBladeIndices = {15, 9, 3};

    // A model as the vegetation draws it (built by the Renderer from its GPU model).
    struct ModelView {
        std::filesystem::path path;
        std::uint64_t version = 0;
        std::string label;
        rhi::BufferHandle vertex_buffer, index_buffer, material_buffer;  // 32-bit indices
        struct Material {
            rhi::TextureHandle base_color, metallic_roughness, normal, occlusion, emissive;
            std::size_t uniform_offset = 0;
            bool masked = false;
        };
        struct Item {
            std::array<std::uint32_t, 4> first_index{}, index_count{};
            std::uint32_t lod_count = 1;
            std::uint32_t material = 0;
            bool double_sided = false;
            bool masked = false;  // alpha-tested (foliage cards)
        };
        std::vector<Material> materials;
        std::vector<Item> items;
        std::array<float, 4> lod_errors{};  // per level, the largest error of the items
        std::uint32_t lod_count = 1;
        glm::vec3 bounds_min{0.0f}, bounds_max{0.0f};
    };
    // RenderModelId -> the model (null when the renderer has none: the layer is not drawn).
    using ModelLookup = std::function<const ModelView*(RenderModelId)>;

    struct FrameInputs {
        std::uint32_t frame_index = 0;
        glm::vec3 camera{0.0f};
        FrustumPlanes planes{};
        bool frustum_culling = true;
        std::array<glm::mat4, 4> cascade_view_proj{};
        std::array<float, 4> cascade_texel{};
        std::uint32_t cascade_mask = 0;
        bool shadows = false;
        glm::vec3 sun_direction{0.0f, -1.0f, 0.0f};
        float pixels_per_unit = 1000.0f;  // viewport height / (2 tan(fov / 2)): LOD selection
        float lod_bias = 0.0f;
        float time = 0.0f;                // seconds (wrapped)
        RenderWind wind;
        std::uint64_t frame_counter = 0;
        bool reset_history = false;
        bool meshes = true;  // model layers and impostors this frame (overlay "Vegetation")
        bool grass = true;   // overlay "Grass"
        bool impostors = true;  // overlay "Impostors": off = meshes all the way out
        // Grass into the shadow cascades: scales the grass's shadow_distance (0 = none).
        float grass_shadow_scale = 1.0f;
        std::array<float, 4> cascade_split_far{};  // view distance where each cascade ends
        // Hi-Z occlusion culling of the main view (README "Vegetation", "Hi-Z occlusion"): the
        // main view is culled by record_cull_late after the Hi-Z of the phase-1 depth and drawn
        // by record_depth_late in the depth prepass phase 2.
        bool occlusion = false;
        glm::mat4 view_proj{1.0f};  // unjittered
        glm::vec4 hiz{0.0f};        // xy depth size (pixels), z Hi-Z levels
    };

    VegetationRenderer() = default;
    VegetationRenderer(const VegetationRenderer&) = delete;
    VegetationRenderer& operator=(const VegetationRenderer&) = delete;

    bool init(rhi::Device& device, PipelineRegistry& pipelines, const Formats& formats);
    void shutdown(rhi::Device& device);

    // ---- Scene upload ----------------------------------------------------------------------
    // Stages the instance buffer when `v` brings a new scatter (nothing otherwise).
    void begin_upload(rhi::Device& device, UploadQueue& queue, const RenderVegetation& v, std::uint32_t owner);
    // True while the instance copies are being staged.
    bool upload_pending(const UploadQueue& queue) const { return staged_owner_ != 0 && queue.has_tasks(staged_owner_); }
    // Impostors `v` still needs (models must have their GPU resources and materials): creates the
    // bake targets (load time). record_bakes() then renders them in bands of views on the
    // background queue, about `gpu_ms` of GPU work per call (< 0: everything), so a scene switch
    // does not hitch; bakes_pending() is true until the last band was recorded.
    void begin_bakes(rhi::Device& device, const RenderVegetation& v, const ModelLookup& models);
    void record_bakes(rhi::Device& device, UploadQueue& queue, double gpu_ms);
    bool bakes_pending() const { return !bakes_.empty(); }
    void cancel_bakes(rhi::Device& device);  // a newer upload request
    // Swaps the staged instances in and builds the layers' draw tables (load time; allocates).
    void commit(rhi::Device& device, const RenderVegetation& v, const ModelLookup& models, bool terrain);

    bool active() const { return enabled_ && (!layers_.empty() || grass_on_); }
    bool grass_active() const { return enabled_ && grass_on_; }
    // World bounds of the instances (for the shadow range); false when there are none.
    bool world_bounds(glm::vec3& min, glm::vec3& max) const;
    std::uint64_t gpu_bytes() const;
    std::uint32_t instance_count() const { return instance_total_; }
    // Visible counts read back from the frame that last used this frame slot (logs).
    struct Stats {
        std::uint32_t meshes = 0, impostors = 0, shadow_casters = 0, grass_tiles = 0, grass_blades = 0;
    };
    const Stats& stats() const { return stats_; }

    // ---- Per frame -------------------------------------------------------------------------
    void prepare(UniformRing& uniforms, const FrameInputs& in, const TerrainRenderer& terrain);
    void record_cull(rhi::CommandList& cmd, std::uint32_t timing_slot, const TerrainRenderer& terrain);
    // Grass interaction (GrassTrail.h): the push texture the grass draws read (t3) this frame.
    void set_grass_trail(rhi::TextureHandle texture) { grass_trail_ = texture; }
    void record_depth(rhi::CommandList& cmd, const UniformRing::Allocation& frame, const TerrainRenderer& terrain);
    // With occlusion (FrameInputs::occlusion): the main view's culling against `hiz` (after the
    // Hi-Z of the phase-1 depth) and its depth draws in the depth prepass phase 2. Nothing
    // otherwise (record_cull and record_depth then do the main view).
    void record_cull_late(rhi::CommandList& cmd, rhi::TextureHandle hiz, std::uint32_t timing_slot);
    void record_depth_late(rhi::CommandList& cmd, const UniformRing::Allocation& frame);
    bool occlusion_culled() const { return static_cast<bool>(late_cull_alloc_); }
    void record_forward(rhi::CommandList& cmd, const UniformRing::Allocation& frame, const LightingBindings& lighting,
                        bool ssr, const TerrainRenderer& terrain);
    // `frame` and `terrain`: grass blades (generated from the terrain) in the nearest cascades.
    void record_shadow(rhi::CommandList& cmd, std::uint32_t cascade, const UniformRing::Allocation& pass,
                       float depth_bias, float slope_bias, const UniformRing::Allocation& frame,
                       const TerrainRenderer& terrain);

private:
    rhi::TextureHandle grass_trail_;  // set per frame (set_grass_trail)
    struct Impostor {
        std::filesystem::path path;
        std::uint64_t version = 0;
        std::uint32_t frames = 0, resolution = 0;
        bool hemisphere = true;
        rhi::TextureHandle albedo, normal;
        glm::vec3 center{0.0f};
        float radius = 1.0f;
        std::uint64_t bytes = 0;
        bool used = false;
    };
    struct Layer {
        vegetation::ModelLayer desc;
        ModelView model;            // a copy of the handles and tables (stable for the scene)
        const Impostor* impostor = nullptr;
        std::uint32_t first_instance = 0, count = 0;
        std::uint32_t entries_base = 0;
        std::uint32_t capacity = 0;    // entries per visible list
        std::uint32_t list_count = 0;  // lists it has (levels x views)
        glm::vec4 bounds{0.0f};     // model-space sphere
        float fade_start = 0.0f, fade_end = 0.0f;
        bool casts_shadows = true;
    };
    // One indirect draw: layer, level and item; its list is (layer, level, set).
    struct Draw {
        std::uint32_t layer = 0, level = 0, item = 0, set = 0;
    };
    enum class Kind : std::uint8_t { Mesh, Impostor };

    // An impostor being baked: its targets and the views done so far.
    struct Bake {
        std::unique_ptr<Impostor> im;
        ModelView model;  // a copy: the handles stay valid while the upload runs
        rhi::TextureHandle raw_albedo, raw_normal, depth, albedo0, normal0;
        std::uint32_t frames = 8, res = 128, mips = 1, next_view = 0;
        std::uint64_t triangles = 0;  // per view
    };
    Impostor* find_impostor(const std::filesystem::path& path, std::uint64_t version, const vegetation::ImpostorDesc& d);
    void release_bake(rhi::Device& device, Bake& b);
    void destroy(rhi::Device& device, Impostor& im);
    bool frame_ready() const;
    void bind_layer(rhi::CommandList& cmd, std::uint32_t layer, std::uint32_t level) const;
    void record_draws(rhi::CommandList& cmd, std::uint32_t set, std::uint32_t pass, const UniformRing::Allocation& frame,
                      const LightingBindings* lighting, bool ssr, glm::vec2 depth_bias);
    void record_grass(rhi::CommandList& cmd, bool forward, bool ssr, const UniformRing::Allocation& frame,
                      const LightingBindings* lighting, const TerrainRenderer& terrain);

    rhi::Device* device_ = nullptr;
    // Pipelines (registered for hot reload; stable addresses). [cull back, cull none]
    std::array<rhi::GraphicsPipelineHandle, 2> mesh_depth_{}, mesh_forward_{}, mesh_forward_ssr_{};
    rhi::GraphicsPipelineHandle mesh_shadow_, mesh_shadow_masked_;
    rhi::GraphicsPipelineHandle impostor_depth_, impostor_forward_, impostor_forward_ssr_, impostor_shadow_;
    rhi::GraphicsPipelineHandle grass_depth_, grass_forward_, grass_forward_ssr_, grass_shadow_;
    rhi::GraphicsPipelineHandle bake_pipeline_, dilate_pipeline_;
    rhi::ComputePipelineHandle cull_pipeline_, args_pipeline_, grass_cull_pipeline_;
    rhi::BufferHandle quad_indices_, blade_indices_;
    std::array<std::uint32_t, kGrassLods> blade_first_index_{};  // each band's section of blade_indices_
    rhi::SamplerHandle material_sampler_, atlas_sampler_, bake_sampler_;
    UniformRing args_ring_, counter_ring_, entry_ring_, grass_args_ring_, grass_entry_ring_;

    // Instances: active and staged (uploading).
    rhi::BufferHandle instances_, staged_instances_;
    std::vector<vegetation::Instance> staged_data_;  // alive until copied
    std::uint64_t instances_version_ = 0, staged_version_ = 0;
    std::uint32_t staged_owner_ = 0;
    std::uint32_t instance_total_ = 0;

    std::vector<std::unique_ptr<Impostor>> impostors_;  // cache (stable addresses)
    std::vector<Bake> bakes_;                            // in progress (scene upload)
    std::vector<Layer> layers_;
    std::vector<Draw> draws_;                                   // set-major
    std::array<std::uint32_t, kSets + 1> set_first_{};          // draws_ range of each set
    std::vector<rhi::DrawIndexedIndirectArgs> args_template_;   // per draw
    rhi::BufferHandle draw_lists_;                              // per draw: counter index (GpuOnly)
    std::uint32_t entries_total_ = 0;
    bool enabled_ = false;
    bool terrain_ = false;
    vegetation::GrassDesc grass_;
    bool grass_on_ = false;
    bool has_sea_ = false;
    float sea_level_ = 0.0f;
    glm::vec3 bounds_min_{0.0f}, bounds_max_{0.0f};

    // This frame.
    UniformRing::Allocation args_alloc_, counters_alloc_, entries_alloc_, uniforms_alloc_, cull_alloc_;
    UniformRing::Allocation late_cull_alloc_;  // main view after the Hi-Z (none: main view in record_cull)
    std::vector<UniformRing::Allocation> layer_allocs_;  // [layer * (kLevels + 1) + level]; level kLevels = culling
    UniformRing::Allocation grass_args_alloc_, grass_entries_alloc_, grass_cull_alloc_;
    std::uint32_t grass_tiles_side_ = 0, grass_max_tiles_ = 0;
    std::array<std::uint32_t, kGrassLods> grass_blades_{};
    // Grass shadows this frame: per cascade the pass data (none = no grass there) and the
    // number of distance bands it draws.
    std::array<UniformRing::Allocation, 4> grass_shadow_allocs_{};
    std::array<std::uint32_t, 4> grass_shadow_bands_{};
    RenderWind previous_wind_;
    float previous_time_ = 0.0f;
    glm::vec3 previous_camera_{0.0f};
    bool have_previous_ = false;
    std::array<const std::uint32_t*, rhi::kMaxFramesInFlight> readback_{};  // counters per slot
    std::array<const rhi::DrawIndexedIndirectArgs*, rhi::kMaxFramesInFlight> grass_readback_{};
    Stats stats_;
};

}  // namespace engine
