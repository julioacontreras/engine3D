#pragma once

// Forward renderer. Owns the RHI device and every GPU resource. Draws every mesh instance of
// the RenderWorld (per-instance transforms in an instance ring, culled per view and shadow
// cascade, sorted by pipeline, model and material); see engine/rendering/README.md.
//
// Frame (render graph by hand for now; see engine/rendering/README.md):
//   1. Shadow: 4 cascades of the sun into a 2D-array depth map (one pass per cascade).
//   2. Depth prepass at the internal resolution (jittered), alpha test for masked materials.
//   3. SSAO (compute, half resolution): linear depth, GTAO, depth-aware blur.
//   4. Forward: PBR with depth test Equal (each pixel shaded once), then the background,
//      into HDR scene color (RGBA16F) + motion vectors (RG16F).
//   5. Resolve: TAA at the internal resolution, or the temporal upscaler (MetalFX) to the
//      output resolution, or nothing (anti-aliasing off).
//   6. Bloom: downsample/upsample chain of the resolved HDR image.
//   7. Output: sharpening, bloom mix, exposure + AgX tone mapping to the sRGB swapchain,
//      then the debug overlay.
//
// Frame-loop guarantees: render() does not allocate and does not create shaders or
// pipelines; everything is created in init(), including the IBL pipelines and the MetalFX
// scaler. Scene content arrives asynchronously (begin_scene_upload / update_scene_upload /
// commit_scene_upload): new GPU resources are created and filled a few at a time between
// frames, and the IBL precomputation runs in bands, on the device's background queue. Exceptions, each outside steady state: a window resize or a change of
// the anti-aliasing mode / render scale in the overlay recreates the render targets (and
// the upscaler); a requested screenshot allocates its readback buffer and PNG memory; in
// debug builds, a shader hot reload swaps pipelines that a worker thread compiled; more
// instances or draws in one frame than ever before grow the instance ring or a draw list
// (x2, logged).

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "rendering/Atmosphere.h"
#include "rendering/AutoExposure.h"
#include "rendering/Camera.h"
#include "rendering/CloudRenderer.h"
#include "rendering/GrassTrail.h"
#include "rendering/DebugLineRenderer.h"
#include "rendering/DebugOverlay.h"
#include "rendering/RenderQuality.h"
#include "rendering/DrawBatching.h"
#include "rendering/LodCrossFade.h"
#include "rendering/DrawCulling.h"
#include "rendering/LightmapBake.h"
#include "rendering/LocalShadows.h"
#include "assets/TextureLoader.h"
#include "rendering/Environment.h"
#include "rendering/FluidRenderer.h"
#include "rendering/OceanRenderer.h"
#include "rendering/WaterRenderer.h"
#include "rendering/ParticleSystem.h"
#include "rendering/PresentPacer.h"
#include "rendering/ProbeLighting.h"
#include "rendering/RayTracedOutdoor.h"
#include "rendering/RenderGraph.h"
#include "rendering/ScreenSpaceReflections.h"
#include "rendering/RenderWorld.h"
#include "rendering/ShaderTypes.h"
#include "rendering/ShaderHotReload.h"
#include "rendering/ShadowCascades.h"
#include "rendering/TerrainRenderer.h"
#include "rendering/Skinning.h"
#include "rendering/UniformRing.h"
#include "rendering/UploadQueue.h"
#include "rendering/VegetationRenderer.h"
#include "rendering/VirtualGeometry.h"
#include "rendering/VolumetricFog.h"
#include "rendering/rhi/Device.h"

namespace engine {

class Input;
class Window;

struct RendererDesc {
    // The first scene's models and environment, loaded by init() (see load_scene_assets).
    SceneRenderAssets scene;
    // Anti-aliasing. Auto = TAA at native resolution. On the M3 Pro reference machine
    // (Phase 3b measurements, engine/rendering/README.md) MetalFX cost a fixed 4-6 ms and
    // gave a worse p99 frame interval than native TAA, so the temporal upscaler is opt-in
    // (AntiAliasing::TemporalUpscaler) until it measures better on some hardware.
    AntiAliasing anti_aliasing = AntiAliasing::Auto;
    // Internal resolution as a fraction of the output resolution, used with the temporal
    // upscaler (TAA and "off" render at native resolution). 0.67 = 1715 x 965 for 1440p.
    float render_scale = 0.67f;
    // Internal resolution with TAA: below 1, TAA upsamples to the output resolution (README
    // "Temporal anti-aliasing"). ENGINE_TAA_SCALE overrides it. Empty: the quality preset's.
    // Render quality preset (RenderQuality.h; main.json render.quality); ENGINE_RENDER_QUALITY
    // overrides it. The explicit values below, when set, win over the preset.
    RenderQuality quality = RenderQuality::Medium;
    std::optional<float> taa_render_scale;
    std::optional<float> lod_bias;  // main.json render.lod_bias (DrawBatching.h lod_threshold_pixels)
    std::optional<bool> lod_crossfade;  // main.json render.lod_crossfade (LodCrossFade.h)
    bool vsync = true;
    // Present rate with vsync (README "Present rate"): Auto presents at a steady divisor of
    // the display rate (60 Hz on a 120 Hz display) while the GPU cannot hold the full rate,
    // and returns to it when the GPU fits; Display presents at every refresh; Fixed at the
    // display rate divided down to at most present_fixed_hz. ENGINE_PRESENT_RATE overrides.
    PresentRateMode present_rate = PresentRateMode::Auto;
    double present_fixed_hz = 60.0;
    bool allow_screenshots = false;  // makes the swapchain readable (slightly slower)
    // Debug overlay (stats and "Rendering" windows) visible at start; F1 toggles it. The
    // game HUD (hud.text) is drawn either way. ENGINE_DEBUG_OVERLAY=0|1 overrides it.
    bool show_debug_overlay = true;
    // --bake-lighting (Phase 10b): the scene is traced whether or not it has probes, and the
    // probe volume updates at four times its budget (bake_lightmap_texels).
    bool bake_lighting = false;
    // Headless (init_headless): output size in pixels and pixels per point. Scale 2 with
    // 2560x1440 matches a 1280x720-point window on a Retina display, so the overlay and HUD
    // are laid out as in a windowed run (the application picks width / 1280).
    std::uint32_t offscreen_width = 2560;
    std::uint32_t offscreen_height = 1440;
    float offscreen_scale = 2.0f;
    // Editor (engine/editor): extra fonts for its UI (DebugOverlay::init), and keyboard and
    // text input for ImGui text fields.
    std::vector<UiFont> ui_fonts;
    bool ui_keyboard = false;
    // The game UI's fonts and images (main.json "ui"), loaded at init.
    GameUiAssets game_ui;
    // Compiled shaders; empty = "shaders" next to the executable (tests pass the build's folder).
    std::filesystem::path shader_dir;
    // Rendering backend; Default = ENGINE_BACKEND or the platform's (rhi::resolve_backend). A
    // window for Vulkan must have been created with WindowDesc::vulkan.
    rhi::Backend backend = rhi::Backend::Default;
};

// Per-second GPU timing summary for the application's frame log.
struct GpuTimeSummary {
    double average_ms = -1.0;
    double worst_ms = -1.0;
    std::uint32_t frames = 0;
};

class Renderer {
public:
    Renderer();
    ~Renderer();
    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;

    bool init(Window& window, const RendererDesc& desc);
    // No window: renders into an offscreen swapchain of desc.offscreen_width x height (the
    // same frame graph; screenshots read it back). Nothing presents, so frames run as fast as
    // the GPU allows, at most frames-in-flight ahead; vsync is off.
    bool init_headless(const RendererDesc& desc);
    void shutdown();

    // True when presentation waits for the display (vsync): the application's frame
    // limiter is then unnecessary.
    bool paces_frames() const { return vsync_; }
    // Expected time between presented frames in seconds (refresh period x the present
    // interval chosen by the present-rate controller), or 0 when nothing paces presentation
    // (headless, vsync off). Game time can follow it: a loop interval within a few percent of
    // it is that period (README "Present rate").
    double present_period_seconds() const;

    // The window's pixel size or density changed.
    void resize(std::uint32_t width_pixels, std::uint32_t height_pixels, float content_scale);

    // ---- Scene upload (asynchronous) ------------------------------------------------------
    // The GPU resources of a scene: every model and the environment, from CPU data the
    // asset pipeline decoded on worker threads (no file is read here). Models and the
    // environment whose (path, version) the renderer already holds are kept.
    //
    // begin_scene_upload() starts uploading what is new; the current scene keeps
    // rendering. It copies `assets` (the shared_ptrs keep the CPU data alive until the
    // upload is done). A second call before the commit replaces the request (work for
    // assets both requests share continues).
    void begin_scene_upload(const SceneRenderAssets& assets);
    // Call once per frame between frames while an upload is in progress: creates a few
    // resources, copies data into the staging ring and records copies and IBL dispatches
    // on the background queue, within a per-frame CPU time, byte and GPU budget. Returns
    // true once everything has finished on the GPU: commit_scene_upload() may then swap.
    // Never waits for the GPU.
    bool update_scene_upload();
    bool scene_upload_in_progress() const { return upload_.active; }
    // Whether the renderer holds model `id` at `version` (RenderModelAsset::id / version) and
    // draws its instances: true from the frame commit_scene_upload() swapped it in (the same
    // frame GameSession::render_assets_uploaded() is called), false while it is still
    // uploading, after it was released, or if its upload failed. Constant time.
    bool has_model(RenderModelId id, std::uint64_t version) const;
    // Swaps the uploaded scene in: the next render() draws it. Releases models the scene
    // no longer uses and the previous environment (no GPU wait: the RHI keeps resources
    // alive for frames in flight). Cheap; no warm-up frame and no wait_idle.
    void commit_scene_upload();
    // Blocking version (renderer init, the application's startup phase while the window
    // is hidden, tools): begin, upload without budgets, commit, then a warm-up frame.
    bool load_scene_assets(const SceneRenderAssets& assets);

    // What the asset pipeline should transcode KTX2 / Basis textures to on this device.
    TranscodeTarget texture_transcode_target() const;

    // Records and submits one frame of `world`. `cpu_frame_ms` is the last frame's
    // wall-clock time, shown in the overlay.
    void render(const RenderWorld& world, const Input& input, float dt_seconds, float cpu_frame_ms);

    // ---- Editor hooks (engine/editor; the runtime without --editor never sets them) ----------
    // Called once per frame while the ImGui frame is open (the UI is built here). It may call
    // set_game_viewport() for this same frame. No ImGui type appears in this header.
    void set_ui_callback(std::function<void()> callback) { ui_callback_ = std::move(callback); }
    // The game is drawn into this rectangle of the window (points) instead of the whole
    // window: the render targets take its size, the tone mapper draws into it, the camera
    // aspect follows it, and the game HUD is placed inside it. w <= 0 = the whole window.
    // Everything outside the rectangle is cleared to the background colour (set_background,
    // sRGB), and the UI draws over it. A change of size recreates the render targets.
    void set_game_viewport(float x, float y, float w, float h) { game_viewport_ = {x, y, w, h}; }
    // Size in points of what the game draws into (the game viewport, or the whole window): the
    // game UI lays itself out in it.
    void game_view_points(float& width, float& height) const;
    // Editor: the game is not shown (another tab): the output pass draws no game image and no HUD.
    void set_game_hidden(bool hidden) { game_hidden_ = hidden; }
    // Editor (Scene tab): the game image is drawn, but not its HUD (overlay text, game UI).
    void set_hud_hidden(bool hidden) { hud_hidden_ = hidden; }
    void set_background(float r, float g, float b) { background_ = {r, g, b}; }
    // The test triangle drawn when the scene has no model (on by default; the editor turns it off).
    void set_test_triangle(bool on) { test_triangle_ = on; }
    // The input the game's orbit camera and F-keys read; render()'s `input` (raw: the UI)
    // otherwise. The editor passes a copy that is empty while the game panel has no focus.
    void set_game_input(const Input* input) { game_input_ = input; }
    // Editor (Scene tab): the orbit camera replaces the scene camera, and only the editor moves
    // it (orbit_camera(); the game's input and the F-keys do not). Turning it on starts from the
    // view of the scene camera, as F2 does; it stays on across scene loads and hot reloads, so
    // saving the scene does not move the view.
    void set_editor_camera(bool on);
    bool editor_camera() const { return editor_camera_; }
    OrbitCamera& orbit_camera() { return camera_; }
    // The last rendered frame's camera (without the anti-aliasing jitter), for picking and gizmos.
    struct ViewInfo {
        glm::mat4 view{1.0f};
        glm::mat4 proj{1.0f};  // reverse Z (Camera.h)
        glm::vec3 position{0.0f};
    };
    ViewInfo last_view() const { return {view_.view, unjittered_proj_, view_.position}; }
    // World-space boxes of the last frame's drawn instances, with their entity (entt value).
    // An entity drawn as several parts has several boxes.
    struct InstanceBox {
        std::uint32_t entity = 0;
        glm::vec3 min{0.0f}, max{0.0f};
    };
    void instance_boxes(std::vector<InstanceBox>& out) const;
    RenderSettings& settings() { return settings_; }
    const OverlayInfo& overlay_info() const { return overlay_info_; }
    // Terrain water (README "Terrain water"): this frame's LOD and upload statistics.
    const WaterRenderer::Stats& water_stats() const { return water_.stats(); }
    const FrameHistory& frame_history() const { return history_; }
    void set_debug_overlay_visible(bool on) { show_debug_overlay_ = on; }
    // The editor's images in its ImGui UI (DebugOverlay::create_image).
    std::uint64_t create_ui_image(std::uint32_t width, std::uint32_t height, const std::uint8_t* rgba) {
        return overlay_.create_image(width, height, rgba);
    }
    void destroy_ui_image(std::uint64_t id) { overlay_.destroy_image(id); }

    // Saves the next rendered frame (including the debug overlay) as a PNG. The file is
    // written before render() returns.
    void request_screenshot(const std::filesystem::path& path);
    bool screenshot_saved() const { return screenshot_saved_; }

    // GPU time since the previous call (for the once-per-second log line).
    GpuTimeSummary take_gpu_summary();
    // Main-thread time of the last render() without its waits (a free frame slot, the
    // drawable): what the frame costs the CPU (tests, benchmarks).
    double last_cpu_record_ms() const { return last_cpu_record_ms_; }
    // Instances in the last frame's ray tracing scene (static geometry: RenderMeshInstance::
    // static_geometry, whole models and mesh_renderer.mesh parts, unskinned; terrain and trees);
    // 0 without ray tracing. Tests.
    std::size_t traced_instance_count() const { return probe_instances_.size(); }
    // Buffers and lists grown in the frame loop since init (each logged "allocates in the frame
    // loop"); sizing at a scene upload does not count. Tests.
    std::uint32_t frame_loop_growths() const { return frame_loop_growths_; }

    // ---- Lightmap bake (Phase 10b; README "Baked lightmaps", runtime/LightBake.h) -------------
    // Path traces `texels` (world positions and normals of lightmap texels) against the committed
    // scene's static geometry as the last rendered frame saw it (sun, lights, sky, probe volume):
    // `settings.samples` paths per texel, written as sums into `sums` (one per texel). Blocks
    // (immediate GPU submissions of fixed-size batches, so the result does not depend on timing);
    // logs progress. Needs RendererDesc::bake_lighting and a GPU with ray tracing.
    bool bake_lightmap_texels(std::span<const lightmap::Texel> texels, const lightmap::BakeSettings& settings,
                              bool full, std::vector<lightmap::Accumulated>& sums);
    // Cells per side of the main terrain's copy in the ray tracing scene (0: not traced). The
    // terrain's lightmap texels are placed on that surface (lightmap::rasterize_terrain).
    std::uint32_t ray_traced_terrain_cells() const { return rt_terrain_model_ != ~0u ? rt_outdoor_.terrain_cells() : 0u; }
    // The probe volume's current state (bake); false without a volume.
    bool read_probe_volume(lightmap::BakedProbes& out) { return probes_.read_volume(out); }
    std::uint64_t probe_volume_sweeps() const { return probes_.volume_sweeps(); }
    // The reflection probes' captured cubes (bake; for GPUs without ray tracing); false without probes.
    bool read_reflection_probes(lightmap::BakedReflections& out);
    // The a-trous denoise of a page on the GPU (LightmapDenoiser; created at the first call). False
    // when unavailable: the caller filters on the CPU (lightmap::atrous_filter).
    bool denoise_lightmap_page(std::span<const lightmap::Texel> gbuffer, std::uint32_t size,
                               std::span<lightmap::FilterTexel> texels, double* gpu_ms = nullptr);

private:
    bool init_impl(Window* window, const RendererDesc& desc);  // window == nullptr: headless

    enum class PassKind : std::uint8_t { Opaque, OpaqueDoubleSided, Masked, MaskedDoubleSided, Count };

    // One glTF primitive of a loaded model.
    struct LodRange {
        std::uint32_t first_index = 0;
        std::uint32_t index_count = 0;
        float error = 0.0f;  // model-space geometric error (0 for level 0)
    };

    struct DrawItem {
        std::uint32_t first_index = 0;  // level 0
        std::uint32_t index_count = 0;
        std::array<LodRange, kMaxDrawLods> lods{};
        std::array<float, kMaxDrawLods> lod_errors{};  // lods[i].error, for select_lod()
        std::uint32_t lod_count = 1;
        std::uint32_t batch = 0;  // batch id of level 0 (level l: batch + l); rebuild_batches()
        std::uint32_t material = 0;
        PassKind kind = PassKind::Opaque;
        std::uint32_t mesh = 0;      // glTF mesh index
        std::uint32_t node = 0;      // glTF node that instanced it
        glm::vec3 bounds_min{0.0f};  // model space (node transforms baked in); bind pose when skinned
        glm::vec3 bounds_max{0.0f};
        bool skinned = false;        // a skinned primitive of a model with skinning data
        // Virtual geometry (README "Virtual geometry"): its ModelData::virtual_geometry record
        // (-1 = drawn only from its LOD levels) and its virtual batch (rebuild_batches).
        std::int32_t virtual_primitive = -1;
        std::uint32_t virtual_batch = 0;
    };

    // Model-space bounds of the unskinned items of a selection (whole model or one mesh): with
    // a skinned instance's posed box they make the instance's box (README "Skinning").
    struct StaticBounds {
        bool any = false;
        glm::vec3 min{0.0f}, max{0.0f};
    };

    struct GpuMaterial {
        rhi::TextureHandle base_color, metallic_roughness, normal, occlusion, emissive;
        std::size_t uniform_offset = 0;  // into the model's material buffer
        bool masked = false;
        // Factors, for the ray tracing scene's material records (Phase 10a).
        glm::vec4 base_color_factor{1.0f};
        glm::vec3 emissive_factor{0.0f};
        float alpha_cutoff = 0.5f;
        float metallic = 1.0f;
    };

    // A glTF mesh that mesh_renderer.mesh can select: the primitives of its first node.
    struct MeshInfo {
        std::string name;
        bool valid = false;           // a node of the default scene uses it
        glm::mat4 unbake{1.0f};       // inverse of that node's transform (mesh-local space)
        glm::vec3 bounds_min{0.0f};   // model space, before unbake
        glm::vec3 bounds_max{0.0f};
        std::uint32_t first_item = 0;  // its items are contiguous in GpuModel::mesh_items
        std::uint32_t item_count = 0;
        bool skinned = false;          // has a skinned item
        StaticBounds static_bounds;    // its unskinned items
    };

    struct ModelPointLight {  // KHR_lights_punctual point or spot light, model space
        gpu::Light light;
        glm::vec3 position{0.0f};
        glm::vec3 direction{0.0f, 0.0f, -1.0f};
    };

    // GPU resources of one model file, shared by all its instances.
    struct GpuModel {
        RenderModelId id = kInvalidRenderModel;
        std::filesystem::path path;
        std::uint64_t version = 0;  // asset version this upload came from
        std::string label;
        rhi::BufferHandle vertex_buffer, index_buffer, material_buffer;
        std::vector<rhi::TextureHandle> textures;
        // Shared ownership of `textures` (README "Generated models"): a generated model that
        // uses another model's textures (ModelData::texture_model) copies its handles and its
        // lease; whichever model unloads last destroys them.
        std::shared_ptr<const int> texture_lease;
        std::filesystem::path texture_model_path;  // the model whose textures it shares (generated models)
        std::uint64_t texture_model_version = 0;   // 0 = owns its textures
        bool generated = false;  // AssetManager::add_generated_model ("generated:<name>"): fracture chunks
        std::vector<GpuMaterial> materials;
        std::vector<DrawItem> items;                // sorted by PassKind, then material
        std::vector<std::uint32_t> mesh_items;      // item indices grouped by mesh (MeshInfo)
        std::vector<MeshInfo> meshes;
        std::vector<ModelPointLight> lights;
        bool has_sun = false;
        glm::vec3 sun_direction{0.0f, -1.0f, 0.0f}, sun_illuminance{0.0f};
        glm::vec3 bounds_min{-1.0f}, bounds_max{1.0f};
        // GPU skinning (README "Skinning"): ModelData::skin_vertices (Storage), the vertex range
        // the skinning pass poses and the palette size the weights reference. The vertex buffer
        // is then also a storage buffer (the pass reads it).
        rhi::BufferHandle skin_buffer;
        SkinnedVertexRange skin_range;
        // Morph targets (ModelData::morph_vertices / morph_deltas, Storage; invalid = none) and
        // the number of morph weights their vertices reference.
        rhi::BufferHandle morph_vertex_buffer, morph_delta_buffer;
        std::uint32_t morph_weight_count = 0;
        // Mesh particle emitters (README "Mesh emitters"): fx::EmissionTriangle per level-0
        // triangle, grouped by glTF mesh (ParticleMesh.h); the range of each mesh.
        rhi::BufferHandle emission_buffer;
        std::vector<glm::uvec2> emission_meshes;
        std::uint32_t emission_triangles = 0;
        // Baked lightmaps (Phase 10b): lightmap UVs per vertex (ModelData::uv2; invalid = none) and
        // the geometry the bake's records name (ModelData::geometry_hash).
        rhi::BufferHandle uv2_buffer;
        std::uint64_t geometry_hash = 0;
        StaticBounds static_bounds;  // unskinned items of the whole model
        // Ray tracing (Phase 10a; README "Ray tracing scene"): the bottom-level structure of the
        // unskinned level-0 items (built on the background queue during the upload).
        rhi::AccelerationStructureHandle rt_blas;
        std::vector<RayTracedScene::Geometry> rt_geometries;
        std::vector<RayTracedScene::Material> rt_materials;  // filled at the commit (resolved textures)
        // mesh_renderer.mesh in the ray tracing scene: per MeshInfo, the indices of its unskinned
        // items in rt_geometries (empty: nothing to trace; all of them: the whole model's structure
        // serves) and its own bottom-level structure otherwise (built with rt_blas; README "Ray
        // tracing scene"). rt_parts: the commit's views of them (RayTracedScene::Part, by mesh).
        std::vector<std::vector<std::uint32_t>> rt_mesh_geometries;
        std::vector<rhi::AccelerationStructureHandle> rt_mesh_blas;
        std::vector<RayTracedScene::Part> rt_parts;
        std::uint32_t vertex_count = 0, index_count = 0;
        std::uint32_t triangles = 0;
        std::uint64_t texture_bytes = 0;
        std::string texture_label;
        // Part of the ray tracing scene's last commit (commit_probes): its index there is its
        // index in models_. Models swapped in by a models-only request are not (until the next
        // full commit) and stay out of the traced instances.
        bool rt_committed = false;
        // Virtual geometry (README "Virtual geometry"): the cluster DAG of its dense primitives,
        // their cluster index list (Storage; indices into the vertex buffer) and where its clusters
        // and nodes start in the scene buffers (rebuild_batches).
        std::shared_ptr<const VirtualGeometryData> virtual_geometry;
        rhi::BufferHandle cluster_index_buffer;
        VirtualGeometry::ModelBase virtual_base;
    };

    // One drawn instance this frame (a RenderMeshInstance that resolved to a model).
    struct FrameInstance {
        std::uint32_t model = 0;  // index into models_
        std::int32_t mesh = -1;   // -1 = every item of the model
        glm::mat4 world{1.0f};    // including the mesh unbake transform
        glm::mat4 previous_world{1.0f};
        glm::vec3 bounds_min{0.0f}, bounds_max{0.0f};  // world space
        bool casts_shadows = true;
        bool virtual_geometry = true;  // RenderMeshInstance::virtual_geometry
        bool static_geometry = false;  // RenderMeshInstance::static_geometry (ray tracing scene)
        std::uint32_t entity = 0;
        float scale = 1.0f;  // largest axis scale of `world` (LOD error scale)
        // Skinned this frame (README "Skinning"): InstanceData::skin, and the posed box of the
        // skinned primitives in model space (per-item culling of skinned items).
        bool skinned = false;
        glm::uvec4 skin{0u};
        glm::vec3 skin_min{0.0f}, skin_max{0.0f};
        std::int32_t lightmap = -1;  // RenderMeshInstance::lightmap (Phase 10b)
    };

    // A batch: one instanced draw of (model, draw item, LOD). See DrawBatching.h.
    struct BatchInfo {
        std::uint32_t model = 0;  // index into models_
        std::uint32_t item = 0;   // index into the model's items
        std::uint32_t lod = 0;
        std::uint32_t first_index = 0;
        std::uint32_t index_count = 0;
        std::uint32_t material = 0;
        PassKind kind = PassKind::Opaque;
    };

    // Draw sets: lists of visible entries per batch for each pass (gpu_cull.slang).
    static constexpr std::uint32_t kSetPrepass1 = 0;  // depth prepass (phase 1; CPU: everything)
    static constexpr std::uint32_t kSetPrepass2 = 1;  // depth prepass phase 2 (occlusion culling)
    static constexpr std::uint32_t kSetMain = 2;      // forward pass after phase 2
    static constexpr std::uint32_t kSetShadow0 = 3;   // + cascade
    // Point and spot light shadow views rendered this frame (README "Local light shadows").
    static constexpr std::uint32_t kSetLocal0 = kSetShadow0 + kShadowCascades;
    static constexpr std::uint32_t kDrawSets = kSetLocal0 + gpu::kMaxLocalShadowViewsPerFrame;
    enum class BatchPass : std::uint8_t { Depth, Forward, Shadow };

    // Anti-aliasing actually in use (Auto resolved, upscaler availability checked).
    enum class AaMode : std::uint8_t { Off, Taa, Upscaler };

    // The view this frame: the scene camera or the orbit camera.
    struct View {
        glm::mat4 view{1.0f};
        glm::vec3 position{0.0f};
        glm::vec3 forward{0.0f, 0.0f, -1.0f};
        float fov_y = 0.785398f;
        float near_plane = 0.05f;
        float far_plane = 0.0f;  // 0 = infinite
    };

    bool create_render_targets(std::uint32_t output_width, std::uint32_t output_height);
    void destroy_render_targets();
    bool create_shadow_map();
    bool create_pipelines();
    bool create_default_textures();
    // A model of a scene upload: CPU-side tables first, then its GPU resources one at a
    // time (create_next_model_resource), then materials once the textures exist.
    struct StagedModel {
        GpuModel model;
        std::shared_ptr<const ModelData> data;
        std::uint32_t owner = 0;           // UploadQueue task owner
        std::vector<std::uint8_t> material_data;  // uniform bytes (alive until copied)
        std::uint32_t next_resource = 0;   // 0 = buffers, 1 + i = texture i
        bool prepared = false;             // every resource created and enqueued
        bool failed = false;
    };
    bool prepare_model_tables(const RenderModelAsset& asset, StagedModel& out);
    // Creates the next GPU resource of `m` and enqueues its copy. False when none is left.
    bool create_next_model_resource(StagedModel& m);
    void resolve_materials(GpuModel& model);
    // One frame of upload work; `blocking` lifts the budgets (load_scene_assets).
    bool advance_scene_upload(bool blocking);
    void drop_staged(StagedModel& m);
    void unload_model(GpuModel& model);
    void update_model_labels();
    // Per frame: resolves the RenderWorld's instances, the camera and the lights.
    void apply_world(const RenderWorld& world, const Input& input, float dt);
    void resolve_instances(const RenderWorld& world);
    void apply_lights(const RenderWorld& world);
    // First frame after a scene load: shadow distance, AO radius, exposure calibration and
    // the orbit camera's framing, from the instances' bounds and the scene sun.
    void calibrate_scene(const RenderWorld& world);
    // Visibility per view and cascade, instance data and the sorted draw lists.
    void build_draw_lists();
    // Grows the instance ring (logged) so `count` instances fit; call before begin_frame().
    void ensure_instance_capacity(std::size_t count);
    // GPU-driven draws (RendererDraws.cpp).
    // `keep_shadow_cache`: a models-only commit (the cascades' content did not change).
    void rebuild_batches(bool keep_shadow_cache = false);
    void rebuild_virtual_batches();  // part of rebuild_batches (README "Virtual geometry")
    // Sizes the per-batch and per-object buffers for a scene request (README "Destruction"):
    // its batches and objects plus the request's reserve and a default headroom. Upload time.
    void reserve_scene_capacity(const SceneRenderAssets& assets, std::span<const StagedModel> staged);
    // The swap of a models-only request (SceneRenderAssets::models_only).
    void commit_models_only();
    // Models part of begin_scene_upload(): stages what is new, drops staged models no longer wanted.
    void begin_models(const SceneRenderAssets& assets, bool replacing);
    // The request may take the models-only path: the environment and lightmaps are the committed ones.
    bool models_only_request(const SceneRenderAssets& assets) const;
    void ensure_draw_capacity(std::size_t objects);
    void read_gpu_draw_stats();
    // `local_view`: a point/spot light's shadow view (BatchPass::Shadow; else the cascade's).
    void record_batches(rhi::CommandList& cmd, std::uint32_t set, BatchPass pass, std::uint32_t cascade,
                        const UniformRing::Allocation* local_view = nullptr);
    // Virtual geometry draws of one set (VirtualGeometry kSet*), like record_batches.
    void record_virtual(rhi::CommandList& cmd, std::uint32_t set, BatchPass pass, std::uint32_t cascade,
                        const UniformRing::Allocation* local_view = nullptr);
    // Visibility buffer: a pass of the large clusters of `set` (main view phase 1 or 2) into depth
    // and visibility (`clear`: the first, which clears the visibility buffer); the forward pass's
    // resolve draws (one per batch with tiles).
    void record_visibility_raster(rhi::CommandList& cmd, std::uint32_t set, bool clear, std::uint32_t timing_slot);
    void record_resolve(rhi::CommandList& cmd);
    // The pipeline state shared by the scene's batch draws of a pass (record_batches, record_virtual).
    void bind_batch_pass(rhi::CommandList& cmd, BatchPass pass, std::uint32_t cascade,
                         const UniformRing::Allocation* local_view);
    void record_cull_phase1(rhi::CommandList& cmd);
    void record_cull_hiz(rhi::CommandList& cmd, std::uint32_t level);
    void record_cull_phase2(rhi::CommandList& cmd);
    void record_depth_prepass2(rhi::CommandList& cmd);
    void record_contact_shadows(rhi::CommandList& cmd);
    // GPU skinning (RendererDraws.cpp; README "Skinning").
    void add_skin_job(std::uint32_t model, const anim::SkinRange& range);
    void ensure_skinning_capacity();  // before begin_frame(): grows (logged) what this frame needs
    void upload_skin_palettes();      // after the rings' begin_frame(): this frame's palettes
    void record_skinning(rhi::CommandList& cmd);         // CPU culling: a pass of its own
    void record_skin_dispatches(rhi::CommandList& cmd);  // inside an open compute pass
    bool skinning_active() const;                        // this frame has skinning work
    void bind_skinned_vertices(rhi::CommandList& cmd);  // storage slot 10 of the scene draws
    void drop_skinning();  // this frame draws every instance unskinned (capacity or ring failure)
    bool resize_skinned_vertices(std::uint32_t capacity);
    // Scene commit (and logged growth): room for `vertices` posed vertices and `matrices` palette
    // entries per frame.
    void reserve_skinning(std::size_t vertices, std::size_t matrices);
    std::uint32_t cascade_update_mask();    // Starts the staged environment's precomputation (upload_.env).
    bool begin_environment(const RenderEnvironment& env);
    void apply_environment_lighting();
    // ---- Atmosphere (Phase 6; README "Atmosphere and procedural sky") ------------------------
    // Environment whose IBL lights the scene: the procedural sky's when the scene's sky is
    // the atmosphere and its first IBL is ready, else the image's.
    const Environment& lighting_environment() const;
    // Sun direction the atmosphere starts from for an upload request.
    glm::vec3 initial_sun_direction(const RenderEnvironment& env) const;
    // Calibration of the procedural sky at commit (environment sun and sky luminance).
    void apply_atmosphere_lighting(const glm::vec3& sun_direction);
    // Per frame: this frame's AtmosphereData, the sun's color at the camera, and IBL rebuilds
    // on the background queue when the sun moved.
    void update_atmosphere(const glm::vec3& sun_direction);
    // IBL rebuilds on the background queue when the sun or the clouds changed (after
    // prepare_clouds: the capture marches this frame's cloud layer).
    void update_atmosphere_ibl();
    gpu::AtmosphereData atmosphere_frame_{};  // this frame's (update_atmosphere)
    gpu::AtmosphereData atmosphere_data(const glm::vec3& sun_direction) const;
    bool create_triangle();
    AaMode resolve_aa_mode(AntiAliasing requested) const;
    void start_hot_reload();

    void update_frame_data(float aspect);
    // Renders one frame's passes once at load time (immediate command list), with every
    // model drawn once, so that the first frames of the loop do not pay for first use of
    // render targets, textures and pipelines on the GPU.
    void warm_up();

    // ---- Frame graph (RendererPasses.cpp; README "Render graph") ------------------------------
    // Declares the frame's passes and resources for the current targets and settings and
    // compiles the graph (transient targets, aliasing, barriers). Load, resize, or a setting
    // that changes the set of passes; never in steady state.
    bool build_frame_graph();
    // Settings the compiled graph depends on (rebuilt when one changes).
    struct GraphKey {
        AaMode aa = AaMode::Taa;
        bool ssao = true, bloom = true, alias = true;
        bool atmosphere = false;
        bool fog = false;
        bool ssr = false;
        std::uint32_t shadow_resolution = 0;  // the cascaded shadow map is bound at build time
        bool lines_depth = false;  // the output pass samples scene depth (depth-tested physics lines)
        bool gpu_cull = false;     // GPU culling passes (phase 1 before the shadows)
        bool vgeo = false;         // virtual geometry culling passes (README "Virtual geometry")
        bool vgeo_visibility = false;  // its main view through the visibility buffer ("Visibility buffer")
        bool vgeo_software = false;    // with the software rasterizer for small clusters
        bool occlusion = false;    // two-phase occlusion culling (Hi-Z, phase 2, second prepass)
        bool contact = false;      // contact shadow pass
        bool particles = false;           // particle simulation and draw passes
        bool particle_distortion = false;  // scene color copy for the heat haze
        bool particle_occlusion = false;   // top-down occlusion map pass
        bool terrain = false;              // terrain culling pass and draws (README "Terrain")
        bool ocean = false;                // ocean simulation, refraction source and surface (README "Ocean")
        bool water = false;                // terrain water simulation passes and surface (README "Terrain water")
        bool vegetation = false;           // vegetation culling pass and draws (README "Vegetation")
        bool clouds = false;               // cloud shadow map, march and temporal passes (README "Volumetric clouds")
        bool fluid = false;                // fluid simulation, splats, smoothing, copy and surface (README "Fluid")
        bool fluid_half = false;           // the fluid's surface targets at half resolution
        bool probes = false;               // light probe pass (README "Light probes")
        bool probe_spheres = false;        // light probe debug spheres
        bool probe_gather = false;         // half-resolution probe irradiance (needs the SSAO depth)
        bool auto_exposure = false;        // exposure histogram and adaptation (README "Automatic exposure")
        std::uint8_t cloud_quality = 0;    // sizes of the cloud targets
        friend bool operator==(const GraphKey&, const GraphKey&) = default;
    };
    GraphKey graph_key() const;
    // Binds this frame's imported textures (histories, swapchain image).
    void bind_frame_graph(rhi::TextureHandle backbuffer);
    // Every pass up to (not including) the swapchain output, then the output pass.
    void record_scene(rhi::CommandList& cmd);
    void record_output(rhi::CommandList& cmd, rhi::TextureHandle backbuffer);
    // Pass bodies (no barriers: the graph issues them).
    void record_shadow_cascade(rhi::CommandList& cmd, std::uint32_t cascade);
    void record_depth_prepass(rhi::CommandList& cmd);
    void record_ssao_depth(rhi::CommandList& cmd);
    void record_ssao_gtao(rhi::CommandList& cmd);
    void record_ssao_blur(rhi::CommandList& cmd);
    void record_forward(rhi::CommandList& cmd);
    void record_taa(rhi::CommandList& cmd);
    void record_exposure(rhi::CommandList& cmd);
    void record_upscale(rhi::CommandList& cmd);
    void record_bloom_down(rhi::CommandList& cmd, std::uint32_t level);
    void record_bloom_up(rhi::CommandList& cmd, std::uint32_t level);
    void record_output_pass(rhi::CommandList& cmd);
    void bind_material(rhi::CommandList& cmd, const GpuModel& model, const GpuMaterial& m, bool all_textures);
    void save_screenshot(rhi::CommandList& cmd, rhi::TextureHandle swapchain_texture);
    void fullscreen_pass(rhi::CommandList& cmd, rhi::TextureHandle target, rhi::LoadOp load, std::string_view label,
                         std::uint32_t timing_slot);
    // Appends to a per-frame list; growth past the reserved capacity is logged (it
    // allocates in the frame loop).
    template <typename T>
    void push_logged(std::vector<T>& list, const T& value, const char* what);

    std::unique_ptr<rhi::Device> device_;
    Window* window_ = nullptr;
    bool vsync_ = true;
    bool allow_screenshots_ = false;

    UniformRing uniforms_;
    DebugOverlay overlay_;
    DebugLineRenderer debug_lines_;  // physics view (U)
    float content_scale_ = 1.0f;     // output pixels per window point
    FrameHistory history_;
    OrbitCamera camera_;
    OverlayInfo overlay_info_;
    RenderSettings settings_;
    std::string model_label_;
    std::string environment_label_;
    std::string texture_label_;
    std::string aa_label_;

    // ---- Targets ---------------------------------------------------------------------------
    // Internal resolution: depth, HDR color, motion, TAA history. Half internal: SSAO.
    // Output resolution: the upscaler's output. Half of the resolved image: bloom chain.
    rhi::Format output_format_ = rhi::Format::BGRA8Srgb;
    rhi::Format hdr_format_ = rhi::Format::RGBA16Float;
    rhi::Format motion_format_ = rhi::Format::RG16Float;
    rhi::Format depth_format_ = rhi::Format::D32Float;
    // RGBA16F: RG11B10 (5-6 bit mantissas) showed rings in the halo of a bright low sun.
    rhi::Format bloom_format_ = rhi::Format::RGBA16Float;
    // Frame-lifetime targets are render graph transients (handles valid while the graph is
    // compiled); histories and the upscaler output persist across frames (imported).
    RenderGraph graph_;
    GraphKey graph_built_{};
    RenderGraph::PassId output_pass_ = 0;  // first pass that needs the swapchain image
    RenderGraph::ResourceId rg_backbuffer_ = RenderGraph::kInvalid, rg_taa_out_ = RenderGraph::kInvalid,
                            rg_taa_prev_ = RenderGraph::kInvalid;
    rhi::TextureHandle hdr_color_;
    rhi::TextureHandle motion_;
    rhi::TextureHandle depth_;
    rhi::TextureHandle ssao_depth_, ssao_raw_, ssao_blurred_;
    UniformRing::Allocation ssao_params_;  // this frame's SsaoParams (the three SSAO passes)
    std::array<rhi::TextureHandle, 2> taa_history_{};
    rhi::TextureHandle upscaled_;
    rhi::UpscalerHandle upscaler_;
    rhi::TextureHandle exposure_texture_;  // 1x1 R16F for the upscaler
    static constexpr std::uint32_t kMaxBloomLevels = 6;
    std::array<rhi::TextureHandle, kMaxBloomLevels> bloom_levels_{};  // one view per mip
    std::array<std::uint32_t, kMaxBloomLevels> bloom_width_{}, bloom_height_{};
    std::uint32_t bloom_level_count_ = 0;
    std::uint32_t output_width_ = 0, output_height_ = 0;
    std::uint32_t render_width_ = 0, render_height_ = 0;
    std::uint32_t ssao_width_ = 0, ssao_height_ = 0;
    std::uint32_t resolved_width_ = 0, resolved_height_ = 0;
    AaMode aa_mode_ = AaMode::Taa;
    float render_scale_ = 1.0f;     // in use (1 unless upscaling)
    float upscale_scale_ = 0.67f;   // requested scale for the upscaler
    float applied_taa_scale_ = 0.0f;
    rhi::TextureHandle resolved_;   // this frame's resolved HDR image (TAA, upscaler or raw)

    rhi::TextureHandle shadow_map_;  // kShadowCascades layers
    std::array<rhi::TextureHandle, kShadowCascades> shadow_layers_{};  // per-layer views (attachments)
    std::uint32_t shadow_resolution_ = 2048;
    // 16-bit: orthographic shadow depth is linear, so 16 bits resolve ~0.6 mm over 40 m,
    // at half the clear/store and sampling bandwidth of D32.
    rhi::Format shadow_format_ = rhi::Format::D16Unorm;

    // ---- Pipelines, samplers, defaults --------------------------------------------------------
    // Shader libraries and pipelines are registered for hot reloading (debug builds).
    PipelineRegistry pipelines_;
    std::shared_ptr<class LightmapDenoiser> lightmap_denoiser_;  // bake only (RendererLightmaps.cpp)
    ShaderHotReload hot_reload_;
    std::array<rhi::GraphicsPipelineHandle, static_cast<std::size_t>(PassKind::Count)> pbr_pipelines_{};
    std::array<rhi::GraphicsPipelineHandle, static_cast<std::size_t>(PassKind::Count)> prepass_pipelines_{};
    rhi::GraphicsPipelineHandle shadow_pipeline_, shadow_masked_pipeline_;
    // LOD cross-fade (LodCrossFade.h): the dithering variants, used by batches with a fade.
    std::array<rhi::GraphicsPipelineHandle, static_cast<std::size_t>(PassKind::Count)> prepass_dither_pipelines_{};
    rhi::GraphicsPipelineHandle shadow_dither_pipeline_, shadow_masked_dither_pipeline_;
    // Virtual geometry draws (README "Virtual geometry"): the same passes with the cluster vertex
    // functions (no vertex layout: they fetch their vertices).
    std::array<rhi::GraphicsPipelineHandle, static_cast<std::size_t>(PassKind::Count)> vg_prepass_pipelines_{};
    std::array<rhi::GraphicsPipelineHandle, static_cast<std::size_t>(PassKind::Count)> vg_pbr_pipelines_{};
    std::array<rhi::GraphicsPipelineHandle, static_cast<std::size_t>(PassKind::Count)> vg_pbr_ssr_pipelines_{};
    rhi::GraphicsPipelineHandle vg_shadow_pipeline_, vg_shadow_masked_pipeline_;
    // Visibility buffer (README "Virtual geometry", "Visibility buffer"): the hardware raster of the
    // large clusters (depth + visibility id) and the resolve's tile draws in the forward pass.
    std::array<rhi::GraphicsPipelineHandle, static_cast<std::size_t>(PassKind::Count)> vg_visibility_pipelines_{};
    rhi::GraphicsPipelineHandle vg_resolve_pipeline_, vg_resolve_ssr_pipeline_;
    rhi::TextureHandle vg_visibility_;  // this frame's visibility buffer (R32Uint, render graph)
    // Virtual batches (model x virtual draw item), and their recording order.
    struct VirtualBatch {
        std::uint32_t model = 0;
        std::uint32_t item = 0;
        std::uint32_t material = 0;
        PassKind kind = PassKind::Opaque;
    };
    std::vector<VirtualBatch> vg_batches_;
    std::vector<std::uint32_t> vg_batch_order_;
    VirtualGeometry vgeo_;
    bool vgeo_frame_ = false;  // this frame's virtual items go through vgeo_ (else their LOD levels)
    rhi::GraphicsPipelineHandle sky_pipeline_, tonemap_pipeline_, exposure_pipeline_, triangle_pipeline_;
    rhi::GraphicsPipelineHandle taa_pipeline_, taa_upsample_pipeline_, bloom_down_pipeline_, bloom_up_pipeline_;
    rhi::ComputePipelineHandle ssao_depth_pipeline_, ssao_gtao_pipeline_, ssao_blur_pipeline_;
    rhi::SamplerHandle material_sampler_, data_sampler_, linear_clamp_, shadow_sampler_;
    rhi::TextureHandle white_srgb_, white_linear_, flat_normal_;

    // ---- Scene --------------------------------------------------------------------------------
    std::vector<GpuModel> models_;              // in SceneRenderAssets order
    std::vector<std::uint32_t> model_slot_;     // RenderModelId -> index into models_ (~0u = none)
    bool environment_loaded_ = false;
    std::filesystem::path environment_path_;
    float environment_rotation_ = 0.0f;
    std::uint64_t environment_version_ = 0;
    rhi::BufferHandle triangle_buffer_;          // test triangle when the scene has no model
    std::uint64_t texture_bytes_ = 0;
    std::uint32_t triangles_drawn_ = 0;
    glm::vec3 scene_min_{-1.0f}, scene_max_{1.0f};  // world bounds of this frame's instances
    glm::vec3 shadow_bounds_min_{-1.0f}, shadow_bounds_max_{1.0f};  // union since load
    glm::vec3 caster_min_{-1.0f}, caster_max_{1.0f};  // world bounds of this frame's shadow casters
    glm::vec3 caster_bounds_min_{-1.0f}, caster_bounds_max_{1.0f};  // union since load (cascade depth range)
    bool scene_calibrated_ = false;  // calibrate_scene() ran since the last scene load
    bool warming_up_ = false;        // warm_up(): draw everything, no culling
    std::uint32_t warned_missing_model_ = 0;  // log-once flags for bad instance references
    bool warned_bad_mesh_ = false;

    // Camera. The scene's active camera drives the view whenever the scene has one; the
    // orbit camera is used when it has none, and (debug builds) when F2 toggles it on.
    View view_;
    bool scene_has_camera_ = false;
    bool debug_camera_ = false;          // F2 (debug builds): orbit camera over a scene camera
    bool editor_camera_ = false;         // set_editor_camera(): orbit camera driven by the editor
    // Places the orbit camera at the scene camera's view (F2, set_editor_camera).
    void orbit_from_scene_camera(const RenderCamera& c);
    bool orbit_framed_ = false;          // the orbit camera was placed for this scene
    RenderCamera last_scene_camera_;
    bool show_debug_overlay_ = true;     // F1
    std::function<void()> ui_callback_;  // editor
    struct ViewportPoints {
        float x = 0.0f, y = 0.0f, w = 0.0f, h = 0.0f;
    };
    bool game_hidden_ = false;           // editor: the game's tab is not shown
    bool hud_hidden_ = false;            // editor: set_hud_hidden()
    bool test_triangle_ = true;          // draw the test triangle in a scene without models
    ViewportPoints game_viewport_;       // editor: points; w <= 0 = the whole window
    struct Rgb {
        float r = 0.0f, g = 0.0f, b = 0.0f;
    };
    Rgb background_{0.93f, 0.93f, 0.94f};
    const Input* game_input_ = nullptr;
    // The viewport in output pixels, from game_viewport_ (the swapchain when inactive).
    struct PixelRect {
        std::uint32_t x = 0, y = 0, w = 0, h = 0;
        bool active = false;
    };
    PixelRect viewport_pixels() const;
    PixelRect applied_viewport_;         // what the render targets and the output pass use

    // Per-frame lists (capacity kept; growth is logged).
    std::vector<FrameInstance> instances_;
    // ---- GPU-driven draws (Phase 6b; README "GPU-driven rendering") ---------------------------
    // Per frame, in per-frame-in-flight Upload rings: InstanceData of every instance, the cull
    // objects (GPU mode), the indirect arguments (kDrawSets x batches) and the visible lists
    // (kDrawSets x objects). Batches are fixed per committed scene.
    struct CpuObject {
        glm::vec3 bounds_min{0.0f}, bounds_max{0.0f};
        std::uint32_t instance = 0;
        std::uint32_t batch = 0;       // camera's level: base_batch + lod
        std::uint32_t base_batch = 0;  // the draw item's level-0 batch
        std::uint32_t lod = 0;
        std::array<std::uint8_t, kShadowCascades> shadow_lods{};  // level per cascade (shadow_lod())
        bool casts_shadows = true;
        std::uint32_t fade = 0;  // LOD cross-fade entry bits (LodCrossFade.h lod_fade_bits)
    };
    UniformRing instance_ring_;          // InstanceData array (structured buffer)
    UniformRing object_ring_;            // gpu::CullObject array
    UniformRing args_ring_;              // rhi::DrawIndexedIndirectArgs [kDrawSets][batches]
    UniformRing entry_ring_;             // visible entries [kDrawSets][objects]
    UniformRing::Allocation instances_alloc_, objects_alloc_, args_alloc_, entries_alloc_, cull_alloc_;
    rhi::BufferHandle visibility_buffer_;  // GpuOnly, one uint per object: visible last frame
    std::size_t visibility_capacity_ = 0;
    std::vector<BatchInfo> batch_info_;
    std::vector<std::uint32_t> batch_order_;  // every batch id, by pipeline, model, material
    BatchTable batches_;
    std::vector<CpuObject> objects_;
    std::vector<std::uint32_t> cpu_counts_;   // CPU mode: [kDrawSets][batches] instances
    std::vector<std::uint32_t> lod_state_;    // per object: current LOD (hysteresis)
    std::vector<std::uint64_t> lod_key_;      // per object: (entity, item) the state belongs to
    std::vector<LodFade> lod_fade_;           // per object: LOD cross-fade (LodCrossFade.h)
    std::vector<std::uint8_t> batch_fading_;  // per batch: drawn with a cross-fade this frame
    std::vector<CpuObject> fading_objects_;   // this frame's outgoing levels (scratch)
    bool gpu_draws_ = false;                  // this frame's lists come from the GPU culling passes
    bool cull_enabled_ = true;                // this frame: frustum culling (off during warm-up)
    std::uint32_t cascade_mask_ = 0xF;        // cascades rendered this frame
    std::uint32_t main_set_ = kSetPrepass1;   // set the forward pass draws
    // Shadow cascade cache (far cascades on alternate frames).
    std::array<glm::mat4, kShadowCascades> cached_cascade_view_proj_{};
    std::array<float, kShadowCascades> cached_cascade_texel_{};
    std::uint32_t shadow_cache_valid_ = 0;    // cascades whose map content matches cached_*
    std::uint64_t shadow_cache_key_ = 0;      // settings the cache was made with
    // GPU-mode statistics read back from an earlier frame's arguments (per frame slot).
    struct DrawStatsSlot {
        const rhi::DrawIndexedIndirectArgs* args = nullptr;
        std::uint32_t batch_count = 0;
        std::vector<std::uint32_t> active;
    };
    std::array<DrawStatsSlot, rhi::kMaxFramesInFlight> draw_stats_{};
    rhi::ComputePipelineHandle cull_phase1_pipeline_, cull_phase2_pipeline_, cull_hiz_pipeline_;
    rhi::ComputePipelineHandle contact_pipeline_;
    rhi::TextureHandle cull_hiz_, contact_shadows_;  // graph transients
    // ---- GPU skinning (Phase 8; README "Skinning") ----------------------------------------------
    // Per frame: the RenderWorld's SkinningFrame, one job per skinned instance (sorted by model
    // when recorded), the palettes (this frame's then last frame's matrices, Upload ring), and
    // the posed vertices of every skinned instance in a GpuOnly buffer. One buffer per frame in
    // flight, not regions of one: hazard tracking (Metal) and buffer barriers (Vulkan) work on
    // whole buffers, so a shared buffer would make each frame's skinning wait for the previous
    // frame's draws (no overlap between frames). Sized at scene commit; more skinned vertices or
    // matrices in one frame than ever before grow them (x2, logged).
    struct SkinWork {
        std::uint32_t model = 0;  // index into models_
        gpu::SkinJob job;
    };
    const anim::SkinningFrame* skin_frame_ = nullptr;
    std::vector<SkinWork> skin_jobs_;
    std::uint32_t skinned_vertices_used_ = 0;      // this frame
    std::uint32_t skinned_vertex_capacity_ = 0;    // vertices per buffer
    std::array<rhi::BufferHandle, rhi::kMaxFramesInFlight> skinned_buffers_{};
    rhi::BufferHandle skinned_vertices_;           // this frame's (upload_skin_palettes)
    UniformRing skin_palette_ring_;
    UniformRing::Allocation skin_palettes_;
    UniformRing::Allocation skin_morph_weights_;  // this frame's then last frame's morph weights (same ring)
    rhi::ComputePipelineHandle skin_pipeline_;
    bool warned_stale_skin_ = false;
    bool warned_skin_capacity_ = false;
    static constexpr std::uint32_t kMaxCullHizLevels = 12;
    std::array<rhi::TextureHandle, kMaxCullHizLevels> cull_hiz_levels_{};
    std::uint32_t cull_hiz_level_count_ = 0;

    // ---- Asynchronous scene upload (Phase 5; see README "Asynchronous scene upload") ---------
    UploadQueue uploads_;  // staging ring + background command list
    IblShared ibl_;
    struct SceneUpload {
        bool active = false;
        SceneRenderAssets assets;          // the request (its shared_ptrs keep the CPU data alive)
        std::vector<StagedModel> staged;   // new models being uploaded
        // Environment being precomputed (when the request's differs from the active one).
        bool has_env = false;
        Environment env;
        std::shared_ptr<const EnvironmentData> env_data;
        EnvironmentData env_fallback;      // built-in sky, when the request has no data
        std::filesystem::path env_path;
        float env_rotation = 0.0f;
        std::uint64_t env_version = 0;
        std::int64_t start_ns = 0;
        std::uint32_t frames = 0;
        std::size_t bytes = 0;
        double worst_frame_ms = 0.0;  // main-thread time of update_scene_upload
        bool bakes_started = false;  // vegetation impostors (Phase 9c) queued for this request
        bool models_only = false;    // SceneRenderAssets::models_only, checked (no scene swap)
    };
    // Bottom levels of models released by a models-only commit while the ray tracing scene's
    // top level still lists them; destroyed at the next commit_probes().
    std::vector<rhi::AccelerationStructureHandle> rt_retired_blas_;
    SceneUpload upload_;
    double last_cpu_record_ms_ = 0.0;
    std::uint32_t frame_loop_growths_ = 0;  // frame_loop_growths()
    std::uint32_t next_owner_ = 1;
    double smoothed_interval_ms_ = 16.7;  // frame interval and GPU frame time (EMA, ~10 frames)
    double smoothed_gpu_ms_ = 16.7;       // pessimistic until measured
    // Present rate (README "Present rate").
    void update_present_rate(double gpu_ms);
    PresentPacer present_pacer_;
    PresentRateMode applied_present_mode_ = PresentRateMode::Auto;
    double applied_present_fixed_hz_ = 60.0;
    std::chrono::steady_clock::time_point present_clock_start_{};
    std::uint64_t present_refresh_check_ = 0;  // frame of the last display refresh-rate check
    char present_label_[48] = {};
    bool present_applied_ = false;
    double gpu_busy_sum_ms_ = 0.0;  // per-second GPU busy summary (debug log)
    std::uint32_t gpu_busy_frames_ = 0;

    // ---- Lighting -----------------------------------------------------------------------------
    Environment environment_;
    Atmosphere atmosphere_;
    bool atmosphere_mode_ = false;      // the committed scene's sky is the atmosphere
    bool atmosphere_upload_ = false;    // the upload request's sky is the atmosphere (IBL built during it)
    float hdri_blend_ = 0.0f;
    float hdri_sky_luminance_ = 0.0f;   // the image's mean sky luminance (blend scale)
    float atmosphere_sky_luminance_ = 0.0f;
    RenderFog fog_;                      // the committed scene's fog
    UniformRing::Allocation atmosphere_alloc_;  // this frame's AtmosphereData
    rhi::TextureHandle sky_view_lut_;           // graph transient
    // ---- Volumetric fog (README "Volumetric fog") ------------------------------------------
    VolumetricFog fog_volume_;
    rhi::TextureHandle fog_integrated_;         // graph transient
    RenderGraph::ResourceId rg_fog_out_ = RenderGraph::kInvalid, rg_fog_prev_ = RenderGraph::kInvalid;
    bool fog_history_valid_ = false;
    glm::mat4 prev_view_{1.0f};
    // The integrated fog volume to bind (a dummy when fog is off).
    rhi::TextureHandle fog_volume_texture() const;
    void prepare_fog();
    // ---- Screen-space reflections (README "Screen-space reflections") ---------------------
    ScreenSpaceReflections ssr_;
    std::array<rhi::GraphicsPipelineHandle, static_cast<std::size_t>(PassKind::Count)> pbr_ssr_pipelines_{};
    rhi::GraphicsPipelineHandle sky_ssr_pipeline_;
    rhi::TextureHandle ssr_normals_, ssr_reflection_, ssr_hiz_, ssr_trace_;
    std::array<rhi::TextureHandle, ScreenSpaceReflections::kMaxHizMips> ssr_hiz_mips_{};
    RenderGraph::ResourceId rg_ssr_out_ = RenderGraph::kInvalid, rg_ssr_prev_ = RenderGraph::kInvalid;
    bool ssr_history_valid_ = false;
    rhi::TextureHandle ssr_previous_color_;  // last frame's resolved image (bound per frame)
    void prepare_ssr();
    std::uint64_t frames_rendered_ = 0;
    // Window not on screen: render() skips the frame and sleeps to this 60 Hz tick instead.
    std::chrono::steady_clock::time_point hidden_idle_until_{};
    void idle_hidden_frame();
    glm::vec3 atmosphere_sun_color_{0.0f};  // sun illuminance at the camera this frame
    // The environment image's own sun and sky (apply_environment_lighting), kept so a scene
    // switch between sky modes can restore them without reloading the image.
    bool image_sun_found_ = false;
    glm::vec3 image_sun_direction_{0.0f, -1.0f, 0.0f};
    glm::vec3 image_sun_illuminance_{0.0f};
    float image_sky_luminance_ = 0.0f;
    glm::vec3 sun_direction_{0.0f, -1.0f, 0.0f};  // direction the light travels
    glm::vec3 sun_illuminance_{0.0f};
    bool sun_casts_shadows_ = true;
    // Sun from the environment (or a model's glTF directional light); a scene directional
    // light replaces it per frame.
    glm::vec3 base_sun_direction_{0.0f, -1.0f, 0.0f};
    glm::vec3 base_sun_illuminance_{0.0f};
    glm::vec3 env_sun_direction_{0.0f, -1.0f, 0.0f};
    glm::vec3 env_sun_illuminance_{0.0f};  // the environment's own sun (or default key light)
    float env_sky_luminance_ = 0.0f;       // mean sky luminance after sun extraction
    // Calibration (calibrate_scene): lux per environment unit, so that the environment's
    // sun matches the scene sun; lights are multiplied by light_scale_ = 1 / that, and the
    // automatic exposure targets the sun plus the sky.
    float environment_scale_ = 1.0f;
    float light_scale_ = 1.0f;
    float base_exposure_ev_ = 0.0f;
    std::array<gpu::Light, gpu::kMaxLights> lights_{};
    std::uint32_t light_count_ = 0;
    bool warned_lights_ = false;

    // ---- Point and spot light shadows (RendererLocalShadows.cpp; README "Local light shadows") ---
    bool create_local_shadow_map();
    void plan_local_shadows();  // after the lights and the frustum, before build_draw_lists()
    void record_local_shadows(rhi::CommandList& cmd);
    struct LocalLightInfo {  // per lights_ entry
        std::uint32_t id = 0;     // RenderLight::id
        bool casts = false;       // scene light with casts_shadows (models' glTF lights: no)
        float intensity = 0.0f;   // candela
        float outer_cone = 0.0f;  // radians
    };
    std::array<LocalLightInfo, gpu::kMaxLights> local_light_info_{};
    LocalShadowPlanner local_planner_;
    std::vector<LocalShadowCaster> local_casters_;
    std::array<LocalShadowView, gpu::kMaxLocalShadowViewsPerFrame> local_views_{};
    std::uint32_t local_view_count_ = 0;  // views rendered this frame (draw sets kSetLocal0 + v)
    std::array<UniformRing::Allocation, gpu::kMaxLocalShadowViewsPerFrame> local_pass_allocs_{};
    UniformRing::Allocation local_shadow_alloc_, local_cull_alloc_;
    rhi::TextureHandle local_shadow_map_;  // kMaxLocalShadowLayers layers, shadow_format_
    std::array<rhi::TextureHandle, gpu::kMaxLocalShadowLayers> local_shadow_layers_{};
    std::uint32_t local_shadow_resolution_ = 1024;
    std::uint64_t local_shadow_key_ = 0;  // settings the layers' content was made with

    // ---- Terrain (Phase 9a; README "Terrain", TerrainRenderer.h) ---------------------------------
    TerrainRenderer terrain_;
    // Several terrains (README "Several terrains"): the scene's other terrains, sharing
    // terrain_'s pipelines and material layers. Drawn in the same passes, right after it.
    std::array<TerrainRenderer, terrain::kMaxTerrains - 1> more_terrains_;

    // ---- Vegetation (Phase 9c; README "Vegetation", VegetationRenderer.h) ------------------------------
    VegetationRenderer vegetation_;
    RenderWind wind_field_;          // this frame's wind (RenderWorld::wind_field)
    float vegetation_time_ = 0.0f;   // seconds, wrapped every hour (leaf flutter)
    // A model as the vegetation draws it (handles and tables of the GPU model).
    VegetationRenderer::ModelView vegetation_view(const GpuModel& model) const;

    // ---- Clouds and weather (Phase 9c; README "Volumetric clouds", "Weather") ---------------------
    CloudRenderer clouds_;
    GrassTrail grass_trail_;  // grass interaction (README "Grass interaction")
    bool grass_trail_off_ = false;  // development override ENGINE_GRASS_TRAIL=0
    std::vector<glm::vec4> grass_benders_;  // this frame's (apply_world)
    bool clouds_scene_ = false;   // the committed scene has a cloud layer (SceneRenderAssets::clouds)
    bool weather_scene_ = false;  // ... a weather component (the fog volume stays in the graph)
    bool force_clouds_ = false;   // ENGINE_CLOUDS=1: a default layer in any atmosphere scene
    clouds::Quality cloud_quality_ = clouds::Quality::Medium;
    RenderClouds world_clouds_;   // this frame's (RenderWorld::clouds)
    RenderWeather weather_;       // this frame's (RenderWorld::weather)
    float frame_dt_ = 0.0f;
    bool view_reset_ = false;  // this frame has no previous view (first frame, scene switch)
    glm::dvec2 forced_cloud_drift_{0.0};  // ENGINE_CLOUDS=1 without a scene layer
    rhi::TextureHandle cloud_march_, cloud_distance_, cloud_shadow_;  // graph transients
    RenderGraph::ResourceId rg_cloud_out_ = RenderGraph::kInvalid, rg_cloud_prev_ = RenderGraph::kInvalid;
    // Sky radiance for the clouds' ambient light, recomputed on the CPU when the sun moves.
    glm::vec3 cloud_sky_radiance_{0.0f}, cloud_horizon_radiance_{0.0f};
    glm::vec3 cloud_sky_sun_{0.0f, -2.0f, 0.0f};  // the sun direction they were computed for
    gpu::CloudData ibl_clouds_{};                 // what the active (or building) sky IBL captured
    bool ibl_has_clouds_ = false;
    void prepare_clouds(const glm::vec3& sun_direction);
    // The cloud shadow map to bind (a dummy when no clouds are drawn this frame).
    rhi::TextureHandle cloud_shadow_texture() const;
    // Exposure in stops: the calibration, the scene's (overlay) offset, the weather's and the
    // scripts'; without the automatic exposure's adaptation (that one stays on the GPU).
    float exposure_ev() const;
    // ---- Automatic exposure (README "Automatic exposure", AutoExposure.h) -----------------------
    AutoExposure auto_exposure_;
    exposure::ExposureControl exposure_control_;  // this frame's (RenderWorld::exposure)
    bool exposure_reset_ = true;     // the next adaptation jumps to its target
    bool auto_exposure_was_on_ = false;
    bool auto_exposure_on() const;   // the scene, the overlay and the scripts allow it
    void prepare_auto_exposure();

    // ---- Ocean (Phase 9b; README "Ocean", OceanRenderer.h) ---------------------------------------
    OceanRenderer ocean_;
    rhi::TextureHandle ocean_refraction_color_, ocean_refraction_depth_;  // graph transients (half res)
    void record_ocean(rhi::CommandList& cmd);

    // ---- Terrain water (README "Terrain water", WaterRenderer.h) -----------------------------------
    // Shares the ocean's refraction source (whichever is drawn makes it).
    WaterRenderer water_;
    void record_water(rhi::CommandList& cmd);

    // ---- Fluid (Phase 9d; README "Fluid", FluidRenderer.h) -------------------------------------------
    FluidRenderer fluid_;
    // Graph transients: particle depth and motion, the splat pass's depth buffer, thickness (half
    // res), the smoothing's intermediate and result, the scene color and depth copies.
    rhi::TextureHandle fluid_depth_, fluid_motion_, fluid_zbuffer_, fluid_thickness_, fluid_smooth_tmp_,
        fluid_smoothed_, fluid_copy_color_, fluid_copy_depth_;
    void record_fluid(rhi::CommandList& cmd);

    // ---- Light probes (Phase 10a; README "Light probes", ProbeLighting.h) ---------------------------
    ProbeLighting probes_;
    bool bake_mode_ = false;  // RendererDesc::bake_lighting

    // ---- Baked lightmaps (Phase 10b; README "Baked lightmaps", RendererLightmaps.cpp) --------------
    struct LightmapPages {
        rhi::TextureHandle irradiance, direction;  // 2D arrays (RGB9E5, RGBA8)
        std::uint32_t size = 0, layers = 0;
        std::uint64_t version = 0;
        std::shared_ptr<const lightmap::LightmapBundle> bundle;  // the records
        bool valid() const { return irradiance.valid() && direction.valid(); }
    };
    LightmapPages lightmap_pages_;         // committed
    LightmapPages staged_lightmap_pages_;  // uploading with the scene
    lightmap::LightmapSettings lightmap_settings_;
    lightmap::LightmapControl lightmap_control_;  // this frame's (RenderWorld::lightmaps)
    rhi::TextureHandle dummy_lightmap_;    // 1x1 array bound when there is no bake
    rhi::BufferHandle dummy_uv2_;          // bound for models without lightmap UVs
    std::uint32_t lightmapped_instances_ = 0;  // this frame
    // The bake's record of the main terrain (LightmapBundle::terrains), matched at the commit by
    // placement and heights; -1 = the terrain is not lightmapped.
    std::int32_t terrain_lightmap_ = -1;
    bool warned_lightmap_hash_ = false;
    bool create_lightmap_defaults();
    void shutdown_lightmap_denoiser();
    void begin_lightmap_upload(const RenderLightmaps& lightmaps);
    void commit_lightmaps(const RenderLightmaps& lightmaps);
    void destroy_lightmap_pages(LightmapPages& pages);
    // InstanceData::lightmap / lightmap_info of an instance (zero when not lightmapped this frame).
    void pack_lightmap(const FrameInstance& fi, gpu::InstanceData& out);
    std::vector<RayTracedScene::Instance> probe_instances_;  // this frame's static instances (reserved)
    // Terrain and vegetation as rays see them (RayTracedOutdoor.h); the terrain's model index in
    // the ray tracing commit (~0u: none).
    RayTracedOutdoor rt_outdoor_;
    std::uint32_t rt_terrain_model_ = ~0u;
    // This frame's probe inputs (update_frame_data); in warm-up every model at its origin.
    void prepare_probes(const glm::vec3& sun_direction);
    // The probe uniforms every lit pass binds (always valid once a frame was prepared).
    const UniformRing::Allocation& probe_lighting() const { return probes_.lighting(); }
    void commit_probes(const RenderLightProbes& probes, const lightmap::BakedProbes* baked,
                       const RenderVegetation* vegetation = nullptr);
    probes::ProbeControl probe_control_;  // this frame's (RenderWorld::probe_control)
    rhi::TextureHandle probe_gather_;     // graph transient: half-resolution probe irradiance
    // What the lit passes bind at t15: the half-resolution gather, or the atlas (per-pixel sampling).
    rhi::TextureHandle probe_irradiance_texture() const {
        return graph_built_.probe_gather && probe_gather_.valid() ? probe_gather_ : probes_.atlas();
    }

    // ---- Particles (Phase 6c; README "Particles", RendererParticles.cpp) -----------------------
    ParticleSystem particles_;
    float particle_time_ = 0.0f;
    rhi::TextureHandle particle_copy_;      // graph transient (distortion)
    rhi::TextureHandle particle_reactive_;  // graph transient: TAA reactive mask
    RenderGraph::ResourceId rg_particle_occlusion_ = RenderGraph::kInvalid;
    // Top-down occlusion map draw: every object, entries per batch (Upload ring, per frame).
    UniformRing occlusion_entry_ring_;
    UniformRing::Allocation occlusion_entries_;
    std::vector<std::uint32_t> occlusion_counts_, occlusion_first_;
    void update_particles(const RenderWorld& world, float dt);
    void prepare_particles();
    void record_particle_occlusion(rhi::CommandList& cmd);
    void record_particle_simulation(rhi::CommandList& cmd);
    void resolve_particle_meshes();
    void create_particle_emission_table(std::uint32_t owner, const ModelData& model, GpuModel& out);

    // ---- GPU pass timing ----------------------------------------------------------------------
    // Timing slots: one per shadow cascade, then the other passes. Only the last pass of a
    // multi-pass group is timed: exclusive accounting charges it the untimed passes before it.
    static constexpr std::uint32_t kTimingShadowFirst = 0;
    static constexpr std::uint32_t kTimingDepth = kShadowCascades;
    static constexpr std::uint32_t kTimingSsao = kShadowCascades + 1;
    static constexpr std::uint32_t kTimingForward = kShadowCascades + 2;
    static constexpr std::uint32_t kTimingResolve = kShadowCascades + 3;
    static constexpr std::uint32_t kTimingBloom = kShadowCascades + 4;
    static constexpr std::uint32_t kTimingOutput = kShadowCascades + 5;
    static constexpr std::uint32_t kTimingVolumetrics = kShadowCascades + 6;
    static constexpr std::uint32_t kTimingSsr = kShadowCascades + 7;
    static constexpr std::uint32_t kTimingCull1 = kShadowCascades + 8;
    static constexpr std::uint32_t kTimingCull2 = kShadowCascades + 9;   // Hi-Z + phase 2
    static constexpr std::uint32_t kTimingDepth2 = kShadowCascades + 10;  // second depth prepass
    static constexpr std::uint32_t kTimingContact = kShadowCascades + 11;
    static constexpr std::uint32_t kTimingParticleSim = kShadowCascades + 12;   // simulation (all dispatches)
    static constexpr std::uint32_t kTimingParticleDraw = kShadowCascades + 13;  // copy + draws
    static constexpr std::uint32_t kTimingSkinning = kShadowCascades + 14;  // CPU culling only (else in Cull1)
    static constexpr std::uint32_t kTimingTerrainCull = kShadowCascades + 15;  // terrain node culling (compute)
    static constexpr std::uint32_t kTimingOceanSim = kShadowCascades + 16;  // ocean waves (FFT, mips)
    static constexpr std::uint32_t kTimingOcean = kShadowCascades + 17;     // refraction source + surface
    static constexpr std::uint32_t kTimingVegetationCull = kShadowCascades + 18;  // vegetation + grass culling
    // Clouds (one group): the march, the shadow map and the temporal pass, each timed.
    static constexpr std::uint32_t kTimingClouds = kShadowCascades + 19;
    static constexpr std::uint32_t kTimingCloudShadow = kShadowCascades + 20;
    static constexpr std::uint32_t kTimingCloudTemporal = kShadowCascades + 21;
    static constexpr std::uint32_t kTimingFluidSim = kShadowCascades + 22;  // fluid simulation (all its passes)
    static constexpr std::uint32_t kTimingFluid = kShadowCascades + 23;     // splats, smoothing, copy, surface
    static constexpr std::uint32_t kTimingProbes = kShadowCascades + 24;        // TLAS, probe rays, blend
    static constexpr std::uint32_t kTimingProbeCapture = kShadowCascades + 25;  // reflection probe capture step
    static constexpr std::uint32_t kTimingProbeTrace = kShadowCascades + 26;    // probe rays (and the TLAS build)
    static constexpr std::uint32_t kTimingProbeGather = kShadowCascades + 27;   // probe irradiance at the pixels
    static constexpr std::uint32_t kTimingExposure = kShadowCascades + 28;      // exposure histogram + adaptation
    static constexpr std::uint32_t kTimingLocalShadows = kShadowCascades + 29;  // point/spot light shadow views
    // Per-effect particle GPU time (ParticleSystem::profile only): the measured effect's draws and
    // the particle draws after them (each its own render pass).
    static constexpr std::uint32_t kTimingParticleProbe = kShadowCascades + 30;
    static constexpr std::uint32_t kTimingParticleRest = kShadowCascades + 31;
    static constexpr std::uint32_t kTimingOceanLocal = kShadowCascades + 32;  // wakes, depth, caustics (in "ocean_sim")
    // Not reported: the fluid's first pass ends this slot, so the untimed work before the fluid
    // simulation (about 2 ms in the 126k dam break) is not counted as "fluid sim".
    static constexpr std::uint32_t kTimingFluidSimStart = kShadowCascades + 33;
    static constexpr std::uint32_t kTimingVgeoCull1 = kShadowCascades + 34;  // virtual geometry phase 1
    static constexpr std::uint32_t kTimingVgeoCull2 = kShadowCascades + 35;  // phase 2 (+ history Hi-Z)
    // Visibility buffer (README "Virtual geometry", "Visibility buffer"): the hardware raster of each
    // phase, the software raster (its compute passes are untimed: the merge's exclusive time holds
    // them) and the resolve tiles. The resolve draws are part of the forward pass.
    static constexpr std::uint32_t kTimingVgeoRaster1 = kShadowCascades + 36;
    static constexpr std::uint32_t kTimingVgeoRaster2 = kShadowCascades + 37;
    static constexpr std::uint32_t kTimingVgeoSoftware = kShadowCascades + 38;
    static constexpr std::uint32_t kTimingVgeoTiles = kShadowCascades + 39;
    // Terrain water (README "Terrain water"): upload, surface, foam, waves, wakes, caustics; the surface.
    static constexpr std::uint32_t kTimingWaterSim = kShadowCascades + 40;
    static constexpr std::uint32_t kTimingWater = kShadowCascades + 41;
    // shadows, depth, SSAO, forward, resolve, bloom, output, volumetrics (sky-view LUT + fog), SSR,
    // culling (GPU culling + Hi-Z), contact shadows, particle simulation, particle draws, skinning,
    // terrain culling, ocean simulation, ocean, vegetation culling, clouds, fluid sim, fluid, probe
    // rays, probe blend, reflection capture, probe gather, exposure, local light shadows, virtual
    // geometry culling, raster, software raster and tiles, terrain water simulation, terrain water
    static constexpr std::size_t kPassGroups = 33;
    std::array<double, kPassGroups> pass_sum_ms_{};
    std::uint32_t pass_frames_ = 0;
    std::array<float, kPassGroups> pass_smoothed_ms_{};  // overlay: moving average (~0.5 s)
    std::array<float, kPassGroups> pass_last_ms_{};      // the most recent completed frame's groups (-1 = not timed)
    void update_pass_timings();
    // Per-frame log (development override ENGINE_FRAME_LOG=<file.csv>; README "Development
    // overrides"): one row per rendered frame in a list reserved at init, written at shutdown.
    // GPU columns belong to the most recent completed frame (about frames-in-flight earlier).
    struct FrameLogRow {
        std::uint64_t frame = 0;
        float interval_ms = 0.0f;   // since the previous frame's start (Application's timer)
        float outside_ms = 0.0f;    // main thread between the previous render() and this one
        float render_ms = 0.0f;     // render(), waits included
        float record_ms = 0.0f;     // render() without the frame-slot and drawable waits
        float gpu_ms = 0.0f;
        std::array<float, kPassGroups> pass_ms{};
        std::uint32_t instances = 0, batches = 0, models = 0;
        std::uint8_t upload = 0, commit = 0;
        float present_hz = 0.0f;       // the present rate chosen for this frame (0 headless)
        std::uint64_t present_id = 0;  // Device::present_log_id()
        double presented_s = -1.0;     // Device::presented_seconds(), filled in a few frames later
    };
    std::vector<FrameLogRow> frame_log_;
    std::size_t frame_log_presented_ = 0;  // first row whose presented time is not settled yet
    void fill_presented_times(bool final_pass);
    std::string frame_log_path_;
    std::int64_t frame_log_last_end_ns_ = 0;
    bool committed_this_frame_ = false;
    void write_frame_log();

    // ---- Per-frame state (no allocation) -------------------------------------------------------
    gpu::FrameData frame_{};
    CascadeSetup cascades_{};
    UniformRing::Allocation frame_alloc_;
    std::array<UniformRing::Allocation, kShadowCascades> shadow_allocs_{};
    FrustumPlanes frustum_planes_{};             // main view (unjittered)
    std::uint64_t frame_counter_ = 0;            // drives the jitter sequence
    glm::vec2 jitter_pixels_{0.0f};              // this frame's jitter (x right, y down)
    glm::mat4 prev_unjittered_view_proj_{1.0f};
    glm::mat4 unjittered_proj_{1.0f};
    bool have_prev_view_proj_ = false;
    bool history_valid_ = false;  // TAA history / upscaler history usable
    std::uint32_t taa_index_ = 0;  // which taa_history_ texture this frame writes
    // Settings that require recreating targets when changed in the overlay.
    AntiAliasing applied_aa_ = AntiAliasing::Auto;
    float applied_scale_ = 0.0f;

    // Screenshot request (debug tool; may allocate).
    std::filesystem::path screenshot_path_;
    bool screenshot_pending_ = false;
    bool screenshot_failed_ = false;
    bool screenshot_saved_ = false;

    // GPU timing for the log.
    double gpu_sum_ms_ = 0.0;
    double gpu_worst_ms_ = -1.0;
    std::uint32_t gpu_frames_ = 0;
};

}  // namespace engine
