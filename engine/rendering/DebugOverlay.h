#pragma once

#include <string_view>

// Dear ImGui debug overlay, rendered through the RHI with an engine Slang shader. ImGui is
// fed from the engine's Input (no SDL backend: SDL stays inside platform/), and its draw
// lists are recorded with the portable CommandList, so it works on every backend.
//
// No ImGui types appear in this header. All GPU memory is created in init(): per frame in
// flight, one vertex and one index region of fixed capacity. Draw lists that do not fit
// are dropped (logged once) instead of growing buffers in the frame loop.

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

#include "physics/DebugLines.h"  // plain data (no physics-library types)
#include "rendering/UniformRing.h"
#include "rendering/rhi/Device.h"
#include "ui/UiFrame.h"  // plain data

namespace engine {

class Input;

// Rolling frame-time history for the overlay graph and statistics.
class FrameHistory {
public:
    static constexpr std::size_t kSize = 240;

    void push(float cpu_ms, float gpu_ms);  // gpu_ms < 0 = unknown
    std::size_t count() const { return count_; }
    std::size_t offset() const { return next_; }  // oldest sample, for ring-buffer plots
    const float* cpu_samples() const { return cpu_.data(); }
    const float* gpu_samples() const { return gpu_.data(); }
    float cpu_average() const { return average(cpu_); }
    float cpu_worst() const { return worst(cpu_); }
    float gpu_average() const { return average(gpu_); }
    float gpu_worst() const { return worst(gpu_); }

private:
    float average(const std::array<float, kSize>& a) const;
    float worst(const std::array<float, kSize>& a) const;

    std::array<float, kSize> cpu_{};
    std::array<float, kSize> gpu_{};
    std::size_t next_ = 0;
    std::size_t count_ = 0;
};

struct OverlayInfo {
    const char* backend = "";
    const char* device = "";
    std::uint32_t width = 0;  // output (swapchain) pixels
    std::uint32_t height = 0;
    std::uint32_t render_width = 0;  // internal (HDR) resolution
    std::uint32_t render_height = 0;
    std::uint32_t triangles = 0;     // main-view triangles after culling, last frame
    std::uint32_t draws = 0;         // main-view draws after culling, last frame
    std::uint32_t shadow_draws = 0;  // all cascades, last frame
    std::uint32_t instances = 0;     // main-view instances drawn (draws are instanced)
    std::uint32_t shadow_instances = 0;
    std::uint32_t cull_objects = 0;  // objects tested (instances x draw items)
    const char* culling = "";        // "GPU, occlusion", "GPU", "CPU"; GPU counts are 3 frames old
    // Virtual geometry (README "Virtual geometry"), GPU counters of a completed frame.
    bool vgeo = false;
    std::uint32_t vgeo_objects = 0, vgeo_clusters = 0, vgeo_tested = 0, vgeo_retried = 0;
    std::uint32_t vgeo_triangles = 0, vgeo_shadow_triangles = 0, vgeo_dropped = 0;
    bool vgeo_visibility = false;  // through the visibility buffer
    std::uint32_t shadow_resolution = 0;  // texels per cascade side of the shadow map in use
    std::uint32_t vgeo_soft_clusters = 0, vgeo_soft_triangles = 0;
    float vgeo_mb = 0.0f;
    const char* model = "";
    const char* environment = "";
    const char* texture_format = "";  // GPU format KTX2/Basis textures are transcoded to
    const char* anti_aliasing = "";   // e.g. "MetalFX x1.49" or "TAA"
    const char* camera = "";          // which camera drives the view
    const char* present = "";         // present rate, e.g. "120 Hz" or "60 Hz (auto, 120 Hz display)"
    double gpu_memory_mb = 0.0;       // Device::allocated_memory_bytes()
    double texture_memory_mb = 0.0;   // material textures
    // Particles (Phase 6c): GPU counts are 2-3 frames old.
    std::uint32_t particles_alive = 0, particle_pool = 0, particle_instances = 0, particle_emitters = 0;
    std::uint32_t particle_dropped = 0, particle_effects = 0;
    // Per-effect GPU time (Settings::particle_profile): one line per effect, most expensive first.
    std::string_view particle_profile;
    // Destruction (Phase 11): instances of chunk meshes of generated models this frame, and the
    // generated models the renderer holds (their vertex + index MB).
    std::uint32_t chunk_instances = 0, generated_models = 0;
    double generated_mb = 0.0;
    // GPU time per pass group, moving average over ~0.5 s (ms, < 0 = not measured).
    static constexpr std::size_t kMaxPassGroups = 32;
    std::array<const char*, kMaxPassGroups> pass_names{};
    std::array<float, kMaxPassGroups> pass_ms{};
    std::size_t pass_count = 0;
};

// Anti-aliasing choice. TemporalUpscaler = MetalFX on Apple (FSR on Vulkan, later): renders
// at render_scale and upscales; it does its own temporal anti-aliasing.
enum class AntiAliasing : int { Auto = -1, Off = 0, Taa = 1, TemporalUpscaler = 2 };

// Renderer settings the overlay edits. Plain data: no ImGui or RHI types.
struct RenderSettings {
    // Render quality preset (RenderQuality.h): 0 low, 1 medium, 2 high. The defaults below are
    // the medium preset; the overlay's "Quality" combo re-applies a whole preset.
    int quality = 1;
    AntiAliasing anti_aliasing = AntiAliasing::Auto;
    bool upscaler_available = false;  // set by the renderer: the device has a temporal upscaler
    float render_scale = 0.67f;     // internal / output resolution with the upscaler
    float taa_render_scale = 1.0f;  // internal / output resolution with TAA (< 1: TAA upsamples)
    float sharpen = 0.2f;           // contrast-limited sharpening after TAA / upscaling
    float taa_min_weight = 0.06f;   // current-frame weight when still
    float taa_max_weight = 0.25f;   // current-frame weight when moving fast or disoccluded
    float taa_clip_gamma = 1.25f;   // variance clipping box size (sigmas)
    float taa_anti_flicker = 0.5f;
    bool bloom = true;
    float bloom_intensity = 0.04f;  // fraction of the image replaced by its blurred version
    bool ssao = true;
    float ssao_strength = 1.0f;     // exponent on the visibility (1 = physically based GTAO)
    float ssao_radius = 0.6f;       // world units; set from the scene size at load
    bool camera_motion_test = false;  // slow automatic orbit, to judge TAA ghosting
    float exposure_ev = 0.0f;       // exposure offset in stops
    // Automatic exposure (README "Automatic exposure"): the scene's settings, editable here.
    bool auto_exposure = true;
    float auto_exposure_min_ev = 0.0f;
    float auto_exposure_max_ev = 3.0f;
    float auto_exposure_speed_up = 1.5f;
    float auto_exposure_speed_down = 3.0f;
    float auto_exposure_target = 0.08f;
    // Shown, not edited: what the GPU measured (a few frames late).
    bool auto_exposure_measured = false;
    float auto_exposure_adaptation = 0.0f;  // stops added
    float auto_exposure_metered = 0.0f;     // metered average
    bool punchy_look = true;        // AgX "punchy" look
    float ibl_intensity = 1.0f;
    float sun_intensity = 1.0f;     // scale on the environment's sun
    float sun_elevation_offset = 0.0f;  // degrees, for testing shadows
    float sun_azimuth_offset = 0.0f;    // degrees
    bool shadows = true;
    int shadow_resolution = 4096;   // texels per cascade side (1024..4096; recreated on change)
    bool show_cascades = false;
    float shadow_distance = 40.0f;  // view distance covered by the cascades
    float split_lambda = 0.75f;
    float normal_offset = 1.5f;     // shadow lookup offset along the normal, in texels
    float depth_bias = -1.0f;       // raster constant bias (reverse Z: negative)
    float slope_bias = -2.0f;       // raster slope-scaled bias
    float cascade_blend = 0.1f;     // fraction of a cascade blended into the next
    int debug_view = 0;  // 0 lit, 1 base color, 2 normals, 3 rough/metal, 4 material AO, 5 shadow,
                         // 6 SSAO, 7 combined AO, 8 motion vectors, 9 screen-space reflections,
                         // 10 level of detail, 11 contact shadows, 12 probe irradiance (indirect
                         // diffuse), 13 probe visibility, 14 specular environment (local probes + sky),
                         // 15 probe coverage (red: local reflection probes, green: the volume),
                         // 16 lightmap only, 17 lightmap UV checker, 18 lightmap texel density
    bool nan_check = false;         // tone mapper paints NaN/Inf pixels magenta
    bool frustum_culling = true;
    // Phase 6b: GPU-driven culling and instanced draws (README "GPU-driven rendering").
    bool gpu_culling = true;        // compute culling + indirect draws; off = CPU culling (fallback)
    bool occlusion_culling = true;  // GPU only: two-phase Hi-Z occlusion culling
    bool lod = true;                // levels of detail (generated at load)
    // Virtual geometry (README "Virtual geometry"; GPU culling only): dense static meshes drawn as
    // clusters picked per frame on the GPU, at most `vgeo_pixel_error` pixels of error.
    bool virtual_geometry = true;
    float vgeo_pixel_error = 0.75f;
    // Phase B: the main view rasterized once into a visibility buffer and shaded per material in
    // the forward pass; clusters under `vgeo_software_pixels` across rasterized in compute. The
    // software rasterizer is off by default: measured slower than the hardware one on both
    // examples (README "Visibility buffer").
    bool vgeo_visibility_buffer = true;
    bool vgeo_software_raster = false;
    float vgeo_software_pixels = 32.0f;
    float lod_bias = -0.5f;         // log2 of the error threshold in pixels (main.json render.lod_bias)
    float lod_hysteresis = 0.25f;   // fraction of the threshold an object must undercut to coarsen
    bool lod_crossfade = true;      // dithered cross-fade between levels (LodCrossFade.h)
    // Phase 6b shadows.
    bool shadow_cache = true;       // far cascades (2, 3) update on alternate frames
    bool contact_shadows = true;    // screen-space short rays toward the sun
    float contact_shadow_length = 0.2f;  // m (scaled with distance, 0.5x .. 2x)
    float contact_shadow_thickness = 0.15f;  // m
    // Point and spot light shadows (README "Local light shadows").
    bool fluid_shadows = true;  // the fluid's water casts sun shadows
    int fluid_resolution = 0;   // the fluid's surface: 0 the scene's choice, 1 full, 2 half resolution
    bool terrain_far_shadows = true;  // the terrain's sun shadow mask beyond the cascades
    bool local_shadows = true;
    int local_shadow_lights = 8;          // lights with a shadow at once (budget)
    int local_shadow_views_per_frame = 12;  // views (spot 1, point 6 faces) re-rendered per frame at most
    bool local_shadow_cache = true;       // re-render a view only when its light or casters changed
    float local_normal_offset = 1.5f;     // texels at the receiver's depth
    float local_depth_bias = -2.0f;       // raster constant bias (reverse Z: negative)
    float local_slope_bias = -2.5f;       // raster slope-scaled bias
    // Shown, not edited: lights with a shadow, layers in use, views rendered this frame.
    std::uint32_t local_shadow_lights_shown = 0, local_shadow_layers_shown = 0, local_shadow_views_shown = 0;
    bool alias_transients = true;   // render graph: transient targets share memory where lifetimes allow
    // Volumetric fog: on when the scene's fog has a density (scene values, editable here).
    bool fog = true;
    float fog_density = 0.0f;       // 1/m
    float fog_anisotropy = 0.6f;
    float fog_range = 40.0f;        // m covered by the froxel volume (from the scene size at load)
    // Screen-space reflections (needs TAA or the temporal upscaler).
    bool ssr = true;
    float ssr_max_roughness = 0.8f;  // rougher surfaces keep the IBL only (Sponza's floor is ~0.7)
    float ssr_intensity = 1.0f;
    // Present rate with vsync (README "Present rate"): 0 auto, 1 every refresh, 2 fixed.
    int present_rate = 0;
    float present_fixed_hz = 60.0f;
    float ssr_thickness = 0.25f;     // m assumed behind a depth sample
    // Physics view (U) lines: on top of everything (default), or depth-tested against the
    // scene with hidden parts faded.
    bool physics_lines_depth_tested = false;
    // Particles (Phase 6c; README "Particles").
    bool particles = true;          // off: nothing spawns or draws (state is kept)
    bool particle_gizmos = false;   // emitter shapes and weather volumes as lines
    bool particle_profile = false;  // per-effect GPU time (README "Per-effect GPU time")
    float physics_line_width = 1.5f;  // output pixels
    // Vegetation (Phase 9c; README "Vegetation").
    bool vegetation = true;         // model layers and impostors
    bool grass = true;
    // Grass into the nearest shadow cascades: scale on each scene's grass shadow_distance
    // (0 = no grass shadows; 1 = as the scene sets it).
    float grass_shadow_scale = 1.0f;
    bool impostors = true;          // off: meshes (coarsest LOD) all the way out
    bool clouds = true;             // volumetric clouds (scenes with a cloud layer; README "Volumetric clouds")
    // Light probes (Phase 10a; README "Light probes"); scenes with a light_probes or reflection_probe.
    bool light_probes = true;       // the irradiance volume (updated and sampled)
    bool reflection_probes = true;  // local reflection probes in the specular
    bool show_probes = false;       // debug spheres at the probes
    int probe_sphere_mode = 0;      // 0 irradiance, 1 distance, 2 state
    float probe_budget_scale = 1.0f;  // multiplies the probes updated per frame
    bool probe_recapture = false;     // capture the reflection probes continuously (measurements)
    // Baked lightmaps (Phase 10b; README "Baked lightmaps").
    bool lightmaps = true;            // static surfaces use the bake (off: probes / sky as without one)
    bool lightmap_directional = true;
    float lightmap_intensity = 1.0f;
    // Shown, not edited: the committed bake.
    std::uint32_t lightmap_pages = 0, lightmap_size = 0, lightmap_records = 0, lightmap_instances = 0;
    bool lightmap_full = false, lightmap_probes_baked = false;
};

// An extra TrueType font the editor UI uses (baked into the overlay's atlas at init).
struct UiFont {
    std::filesystem::path path;
    float size_points = 15.0f;  // baked at size_points x the display scale, drawn at size_points
};

// The game UI's fonts and images (main.json "ui"; DebugOverlay::build_game_ui). Fonts are
// baked into the overlay's atlas at init, once per size in `sizes` (points); text of other
// sizes uses the nearest bake, scaled. Images are decoded and uploaded at init.
struct GameUiFont {
    std::string name;
    std::filesystem::path path;
    std::vector<float> sizes;
};
struct GameUiImage {
    std::string key;  // the path scripts use, relative to the game folder ("assets/ui/sword.png")
    std::filesystem::path path;
};
struct GameUiAssets {
    std::vector<GameUiFont> fonts;  // index = ui::DrawCmd::font
    std::vector<GameUiImage> images;
};

class DebugOverlay {
public:
    DebugOverlay() = default;
    ~DebugOverlay();
    DebugOverlay(const DebugOverlay&) = delete;
    DebugOverlay& operator=(const DebugOverlay&) = delete;

    // `content_scale` = pixels per point; fonts are rasterized at that density.
    // `depth_format` may be Undefined when the overlay's pass has no depth attachment.
    // `ui_fonts` (the editor): loaded after the two built-in fonts, so the first one is the
    // font with index 2 in the atlas; a font that fails to load is replaced by the default font.
    // `game_ui`: the game UI's fonts and images (load time: decodes and uploads them here).
    bool init(rhi::Device& device, rhi::Format color_format, rhi::Format depth_format, float content_scale,
              const std::vector<UiFont>& ui_fonts = {}, const GameUiAssets& game_ui = {});
    void shutdown();

    // Starts the ImGui frame from engine input; sizes in points and pixels.
    void begin_frame(const Input& input, float dt_seconds, float width_points, float height_points,
                     float width_pixels, float height_pixels);
    // Editor: the rectangle (points) the game occupies. The game HUD and the debug windows are
    // placed inside it instead of in the whole window. Empty (w = 0) = the whole window.
    void set_game_rect(float x, float y, float w, float h) { game_rect_[0] = x, game_rect_[1] = y, game_rect_[2] = w, game_rect_[3] = h; }
    // Editor: keyboard and text input go to ImGui (the chat). Off, only the mouse does.
    void set_keyboard_enabled(bool on) { keyboard_enabled_ = on; }
    // True when ImGui wants the mouse (hovering a window): the camera ignores it then.
    bool wants_mouse() const;

    void build_stats_window(const FrameHistory& history, const OverlayInfo& info);
    // Collapsible "Rendering" window with exposure, lighting, shadow and debug controls.
    void build_settings_window(RenderSettings& settings);
    // Game HUD for script text (hud.text in Lua): large text on a subtle panel at the top
    // centre, drawn whether or not the debug windows are. With `debug_windows` visible it
    // moves below the stats window if they would overlap. Does nothing for empty text.
    // Call after build_stats_window().
    void build_hud(std::string_view text, bool debug_windows);
    // The game UI (Lua ui.*) of this frame, inside the game rectangle, under the HUD text and
    // the debug windows. Call before build_hud().
    void build_game_ui(const ui::UiFrame& frame);
    // Small "Physics view (U)" label at the bottom left with the line count (`drawn` <
    // `lines` when the renderer's cap was hit; `truncated`: the producer dropped lines),
    // the producer's statistics of its last build and, below, the color legend (one entry
    // per line of `legend`; nothing when empty).
    void build_physics_label(std::size_t lines, std::size_t drawn, bool truncated, const DebugLineStats& stats,
                             std::string_view legend);

    // Finishes the ImGui frame and copies vertices/indices into this frame's region.
    // Call after Device::begin_frame() and before recording.
    void prepare(std::uint32_t frame_index, UniformRing& uniforms);
    // Records the draws into the current render pass.
    void record(rhi::CommandList& cmd);

    // The editor: an image (RGBA8, sRGB, top row first) for ImGui::Image / AddImage, as an
    // ImTextureID (0 = it could not be created). Render thread. destroy_image() any time after.
    std::uint64_t create_image(std::uint32_t width, std::uint32_t height, const std::uint8_t* rgba);
    void destroy_image(std::uint64_t id);

private:
    static constexpr std::size_t kMaxVertices = 128 * 1024;
    static constexpr std::size_t kMaxIndices = 384 * 1024;

    rhi::Device* device_ = nullptr;
    void* context_ = nullptr;  // ImGuiContext*
    rhi::GraphicsPipelineHandle pipeline_;
    rhi::ShaderLibraryHandle shaders_;
    rhi::TextureHandle font_texture_;
    void* hud_font_ = nullptr;  // ImFont*: the HUD's larger font, baked into the same atlas
    // Stats window rectangle (points) of the current frame, for HUD placement.
    float stats_right_ = 0.0f, stats_bottom_ = 0.0f;
    bool stats_visible_ = false;
    float game_rect_[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool keyboard_enabled_ = false;
    // Game UI: per font index, its bakes (ImFont*) by ascending pixel size; images by key.
    struct FontBake {
        void* font = nullptr;
        float pixels = 0.0f;
    };
    bool load_game_ui(const GameUiAssets& assets, float scale);  // fonts (before the atlas is built)
    bool upload_game_ui_images(const GameUiAssets& assets);
    void* game_font(std::uint8_t index, float pixels) const;
    std::vector<std::vector<FontBake>> game_fonts_;
    std::unordered_map<std::string, rhi::TextureHandle> ui_images_;
    std::vector<rhi::TextureHandle> editor_images_;  // create_image(), destroyed at shutdown if still alive
    std::vector<std::string> missing_images_;  // logged once each
    float content_scale_ = 1.0f;

    rhi::SamplerHandle sampler_;
    rhi::BufferHandle vertex_buffer_;  // frames_in_flight regions of kMaxVertices
    rhi::BufferHandle index_buffer_;   // frames_in_flight regions of kMaxIndices
    std::size_t vertex_stride_ = 0;
    std::size_t index_size_ = 0;

    // Per-frame state between prepare() and record().
    std::uint32_t frame_index_ = 0;
    UniformRing::Allocation projection_;
    bool frame_ready_ = false;
    bool overflow_logged_ = false;
};

}  // namespace engine
