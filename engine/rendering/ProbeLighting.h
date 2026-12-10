#pragma once

// Light probes (Phase 10a; README "Light probes"): indirect light from probes updated on the
// GPU with hardware ray tracing.
//
//   - An irradiance volume (DDGI, Majercik et al. 2019/2021): a grid of probes, each with 6x6
//     octahedral irradiance texels and 14x14 distance-moment texels for Chebyshev visibility,
//     in one RGBA16F atlas. Every frame a budget of probes (round robin) traces rays against the
//     ray tracing scene (RayTracedScene), shades the hits with the sun (shadow rays), the
//     punctual lights, emissive and the probes' own last state (multi-bounce) or returns the
//     sky, and blends the result into the probes with hysteresis; probes are relocated out of
//     walls and turned off inside geometry. Lit passes sample the 8 probes around a point
//     (sampleProbeIrradiance) instead of the sky's irradiance, faded to the sky at the
//     volume's edge.
//   - Local reflection probes: cubemaps captured by ray tracing from a point (the same hit
//     shading, textured), prefiltered like the sky's (the IBL prefilter pipeline) into one cube
//     array, and blended in the lit passes by box influence with parallax correction; SSR
//     replaces them where it finds a reflection. A capture is spread over 5 frames; captures
//     run at load (after the volume has converged), on request (Lua) and when the sun moves.
//
// Without hardware ray tracing (RHI supports_ray_tracing() false, e.g. MoltenVK) a baked volume
// (lightmap bake files with probes) is loaded frozen on its baked grid and gathered and sampled as
// usual; without a bake, and for reflection probes, the lit passes keep the sky's light.
//
// Frame-loop guarantees: everything is created at the scene commit (an automatic volume, sized
// from the static geometry, at the first frame after it); per frame only uniform data and
// command recording.

#include <array>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include <glm/glm.hpp>

#include "rendering/Environment.h"
#include "rendering/LightmapDesc.h"
#include "rendering/ProbeDesc.h"
#include "rendering/ProbeGrid.h"
#include "rendering/RayTracedScene.h"
#include "rendering/RenderWorld.h"
#include "rendering/ShaderHotReload.h"
#include "rendering/ShaderTypes.h"
#include "rendering/UniformRing.h"
#include "rendering/rhi/Device.h"

namespace engine {

class ProbeLighting {
public:
    // Overlay settings (RenderSettings mirrors them).
    struct Settings {
        bool enabled = true;             // volume updated and sampled
        bool reflections = true;         // local reflection probes sampled
        bool show_probes = false;        // debug spheres
        int sphere_mode = 0;             // 0 irradiance, 1 distance, 2 state
        float budget_scale = 1.0f;       // multiplies the update budget
        bool gather = false;             // the frame graph has the quarter-resolution gather pass
        bool recapture = false;          // capture the reflection probes over and over (measurements)
    };
    struct FrameInputs {
        std::uint32_t frame_index = 0;
        std::uint64_t frame_number = 0;
        UniformRing* uniforms = nullptr;
        UniformRing::Allocation frame;  // FrameData of this frame
        rhi::TextureHandle sky_cube;    // the lighting environment's cube (rays that miss)
        std::uint32_t sky_mips = 1;
        float sky_scale = 1.0f;         // IBL scale (intensity x weather)
        std::uint32_t light_count = 0;
        glm::vec3 sun_direction{0.0f, -1.0f, 0.0f};
        glm::vec3 sun_color{0.0f};
        std::span<const RayTracedScene::Instance> instances;  // static instances
        bool has_static_bounds = false;
        glm::vec3 static_min{0.0f}, static_max{0.0f};
        const probes::ProbeControl* control = nullptr;  // null = defaults
        // The camera (volumes that follow it: LightProbeVolumeDesc::follow "camera").
        bool has_camera = false;
        glm::vec3 camera{0.0f};
        Settings settings;
    };
    struct Statistics {
        std::uint32_t probes = 0, active = 0, updated = 0, rays = 0;
        std::uint32_t reflection_probes = 0, captured = 0;
        std::uint32_t frames_per_sweep = 0;
        float spacing = 0.0f;
        std::uint32_t entered = 0;    // probes of layers that entered a following volume this frame (reset)
        std::uint32_t entering = 0;   // probes of entering layers updated this frame (ahead of the round robin)
    };

    static constexpr std::uint32_t kCaptureSize = 128;
    static constexpr std::uint32_t kCaptureMips = 8;     // 128 .. 1 (prefilter source)
    static constexpr std::uint32_t kReflectionMips = 6;  // 128 .. 4

    // `max_instances`: the ray tracing scene's capacity (RayTracedScene::init).
    bool init(rhi::Device& device, PipelineRegistry& pipelines, const IblShared& ibl, rhi::Format hdr_format,
              rhi::Format depth_format, std::uint32_t max_instances = RayTracedScene::kMaxInstances);
    std::uint32_t instance_capacity() const { return scene_.capacity(); }
    void shutdown();

    // Scene commit: the volume and reflection probes of the new scene, and the ray tracing
    // scene for its models (their bottom-level structures built during the upload).
    // `baked` (Phase 10b, optional, alive while committed): a bake's volume state; when its grid is
    // the volume's, the atlas starts from it and the volume is frozen (no probe rays: no cost).
    // `trace_always`: commit the ray tracing scene even without probes (lightmap bakes).
    // `baked_reflections` (optional, alive while committed): a bake's reflection cubes, used instead of
    // captures on GPUs without ray tracing when they were baked for these probes.
    void commit(const RenderLightProbes& probes, std::span<const RayTracedScene::ModelView> models,
                const lightmap::BakedProbes* baked = nullptr, bool trace_always = false,
                const lightmap::BakedReflections* baked_reflections = nullptr);
    bool volume_frozen() const { return frozen_; }
    bool scene_has_probes() const { return volume_requested_ || !reflection_.empty(); }
    bool volume_requested() const { return volume_requested_; }
    bool supported() const { return supported_; }
    // The frame graph needs the probe passes: ray tracing, or a baked volume without it.
    bool usable() const { return supported_ || (frozen_ && volume_ready_) || !reflection_.empty(); }

    // Per frame, before recording: this frame's lighting uniforms (lighting()) and the work the
    // probe pass records.
    void prepare(const FrameInputs& in);
    // The probe pass (graph pass "Light probes", before the shadows): the top-level structure,
    // probe rays and blending, a step of a reflection capture. Outside passes.
    void record(rhi::CommandList& cmd, std::uint32_t trace_timing_slot, std::uint32_t blend_timing_slot,
                std::uint32_t capture_timing_slot);
    // The probe irradiance at every pixel at half resolution (probe_gather.slang), from the SSAO
    // linear depth; `ssao` is that pass's SsaoParams. A compute pass of its own.
    void record_gather(rhi::CommandList& cmd, const UniformRing::Allocation& ssao, rhi::TextureHandle linear_depth,
                       rhi::TextureHandle output, std::uint32_t width, std::uint32_t height,
                       std::uint32_t timing_slot) const;
    bool volume_active() const { return lighting_data_.volume_info.x > 0u; }
    // Debug spheres, inside a render pass on the HDR target with the scene depth (read only).
    void record_debug(rhi::CommandList& cmd, const UniformRing::Allocation& frame) const;
    bool debug_visible() const { return show_spheres_; }
    // Starts the volume and the reflection captures over (after the renderer's warm-up frames,
    // which trace every model at its origin): the atlas is cleared at the next update.
    void restart();

    // What every lit pass binds: b5 lighting(), t13 reflection_cubes(), t15 atlas().
    const UniformRing::Allocation& lighting() const { return lighting_alloc_; }
    rhi::TextureHandle atlas() const { return atlas_.valid() ? atlas_ : dummy_atlas_; }
    rhi::TextureHandle reflection_cubes() const { return cubes_.valid() ? cubes_ : dummy_cubes_; }
    bool has_work() const { return volume_ready_ || !reflection_.empty(); }

    // ---- Lightmap bake (Phase 10b; README "Baked lightmaps") ------------------------------------
    // One batch of a bake: paths from `texel_count` texels (3 float4 each, LightmapBake.h Texel)
    // starting at `first_texel`, `samples` per texel, added to `sums` (3 float4 per texel). Records
    // the top-level structure of the last prepared frame's static instances, then bakeLightmap.
    // Bake time only (immediate command lists; the caller waited for the GPU).
    struct BakeBatch {
        rhi::BufferHandle texels, sums;
        std::uint32_t first_texel = 0, texel_count = 0;
        std::uint32_t first_sample = 0, samples = 1, bounces = 3;
        bool full = false;
        bool probe_tail = true;  // the volume's irradiance after the last bounce (when it is on)
        rhi::TextureHandle sky_cube;
        float sky_scale = 1.0f;
        std::uint32_t light_count = 0;
    };
    bool record_bake(rhi::CommandList& cmd, UniformRing& uniforms, const UniformRing::Allocation& frame,
                     const BakeBatch& batch);
    // The volume's current state (its atlas, read back; blocks) for a bake.
    bool read_volume(lightmap::BakedProbes& out);
    // The reflection probes' cubes (every probe captured; blocks) for a bake. `read` reads one layer
    // of a 2D array view (a mip of the cube array) as float4 texels (LightmapDenoiser::read_page).
    using ReadLayer = std::function<bool(rhi::TextureHandle view, std::uint32_t size, std::uint32_t layer,
                                         std::vector<glm::vec4>& out)>;
    bool read_reflections(lightmap::BakedReflections& out, const ReadLayer& read);
    bool volume_ready() const { return volume_ready_; }
    // Sweeps of the slowest volume.
    std::uint64_t volume_sweeps() const;
    std::uint32_t volume_count() const { return volume_ready_ ? static_cast<std::uint32_t>(volumes_.size()) : 0u; }
    // Volumes that follow (README "Light probes", "Volumes that follow"): a counter of their moves
    // (the ray tracing scene's vegetation is chosen again around them), and the current probe extent of
    // each (min, max; up to out.size()); returns how many follow.
    std::uint64_t follow_serial() const { return follow_serial_; }
    std::uint32_t following_boxes(std::span<glm::vec3> mins, std::span<glm::vec3> maxs) const;
    // Volume i's grid this frame (commit order) and its scroll (anchor mod counts); for tests.
    probes::GridLayout volume_grid(std::uint32_t i) const { return i < volumes_.size() ? volumes_[i].grid : probes::GridLayout{}; }
    glm::uvec3 volume_scroll(std::uint32_t i) const {
        return i < volumes_.size() && volumes_[i].follows ? probes::scroll_of(volumes_[i].anchor, volumes_[i].grid.counts)
                                                          : glm::uvec3(0u);
    }
    const Statistics& statistics() const { return stats_; }

private:
    struct ReflectionState {
        probes::ReflectionProbeDesc desc;
        glm::vec3 position{0.0f};
        std::uint32_t source = 0;      // index in the commit's list (control serials)
        std::uint32_t serial = 0;      // last capture request seen
        bool captured = false;
        bool pending = true;
        std::array<rhi::TextureHandle, kReflectionMips> views{};  // 6 layers of mip m, 2D array
    };
    // One irradiance volume (README "Light probes", "Several volumes"): its probes sit in the shared
    // atlas from `base`; each is updated every frame with its own budget and schedule.
    struct Volume {
        probes::LightProbeVolumeDesc desc;
        glm::vec3 center{0.0f};
        bool automatic = false;      // the static geometry's bounds (first frame)
        probes::GridLayout grid;
        std::uint32_t base = 0;      // first probe in the atlas
        std::uint32_t budget = 0;    // probes per frame before the update-rate scale
        probes::UpdateSchedule schedule;
        std::uint64_t updates_done = 0;   // probe updates since it started (sweeps = / count)
        std::uint64_t relearn_until = 0;  // updates_done below this: no hysteresis
        // A volume that follows the camera or an entity (README "Light probes", "Volumes that
        // follow"): its probe (0, 0, 0) at lattice cell `anchor` (grid.origin = anchor x spacing),
        // slots scrolled by anchor mod counts; layers that entered and still wait for their first
        // update (lattice slabs, oldest first, `pending_done` of their probes updated).
        bool follows = false;
        std::uint32_t source = 0;  // place among the scene's volumes (ProbeControl::follow_target)
        glm::ivec3 anchor{0};
        static constexpr std::uint32_t kMaxPending = 6;
        std::array<probes::Slab, kMaxPending> pending{};
        std::array<std::uint32_t, kMaxPending> pending_done{};
        std::uint32_t pending_count = 0;
        // This frame: up to two updates (layers that entered, then the round robin), each a trace and a
        // blend, after the resets of the layers that entered.
        struct Update {
            probes::UpdateRange range;
            UniformRing::Allocation trace, blend;
        };
        std::array<Update, 2> updates{};
        std::uint32_t update_count = 0;
        std::array<UniformRing::Allocation, 3> resets{};
        std::array<std::uint32_t, 3> reset_probes{};
        std::uint32_t reset_count = 0;
        UniformRing::Allocation lighting;
        bool trace_this_frame = false;
    };
    // Moves a following volume toward `target`: its new anchor, the resets of the layers that entered
    // (pushed as this frame's uniforms) and their pending slabs.
    void follow(Volume& v, const glm::vec3& target, UniformRing& uniforms);
    // Grids of every volume (an automatic one from the static bounds) and the shared atlas.
    bool configure_volumes(const glm::vec3* static_min, const glm::vec3* static_max);
    bool configure_grids();
    std::uint32_t total_probes() const;
    const probes::LightProbeVolumeDesc& primary_desc() const;
    gpu::ProbeVolume gpu_volume(const Volume& v, bool on, float intensity_scale) const;
    bool create_reflections(const RenderLightProbes& probes, const lightmap::BakedReflections* baked);
    void warm_up();  // every probe pass once on a tiny scene (init)
    void destroy_volume();
    void destroy_reflections();
    void record_capture_step(rhi::CommandList& cmd, std::uint32_t timing_slot);

    rhi::Device* device_ = nullptr;
    const IblShared* ibl_ = nullptr;
    bool supported_ = false;
    RayTracedScene scene_;
    rhi::ComputePipelineHandle trace_pipeline_, capture_pipeline_, blend_pipeline_, clear_pipeline_, reset_pipeline_, gather_pipeline_,
        bake_pipeline_;
    rhi::GraphicsPipelineHandle debug_pipeline_;
    rhi::SamplerHandle linear_clamp_;
    rhi::TextureHandle dummy_atlas_, dummy_cubes_;

    // Volumes (commit order; volumes_[0] is the scene's first).
    std::vector<Volume> volumes_;
    std::array<std::uint32_t, gpu::kMaxProbeVolumes> blend_order_{};
    bool volume_requested_ = false;
    bool volume_auto_ = false;       // some volume waits for the static bounds
    bool volume_ready_ = false;      // atlas and ray buffer exist
    bool atlas_cleared_ = false;
    const lightmap::BakedProbes* baked_ = nullptr;  // commit()'s
    bool frozen_ = false;                            // the atlas is a bake's: no updates
    std::uint32_t frozen_capture_delay_ = 0;         // frames before a frozen volume's captures
    probes::AtlasLayout atlas_layout_;
    rhi::TextureHandle atlas_;
    rhi::BufferHandle rays_;
    std::uint32_t ray_capacity_probes_ = 0;  // probes the ray buffer holds per update (the largest volume's)
    std::uint32_t relight_serial_ = 0;
    std::uint32_t changed_serial_ = 0;  // ProbeControl::changed_serial last seen
    std::uint32_t rng_ = 0x9E3779B9u;

    // Reflection probes.
    std::vector<ReflectionState> reflection_;  // blend order (cube index)
    rhi::TextureHandle cubes_, capture_cube_, capture_view_;
    std::uint32_t capture_probe_ = ~0u;  // probe being captured
    std::uint32_t capture_step_ = 0;
    std::uint32_t capture_serial_ = 0;
    glm::vec3 captured_sun_dir_{0.0f};
    glm::vec3 captured_sun_color_{0.0f};
    // Baked cubes to copy into cubes_ in the next probe pass (no ray tracing; Upload buffer, one
    // 256-byte-aligned image per mip, probe and face).
    rhi::BufferHandle reflection_upload_;
    bool reflection_upload_pending_ = false;

    // This frame.
    UniformRing* uniforms_ = nullptr;
    UniformRing::Allocation frame_alloc_, lighting_alloc_;
    gpu::ProbeLightingData lighting_data_{};
    bool trace_this_frame_ = false;  // some volume traces
    bool reset_this_frame_ = false;  // some following volume resets entering layers
    std::uint64_t follow_serial_ = 0;  // moves of following volumes since the commit
    bool capture_this_frame_ = false;
    bool show_spheres_ = false;
    int sphere_mode_ = 0;
    std::uint32_t frame_index_ = 0;
    rhi::TextureHandle sky_cube_;
    gpu::ProbeTraceParams trace_params_{};
    std::vector<RayTracedScene::Instance> instances_;
    Statistics stats_;
};

}  // namespace engine
