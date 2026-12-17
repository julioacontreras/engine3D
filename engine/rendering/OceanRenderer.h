#pragma once

// The ocean's GPU side (Phase 9b; README "Ocean"): owned by the Renderer, which calls it from
// the frame data and the passes.
//
//   Load time (init): pipelines, the grid index buffer, the node ring, the FFT and foam
//     buffers, the displacement textures (three, rotated per frame so a frame never writes
//     what an earlier frame in flight still reads) and derivative textures (two), and the
//     procedural foam texture (ocean_textures.slang). Nothing is created later.
//   Per frame:
//     set()                 the RenderWorld's ocean (enabled, waves, look, time)
//     prepare()             CPU selection of the camera-centred CDLOD nodes, frustum culling,
//                           this frame's uniforms (a few hundred nodes, no allocation)
//     record_simulation()   local detail first (OceanRendererLocal.cpp, ocean_local.slang: the
//                           wake simulation, the water depth from the terrain, the caustics of
//                           last frame's waves), then the GPU waves: FFT (or Gerstner) into the
//                           displacement and derivative arrays of the three cascades, foam
//                           accumulation, mips
//     record_refraction()   after the opaque forward pass: half-resolution copy of the scene
//                           color and view depth (what is behind the water)
//     record_draw()         the surface, inside the Renderer's "Ocean" render pass (color
//                           blended over the scene, depth written, motion and SSR inputs)

#include <array>
#include <cstdint>
#include <span>

#include <glm/glm.hpp>

#include "rendering/DrawCulling.h"
#include "rendering/RenderWorld.h"
#include "rendering/ShaderHotReload.h"
#include "rendering/UniformRing.h"
#include "rendering/rhi/Device.h"
#include "simulation/OceanSpectrum.h"

namespace engine {

class OceanRenderer {
public:
    struct Formats {
        rhi::Format hdr = rhi::Format::RGBA16Float;
        rhi::Format motion = rhi::Format::RG16Float;
        rhi::Format depth = rhi::Format::D32Float;
        rhi::Format ssr_normal = rhi::Format::RG16Float;
        rhi::Format ssr_reflection = rhi::Format::RGBA8Unorm;
    };
    // The lighting inputs of the surface (as the scene's forward draws).
    struct LightingBindings {
        rhi::TextureHandle irradiance, prefiltered, brdf_lut, shadow_map, ssao, ssao_depth, fog, contact;
        rhi::TextureHandle cloud_shadow;  // t14 (README "Volumetric clouds")
        rhi::SamplerHandle linear_clamp, shadow, data;
        // Light probes (README "Light probes"): b5 the probe lighting data, t19 the volume's atlas.
        UniformRing::Allocation probes;
        rhi::TextureHandle probe_atlas;
    };
    struct FrameInputs {
        std::uint32_t frame_index = 0;  // ring region (frame in flight)
        glm::vec3 camera{0.0f};
        FrustumPlanes planes{};         // main view, unjittered
        bool frustum_culling = true;
        bool reset_history = false;     // no previous camera (first frame, scene switch)
        std::uint32_t refraction_width = 1, refraction_height = 1;
        float dt = 1.0f / 60.0f;        // frame time (s): set by prepare() from the wave clock
        // The terrain's heights (shore waves, breaking, shallow water): invalid = none.
        rhi::TextureHandle terrain_heights;
        glm::vec3 terrain_origin{0.0f};  // world position of the heights' local (0, 0, 0)
        float terrain_spacing = 1.0f;    // m between samples
        std::uint32_t terrain_samples = 0;
    };

    // Local detail (ocean_local.slang): grids of kLocalSize texels around the camera.
    static constexpr std::uint32_t kLocalSize = 256;
    static constexpr float kWakeTexel = 0.25f;   // 64 m of wakes
    static constexpr float kShoreTexel = 4.0f;   // 1 km of water depth
    // Sources pushing the wakes: the nearest ones to the camera inside the wake grid (the rest
    // are too far for their ripples to show).
    static constexpr std::uint32_t kMaxWakeSources = 64;

    static constexpr std::uint32_t kMaxNodes = 2048;
    static constexpr std::uint32_t kDisplacementRing = 3;
    static constexpr std::uint32_t kFoamTextureSize = 512;
    static constexpr rhi::Format kRefractionColorFormat = rhi::Format::RG11B10Float;
    static constexpr rhi::Format kRefractionDepthFormat = rhi::Format::R32Float;

    // OceanSimParams (include/ocean_spectrum.slang) and OceanLocalParams (ocean_local.slang):
    // the terrain water (WaterRenderer) runs the same kernels with its own waves and wakes.
    struct SimParamsGpu {
        glm::vec4 spectrum, wind, sizes, band_min, band_max, time, foam, foam_threshold, foam_gain;
        glm::uvec4 counts;
        glm::vec4 gerstner[ocean::kCascades * ocean::kGerstnerWaves * 2];
    };
    struct LocalParamsGpu {
        glm::vec4 wake_origin;
        glm::ivec4 wake_shift;
        glm::vec4 wake_params;
        glm::vec4 shore_origin;
        glm::vec4 terrain;
        glm::vec4 terrain_size;
        glm::vec4 caustics;
        glm::vec4 sources[kMaxWakeSources * 2];  // xyz velocity: relative to the water
        glm::vec4 flow_field;   // terrain water: xy flow texture corner (world xz), z 1 / texel, w 1 = current
        glm::vec4 flow_size;    // x max speed (m/s), y vortex count, zw 1 / texture size
        glm::vec4 vortex_time;  // x time (s), y the churn's decay per frame
        glm::vec4 vortex[16];   // x z centre, circulation, core radius
    };
    using GerstnerTable = std::array<std::array<ocean::GerstnerWave, ocean::kGerstnerWaves>, ocean::kCascades>;
    // This frame's simulation parameters: the waves at `wrapped_time` (s, within
    // ocean::kRepeatSeconds), foam decaying over `dt` (reset: cleared), written to texture `current`.
    static SimParamsGpu sim_params(const ocean::SpectrumParams& spectrum, const ocean::FoamThresholds& foam,
                                   const GerstnerTable& gerstner, double wrapped_time, double dt, bool reset,
                                   std::uint32_t current);
    // The wake sources of `wakes` inside the square [corner, corner + extent] (x, z), the
    // nearest to `camera` first, into p.sources; returns how many (at most kMaxWakeSources).
    // No allocation (a partial selection over a fixed array).
    static std::uint32_t pick_wake_sources(std::span<const RenderOceanWake> wakes, glm::vec3 camera, glm::vec2 corner,
                                           float extent, float min_radius, LocalParamsGpu& p);
    // Wave equation constants of the wake grid (shared with the terrain water).
    static glm::vec4 wake_params(float dt, float strength);
    // The propeller churn's decay per frame (it fades faster than the hull's foam).
    static float wake_churn_decay(float dt);

    OceanRenderer() = default;
    OceanRenderer(const OceanRenderer&) = delete;
    OceanRenderer& operator=(const OceanRenderer&) = delete;

    bool init(rhi::Device& device, PipelineRegistry& pipelines, const Formats& formats);
    void shutdown(rhi::Device& device);

    // This frame's ocean (RenderWorld::ocean). Cheap; recomputes the spectrum's derived
    // tables only when the waves changed.
    void set(const RenderOcean& ocean);
    bool active() const { return enabled_; }
    bool camera_underwater() const { return enabled_ && ocean_.camera_underwater; }
    // The surface or the underwater view will be drawn this frame (after prepare()): it needs
    // the refraction source.
    bool needs_refraction() const { return enabled_ && (visible_ > 0 || ocean_.camera_underwater); }
    // The procedural foam texture (RGBA8 with mips, made at init): the terrain water uses it too.
    rhi::TextureHandle foam_texture() const { return foam_texture_; }

    // Node selection, culling and this frame's uniforms. Call after the frame's UniformRing
    // begin_frame (and after set()).
    void prepare(UniformRing& uniforms, const FrameInputs& in);
    // The waves timed with `timing_slot`; the local detail after them with `local_slot`.
    void record_simulation(rhi::CommandList& cmd, std::uint32_t timing_slot, std::uint32_t local_slot = rhi::kNoTiming);
    // A render pass of its own into `color_out` / `depth_out` (half resolution).
    void record_refraction(rhi::CommandList& cmd, const UniformRing::Allocation& frame, rhi::TextureHandle hdr,
                           rhi::TextureHandle depth, rhi::TextureHandle color_out, rhi::TextureHandle depth_out,
                           rhi::SamplerHandle linear_clamp);
    // Inside the Renderer's "Ocean" pass (targets: hdr, motion [, SSR normals, SSR inputs], depth).
    void record_draw(rhi::CommandList& cmd, const UniformRing::Allocation& frame, const LightingBindings& lighting,
                     rhi::TextureHandle refraction_color, rhi::TextureHandle refraction_depth, bool ssr);

    std::uint32_t selected_nodes() const { return selected_; }
    std::uint32_t visible_nodes() const { return visible_; }
    std::uint64_t gpu_bytes() const { return gpu_bytes_; }
    float significant_wave_height() const { return wave_height_; }
    // This frame's displacement array (layer c = cascade c; rgb dx, dy, dz, a foam), in
    // ShaderRead state after record_simulation. For tests and debugging.
    rhi::TextureHandle displacement_texture() const { return displacement_[current_]; }
    // Local detail textures (ShaderRead after record_simulation): wake state (r height, g last
    // height, b foam), water depth (r depth, gb gradient, a depth), caustics (r, g at two depths).
    rhi::TextureHandle wake_texture() const { return wake_[wake_current_]; }
    rhi::TextureHandle depth_texture() const { return shore_; }
    rhi::TextureHandle caustics_texture() const { return caustics_; }
    std::uint32_t wake_sources() const { return wake_source_count_; }

private:
    struct NodeGpu {
        glm::vec4 rect;
        glm::vec4 morph;
    };
    void update_waves();
    void select_nodes(const FrameInputs& in, float lod, float node0);
    // OceanRendererLocal.cpp.
    bool init_local(rhi::Device& device, PipelineRegistry& pipelines);
    void shutdown_local(rhi::Device& device);
    rhi::BufferHandle initialize_local(rhi::CommandList& cmd);  // load time: defined contents (destroy the buffer after the submit)
    struct LocalUniforms {
        glm::vec4 wake{0.0f}, shore_frame{0.0f}, shore_wave{0.0f}, caustics{0.0f}, shafts{0.0f};
    };
    LocalUniforms prepare_local(UniformRing& uniforms, const FrameInputs& in);
    void record_local(rhi::CommandList& cmd, std::uint32_t timing_slot);

    rhi::Device* device_ = nullptr;
    rhi::GraphicsPipelineHandle draw_pipeline_, draw_ssr_pipeline_, refraction_pipeline_;
    // Under water: [targets 2 or 4][multiply, add].
    std::array<std::array<rhi::GraphicsPipelineHandle, 2>, 2> underwater_pipelines_{};
    rhi::ComputePipelineHandle rows_pipeline_, columns_pipeline_, gerstner_pipeline_, foam_pipeline_;
    rhi::BufferHandle grid_indices_, fft_buffer_, foam_buffer_;
    std::uint32_t grid_index_count_ = 0;
    std::array<rhi::TextureHandle, kDisplacementRing> displacement_{}, displacement_mip0_{};
    std::array<rhi::TextureHandle, 2> derivatives_{}, derivatives_mip0_{};
    rhi::TextureHandle foam_texture_;
    rhi::SamplerHandle ocean_sampler_;
    UniformRing node_ring_;
    std::uint64_t gpu_bytes_ = 0;

    // The ocean.
    RenderOcean ocean_;
    bool enabled_ = false;
    bool have_waves_ = false;
    ocean::WaveDesc waves_;
    ocean::SpectrumParams spectrum_;
    ocean::SlopeVarianceTable variance_;
    ocean::FoamThresholds foam_;
    float foam_amount_ = 0.5f;
    GerstnerTable gerstner_{};
    float wave_height_ = 0.0f;
    std::uint64_t generation_ = ~0ull;

    // Simulation state.
    std::uint64_t sim_frame_ = 0;       // simulations run (rotates the textures)
    std::uint32_t current_ = 0;         // displacement_ index written by this frame's simulation
    std::uint32_t previous_ = 0;        // last frame's (== current_ after a reset)
    double last_time_ = 0.0;
    bool foam_reset_ = true;

    // Local detail (OceanRendererLocal.cpp).
    rhi::ComputePipelineHandle wake_pipeline_, shore_pipeline_, caustics_pipeline_;
    std::array<rhi::TextureHandle, 2> wake_{};
    rhi::TextureHandle shore_, caustics_, caustics_mip0_, dummy_heights_;
    rhi::SamplerHandle local_clamp_;
    std::uint32_t wake_current_ = 0;
    bool wake_reset_ = true;
    bool have_wake_origin_ = false;
    std::int64_t wake_origin_x_ = 0, wake_origin_z_ = 0;    // texel coordinates of the grid's corner
    std::int64_t shore_origin_x_ = 0, shore_origin_z_ = 0;
    bool shore_due_ = true;                                  // recompute the depth this frame
    std::uint64_t shore_terrain_id_ = ~0ull;                 // terrain the depth was computed from
    float shore_sea_level_ = 0.0f;
    rhi::TextureHandle terrain_heights_;
    std::uint32_t wake_source_count_ = 0;
    UniformRing::Allocation local_alloc_;

    // This frame.
    UniformRing::Allocation nodes_alloc_, sim_alloc_, uniforms_alloc_;
    std::uint32_t selected_ = 0, visible_ = 0;
    glm::vec4 previous_camera_{0.0f};
    bool have_previous_ = false;
};

}  // namespace engine
