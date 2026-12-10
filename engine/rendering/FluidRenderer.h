#pragma once

// The particle fluid's GPU side (Phase 9d; README "Fluid"): owned by the Renderer, which calls it
// from the scene commit, the frame data and the passes.
//
//   init()        pipelines and the quad index buffer (load time)
//   commit()      the scene's fluid: the particle and grid buffers sized for its pool and domain,
//                 the ground heights, the statistics readback (scene switch only)
//   set()         this frame's work (RenderWorld::fluid)
//   prepare()     reads back the statistics of the frame that last used this frame slot into the
//                 session's FluidFeedback, uploads the collision shapes, spawns, impulses and
//                 drains, finds the fluid's screen rectangle (no allocation)
//   record_simulation()  the solver's compute passes (fluid_simulate.slang)
//   record_depth() / record_thickness() / record_smooth() / record_copy() / record_composite()
//                 the screen-space renderer's passes (fluid_splat, fluid_smooth, fluid_copy,
//                 fluid_composite)

#include <array>
#include <functional>
#include <string_view>
#include <cstdint>

#include <glm/glm.hpp>

#include "rendering/RenderWorld.h"
#include "rendering/ShaderHotReload.h"
#include "rendering/UniformRing.h"
#include "rendering/rhi/Device.h"
#include "simulation/FluidSolver.h"

namespace engine {

class FluidRenderer {
public:
    struct Formats {
        rhi::Format hdr = rhi::Format::RGBA16Float;
        rhi::Format motion = rhi::Format::RG16Float;
        rhi::Format depth = rhi::Format::D32Float;
        rhi::Format ssr_normal = rhi::Format::RG16Float;
        rhi::Format ssr_reflection = rhi::Format::RGBA8Unorm;
        rhi::Format shadow = rhi::Format::D16Unorm;
    };
    struct LightingBindings {
        rhi::TextureHandle irradiance, prefiltered, shadow_map, fog, cloud_shadow;
        rhi::SamplerHandle linear_clamp, shadow;
        // Light probes (README "Light probes", "Probe-lit fluid"): b2 the probe lighting data, t10 the
        // volumes' atlas. Without them (invalid) the water keeps the sky's light.
        UniformRing::Allocation probes;
        rhi::TextureHandle probe_atlas;
    };
    struct FrameInputs {
        std::uint32_t frame_index = 0;     // frame slot (readback and rings)
        glm::mat4 view_proj{1.0f};         // unjittered (screen rectangle)
        glm::vec3 camera{0.0f};
        float proj_y = 1.0f;               // projection[1][1]
        std::uint32_t render_width = 1, render_height = 1;
        float frame_dt = 1.0f / 60.0f;     // this frame's time step (motion vectors)
        bool simulate = true;              // false while the renderer warms up
        bool half_surface = false;         // the surface targets are half the internal size (GraphKey::fluid_half)
        // Sun shadows: the cascades the water casts into (record_shadow).
        bool shadows = false;
        std::array<glm::mat4, 4> cascade_view_proj{};
        std::array<float, 4> cascade_split_far{};     // view depth where each cascade ends
        glm::vec3 sun_direction{0.0f, -1.0f, 0.0f};  // the direction light travels
    };
    struct Stats {
        std::uint32_t count = 0, spray = 0, dropped = 0;
        std::uint32_t passes = 0;  // compute passes recorded for the simulation this frame
        std::uint32_t shapes = 0;  // collision shapes this frame
    };

    // Targets of the screen-space passes (the render graph's transients).
    static constexpr rhi::Format kDepthFormat = rhi::Format::R32Float;       // linear view depth, 0 = none
    static constexpr rhi::Format kMotionFormat = rhi::Format::RG16Float;     // nearest particle's motion
    static constexpr rhi::Format kZBufferFormat = rhi::Format::D32Float;     // the splat pass's own depth
    static constexpr rhi::Format kThicknessFormat = rhi::Format::RG16Float;  // thickness, foam (half res)
    static constexpr rhi::Format kCopyColorFormat = rhi::Format::RG11B10Float;
    static constexpr rhi::Format kCopyDepthFormat = rhi::Format::R32Float;
    static constexpr std::uint32_t kStatsBytes = 1280;  // per frame slot (kStateSize uints), then the water columns

    FluidRenderer() = default;
    FluidRenderer(const FluidRenderer&) = delete;
    FluidRenderer& operator=(const FluidRenderer&) = delete;

    bool init(rhi::Device& device, PipelineRegistry& pipelines, const Formats& formats);
    void shutdown(rhi::Device& device);

    // Scene commit: (re)creates the pool for the scene's fluid, or releases it.
    void commit(const RenderFluidAsset& asset);
    // The committed scene has a fluid: its passes are in the frame graph.
    bool active() const { return committed_; }
    void set(const RenderFluid& fluid);
    void prepare(UniformRing& uniforms, const FrameInputs& in);
    // Something to draw this frame (particles exist and the domain is on screen).
    bool visible() const { return committed_ && visible_; }
    // The committed scene asks for the half-resolution surface (FluidLook::half_resolution).
    // Pools of kHalfSurfaceParticles and more get it by default (overlay "full" or
    // ENGINE_FLUID_HALF_RES=0 still force the full resolution).
    static constexpr std::uint32_t kHalfSurfaceParticles = 98304;
    bool half_resolution_requested() const {
        return committed_ && (desc_.look.half_resolution || capacity_ >= kHalfSurfaceParticles);
    }

    // `start_slot`: a timing slot for the first pass, so `timing_slot` (the last pass) measures
    // the simulation alone (Metal's pass times are exclusive: from the previous timed pass's end).
    void record_simulation(rhi::CommandList& cmd, std::uint32_t timing_slot, std::uint32_t start_slot = rhi::kNoTiming);
    // Inside shadow cascade `cascade`'s render pass: the water particles (not the spray) as
    // discs facing the sun, covering a share kShadowOpacity of the texels (a lighter shadow
    // than a solid's once filtered).
    static constexpr float kShadowOpacity = 0.5f;
    void record_shadow(rhi::CommandList& cmd, std::uint32_t cascade, float depth_bias, float slope_bias);
    void record_depth(rhi::CommandList& cmd, const UniformRing::Allocation& frame, rhi::TextureHandle scene_depth,
                      rhi::TextureHandle depth_out, rhi::TextureHandle motion_out, rhi::TextureHandle zbuffer);
    void record_thickness(rhi::CommandList& cmd, const UniformRing::Allocation& frame, rhi::TextureHandle scene_depth,
                          rhi::TextureHandle thickness_out);
    // One direction of the separable filter (0 = x, 1 = y).
    void record_smooth(rhi::CommandList& cmd, std::uint32_t direction, rhi::TextureHandle in, rhi::TextureHandle out,
                       std::uint32_t timing_slot);
    void record_copy(rhi::CommandList& cmd, rhi::TextureHandle hdr, rhi::TextureHandle depth,
                     rhi::TextureHandle color_out, rhi::TextureHandle depth_out);
    // A render pass of its own: the surface and the spray over hdr / motion / depth (and the SSR
    // inputs when `ssr_normal` is valid).
    void record_composite(rhi::CommandList& cmd, const UniformRing::Allocation& frame, const LightingBindings& lighting,
                          rhi::TextureHandle hdr, rhi::TextureHandle motion, rhi::TextureHandle depth,
                          rhi::TextureHandle ssr_normal, rhi::TextureHandle ssr_reflection,
                          rhi::TextureHandle smoothed, rhi::TextureHandle thickness, rhi::TextureHandle particle_motion,
                          rhi::TextureHandle copy_color, rhi::TextureHandle copy_depth, std::uint32_t timing_slot);

    const Stats& stats() const { return stats_; }
    std::uint64_t gpu_bytes() const { return gpu_bytes_; }
    std::uint32_t capacity() const { return capacity_; }
    const fluid::GridLayout& grid() const { return grid_; }

    // For tests (tests/simulation/FluidGpuTests.cpp): the particle array the last simulation
    // wrote (float4 index into the work buffer) and the buffers.
    rhi::BufferHandle work_buffer() const { return work_; }
    rhi::BufferHandle grid_buffer() const { return grid_buffer_; }
    std::uint32_t current_array_offset() const { return array_offset(current_); }
    // Copies the live count and every particle (position, foam, velocity, density: 8 floats
    // after a 4-uint header) into `readback` (Storage, Readback memory, export_bytes() long).
    // Outside the frame loop (tests).
    void record_export(rhi::CommandList& cmd, rhi::BufferHandle readback);
    std::size_t export_bytes() const { return 16u + std::size_t{capacity_} * 32u; }
    // Benchmarks (tests/simulation/FluidGpuTests.cpp "[fluid-bench]"): called after each compute
    // pass of the simulation with its label, to submit and time the passes one by one.
    std::function<void(std::string_view)> pass_hook;

private:
    struct SimParams;
    std::uint32_t array_offset(std::uint32_t a) const { return a * 3u * capacity_; }
    void release_pool();
    void fill_base(SimParams& p) const;
    void compute_pass(rhi::CommandList& cmd, std::string_view label, rhi::ComputePipelineHandle pipeline,
                      const UniformRing::Allocation& params, std::uint32_t groups, bool indirect,
                      std::uint32_t timing_slot = rhi::kNoTiming);
    bool draw_ready() const;
    glm::ivec4 surface_rect() const;  // rect_ in surface pixels

    rhi::Device* device_ = nullptr;
    std::uint32_t frames_in_flight_ = 1;
    bool draw_enabled_ = true, sim_enabled_ = true;  // ENGINE_FLUID_DRAW / ENGINE_FLUID_SIM = 0
    bool aniso_enabled_ = true, cull_interior_ = true;  // ENGINE_FLUID_ANISOTROPIC / ENGINE_FLUID_CULL_INTERIOR = 0
    // Pipelines (owned by the registry).
    rhi::ComputePipelineHandle begin_, spawn_args_, spawn_, predict_, scan_blocks_, scan_sums_, scan_add_, reorder_,
        count_, neighbours_, lambda_, delta_, vorticity_, finish_, stats_pipeline_, columns_pipeline_, export_, smooth_,
        occupancy_pipeline_;
    rhi::GraphicsPipelineHandle depth_pipeline_, thickness_pipeline_, copy_pipeline_, shadow_pipeline_;
    std::array<UniformRing::Allocation, 4> shadow_allocs_{};  // this frame, per cascade (none = no shadow)
    std::array<rhi::GraphicsPipelineHandle, 2> composite_pipeline_{}, spray_pipeline_{};  // [ssr]
    rhi::BufferHandle quad_indices_;
    rhi::TextureHandle dummy_ground_;
    UniformRing params_ring_, input_ring_;

    // The committed fluid's pool.
    bool committed_ = false;
    fluid::FluidDesc desc_;
    glm::vec3 origin_{0.0f};
    fluid::GridLayout grid_;
    fluid::RestLattice rest_;
    std::uint32_t capacity_ = 0;
    rhi::BufferHandle work_, grid_buffer_, stats_buffer_;
    rhi::TextureHandle ground_;
    float ground_spacing_ = 0.0f;
    glm::vec2 ground_origin_{0.0f};
    std::uint32_t ground_samples_ = 0;
    std::uint64_t gpu_bytes_ = 0;
    std::uint32_t current_ = 0;  // particle array holding the latest state (0 or 1)
    std::uint32_t grid_count_ = 0, grid_start_ = 0, grid_sums_ = 0, grid_rank_ = 0;  // uint offsets
    std::uint32_t grid_nbr_ = 0, grid_nbr_count_ = 0;
    std::uint32_t grid_columns_ = 0, columns_ = 0, stats_stride_ = 0;
    std::uint32_t occupancy_k_ = 1, occupancy_ = 0;  // buoyancy readback: blocks of k^3 cells, how many
    glm::uvec3 occupancy_dims_{0u};  // water columns: uint offset, count; bytes per slot

    // This frame.
    RenderFluid fluid_;
    bool have_frame_ = false;
    std::uint64_t generation_ = ~0ull;
    bool clear_pending_ = false;
    bool visible_ = false;
    std::uint32_t frame_index_ = 0;
    float frame_dt_ = 1.0f / 60.0f;
    bool simulate_ = true;
    glm::ivec4 rect_{0};  // fluid's screen rectangle in internal pixels (x0, y0, x1, y1)
    std::uint32_t render_width_ = 1, render_height_ = 1;
    std::uint32_t surface_scale_ = 1, surface_width_ = 1, surface_height_ = 1;  // surface targets
    float proj_y_ = 1.0f;
    UniformRing::Allocation input_alloc_, draw_alloc_;
    std::uint32_t shapes_ = 0, impulses_ = 0, drains_ = 0;
    std::array<std::uint8_t, fluid::kMaxShapes> shape_index_{};  // the frame's shapes that reach the domain
    std::uint32_t shape_offset_ = 0, impulse_offset_ = 0, drain_offset_ = 0;
    // Spawns grouped per step: batch offset (float4 index) and counts.
    std::array<std::uint32_t, fluid::kMaxStepsPerFrame> step_batch_offset_{}, step_batches_{}, step_particles_{};
    // What each frame slot's statistics belong to.
    struct SlotInfo {
        bool valid = false;
        std::uint64_t generation = 0;
        std::uint32_t bodies = 0;
        std::array<std::uint32_t, fluid::kMaxShapes> ids{};
        std::array<std::uint8_t, fluid::kMaxShapes> slot{};  // shape index of each dynamic body
    };
    std::array<SlotInfo, rhi::kMaxFramesInFlight> slots_{};
    Stats stats_;
};

}  // namespace engine
