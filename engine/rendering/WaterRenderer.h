#pragma once

// The terrain water's GPU side (README "Terrain water"): lakes, reservoirs and rivers of the
// shallow-water simulation (simulation/ShallowWater.h), owned by the Renderer, which calls it
// from the frame data and the passes, next to the ocean (both may be in one scene).
//
//   Load time (init): pipelines (water.slang, water_simulate.slang, and the ocean's FFT and local
//     kernels, run on the water's own textures), the node grid, the FFT, wave and wake textures.
//   Water start (set() with a new generation or grid size; a scene load, not the frame loop):
//     the grid textures (raw bed and depth, flow, the surface with its mips, the foam buffers, the
//     wetness buffer the terrain reads), filled with the whole grid at once, and the upload ring.
//   Per frame:
//     set()                the RenderWorld's water (spans valid until the next simulation step)
//     prepare()            when the simulation stepped: packs a window of the grid around the
//                          camera and a band of rows that sweeps the rest (half the floats as
//                          halves) into the upload ring, and keeps a coarse map of where the
//                          water is (culling); then the camera-centred CDLOD nodes over the wet
//                          part of the rectangle, and this frame's uniforms. No allocation.
//     record_simulation()  the upload, the surface (dry texels next to water continue its level)
//                          and its mips, the carried foam, the wind waves (the ocean's FFT with
//                          the water's short fetch), the wakes and the caustics
//     record_refraction()  as the ocean's, when there is no ocean to make it
//     record_draw()        the surface (and the underwater view), inside the Renderer's "Water"
//                          render pass

#include <array>
#include <cstdint>
#include <span>
#include <vector>

#include <glm/glm.hpp>

#include "rendering/DrawCulling.h"
#include "rendering/OceanRenderer.h"
#include "rendering/RenderWorld.h"
#include "rendering/ShaderHotReload.h"
#include "rendering/UniformRing.h"
#include "rendering/rhi/Device.h"
#include "simulation/OceanSpectrum.h"

namespace engine {

class WaterRenderer {
public:
    using Formats = OceanRenderer::Formats;
    using LightingBindings = OceanRenderer::LightingBindings;
    struct FrameInputs {
        std::uint32_t frame_index = 0;  // ring region (frame in flight)
        glm::vec3 camera{0.0f};
        FrustumPlanes planes{};         // main view, unjittered
        bool frustum_culling = true;
        bool reset_history = false;     // no previous camera (first frame, scene switch)
        std::uint32_t refraction_width = 1, refraction_height = 1;
        int render_quality = 1;         // RenderQuality (0 low, 1 medium, 2 high): caps the water's own
    };
    // What the terrain needs to darken the ground the water left (terrain.slang): the wetness
    // buffer (a float per texel, row-major) and where it lies.
    struct Wetness {
        rhi::BufferHandle buffer;             // invalid: no water
        glm::vec4 rect{0.0f};                 // xy world xz of texel (0, 0)'s corner, z 1 / texel size, w strength
        glm::uvec4 size{0u};                  // x, y texels
    };
    struct Stats {
        std::uint32_t selected_nodes = 0, visible_nodes = 0;
        std::uint32_t uploaded_texels = 0;    // this frame
        double pack_ms = 0.0;                 // CPU time packing the upload this frame
        std::uint32_t texture_width = 0, texture_height = 0, downsample = 1;
        std::uint32_t wake_sources = 0;
    };

    static constexpr std::uint32_t kMaxNodes = 2048;
    static constexpr std::uint32_t kMaxTextureSize = 2048;  // grid texels per side on the GPU (larger grids average)
    static constexpr std::uint32_t kSurfaceMips = 8;
    static constexpr std::uint32_t kBlock = 16;              // texels per side of a culling block
    static constexpr std::uint32_t kLocalSize = OceanRenderer::kLocalSize;
    static constexpr float kWakeTexel = OceanRenderer::kWakeTexel;
    static constexpr std::uint32_t kMaxWakeSources = OceanRenderer::kMaxWakeSources;

    WaterRenderer() = default;
    WaterRenderer(const WaterRenderer&) = delete;
    WaterRenderer& operator=(const WaterRenderer&) = delete;

    // `foam_texture`: the ocean's procedural foam texture (OceanRenderer::foam_texture()).
    bool init(rhi::Device& device, PipelineRegistry& pipelines, const Formats& formats, rhi::TextureHandle foam_texture);
    void shutdown(rhi::Device& device);

    // This frame's water (RenderWorld::water). A new generation or grid size creates the grid
    // textures (and fills them with the whole grid): water start, not steady state.
    void set(const RenderWater& water);
    bool active() const { return enabled_; }
    bool camera_underwater() const { return enabled_ && water_.camera_underwater; }
    bool needs_refraction() const { return enabled_ && (stats_.visible_nodes > 0 || water_.camera_underwater); }

    void prepare(UniformRing& uniforms, const FrameInputs& in);
    void record_simulation(rhi::CommandList& cmd, std::uint32_t timing_slot);
    void record_refraction(rhi::CommandList& cmd, const UniformRing::Allocation& frame, rhi::TextureHandle hdr,
                           rhi::TextureHandle depth, rhi::TextureHandle color_out, rhi::TextureHandle depth_out,
                           rhi::SamplerHandle linear_clamp);
    void record_draw(rhi::CommandList& cmd, const UniformRing::Allocation& frame, const LightingBindings& lighting,
                     rhi::TextureHandle refraction_color, rhi::TextureHandle refraction_depth, bool ssr);

    Wetness wetness() const;
    const Stats& stats() const { return stats_; }
    std::uint64_t gpu_bytes() const { return gpu_bytes_ + grid_bytes_; }
    // For tests: the surface (RGBA32F, mips: x surface x coverage, y coverage, z bed, w depth x
    // coverage) and the flow (RGBA16F: velocity x z, depth, wetness), ShaderRead after
    // record_simulation.
    rhi::TextureHandle surface_texture() const { return surface_; }
    rhi::TextureHandle flow_texture() const { return flow_; }

private:
    struct NodeGpu {
        glm::vec4 rect;
        glm::vec4 morph;
    };
    struct Rect {
        std::uint32_t x = 0, y = 0, w = 0, h = 0;
        bool empty() const { return w == 0 || h == 0; }
    };
    // Coarse map of the water, per block of kBlock x kBlock texels, as a max-pyramid: any water
    // (dilated by a block), lowest and highest surface.
    struct Block {
        float lo = 0.0f, hi = 0.0f;
        bool wet = false;
    };

    void destroy_grid(rhi::Device& device);
    bool create_grid(const RenderWater& w);
    void update_waves();
    // Packs texels [r] of the grid (averaging downsample^2 cells) into `out` (uint4 per texel)
    // and refreshes the blocks they cover.
    void pack(const Rect& r, std::uint32_t* out);
    void rebuild_pyramid();
    const Block& block(std::uint32_t level, std::uint32_t bx, std::uint32_t bz) const;
    void select_nodes(const FrameInputs& in, float lod, float node0, std::uint32_t max_level, float dy);

    rhi::Device* device_ = nullptr;
    // Pipelines (registry-owned).
    rhi::GraphicsPipelineHandle draw_pipeline_, draw_ssr_pipeline_, refraction_pipeline_;
    std::array<std::array<rhi::GraphicsPipelineHandle, 2>, 2> underwater_pipelines_{};
    rhi::ComputePipelineHandle upload_pipeline_, surface_pipeline_, mip_pipeline_, foam_pipeline_;
    rhi::ComputePipelineHandle rows_pipeline_, columns_pipeline_, gerstner_pipeline_;
    rhi::ComputePipelineHandle wake_pipeline_, caustics_pipeline_;
    // Load-time resources.
    rhi::BufferHandle grid_indices_, fft_buffer_, foam_buffer_, dummy_buffer_;
    std::uint32_t grid_index_count_ = 0;
    std::array<rhi::TextureHandle, 2> displacement_{}, displacement_mip0_{}, derivatives_{}, derivatives_mip0_{};
    std::array<rhi::TextureHandle, 2> wake_{};
    rhi::TextureHandle caustics_, caustics_mip0_, foam_texture_;
    rhi::SamplerHandle water_sampler_, clamp_sampler_;
    UniformRing node_ring_;
    std::uint64_t gpu_bytes_ = 0;

    // Grid resources (water start).
    rhi::TextureHandle raw_, flow_, surface_;
    std::array<rhi::TextureHandle, kSurfaceMips> surface_mips_{};
    std::array<rhi::BufferHandle, 2> carried_{};
    rhi::BufferHandle wetness_buffer_;
    UniformRing upload_ring_;
    std::uint64_t grid_bytes_ = 0;
    std::uint32_t tex_w_ = 0, tex_h_ = 0, downsample_ = 1, surface_mip_count_ = 1;
    std::uint32_t grid_x_ = 0, grid_z_ = 0;
    float texel_ = 1.0f;
    std::uint32_t blocks_x_ = 0, blocks_z_ = 0, pyramid_levels_ = 0;
    std::vector<Block> blocks_;                      // all levels, level 0 first
    std::array<std::uint32_t, 16> level_offset_{};  // first block of each level
    std::array<glm::uvec2, 16> level_size_{};

    // The water.
    RenderWater water_;
    bool enabled_ = false;
    bool have_waves_ = false;
    ocean::WaveDesc waves_;
    float foam_amount_ = -1.0f;
    ocean::SpectrumParams spectrum_;
    ocean::SlopeVarianceTable variance_;
    ocean::FoamThresholds foam_;
    float wave_height_ = 0.0f;
    std::uint64_t generation_ = ~0ull;
    std::uint64_t uploaded_revision_ = ~0ull;
    float level_lo_ = 0.0f, level_hi_ = 0.0f;  // the surface's range (all wet texels)

    // Simulation state.
    std::uint64_t sim_frame_ = 0;
    double last_time_ = 0.0;
    bool reset_ = true;            // foam, wakes: start again
    bool surface_full_ = true;     // the next surface pass covers the whole texture
    std::uint32_t band_row_ = 0;   // next row of the sweep
    std::uint32_t carried_current_ = 0;
    std::uint32_t wake_current_ = 0;
    bool have_wake_origin_ = false;
    std::int64_t wake_origin_x_ = 0, wake_origin_z_ = 0;

    // This frame.
    std::array<Rect, 2> rects_{};
    std::uint32_t rect_count_ = 0;
    std::array<UniformRing::Allocation, 2> upload_data_{}, upload_params_{};
    UniformRing::Allocation surface_params_, foam_params_, sim_alloc_, local_alloc_, uniforms_alloc_, nodes_alloc_;
    std::array<UniformRing::Allocation, kSurfaceMips> mip_params_{};
    bool simulate_ = false;
    bool wakes_on_ = false, caustics_on_ = false, carried_on_ = false;
    glm::vec4 previous_camera_{0.0f};
    bool have_previous_ = false;
    Stats stats_;
};

}  // namespace engine
