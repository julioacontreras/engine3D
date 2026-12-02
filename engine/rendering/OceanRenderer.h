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
//     record_simulation()   GPU waves: FFT (or Gerstner) into the displacement and derivative
//                           arrays of the three cascades, foam accumulation, mips
//     record_refraction()   after the opaque forward pass: half-resolution copy of the scene
//                           color and view depth (what is behind the water)
//     record_draw()         the surface, inside the Renderer's "Ocean" render pass (color
//                           blended over the scene, depth written, motion and SSR inputs)

#include <array>
#include <cstdint>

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
    };
    struct FrameInputs {
        std::uint32_t frame_index = 0;  // ring region (frame in flight)
        glm::vec3 camera{0.0f};
        FrustumPlanes planes{};         // main view, unjittered
        bool frustum_culling = true;
        bool reset_history = false;     // no previous camera (first frame, scene switch)
        std::uint32_t refraction_width = 1, refraction_height = 1;
    };

    static constexpr std::uint32_t kMaxNodes = 2048;
    static constexpr std::uint32_t kDisplacementRing = 3;
    static constexpr std::uint32_t kFoamTextureSize = 512;
    static constexpr rhi::Format kRefractionColorFormat = rhi::Format::RG11B10Float;
    static constexpr rhi::Format kRefractionDepthFormat = rhi::Format::R32Float;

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

    // Node selection, culling and this frame's uniforms. Call after the frame's UniformRing
    // begin_frame (and after set()).
    void prepare(UniformRing& uniforms, const FrameInputs& in);
    void record_simulation(rhi::CommandList& cmd, std::uint32_t timing_slot);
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

private:
    struct NodeGpu {
        glm::vec4 rect;
        glm::vec4 morph;
    };
    void update_waves();
    void select_nodes(const FrameInputs& in, float lod, float node0);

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
    std::array<std::array<ocean::GerstnerWave, ocean::kGerstnerWaves>, ocean::kCascades> gerstner_{};
    float wave_height_ = 0.0f;
    std::uint64_t generation_ = ~0ull;

    // Simulation state.
    std::uint64_t sim_frame_ = 0;       // simulations run (rotates the textures)
    std::uint32_t current_ = 0;         // displacement_ index written by this frame's simulation
    std::uint32_t previous_ = 0;        // last frame's (== current_ after a reset)
    double last_time_ = 0.0;
    bool foam_reset_ = true;

    // This frame.
    UniformRing::Allocation nodes_alloc_, sim_alloc_, uniforms_alloc_;
    std::uint32_t selected_ = 0, visible_ = 0;
    glm::vec4 previous_camera_{0.0f};
    bool have_previous_ = false;
};

}  // namespace engine
