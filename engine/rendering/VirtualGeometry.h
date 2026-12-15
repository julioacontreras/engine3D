#pragma once

// Virtual geometry (README "Virtual geometry"): the GPU side of the cluster level-of-detail DAGs
// built at asset load (engine/assets/ClusterLod.h).
//
// Scene commit (rebuild_scene): every virtual model's clusters and hierarchy nodes go into two
// scene-wide storage buffers; each model keeps its own cluster index buffer (GpuModel), next to
// its vertex buffer.
//
// Per frame, the Renderer lists one object per (instance, virtual draw item) and calls prepare();
// the culling passes (vgeo_cull.slang) then pick the cut through every object's DAG on the GPU,
// test each selected cluster against the main view (frustum, and with occlusion culling the Hi-Z),
// the shadow cascades rendered this frame and the point/spot light views, and write the draw
// lists: per draw set and batch (one batch per model and virtual draw item), DrawIndirectArgs and
// (instance, cluster) entries. Each list is one non-indexed instanced draw of 384 vertices per
// cluster (pbr.slang vertexCluster, shadow.slang vertexClusterDepth / vertexClusterMasked).
//
// Occlusion (two phases, like the object culling): phase 1 tests the main view against the Hi-Z of
// the previous frame's final depth (the history, built after the second depth prepass); clusters
// it hides wait in a retry list that phase 2 tests against this frame's Hi-Z (built from the
// phase 1 depth). Clusters visible in phase 1 are drawn by the first prepass (set 0), the others by
// the second (set 1); the forward pass draws both.
//
// Buffers written by the GPU (work, arguments, entries) exist once per frame in flight, so that a
// frame's culling never waits for the previous frame's draws. The counters of each frame are
// copied to a readback buffer (statistics, and growth when a list overflowed: logged).

#include <array>
#include <cstdint>
#include <span>
#include <vector>

#include <glm/glm.hpp>

#include "rendering/ShaderTypes.h"
#include "rendering/UniformRing.h"
#include "rendering/rhi/Device.h"

namespace engine {

struct PipelineRegistry;
struct VirtualGeometryData;

class VirtualGeometry {
public:
    // Draw sets (vgeo_cull.slang).
    static constexpr std::uint32_t kSetMain1 = 0;     // main view, visible in phase 1 (first prepass)
    static constexpr std::uint32_t kSetMain2 = 1;     // main view, visible in phase 2 (second prepass)
    static constexpr std::uint32_t kSetCascade0 = 2;  // + shadow cascade
    static constexpr std::uint32_t kSetLocal0 = 6;    // + point/spot light shadow view
    static constexpr std::uint32_t kMaxLocalViews = 12;
    static constexpr std::uint32_t kSets = kSetLocal0 + kMaxLocalViews;
    static constexpr std::uint32_t kArgsBytes = 16;  // rhi::DrawIndirectArgs

    // Where a model's clusters and nodes start in the scene buffers.
    struct ModelBase {
        std::uint32_t cluster = 0;
        std::uint32_t node = 0;
    };

    // GPU counters of a completed frame (vgeo_cull.slang kSt*).
    struct Stats {
        bool valid = false;
        std::uint32_t objects = 0;
        std::uint32_t nodes = 0;            // hierarchy nodes visited
        std::uint32_t tested = 0;           // clusters tested
        std::uint32_t main_clusters = 0;    // drawn in the main view
        std::uint32_t main_triangles = 0;
        std::uint32_t shadow_triangles = 0;  // every shadow view
        std::uint32_t retried = 0;          // hidden in phase 1, tested again in phase 2
        std::uint32_t entries = 0;          // draw entries in all sets
        std::uint32_t dropped = 0;          // list overflows (the lists grow)
    };

    struct FrameInputs {
        glm::mat4 view_proj{1.0f};  // unjittered
        std::array<glm::vec4, 6> planes{};
        std::array<glm::mat4, 4> cascade_view_proj{};
        std::array<float, 4> cascade_texel{};  // world size of a shadow texel per cascade
        float shadow_texel_fraction = 0.5f;    // a cascade's clusters err at most this much of a texel
        glm::vec3 camera{0.0f};
        float lod_scale = 1.0f;  // pixels per unit of error at distance 1, divided by the pixel threshold
        std::uint32_t render_width = 1, render_height = 1;
        std::uint32_t current_hiz_levels = 0;  // this frame's Hi-Z (phase 2), 0 = no occlusion
        bool frustum = true;
        bool occlusion = false;
        bool shadows = true;
        std::uint32_t cascade_mask = 0xF;
        std::uint32_t local_views = 0;
    };

    bool init(rhi::Device& device, PipelineRegistry& pipelines);
    void shutdown();

    // Scene commit: the scene's cluster and node buffers from each virtual model's data (null =
    // none; `bases` gets each model's offsets) and the batch count (model x virtual draw item).
    bool rebuild_scene(std::span<const VirtualGeometryData* const> models, std::span<ModelBase> bases,
                       std::uint32_t batch_count, std::uint32_t max_tree_depth);
    bool scene_ready() const { return batch_count_ > 0 && clusters_.valid() && nodes_.valid(); }
    std::uint32_t batch_count() const { return batch_count_; }

    // Per frame, after the rings' begin_frame(): reads the counters of the frame that last used
    // this slot (Device::begin_frame waited for it) and grows the lists when one overflowed.
    void begin_frame();
    // This frame's objects (filled by the Renderer between begin_frame and prepare).
    std::vector<gpu::VgObject>& objects() { return objects_; }
    // Uploads the objects and this frame's culling constants. False: nothing to draw this frame.
    bool prepare(UniformRing& uniforms, const FrameInputs& in);
    bool active() const { return active_; }

    // Phase 1 (before the shadow passes): traversal, cluster tests, the lists of every set.
    // `instances`: this frame's InstanceData; `local_cull`: gpu_cull.slang LocalShadowCull (or
    // none when there is no local view); `fallback`: any sampled texture for unused Hi-Z slots.
    void record_phase1(rhi::CommandList& cmd, const UniformRing::Allocation& instances,
                       const UniformRing::Allocation& local_cull, rhi::TextureHandle fallback, std::uint32_t timing_slot);
    // Phase 2 (after "Hi-Z (culling)"): the retry list against this frame's Hi-Z, set 1's lists.
    void record_phase2(rhi::CommandList& cmd, const UniformRing::Allocation& instances, rhi::TextureHandle current_hiz,
                       rhi::TextureHandle fallback, std::uint32_t timing_slot);
    // After the second depth prepass: the history Hi-Z from this frame's final depth, for the next
    // frame's phase 1. `hiz_pipeline`: gpu_cull.slang's Hi-Z reduction (t0 source, u1 level).
    void record_history(rhi::CommandList& cmd, rhi::TextureHandle depth, rhi::ComputePipelineHandle hiz_pipeline);
    // The history is invalid (resize, camera cut, occlusion turned off): phase 1 draws everything.
    void invalidate_history() { history_valid_ = false; }

    // This frame's draw lists.
    rhi::BufferHandle args() const { return args_[frame_]; }
    std::size_t args_offset(std::uint32_t set, std::uint32_t batch) const {
        return (std::size_t{set} * batch_count_ + batch) * kArgsBytes;
    }
    rhi::BufferHandle entries() const { return entries_[frame_]; }
    rhi::BufferHandle clusters() const { return clusters_; }

    const Stats& stats() const { return stats_; }
    // GPU memory of the scene buffers and the per-frame lists.
    std::size_t byte_size() const;

private:
    struct Capacity {
        std::uint32_t queue = 1u << 17;    // node entries per half of the queue
        std::uint32_t leaves = 1u << 17;   // groups reached
        std::uint32_t visible = 1u << 19;  // (object, cluster, set) appends, = draw entries
        std::uint32_t retry = 1u << 17;    // hidden in phase 1
    };
    bool create_frame_buffers();
    void destroy_frame_buffers();
    void ensure_history(std::uint32_t width, std::uint32_t height);
    void destroy_history();
    void bind_common(rhi::CommandList& cmd, const UniformRing::Allocation& instances) const;
    std::uint32_t bin_count() const { return kSets * batch_count_; }
    std::uint32_t work_uints() const;

    rhi::Device* device_ = nullptr;
    rhi::ComputePipelineHandle clear_, seed_, nodes_pipeline_, clusters_pipeline_, retry_, scan_, scatter_;
    rhi::BufferHandle clusters_, nodes_;  // scene buffers (GpuOnly)
    std::uint32_t batch_count_ = 0;
    std::uint32_t tree_depth_ = 0;
    std::size_t scene_bytes_ = 0;

    Capacity capacity_;
    std::uint32_t frames_ = 0;
    std::uint32_t frame_ = 0;
    std::array<rhi::BufferHandle, rhi::kMaxFramesInFlight> work_{}, args_{}, entries_{}, readback_{};
    std::array<bool, rhi::kMaxFramesInFlight> readback_pending_{};
    std::array<std::uint32_t, rhi::kMaxFramesInFlight> readback_objects_{};
    std::size_t frame_bytes_ = 0;
    UniformRing object_ring_;
    std::vector<gpu::VgObject> objects_;
    UniformRing::Allocation objects_alloc_, cull_alloc_, local_alloc_;
    UniformRing* uniforms_ = nullptr;  // this frame's (prepare): the dispatches' VgStep constants
    bool active_ = false;
    bool occlusion_ = false;
    std::uint32_t traversals_ = 1;  // this frame's: the camera's, then one per cascade rendered
    std::array<std::uint32_t, 5> traversal_ids_{};
    std::uint32_t current_hiz_levels_ = 0;

    // History Hi-Z (persistent): level m is (render size >> (m + 1)), the farthest depth.
    static constexpr std::uint32_t kMaxHistoryLevels = 12;
    rhi::TextureHandle history_;
    std::array<rhi::TextureHandle, kMaxHistoryLevels> history_levels_{};
    std::uint32_t history_levels_count_ = 0;
    std::uint32_t history_width_ = 0, history_height_ = 0;  // render size it was made for
    bool history_valid_ = false;
    glm::mat4 history_view_proj_{1.0f};  // the view it was drawn from
    glm::mat4 frame_view_proj_{1.0f};    // this frame's (becomes the history's when recorded)

    Stats stats_;
    std::uint32_t growths_ = 0;
};

}  // namespace engine
