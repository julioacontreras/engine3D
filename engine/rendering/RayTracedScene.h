#pragma once

// The scene as rays see it (Phase 10a; README "Ray tracing scene"): one bottom-level
// acceleration structure per model (built on the background queue while the scene uploads, by
// the renderer), and per committed scene the data a hit needs: every model's vertices and
// indices copied into two combined buffers (rays fetch normals and texture coordinates there),
// one record per geometry (draw item) and per material, and a 128 x 128 albedo layer per
// material (its base color texture x factor, with mips) so hits are textured and alpha-tested
// geometry (leaves, chains) lets light through where its texture is transparent. The top-level
// structure is rebuilt every frame from the static instances (meshes that do not move with a
// body or an animator), so a script that moves one is seen at once.
//
// Frame-loop guarantees: commit() creates everything (scene switch); record() only writes into
// rings sized at init and records GPU work (the one-time copies and material builds run in the
// first frame after a commit, a few tenths of a millisecond).

#include <cstdint>
#include <span>
#include <vector>

#include <glm/glm.hpp>

#include "rendering/ShaderHotReload.h"
#include "rendering/UniformRing.h"
#include "rendering/rhi/Device.h"

namespace engine {

class RayTracedScene {
public:
    // One geometry of a model's bottom-level structure (a level-0 draw item), in build order.
    struct Geometry {
        std::uint32_t first_index = 0;  // into the model's index buffer
        std::uint32_t index_count = 0;
        std::uint32_t material = 0;     // the model's material
        bool double_sided = false;
        bool masked = false;
    };
    struct Material {
        rhi::TextureHandle base_color, emissive, metallic_roughness;  // resolved (defaults for missing maps)
        glm::vec4 base_color_factor{1.0f};
        glm::vec3 emissive_factor{0.0f};
        float alpha_cutoff = 0.5f;
        float metallic = 0.0f;
        bool masked = false;
    };
    // One glTF mesh of a model drawn on its own (mesh_renderer.mesh; README "Ray tracing scene"):
    // a bottom-level structure of some of the model's geometries (indices into
    // ModelView::geometries, in build order) over the model's own vertex and index buffers.
    // `blas` invalid: the part is not traced.
    struct Part {
        rhi::AccelerationStructureHandle blas;
        std::span<const std::uint32_t> geometries;
    };
    // A committed model as the scene needs it. `blas` invalid: the model is not traced.
    struct ModelView {
        rhi::BufferHandle vertex_buffer, index_buffer;
        std::uint32_t vertex_count = 0;
        std::uint32_t index_count = 0;
        rhi::AccelerationStructureHandle blas;
        std::span<const Geometry> geometries;
        std::span<const Material> materials;
        std::span<const Part> parts;  // Instance::part indexes it
    };
    // A static instance of model `model` (index into the committed ModelViews) this frame.
    struct Instance {
        std::uint32_t model = 0;
        glm::mat4 world{1.0f};
        std::uint32_t part = ~0u;  // index into the model's ModelView::parts; ~0u = the whole model
    };

    static constexpr std::uint32_t kAlbedoSize = 128;
    static constexpr std::uint32_t kAlbedoMips = 8;
    static constexpr std::uint32_t kMaxInstances = 16384;
    // A lightmap bake's capacity (RendererDesc::bake_lighting): every tree of a large terrain.
    static constexpr std::uint32_t kMaxBakeInstances = 131072;
    static constexpr std::uint32_t kVertexStride = 48;  // MeshVertex

    // The bottom-level structure of a model's geometries (renderer upload; the caller records
    // CommandList::build_bottom_level on the background queue after the model's copies).
    static rhi::AccelerationStructureHandle create_model_blas(rhi::Device& device, rhi::BufferHandle vertex_buffer,
                                                              std::uint32_t vertex_count, rhi::BufferHandle index_buffer,
                                                              std::span<const Geometry> geometries,
                                                              std::string_view label);

    // `max_instances`: the top-level structure's capacity (instance ring and list reserved for it).
    bool init(rhi::Device& device, PipelineRegistry& pipelines, std::uint32_t max_instances = kMaxInstances);
    std::uint32_t capacity() const { return max_instances_; }
    void shutdown(rhi::Device& device);

    // Scene commit: combined buffers, records, the albedo array and the top-level structure for
    // these models (their bottom-level structures must have been built). False (logged) when
    // nothing can be traced.
    bool commit(rhi::Device& device, std::span<const ModelView> models);
    void clear(rhi::Device& device);
    bool active() const { return tlas_.valid(); }

    // This frame's top-level structure from `instances` (and, the first frame after a commit,
    // the combined copies and material builds). Outside passes. `uniforms` holds the material
    // build parameters. Returns false when nothing is traceable this frame.
    bool record(rhi::CommandList& cmd, std::uint32_t frame_index, std::span<const Instance> instances,
                UniformRing& uniforms);
    bool ready() const { return built_; }

    // Binds what the hit shaders read (probe_trace.slang): t0 albedo layers, s1 repeat sampler,
    // storage 8 vertices, 9 indices, 10 geometry records, 11 scene, 12 instances, 14 materials.
    void bind(rhi::CommandList& cmd) const;

    std::uint32_t instance_count() const { return instance_count_; }
    std::uint32_t triangle_count() const { return triangles_; }
    std::uint64_t gpu_bytes() const { return gpu_bytes_; }

private:
    struct CommittedModel {
        rhi::BufferHandle vertex_buffer, index_buffer;
        std::uint64_t vertex_offset = 0, index_offset = 0;  // bytes in the combined buffers
        std::uint64_t vertex_bytes = 0, index_bytes = 0;
        std::uint32_t blas_index = ~0u;      // in the top-level structure's list
        std::uint32_t first_geometry = 0;    // record index
        // Per ModelView::parts entry: its top-level list index (~0u: not traced) and first record.
        std::vector<glm::uvec2> parts;
    };
    struct PendingMaterial {
        Material material;
        std::uint32_t layer = 0;
    };

    rhi::Device* device_ = nullptr;
    rhi::ComputePipelineHandle material_pipeline_;
    rhi::SamplerHandle repeat_sampler_;
    rhi::TextureHandle albedo_;
    rhi::BufferHandle vertices_, indices_, geometries_, materials_;
    rhi::AccelerationStructureHandle tlas_;
    UniformRing instance_ring_;  // per frame: 3 float4 per instance (normal matrix, first record)
    UniformRing::Allocation instances_alloc_;
    std::vector<CommittedModel> models_;
    std::vector<PendingMaterial> pending_materials_;
    std::vector<rhi::RayTracingInstance> tlas_instances_;  // reserved at init
    bool needs_init_ = false;  // combined copies and material builds not recorded yet
    bool built_ = false;       // a top-level structure was built this frame
    std::uint32_t instance_count_ = 0;
    std::uint32_t triangles_ = 0;
    std::uint64_t gpu_bytes_ = 0;
    bool warned_instances_ = false;
    std::uint32_t max_instances_ = kMaxInstances;
};

}  // namespace engine
