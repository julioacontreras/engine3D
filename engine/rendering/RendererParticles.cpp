// Particles in the frame (Phase 6c; README "Particles"): the per-frame CPU update of the
// particle system, its GPU data, the top-down occlusion map draw (the scene from above, for
// rain and snow under roofs) and the simulation pass. The graph declaration is in
// RendererPasses.cpp; the system itself in ParticleSystem*.cpp.

#include <algorithm>
#include <cstring>

#include "assets/GltfLoader.h"
#include "rendering/ParticleMesh.h"

#include "core/Log.h"
#include "core/Profiler.h"
#include "rendering/Renderer.h"

namespace engine {

void Renderer::update_particles(const RenderWorld& world, float dt) {
    ENGINE_PROFILE_SCOPE("Particles (CPU)");
    particles_.enabled = settings_.particles;
    particles_.debug_view = settings_.particle_gizmos;
    particles_.profile = settings_.particle_profile || particles_.profile_forced();
    particle_time_ += dt;
    ParticleSystem::ViewInfo v;
    v.position = view_.position;
    v.forward = view_.forward;
    v.right = glm::normalize(glm::vec3(view_.view[0][0], view_.view[1][0], view_.view[2][0]));
    v.up = glm::normalize(glm::vec3(view_.view[0][1], view_.view[1][1], view_.view[2][1]));
    v.near_plane = view_.near_plane;
    particles_.update(world.effects, {}, world.wind, dt, v, frame_counter_, world.meshes);
    particles_.set_colliders(world.effect_colliders);
}

// Mesh emitters (README "Mesh emitters"): the triangle table of every uploaded model (16 bytes
// per level-0 triangle), in CPU-visible memory written once at the upload (no staging copy).
void Renderer::create_particle_emission_table(std::uint32_t owner, const ModelData& model, GpuModel& out) {
    (void)owner;
    const fx::EmissionTable table = fx::build_emission_table(model);
    out.emission_meshes = table.mesh_ranges;
    out.emission_triangles = static_cast<std::uint32_t>(table.triangles.size());
    if (table.triangles.empty()) return;
    rhi::BufferDesc d;
    d.size = table.triangles.size() * sizeof(fx::EmissionTriangle);
    d.usage = rhi::BufferUsage::Storage;
    d.memory = rhi::MemoryType::Upload;
    d.debug_name = "Particle emission triangles";
    out.emission_buffer = device_->create_buffer(d);
    void* dst = out.emission_buffer.valid() ? device_->mapped_data(out.emission_buffer) : nullptr;
    if (dst == nullptr) {
        if (out.emission_buffer.valid()) device_->destroy(out.emission_buffer);
        out.emission_buffer = {};
        out.emission_triangles = 0;
        return;
    }
    std::memcpy(dst, table.triangles.data(), d.size);
}

// The mesh each spawning mesh emitter samples this frame: the frame instance of the entity it
// emits from (its world with the mesh unbake, its model's table, and when it is skinned this
// frame its posed vertices).
void Renderer::resolve_particle_meshes() {
    const std::span<const ParticleSystem::MeshRequest> requests = particles_.mesh_requests();
    for (std::uint32_t r = 0; r < requests.size(); ++r) {
        const ParticleSystem::MeshRequest& q = requests[r];
        for (const FrameInstance& fi : instances_) {
            if (fi.entity != q.entity) continue;
            const GpuModel& model = models_[fi.model];
            if (!model.emission_buffer.valid() || !model.vertex_buffer.valid()) break;
            std::int32_t mesh = fi.mesh;
            if (!q.mesh_name.empty()) {
                mesh = -2;
                for (std::size_t k = 0; k < model.meshes.size(); ++k) {
                    if (model.meshes[k].name == q.mesh_name) mesh = static_cast<std::int32_t>(k);
                }
                if (mesh == -2) break;  // no such mesh: nothing spawns
            }
            ParticleSystem::MeshSource src;
            src.table = model.emission_buffer;
            src.vertices = model.vertex_buffer;
            src.world = fi.world;
            if (mesh >= 0 && static_cast<std::size_t>(mesh) < model.emission_meshes.size()) {
                src.first = model.emission_meshes[static_cast<std::size_t>(mesh)].x;
                src.count = model.emission_meshes[static_cast<std::size_t>(mesh)].y;
                // A named mesh the instance does not draw: its own node transform is baked in.
                if (mesh != fi.mesh && fi.mesh >= 0 && static_cast<std::size_t>(fi.mesh) < model.meshes.size()) {
                    src.world = fi.world * glm::inverse(model.meshes[static_cast<std::size_t>(fi.mesh)].unbake) *
                                model.meshes[static_cast<std::size_t>(mesh)].unbake;
                }
            } else {
                src.first = 0;
                src.count = model.emission_triangles;
            }
            if (fi.skinned && skinning_active()) {
                src.skinned = true;
                src.vertices = skinned_vertices_;
                src.skin_offset = fi.skin.x;
                // Unskinned vertices outside the posed range keep their bind position: emit from
                // the model's own vertex buffer when the range does not cover the mesh.
                if (src.count == 0) src.skinned = false;
            }
            particles_.set_mesh_source(r, src);
            break;
        }
    }
}

void Renderer::prepare_particles() {
    ParticleSystem::PrepareInfo info;
    info.frame_index = device_->frame_index();
    info.frame = frame_counter_;
    info.render_width = render_width_;
    info.render_height = render_height_;
    info.proj = frame_.proj;
    info.scene_y = glm::vec2(shadow_bounds_min_.y, shadow_bounds_max_.y);
    info.time = particle_time_;
    resolve_particle_meshes();
    particles_.prepare(*device_, uniforms_, info);
    overlay_info_.particles_alive = particles_.stats().alive;
    overlay_info_.particle_pool = particles_.pool_size();
    overlay_info_.particle_instances = particles_.stats().instances;
    overlay_info_.particle_emitters = particles_.stats().emitters;
    overlay_info_.particle_dropped = particles_.stats().dropped;
    overlay_info_.particle_effects = particles_.stats().effects;
    overlay_info_.particle_profile = particles_.profile ? particles_.profile_text() : std::string_view();

    // Occlusion map draw lists: every object of this frame at its camera level, one entry
    // list per batch (only on the frames the map is re-rendered).
    occlusion_entries_ = {};
    occlusion_entry_ring_.begin_frame(device_->frame_index());
    if (!particles_.occlusion_due() || objects_.empty() || !instances_alloc_) return;
    const std::size_t batches = batch_info_.size();
    if (occlusion_counts_.size() != batches) {
        occlusion_counts_.assign(batches, 0u);  // after a scene commit (already sized there)
        occlusion_first_.assign(batches, 0u);
    }
    std::fill(occlusion_counts_.begin(), occlusion_counts_.end(), 0u);
    for (const CpuObject& o : objects_) ++occlusion_counts_[o.batch];
    std::uint32_t first = 0;
    for (std::size_t b = 0; b < batches; ++b) {
        occlusion_first_[b] = first;
        first += occlusion_counts_[b];
    }
    const std::size_t bytes = std::size_t{first} * sizeof(std::uint32_t);
    if (bytes + 256 > occlusion_entry_ring_.capacity_per_frame()) {
        std::size_t size = occlusion_entry_ring_.capacity_per_frame();
        while (size < bytes + 256) size *= 2;
        ++frame_loop_growths_;
        ENGINE_LOG_WARN("Renderer: occlusion map entry ring grows to {} KB (allocates in the frame loop)", size / 1024);
        occlusion_entry_ring_.resize(*device_, size);
        occlusion_entry_ring_.begin_frame(device_->frame_index());
    }
    occlusion_entries_ = occlusion_entry_ring_.allocate(bytes);
    if (!occlusion_entries_) return;
    auto* entries = static_cast<std::uint32_t*>(occlusion_entries_.cpu);
    std::fill(occlusion_counts_.begin(), occlusion_counts_.end(), 0u);
    for (const CpuObject& o : objects_) {
        entries[occlusion_first_[o.batch] + occlusion_counts_[o.batch]++] = pack_draw_entry(o.instance, o.lod);
    }
}

void Renderer::record_particle_occlusion(rhi::CommandList& cmd) {
    if (!particles_.occlusion_due() || !occlusion_entries_ || !instances_alloc_) return;
    ENGINE_PROFILE_SCOPE("Record particle occlusion map");
    const UniformRing::Allocation pass_data = uniforms_.push(gpu::ShadowPassData{particles_.occlusion_view_proj()});
    if (!pass_data) return;
    rhi::RenderPassDesc pass;
    pass.label = "Particle occlusion map";
    pass.depth = {particles_.occlusion_map(), rhi::LoadOp::Clear, rhi::StoreOp::Store, 0.0f};
    cmd.begin_render_pass(pass);
    rhi::GraphicsPipelineHandle bound{};
    bool have_bound = false;
    std::uint32_t bound_model = ~0u, bound_material = ~0u;
    for (const std::uint32_t b : batch_order_) {
        const std::uint32_t count = occlusion_counts_[b];
        if (count == 0) continue;
        const BatchInfo& bi = batch_info_[b];
        const GpuModel& model = models_[bi.model];
        const bool masked = static_cast<std::uint32_t>(bi.kind) >= 2;
        const rhi::GraphicsPipelineHandle p = masked ? shadow_masked_pipeline_ : shadow_pipeline_;
        if (!have_bound || p != bound) {
            bound = p;
            have_bound = true;
            bound_model = bound_material = ~0u;
            cmd.set_pipeline(p);
            cmd.set_depth_bias(0.0f, 0.0f, 0.0f);
            cmd.set_uniform_buffer(0, pass_data.buffer, pass_data.offset);
            cmd.set_storage_buffer(8, instances_alloc_.buffer, instances_alloc_.offset);
            cmd.set_storage_buffer(9, occlusion_entries_.buffer, occlusion_entries_.offset);
            bind_skinned_vertices(cmd);
            cmd.set_sampler(0, material_sampler_);
        }
        if (bi.model != bound_model) {
            cmd.set_vertex_buffer(0, model.vertex_buffer);
            cmd.set_index_buffer(model.index_buffer, rhi::IndexType::Uint32);
            bound_model = bi.model;
            bound_material = ~0u;
        }
        if (masked && bi.material != bound_material) {
            bind_material(cmd, model, model.materials[bi.material], false);
            bound_material = bi.material;
        }
        cmd.draw_indexed(bi.index_count, count, bi.first_index, 0, occlusion_first_[b]);
    }
    cmd.end_render_pass();
    particles_.occlusion_rendered();
    ENGINE_LOG_DEBUG("Particles: top-down occlusion map rendered (frame {})", frame_counter_);
}

void Renderer::record_particle_simulation(rhi::CommandList& cmd) {
    particles_.record_simulate(cmd, frame_alloc_, depth_, shadow_map_, lighting_environment().irradiance_cube(),
                               cloud_shadow_texture(), linear_clamp_, shadow_sampler_, kTimingParticleSim,
                               probe_lighting(), probes_.atlas());
}

}  // namespace engine
