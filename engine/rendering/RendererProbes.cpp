// Light probes in the frame (Phase 10a; README "Light probes"): the committed models as the
// ray tracing scene sees them, and this frame's probe inputs.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>

#include "core/Log.h"
#include "core/Profiler.h"
#include "core/Time.h"
#include "rendering/LightmapDenoiser.h"
#include "rendering/Renderer.h"

namespace engine {

void Renderer::commit_probes(const RenderLightProbes& probes, const lightmap::BakedProbes* baked,
                             const RenderVegetation* vegetation) {
    ENGINE_PROFILE_FUNCTION();
    std::vector<RayTracedScene::ModelView> views;
    // Every model held now is part of this commit (by index); bottom levels a models-only
    // commit released go once the old top level is replaced.
    for (GpuModel& m : models_) m.rt_committed = m.vertex_buffer.valid();
    const bool wanted = probes.volume || !probes.reflection_probes.empty() || bake_mode_;
    if (wanted && device_->supports_ray_tracing()) {
        views.resize(models_.size());
        for (std::size_t i = 0; i < models_.size(); ++i) {
            GpuModel& m = models_[i];
            m.rt_materials.clear();
            m.rt_materials.reserve(m.materials.size());
            for (const GpuMaterial& g : m.materials) {
                RayTracedScene::Material r;
                r.base_color = g.base_color.valid() ? g.base_color : white_srgb_;
                r.emissive = g.emissive.valid() ? g.emissive : white_srgb_;
                r.metallic_roughness = g.metallic_roughness.valid() ? g.metallic_roughness : white_linear_;
                r.base_color_factor = g.base_color_factor;
                r.emissive_factor = g.emissive_factor;
                r.alpha_cutoff = g.alpha_cutoff;
                r.metallic = g.metallic;
                r.masked = g.masked;
                m.rt_materials.push_back(r);
            }
            RayTracedScene::ModelView& v = views[i];
            v.vertex_buffer = m.vertex_buffer;
            v.index_buffer = m.index_buffer;
            v.vertex_count = m.vertex_count;
            v.index_count = m.index_count;
            v.blas = m.rt_materials.empty() ? rhi::AccelerationStructureHandle{} : m.rt_blas;
            v.geometries = m.rt_geometries;
            v.materials = m.rt_materials;
            // Meshes drawn on their own (mesh_renderer.mesh): part k = mesh k.
            m.rt_parts.assign(m.rt_mesh_blas.size(), RayTracedScene::Part{});
            for (std::size_t k = 0; k < m.rt_mesh_blas.size() && k < m.rt_mesh_geometries.size(); ++k) {
                m.rt_parts[k] = {m.rt_mesh_blas[k], m.rt_mesh_geometries[k]};
            }
            v.parts = m.rt_parts;
        }
        // Terrain and vegetation (RayTracedOutdoor.h): the terrain as one more model, the trees as
        // instances of their own models nearest the probes.
        RayTracedOutdoor::Budget budget = RayTracedOutdoor::budget_from_environment();
        if (bake_mode_) {
            // A lightmap bake (README "Baked lightmaps"): the terrain at a finer resolution (its
            // lightmap texels lie on this surface) and as many trees as the scene can trace, so
            // the ground under them is shaded. Bake time only.
            if (budget.terrain_cells > 0) budget.terrain_cells = std::max(budget.terrain_cells, RayTracedOutdoor::kBakeTerrainCells);
            if (budget.vegetation_instances > 0) budget.vegetation_instances = probes_.instance_capacity();
        }
        rt_terrain_model_ = ~0u;
        if (terrain_.active() && terrain_.heights() != nullptr && budget.terrain_cells > 0 &&
            rt_outdoor_.build_terrain(*device_, *terrain_.heights(), terrain_.origin(), terrain_.desc().material,
                                      budget.terrain_cells, white_srgb_, white_linear_)) {
            rt_terrain_model_ = static_cast<std::uint32_t>(views.size());
            views.push_back(rt_outdoor_.terrain_view());
        } else {
            rt_outdoor_.clear(*device_);
        }
        if (vegetation != nullptr) {
            std::vector<RayTracedOutdoor::Box> focus;
            const auto box = [&](const glm::vec3& c, const glm::vec3& size) {
                if (size.x > 0.0f && size.y > 0.0f && size.z > 0.0f) focus.push_back({c - 0.5f * size, c + 0.5f * size});
            };
            // Volumes that follow focus the choice as they move (prepare_probes: refocus).
            if (probes.volume && probes.desc.follow.empty()) box(probes.center, probes.desc.size);
            for (const RenderProbeVolume& v : probes.more_volumes) {
                if (v.desc.follow.empty()) box(v.center, v.desc.size);
            }
            for (const RenderReflectionProbe& r : probes.reflection_probes) box(r.position, r.desc.size);
            const auto model_index = [&](RenderModelId id) {
                if (id >= model_slot_.size() || model_slot_[id] == ~0u) return ~0u;
                const std::uint32_t slot = model_slot_[id];
                return slot < models_.size() && views[slot].blas.valid() ? slot : ~0u;
            };
            rt_outdoor_.select_vegetation(*vegetation, model_index, focus, budget.vegetation_instances);
        }
    } else {
        rt_outdoor_.clear(*device_);
        rt_terrain_model_ = ~0u;
    }
    // Baked reflection cubes: used on GPUs without ray tracing (README "Light probes").
    const lightmap::BakedReflections* reflections =
        lightmap_pages_.bundle && lightmap_settings_.bake_probes && lightmap_pages_.bundle->reflections.valid
            ? &lightmap_pages_.bundle->reflections
            : nullptr;
    probes_.commit(probes, views, baked, bake_mode_, reflections);
    for (rhi::AccelerationStructureHandle& b : rt_retired_blas_) device_->destroy(b);
    rt_retired_blas_.clear();
}

void Renderer::prepare_probes(const glm::vec3& sun_direction) {
    ENGINE_PROFILE_SCOPE("Light probes (prepare)");
    // Static instances of whole models (the warm-up's: every model at its origin).
    probe_instances_.clear();
    bool have_bounds = false;
    glm::vec3 bmin(0.0f), bmax(0.0f);
    if (probes_.supported()) {
        for (const FrameInstance& fi : instances_) {
            if (!(fi.static_geometry || warming_up_) || fi.skinned) continue;
            // Models swapped in by a models-only commit are not in the traced scene until the next commit.
            if (fi.model >= models_.size() || !models_[fi.model].rt_blas.valid() || !models_[fi.model].rt_committed) {
                continue;
            }
            // A mesh drawn on its own (mesh_renderer.mesh; fi.world has the node transform removed,
            // the vertices are in model space): its own structure, or the whole model's when the
            // mesh is all of it.
            std::uint32_t part = ~0u;
            if (fi.mesh >= 0) {
                const GpuModel& m = models_[fi.model];
                const auto k = static_cast<std::size_t>(fi.mesh);
                if (k >= m.rt_mesh_geometries.size() || m.rt_mesh_geometries[k].empty()) continue;
                if (m.rt_mesh_geometries[k].size() != m.rt_geometries.size()) {
                    if (k >= m.rt_mesh_blas.size() || !m.rt_mesh_blas[k].valid()) continue;
                    part = static_cast<std::uint32_t>(k);
                }
            }
            if (probe_instances_.size() >= probes_.instance_capacity()) break;  // reserved: no growth
            probe_instances_.push_back({fi.model, fi.world, part});
            bmin = have_bounds ? glm::min(bmin, fi.bounds_min) : fi.bounds_min;
            bmax = have_bounds ? glm::max(bmax, fi.bounds_max) : fi.bounds_max;
            have_bounds = true;
        }
    }
    // Terrain and vegetation (not part of the automatic volume's bounds: the probes stay where
    // the scene's own geometry is).
    if (probes_.supported() && !warming_up_) {
        // Volumes that follow (README "Light probes", "Volumes that follow"): the traced vegetation is
        // chosen again around them once they have moved far enough (last frame's boxes).
        if (probes_.follow_serial() != 0) {
            std::array<glm::vec3, probes::kMaxProbeVolumes> mins{}, maxs{};
            std::array<RayTracedOutdoor::Box, probes::kMaxProbeVolumes> boxes{};
            const std::uint32_t n = probes_.following_boxes(mins, maxs);
            for (std::uint32_t i = 0; i < n; ++i) boxes[i] = {mins[i], maxs[i]};
            rt_outdoor_.refocus(std::span(boxes.data(), n));
        }
        if (rt_terrain_model_ != ~0u && probe_instances_.size() < probes_.instance_capacity()) {
            probe_instances_.push_back({rt_terrain_model_, rt_outdoor_.terrain_world()});
        }
        for (const RayTracedScene::Instance& v : rt_outdoor_.vegetation()) {
            if (probe_instances_.size() >= probes_.instance_capacity()) break;
            if (v.model >= models_.size() || !models_[v.model].rt_committed) continue;
            probe_instances_.push_back(v);
        }
    }
    const Environment& env = lighting_environment();
    ProbeLighting::FrameInputs in;
    in.frame_index = warming_up_ ? 0u : device_->frame_index();
    in.frame_number = frame_counter_;
    in.uniforms = &uniforms_;
    in.frame = frame_alloc_;
    in.sky_cube = env.environment_cube().valid() ? env.environment_cube() : white_linear_;
    in.sky_mips = env.face_size() > 0 ? static_cast<std::uint32_t>(std::bit_width(env.face_size())) : 1u;
    in.sky_scale = frame_.ibl_params.x;
    in.light_count = light_count_;
    in.sun_direction = sun_direction;
    in.sun_color = glm::vec3(frame_.sun_color);
    in.instances = probe_instances_;
    in.has_static_bounds = have_bounds && !warming_up_;
    in.static_min = bmin;
    in.static_max = bmax;
    in.control = &probe_control_;
    in.has_camera = !warming_up_;
    in.camera = view_.position;
    in.settings.enabled = settings_.light_probes;
    in.settings.reflections = settings_.reflection_probes;
    in.settings.show_probes = settings_.show_probes;
    in.settings.sphere_mode = settings_.probe_sphere_mode;
    in.settings.budget_scale = settings_.probe_budget_scale;
    in.settings.gather = graph_built_.probe_gather;
    in.settings.recapture = settings_.probe_recapture;
    probes_.prepare(in);
}

bool Renderer::bake_lightmap_texels(std::span<const lightmap::Texel> texels, const lightmap::BakeSettings& settings,
                                    bool full, std::vector<lightmap::Accumulated>& sums) {
    ENGINE_PROFILE_FUNCTION();
    sums.assign(texels.size(), lightmap::Accumulated{});
    if (texels.empty()) return true;
    if (!probes_.supported()) {
        ENGINE_LOG_ERROR("Lightmap bake: this GPU has no ray tracing");
        return false;
    }
    device_->wait_idle();
    rhi::BufferDesc bd;
    bd.size = texels.size_bytes();
    bd.usage = rhi::BufferUsage::Storage;
    bd.debug_name = "Lightmap bake texels";
    const rhi::BufferHandle texel_buffer = device_->create_buffer(bd, texels.data());
    bd.size = sums.size() * sizeof(lightmap::Accumulated);
    bd.memory = rhi::MemoryType::Readback;
    bd.debug_name = "Lightmap bake sums";
    const rhi::BufferHandle sum_buffer = device_->create_buffer(bd);
    auto* mapped = sum_buffer.valid() ? static_cast<lightmap::Accumulated*>(device_->mapped_data(sum_buffer)) : nullptr;
    if (!texel_buffer.valid() || mapped == nullptr) {
        ENGINE_LOG_ERROR("Lightmap bake: {:.0f} MB of bake buffers could not be created",
                         2.0 * static_cast<double>(texels.size_bytes()) / (1024.0 * 1024.0));
        if (texel_buffer.valid()) device_->destroy(texel_buffer);
        if (sum_buffer.valid()) device_->destroy(sum_buffer);
        return false;
    }
    std::memset(static_cast<void*>(mapped), 0, sums.size() * sizeof(lightmap::Accumulated));  // GPU memory
    // Fixed batches (a few tens of milliseconds of GPU work each, so the machine stays responsive)
    // and a fixed number of paths per dispatch: the same sums whatever the GPU's speed.
    constexpr std::uint32_t kBatchTexels = 1u << 17;
    constexpr std::uint32_t kPathsPerDispatch = 8;
    const auto count = static_cast<std::uint32_t>(texels.size());
    const std::uint32_t samples = std::max(settings.samples, 1u);
    const std::uint64_t total = std::uint64_t{(samples + kPathsPerDispatch - 1) / kPathsPerDispatch} *
                                ((count + kBatchTexels - 1) / kBatchTexels);
    const Environment& env = lighting_environment();
    lightmap::BakeSettings s = settings;
    s.bounces = std::max(s.bounces, 1u);
    std::uint64_t done = 0;
    int last_percent = -10;
    double gpu_total = 0.0;
    const std::int64_t start = Clock::now_ns();
    bool ok = true;
    for (std::uint32_t first_sample = 0; first_sample < samples && ok; first_sample += kPathsPerDispatch) {
        for (std::uint32_t first = 0; first < count && ok; first += kBatchTexels) {
            uniforms_.begin_frame(0);  // the GPU is idle (each batch waits)
            const UniformRing::Allocation frame = uniforms_.push(frame_);
            ProbeLighting::BakeBatch b;
            b.texels = texel_buffer;
            b.sums = sum_buffer;
            b.first_texel = first;
            b.texel_count = std::min(kBatchTexels, count - first);
            b.first_sample = first_sample;
            b.samples = std::min(kPathsPerDispatch, samples - first_sample);
            b.bounces = s.bounces;
            b.full = full;
            b.sky_cube = env.environment_cube().valid() ? env.environment_cube() : white_linear_;
            b.sky_scale = frame_.ibl_params.x;
            b.light_count = light_count_;
            rhi::CommandList& cmd = device_->begin_immediate();
            const bool recorded = probes_.record_bake(cmd, uniforms_, frame, b);
            double ms = 0.0;
            ok = device_->submit_immediate(&ms) && recorded;
            gpu_total += ms;
            ++done;
            const int percent = static_cast<int>(100 * done / total);
            if (percent >= last_percent + 10 || done == total) {
                last_percent = percent;
                const double elapsed = ns_to_seconds(Clock::now_ns() - start);
                ENGINE_LOG_INFO("Lightmap bake: {}% ({} texels, {} paths each; {:.1f} s, about {:.0f} s left)", percent,
                                count, samples, elapsed,
                                done > 0 ? elapsed * static_cast<double>(total - done) / static_cast<double>(done) : 0.0);
            }
        }
    }
    if (ok) std::memcpy(sums.data(), mapped, sums.size() * sizeof(lightmap::Accumulated));
    else ENGINE_LOG_ERROR("Lightmap bake: the GPU work failed");
    ENGINE_LOG_INFO("Lightmap bake: {} texels x {} paths ({} bounces{}) in {:.1f} s ({:.1f} s of GPU time)", count,
                    samples, s.bounces, full ? ", direct light too" : "", ns_to_seconds(Clock::now_ns() - start),
                    gpu_total / 1000.0);
    device_->destroy(texel_buffer);
    device_->destroy(sum_buffer);
    return ok;
}

bool Renderer::read_reflection_probes(lightmap::BakedReflections& out) {
    if (!lightmap_denoiser_) {
        lightmap_denoiser_ = std::make_shared<LightmapDenoiser>();
        if (!lightmap_denoiser_->init(*device_, pipelines_)) return false;
    }
    if (!lightmap_denoiser_->ready()) return false;
    LightmapDenoiser& reader = *lightmap_denoiser_;
    return probes_.read_reflections(out, [&reader](rhi::TextureHandle view, std::uint32_t size, std::uint32_t layer,
                                                   std::vector<glm::vec4>& texels) {
        return reader.read_page(view, size, layer, texels);
    });
}

}  // namespace engine
