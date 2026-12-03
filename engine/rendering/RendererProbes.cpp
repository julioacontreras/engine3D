// Light probes in the frame (Phase 10a; README "Light probes"): the committed models as the
// ray tracing scene sees them, and this frame's probe inputs.

#include <algorithm>
#include <bit>
#include <cmath>

#include "core/Log.h"
#include "core/Profiler.h"
#include "rendering/Renderer.h"

namespace engine {

void Renderer::commit_probes(const RenderLightProbes& probes) {
    ENGINE_PROFILE_FUNCTION();
    std::vector<RayTracedScene::ModelView> views;
    const bool wanted = probes.volume || !probes.reflection_probes.empty();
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
        }
    }
    probes_.commit(probes, views);
}

void Renderer::prepare_probes(const glm::vec3& sun_direction) {
    ENGINE_PROFILE_SCOPE("Light probes (prepare)");
    // Static instances of whole models (the warm-up's: every model at its origin).
    probe_instances_.clear();
    bool have_bounds = false;
    glm::vec3 bmin(0.0f), bmax(0.0f);
    if (probes_.supported()) {
        for (const FrameInstance& fi : instances_) {
            if (!(fi.static_geometry || warming_up_) || fi.mesh >= 0 || fi.skinned) continue;
            if (fi.model >= models_.size() || !models_[fi.model].rt_blas.valid()) continue;
            if (probe_instances_.size() >= RayTracedScene::kMaxInstances) break;  // reserved: no growth
            probe_instances_.push_back({fi.model, fi.world});
            bmin = have_bounds ? glm::min(bmin, fi.bounds_min) : fi.bounds_min;
            bmax = have_bounds ? glm::max(bmax, fi.bounds_max) : fi.bounds_max;
            have_bounds = true;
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
    in.settings.enabled = settings_.light_probes;
    in.settings.reflections = settings_.reflection_probes;
    in.settings.show_probes = settings_.show_probes;
    in.settings.sphere_mode = settings_.probe_sphere_mode;
    in.settings.budget_scale = settings_.probe_budget_scale;
    in.settings.gather = graph_built_.probe_gather;
    in.settings.recapture = settings_.probe_recapture;
    probes_.prepare(in);
}

}  // namespace engine
