// Point and spot light shadows (README "Local light shadows"): the shadow layers, the
// per-frame plan (LocalShadows.h: which lights, which views re-render), the uniforms of the
// lit passes and of the GPU culling, and the shadow passes of this frame's views.

#include <algorithm>
#include <cstring>

#include "core/Log.h"
#include "core/Profiler.h"
#include "rendering/Renderer.h"

namespace engine {
namespace {

std::uint64_t matrix_key(const glm::mat4& m) {
    std::uint64_t h = 0xCBF29CE484222325ull;
    for (int c = 0; c < 4; ++c) {
        for (int r = 0; r < 3; ++r) {
            std::uint32_t bits = 0;
            std::memcpy(&bits, &m[c][r], sizeof(bits));
            h = (h ^ bits) * 0x100000001B3ull;
        }
    }
    return h;
}

}  // namespace

bool Renderer::create_local_shadow_map() {
    rhi::TextureDesc td;
    td.width = td.height = local_shadow_resolution_;
    td.array_layers = gpu::kMaxLocalShadowLayers;
    td.type = rhi::TextureType::Texture2DArray;
    td.format = shadow_format_;
    td.usage = rhi::TextureUsage::DepthStencil | rhi::TextureUsage::Sampled;
    td.debug_name = "Local light shadow layers";
    local_shadow_map_ = device_->create_texture(td);
    if (!local_shadow_map_.valid()) return false;
    for (std::uint32_t l = 0; l < gpu::kMaxLocalShadowLayers; ++l) {
        rhi::TextureViewDesc v;
        v.texture = local_shadow_map_;
        v.type = rhi::TextureType::Texture2D;
        v.base_layer = l;
        v.debug_name = "Local light shadow layer";
        local_shadow_layers_[l] = device_->create_texture_view(v);
        if (!local_shadow_layers_[l].valid()) return false;
    }
    local_planner_.reset();
    local_casters_.reserve(4096);
    return true;
}

void Renderer::plan_local_shadows() {
    ENGINE_PROFILE_SCOPE("Local light shadows (plan)");
    local_view_count_ = 0;
    // Settings that change every view's content.
    std::uint64_t key = 0;
    auto mix = [&key](float v) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        key = (key ^ bits) * 0x100000001B3ull;
    };
    mix(settings_.local_depth_bias);
    mix(settings_.local_slope_bias);
    if (key != local_shadow_key_) {
        local_shadow_key_ = key;
        local_planner_.reset();
    }
    const bool enabled = settings_.local_shadows && settings_.local_shadow_lights > 0 && local_shadow_map_.valid();

    std::array<LocalShadowLight, gpu::kMaxLights> lights{};
    std::uint32_t count = 0;
    if (enabled) {
        for (std::uint32_t i = 0; i < light_count_ && i < gpu::kMaxLights; ++i) {
            const LocalLightInfo& info = local_light_info_[i];
            if (!info.casts || info.intensity <= 0.0f) continue;
            const gpu::Light& g = lights_[i];
            LocalShadowLight& l = lights[count++];
            l.id = info.id;
            l.gpu_index = i;
            l.spot = g.direction_type.w > 0.5f;
            l.position = glm::vec3(g.position_range);
            l.direction = glm::vec3(g.direction_type);
            l.range = local_shadow_range(g.position_range.w, info.intensity);
            l.outer_cone = info.outer_cone;
        }
    }

    // Casters: every shadow-casting instance; its key changes when its shadow may change.
    local_casters_.clear();
    if (count > 0) {
        for (const FrameInstance& fi : instances_) {
            if (!fi.casts_shadows) continue;
            LocalShadowCaster c;
            c.bounds_min = fi.bounds_min;
            c.bounds_max = fi.bounds_max;
            std::uint64_t k = (std::uint64_t{fi.entity} << 32) ^ (std::uint64_t{fi.model} << 12) ^
                              static_cast<std::uint64_t>(static_cast<std::uint32_t>(fi.mesh));
            k ^= matrix_key(fi.world) * 0x9E3779B97F4A7C15ull;
            if (fi.skinned) k ^= std::uint64_t{frame_counter_} * 0xD6E8FEB86659FD93ull;  // animated: every frame
            c.key = k;
            if (local_casters_.size() == local_casters_.capacity()) {
                ++frame_loop_growths_;
                ENGINE_LOG_WARN("Renderer: local shadow caster list grows past {} (allocates in the frame loop)",
                                local_casters_.capacity());
            }
            local_casters_.push_back(c);
        }
    }

    LocalShadowSettings ls;
    ls.max_lights = static_cast<std::uint32_t>(std::clamp(settings_.local_shadow_lights, 0, 8));
    ls.views_per_frame = static_cast<std::uint32_t>(
        std::clamp(settings_.local_shadow_views_per_frame, 1, static_cast<int>(gpu::kMaxLocalShadowViewsPerFrame)));
    ls.resolution = local_shadow_resolution_;
    ls.cache = settings_.local_shadow_cache && !warming_up_;
    const float dt = frame_dt_ > 0.0f ? frame_dt_ : 1.0f / 60.0f;
    local_planner_.plan(std::span<const LocalShadowLight>(lights.data(), count), frustum_planes_, view_.position,
                        local_casters_, ls, dt);

    // The GPU culling and recording use this frame's views (set kSetLocal0 + v).
    gpu::LocalShadowCull cull{};
    for (const LocalShadowView& v : local_planner_.views()) {
        const std::uint32_t i = local_view_count_++;
        local_views_[i] = v;
        for (std::uint32_t p = 0; p < 6; ++p) cull.planes[i * 6 + p] = v.planes[p];
        cull.spheres[i] = v.sphere;
        local_pass_allocs_[i] = uniforms_.push(gpu::ShadowPassData{v.view_proj});
    }
    cull.counts = glm::uvec4(local_view_count_, kSetLocal0, 0u, 0u);
    local_cull_alloc_ = uniforms_.push(cull);

    gpu::LocalShadowData data{};
    local_planner_.fill(data, settings_.local_normal_offset, enabled);
    local_shadow_alloc_ = uniforms_.push(data);

    settings_.local_shadow_lights_shown = local_planner_.shadowed_lights();
    settings_.local_shadow_layers_shown = local_planner_.used_layers();
    settings_.local_shadow_views_shown = local_view_count_;
}

void Renderer::record_local_shadows(rhi::CommandList& cmd) {
    if (local_view_count_ == 0) return;
    ENGINE_PROFILE_SCOPE("Record local light shadows");
    for (std::uint32_t v = 0; v < local_view_count_; ++v) {
        if (!local_pass_allocs_[v]) continue;
        rhi::RenderPassDesc pass;
        pass.label = "Local light shadow";
        // Only the last view is timed: timings are exclusive (from the end of the previous
        // timed pass), so its time covers every view of the frame.
        pass.timing_slot = v + 1 == local_view_count_ ? kTimingLocalShadows : rhi::kNoTiming;
        pass.depth = {local_shadow_layers_[local_views_[v].layer], rhi::LoadOp::Clear, rhi::StoreOp::Store, 0.0f};
        cmd.begin_render_pass(pass);
        record_batches(cmd, kSetLocal0 + v, BatchPass::Shadow, 0, &local_pass_allocs_[v]);
        record_virtual(cmd, VirtualGeometry::kSetLocal0 + v, BatchPass::Shadow, 0, &local_pass_allocs_[v]);
        cmd.end_render_pass();
    }
}

}  // namespace engine
