// GPU-driven, instanced scene draws (Phase 6b; README "GPU-driven rendering"): batches,
// level-of-detail selection, per-frame draw data, the GPU culling passes (two-phase Hi-Z
// occlusion), the CPU culling fallback, batch recording, cascade caching and contact
// shadows; GPU skinning (Phase 8; README "Skinning").

#include <algorithm>
#include <cstring>
#include <limits>
#include <numeric>

#include "core/Log.h"
#include "core/Profiler.h"
#include "rendering/Renderer.h"

namespace engine {
namespace {

bool masked_kind(std::uint32_t kind) { return kind >= 2; }
std::uint32_t groups_for(std::uint32_t size, std::uint32_t group) { return (size + group - 1) / group; }
constexpr std::size_t kArgsBytes = sizeof(rhi::DrawIndexedIndirectArgs);
constexpr std::uint32_t kCullFrustum = 1, kCullOcclusion = 2, kCullShadows = 4;
// Shadow casters use the coarsest level whose error is below this fraction of a texel.
constexpr float kShadowLodTexelFraction = 0.5f;

// Grows a per-frame ring so `bytes` fit (x2 steps, logged: allocates in the frame loop).
bool grow_ring(rhi::Device& device, UniformRing& ring, std::size_t bytes, const char* what) {
    if (bytes <= ring.capacity_per_frame()) return false;
    std::size_t size = std::max<std::size_t>(ring.capacity_per_frame(), 4096);
    while (size < bytes) size *= 2;
    ENGINE_LOG_WARN("Renderer: {} ring grows to {} KB per frame in flight (allocates in the frame loop)", what,
                    size / 1024);
    if (!ring.resize(device, size)) ENGINE_LOG_ERROR("Renderer: {} ring growth failed", what);
    return true;
}

// Sizes a per-frame ring for `bytes` at scene upload time (not the frame loop): no warning.
// True when the ring was reallocated (pointers into its old memory are gone).
bool reserve_ring(rhi::Device& device, UniformRing& ring, std::size_t bytes, const char* what) {
    if (bytes <= ring.capacity_per_frame()) return false;
    const std::size_t size = (bytes + 4095) / 4096 * 4096;
    if (!ring.resize(device, size)) {
        ENGINE_LOG_ERROR("Renderer: {} ring could not be sized to {} KB", what, size / 1024);
        return true;
    }
    ENGINE_LOG_INFO("Renderer: {} ring sized to {} KB per frame in flight at the scene upload", what, size / 1024);
    return true;
}

// Default room for models added while a scene runs (run-time fracture), on top of the
// committed scene and SceneRenderAssets::reserve_*: a quarter more, at least this many.
constexpr std::size_t kHeadroomBatches = 256;
constexpr std::size_t kHeadroomObjects = 256;

}  // namespace

// ---- Capacity (scene upload; may allocate) -----------------------------------------------------

void Renderer::reserve_scene_capacity(const SceneRenderAssets& assets, std::span<const StagedModel> staged) {
    ENGINE_PROFILE_FUNCTION();
    // Batches and objects of the request's models: held ones (kept by the commit) and staged ones.
    std::size_t batches = 0, items = 0, generated_items = 0;
    auto count = [&](const GpuModel& m) {
        for (const DrawItem& d : m.items) batches += d.lod_count;
        items += m.items.size();
        if (m.generated) generated_items += m.items.size();
    };
    for (const RenderModelAsset& a : assets.models) {
        const GpuModel* g = nullptr;
        for (const StagedModel& m : staged) {
            if (m.model.path == a.path && m.model.version == a.version) g = &m.model;
        }
        for (const GpuModel& m : models_) {
            if (g == nullptr && m.vertex_buffer.valid() && m.path == a.path && m.version == a.version) g = &m;
        }
        if (g != nullptr) count(*g);
    }
    // A models-only commit keeps released models' slots (holes) and appends new ones.
    const std::size_t models = models_.size() + staged.size();
    batches += assets.reserve_batches + std::max(batches / 4, kHeadroomBatches);
    // Objects: last frame's, every chunk of every generated model visible at once, the reserve.
    const std::size_t objects = std::max(objects_.size(), items) + generated_items + assets.reserve_objects +
                                kHeadroomObjects;
    const std::size_t instances = std::max(instances_.size(), assets.models.size()) + generated_items +
                                  assets.reserve_objects + kHeadroomObjects;

    if (reserve_ring(*device_, args_ring_, std::size_t{kDrawSets} * batches * kArgsBytes + 256, "draw argument")) {
        // The statistics readback points into the old ring's memory. A models-only upload sizes
        // the ring while the current batches keep rendering until its commit, so a frame slot
        // recorded before the resize still matches batch_info_ and read_gpu_draw_stats() would
        // read freed memory (crashed headless in examples/destruction at the second run-time model).
        for (DrawStatsSlot& st : draw_stats_) st.args = nullptr;
    }
    reserve_ring(*device_, instance_ring_, instances * sizeof(gpu::InstanceData) + 256, "instance");
    reserve_ring(*device_, object_ring_, objects * sizeof(gpu::CullObject) + 256, "cull object");
    reserve_ring(*device_, entry_ring_, std::size_t{kDrawSets} * objects * kMaxDrawLods * sizeof(std::uint32_t) + 256,
                 "draw entry");
    // The commit's per-batch tables (assign/resize within capacity allocate nothing).
    models_.reserve(models);
    batch_info_.reserve(batches);
    batch_order_.reserve(batches);
    batches_.reserve(static_cast<std::uint32_t>(batches));
    cpu_counts_.reserve(std::size_t{kDrawSets} * batches);
    occlusion_counts_.reserve(batches);
    occlusion_first_.reserve(batches);
    for (DrawStatsSlot& st : draw_stats_) st.active.reserve(batches);
    objects_.reserve(objects);
    vgeo_.objects().reserve(objects);
    lod_key_.reserve(objects);
    lod_state_.reserve(objects);
    instances_.reserve(instances);
    std::size_t max_id = 0;
    for (const RenderModelAsset& a : assets.models) max_id = std::max<std::size_t>(max_id, a.id);
    model_slot_.reserve(max_id + 1 + kHeadroomObjects);
}

// ---- Batches (scene commit; may allocate) ------------------------------------------------------

void Renderer::rebuild_batches(bool keep_shadow_cache) {
    ENGINE_PROFILE_FUNCTION();
    batch_info_.clear();
    std::uint32_t next = 0;
    for (std::uint32_t m = 0; m < models_.size(); ++m) {
        GpuModel& model = models_[m];
        for (std::uint32_t k = 0; k < model.items.size(); ++k) {
            DrawItem& d = model.items[k];
            d.batch = next;
            for (std::uint32_t l = 0; l < d.lod_count; ++l) {
                BatchInfo b;
                b.model = m;
                b.item = k;
                b.lod = l;
                b.first_index = d.lods[l].first_index;
                b.index_count = d.lods[l].index_count;
                b.material = d.material;
                b.kind = d.kind;
                batch_info_.push_back(b);
                ++next;
            }
        }
    }
    if (next > kMaxBatchIds) {
        ENGINE_LOG_ERROR("Renderer: {} batches exceed the GPU culling limit of {}; the scene is drawn incompletely",
                         next, kMaxBatchIds);
    }
    batch_order_.resize(next);
    std::iota(batch_order_.begin(), batch_order_.end(), 0u);
    // Pipeline, then buffers, then material: fewest state changes when recording.
    std::sort(batch_order_.begin(), batch_order_.end(), [this](std::uint32_t a, std::uint32_t b) {
        const BatchInfo& x = batch_info_[a];
        const BatchInfo& y = batch_info_[b];
        if (x.kind != y.kind) return x.kind < y.kind;
        if (x.model != y.model) return x.model < y.model;
        if (x.material != y.material) return x.material < y.material;
        return a < b;
    });
    batches_.begin(next);
    cpu_counts_.assign(std::size_t{kDrawSets} * std::max(next, 1u), 0u);
    rebuild_virtual_batches();
    lod_state_.clear();
    lod_key_.clear();
    if (!keep_shadow_cache) {
        shadow_cache_valid_ = 0;
        local_planner_.reset();
    }
    for (DrawStatsSlot& s : draw_stats_) {
        s.args = nullptr;
        s.active.clear();
        s.active.reserve(next);
    }
    // Sized at the upload (reserve_scene_capacity); growing here means it was not (logged).
    frame_loop_growths_ += grow_ring(*device_, args_ring_, std::size_t{kDrawSets} * std::max(next, 1u) * kArgsBytes + 256, "draw argument");
    args_ring_.begin_frame(device_->frame_index());
    ENGINE_LOG_INFO("Renderer: {} batches (model x draw item x LOD) for {} models", next, models_.size());
}

// Virtual geometry (README "Virtual geometry"): one batch per model and virtual draw item, and the
// scene's cluster and node buffers.
void Renderer::rebuild_virtual_batches() {
    vg_batches_.clear();
    std::vector<const VirtualGeometryData*> data(models_.size(), nullptr);
    std::uint32_t depth = 0;
    for (std::uint32_t m = 0; m < models_.size(); ++m) {
        GpuModel& model = models_[m];
        if (!model.virtual_geometry || !model.cluster_index_buffer.valid()) continue;
        data[m] = model.virtual_geometry.get();
        depth = std::max(depth, model.virtual_geometry->tree_depth);
        for (std::uint32_t k = 0; k < model.items.size(); ++k) {
            DrawItem& d = model.items[k];
            if (d.virtual_primitive < 0) continue;
            d.virtual_batch = static_cast<std::uint32_t>(vg_batches_.size());
            vg_batches_.push_back({m, k, d.material, d.kind});
        }
    }
    vg_batch_order_.resize(vg_batches_.size());
    std::iota(vg_batch_order_.begin(), vg_batch_order_.end(), 0u);
    std::sort(vg_batch_order_.begin(), vg_batch_order_.end(), [this](std::uint32_t a, std::uint32_t b) {
        const VirtualBatch& x = vg_batches_[a];
        const VirtualBatch& y = vg_batches_[b];
        if (x.kind != y.kind) return x.kind < y.kind;
        if (x.model != y.model) return x.model < y.model;
        if (x.material != y.material) return x.material < y.material;
        return a < b;
    });
    // The software rasterizer reads each batch's model buffers.
    std::vector<VirtualGeometry::RasterBatch> raster(vg_batches_.size());
    for (std::size_t b = 0; b < vg_batches_.size(); ++b) {
        const GpuModel& model = models_[vg_batches_[b].model];
        const PassKind kind = vg_batches_[b].kind;
        raster[b] = {model.vertex_buffer, model.cluster_index_buffer,
                     kind == PassKind::OpaqueDoubleSided || kind == PassKind::MaskedDoubleSided};
    }
    vgeo_.set_raster_batches(std::move(raster));
    std::vector<VirtualGeometry::ModelBase> bases(models_.size());
    if (!vgeo_.rebuild_scene(data, bases, static_cast<std::uint32_t>(vg_batches_.size()), depth)) {
        ENGINE_LOG_ERROR("Renderer: virtual geometry unavailable; dense meshes are drawn from their LOD levels");
    }
    for (std::uint32_t m = 0; m < models_.size(); ++m) models_[m].virtual_base = bases[m];
}

// Object count of this frame's instances (before LOD selection), for capacity checks.
void Renderer::ensure_draw_capacity(std::size_t objects) {
    const std::size_t n = std::max<std::size_t>(objects, 1);
    frame_loop_growths_ += grow_ring(*device_, instance_ring_, std::max<std::size_t>(instances_.size(), 1) * sizeof(gpu::InstanceData) + 256,
              "instance");
    frame_loop_growths_ += grow_ring(*device_, object_ring_, n * sizeof(gpu::CullObject) + 256, "cull object");
    // Entry slots: each object reserves one slot in every batch (level) it may be drawn with:
    // the camera's level and its cascades' levels, at most kMaxDrawLods distinct ones.
    frame_loop_growths_ += grow_ring(*device_, entry_ring_, std::size_t{kDrawSets} * n * kMaxDrawLods * sizeof(std::uint32_t) + 256,
              "draw entry");
    if (n > visibility_capacity_ || !visibility_buffer_.valid()) {
        std::size_t capacity = std::max<std::size_t>(visibility_capacity_, 4096);
        while (capacity < n) capacity *= 2;
        if (visibility_buffer_.valid()) {
            ++frame_loop_growths_;
            ENGINE_LOG_WARN("Renderer: occlusion visibility buffer grows to {} objects (allocates in the frame loop)",
                            capacity);
            device_->destroy(visibility_buffer_);
        }
        // Zero = not visible last frame: everything goes through phase 2 once.
        const std::vector<std::uint32_t> zeros(capacity, 0u);
        rhi::BufferDesc d;
        d.size = capacity * sizeof(std::uint32_t);
        d.usage = rhi::BufferUsage::Storage;
        d.memory = rhi::MemoryType::GpuOnly;
        d.debug_name = "Occlusion visibility";
        visibility_buffer_ = device_->create_buffer(d, zeros.data());
        visibility_capacity_ = visibility_buffer_.valid() ? capacity : 0;
    }
}

// ---- Cascade cache -----------------------------------------------------------------------------

std::uint32_t Renderer::cascade_update_mask() {
    // Settings that change every cascade's content.
    std::uint64_t key = 0;
    auto mix = [&key](float v) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        key = (key ^ bits) * 0x100000001B3ull;
    };
    mix(settings_.shadow_distance);
    mix(settings_.split_lambda);
    mix(settings_.depth_bias);
    mix(settings_.slope_bias);
    mix(settings_.shadow_cache ? 1.0f : 0.0f);
    mix(static_cast<float>(render_width_));
    if (key != shadow_cache_key_ || warming_up_) {
        shadow_cache_key_ = key;
        shadow_cache_valid_ = 0;
    }
    std::uint32_t mask = 0xFu;
    if (settings_.shadow_cache) {
        // Near cascades every frame; cascades 2 and 3 on alternate frames (one each frame,
        // so the per-frame cost stays even).
        mask = 0x3u | ((frame_counter_ & 1u) == 0 ? 0x4u : 0x8u);
    }
    mask |= ~shadow_cache_valid_ & 0xFu;  // never rendered (or invalidated): now
    return mask;
}

// ---- Per-frame draw data -----------------------------------------------------------------------

void Renderer::read_gpu_draw_stats() {
    DrawStatsSlot& st = draw_stats_[device_->frame_index()];
    if (warming_up_ || st.args == nullptr || st.batch_count != batch_info_.size()) return;
    // The frame that last used this slot has completed (begin_frame waited for it).
    std::uint32_t draws = 0, instances = 0, triangles = 0, shadow_draws = 0, shadow_instances = 0;
    for (const std::uint32_t b : st.active) {
        const std::uint32_t n = st.args[std::size_t{main_set_} * st.batch_count + b].instance_count;
        if (n > 0) {
            ++draws;
            instances += n;
            triangles += n * (batch_info_[b].index_count / 3);
        }
        for (std::uint32_t c = 0; c < kShadowCascades; ++c) {
            const std::uint32_t s = st.args[std::size_t{kSetShadow0 + c} * st.batch_count + b].instance_count;
            if (s > 0) {
                ++shadow_draws;
                shadow_instances += s;
            }
        }
    }
    overlay_info_.draws = draws;
    overlay_info_.instances = instances;
    overlay_info_.shadow_draws = shadow_draws;
    overlay_info_.shadow_instances = shadow_instances;
    triangles_drawn_ = triangles;
}

void Renderer::build_draw_lists() {
    ENGINE_PROFILE_SCOPE("Culling and draw lists");
    gpu_draws_ = graph_built_.gpu_cull;
    main_set_ = gpu_draws_ && graph_built_.occlusion ? kSetMain : kSetPrepass1;
    // Virtual geometry (README "Virtual geometry"): with its passes in the graph, dense static
    // items are drawn as clusters picked on the GPU; otherwise from their LOD levels.
    vgeo_frame_ = gpu_draws_ && graph_built_.vgeo && vgeo_.scene_ready();
    std::vector<gpu::VgObject>& vg_objects = vgeo_.objects();
    vg_objects.clear();
    if (gpu_draws_) read_gpu_draw_stats();
    cull_enabled_ = settings_.frustum_culling && !warming_up_;
    const bool shadows = frame_.shadow_params.w != 0.0f;
    const auto batch_count = static_cast<std::uint32_t>(batch_info_.size());
    objects_.clear();
    batches_.begin(batch_count);
    instances_alloc_ = objects_alloc_ = args_alloc_ = entries_alloc_ = cull_alloc_ = {};
    overlay_info_.culling = gpu_draws_ ? (graph_built_.occlusion ? "GPU + occlusion" : "GPU") : "CPU";
    if (instances_.empty() || batch_count == 0) {
        overlay_info_.cull_objects = 0;
        overlay_info_.draws = overlay_info_.instances = overlay_info_.shadow_draws = overlay_info_.shadow_instances = 0;
        triangles_drawn_ = 0;
        return;
    }
    instances_alloc_ = instance_ring_.allocate(instances_.size() * sizeof(gpu::InstanceData));
    if (!instances_alloc_) return;
    auto* instance_data = static_cast<gpu::InstanceData*>(instances_alloc_.cpu);

    // Level of detail: projected error against a threshold in output pixels.
    const bool use_lod = settings_.lod && !warming_up_;
    const float proj_scale = lod_projection_scale(view_.fov_y, static_cast<float>(std::max(output_height_, 1u)));
    const float threshold = lod_threshold_pixels(settings_.lod_bias);
    const float hysteresis = std::clamp(settings_.lod_hysteresis, 0.0f, 0.9f);
    // LOD cross-fade (LodCrossFade.h): a fading object's old level is a second cull object
    // with the complementary mask, appended after the others (so object indices, which key
    // the hysteresis state, do not move).
    const bool crossfade = use_lod && settings_.lod_crossfade;
    fading_objects_.clear();
    batch_fading_.assign(batch_count, 0);

    lightmapped_instances_ = 0;
    for (std::uint32_t i = 0; i < instances_.size(); ++i) {
        const FrameInstance& fi = instances_[i];
        instance_data[i] = pack_instance(fi.world, fi.previous_world);
        instance_data[i].skin = fi.skin;
        pack_lightmap(fi, instance_data[i]);
        const GpuModel& model = models_[fi.model];
        const bool whole = fi.mesh < 0;
        const MeshInfo* mesh = whole ? nullptr : &model.meshes[static_cast<std::size_t>(fi.mesh)];
        const std::uint32_t count = whole ? static_cast<std::uint32_t>(model.items.size()) : mesh->item_count;
        // Models made of many parts (Sponza) are culled and LOD-selected per part.
        const bool per_item = count > 1;
        for (std::uint32_t k = 0; k < count; ++k) {
            const std::uint32_t item = whole ? k : model.mesh_items[mesh->first_item + k];
            const DrawItem& d = model.items[item];
            if (vgeo_frame_ && d.virtual_primitive >= 0 && !fi.skinned && fi.virtual_geometry) {
                // Culled and LOD-selected per cluster on the GPU (VirtualGeometry).
                const VirtualPrimitive& vp = model.virtual_geometry->primitives[static_cast<std::size_t>(d.virtual_primitive)];
                gpu::VgObject vo;
                vo.instance = i;
                vo.cluster_base = model.virtual_base.cluster;
                vo.node_base = model.virtual_base.node;
                vo.root_first = vp.first_node;
                vo.root_count = vp.level_count;
                vo.batch = d.virtual_batch;
                const auto kind = static_cast<std::uint32_t>(d.kind);
                vo.flags = (fi.casts_shadows ? 1u : 0u) | (masked_kind(kind) ? 2u : 0u) |
                           (d.kind == PassKind::OpaqueDoubleSided || d.kind == PassKind::MaskedDoubleSided ? 4u : 0u);
                vo.scale = fi.scale;
                push_logged(vg_objects, vo, "virtual geometry objects");
                continue;
            }
            Aabb box{fi.bounds_min, fi.bounds_max};
            if (per_item) {
                // A skinned item's bind-pose bounds do not hold once it moves: its posed box.
                box = fi.skinned && d.skinned ? transform_aabb(fi.world, fi.skin_min, fi.skin_max)
                                              : transform_aabb(fi.world, d.bounds_min, d.bounds_max);
            }
            const auto o = static_cast<std::uint32_t>(objects_.size());
            std::uint32_t lod = 0;
            if (use_lod && d.lod_count > 1) {
                const std::uint64_t key = (std::uint64_t{fi.entity} << 32) | (std::uint64_t{fi.model} << 20) | item;
                const bool known = o < lod_key_.size() && lod_key_[o] == key;
                const float dist = distance_to_box(view_.position, box.min, box.max);
                const float ppu =
                    dist > 1e-4f ? proj_scale * fi.scale / dist : std::numeric_limits<float>::infinity();
                const std::span<const float> errors(d.lod_errors.data(), d.lod_count);
                // A new object starts at its plain selection (no hysteresis history yet).
                lod = known ? select_lod(errors, ppu, threshold, lod_state_[o], hysteresis)
                            : select_lod(errors, ppu, threshold, 0, 0.0f);
                if (o >= lod_key_.size()) {
                    lod_key_.push_back(key);  // grows only past the most objects so far
                    lod_state_.push_back(lod);
                    lod_fade_.push_back({});
                } else {
                    if (known) {
                        lod_fade_step(lod_fade_[o], lod_state_[o], lod, crossfade);
                    } else {
                        lod_fade_[o] = {};
                    }
                    lod_key_[o] = key;
                    lod_state_[o] = lod;
                }
            }
            const LodFade fade = use_lod && d.lod_count > 1 && o < lod_fade_.size() ? lod_fade_[o] : LodFade{};
            CpuObject obj;
            obj.bounds_min = box.min;
            obj.bounds_max = box.max;
            obj.instance = i;
            obj.base_batch = d.batch;
            obj.batch = d.batch + lod;
            obj.lod = lod;
            obj.casts_shadows = fi.casts_shadows;
            obj.fade = lod_fade_bits(fade.frames, false);
            // The batch ranges hold every level the object may be drawn with in any set: the
            // camera's and, for casters, each cascade's (coarser where the shadow map's texels
            // are larger than the level's error).
            batches_.add(obj.batch);
            std::uint32_t added = 1u << lod;
            for (std::uint32_t c = 0; c < kShadowCascades; ++c) {
                std::uint32_t sl = lod;
                if (use_lod && fi.casts_shadows && d.lod_count > 1) {
                    sl = shadow_lod(std::span<const float>(d.lod_errors.data(), d.lod_count), fi.scale,
                                    cascades_.texel_world[c], kShadowLodTexelFraction, lod);
                }
                obj.shadow_lods[c] = static_cast<std::uint8_t>(sl);
                if (fi.casts_shadows && (added >> sl & 1u) == 0) {
                    batches_.add(d.batch + sl);
                    added |= 1u << sl;
                }
            }
            if (fade.frames > 0) {
                // The outgoing level: its batch and shadow levels (never finer than its own
                // camera level), with the complementary mask.
                CpuObject old = obj;
                old.lod = fade.from;
                old.batch = d.batch + fade.from;
                old.fade = lod_fade_bits(fade.frames, true);
                batches_.add(old.batch);
                batch_fading_[obj.batch] = batch_fading_[old.batch] = 1;
                std::uint32_t old_added = 1u << fade.from;
                for (std::uint32_t c = 0; c < kShadowCascades; ++c) {
                    std::uint32_t sl = fade.from;
                    if (fi.casts_shadows) {
                        sl = shadow_lod(std::span<const float>(d.lod_errors.data(), d.lod_count), fi.scale,
                                        cascades_.texel_world[c], kShadowLodTexelFraction, fade.from);
                    }
                    old.shadow_lods[c] = static_cast<std::uint8_t>(sl);
                    batch_fading_[d.batch + sl] = batch_fading_[d.batch + obj.shadow_lods[c]] = 1;
                    if (fi.casts_shadows && (old_added >> sl & 1u) == 0) {
                        batches_.add(d.batch + sl);
                        old_added |= 1u << sl;
                    }
                }
                fading_objects_.push_back(old);
            }
            push_logged(objects_, obj, "cull objects");
        }
    }
    for (const CpuObject& f : fading_objects_) push_logged(objects_, f, "cull objects");
    overlay_info_.vgeo = vgeo_frame_;
    if (vgeo_frame_) {
        const VirtualGeometry::Stats& vs = vgeo_.stats();
        overlay_info_.vgeo_objects = static_cast<std::uint32_t>(vg_objects.size());
        overlay_info_.vgeo_clusters = vs.main_clusters;
        overlay_info_.vgeo_tested = vs.tested;
        overlay_info_.vgeo_retried = vs.retried;
        overlay_info_.vgeo_triangles = vs.main_triangles;
        overlay_info_.vgeo_shadow_triangles = vs.shadow_triangles;
        overlay_info_.vgeo_dropped = vs.dropped;
        overlay_info_.vgeo_mb = static_cast<float>(static_cast<double>(vgeo_.byte_size()) / 1048576.0);
        overlay_info_.vgeo_visibility = graph_built_.vgeo_visibility;
        overlay_info_.vgeo_soft_clusters = vs.soft_clusters;
        overlay_info_.vgeo_soft_triangles = vs.soft_triangles;
        VirtualGeometry::FrameInputs vi;
        vi.view_proj = frame_.unjittered_view_proj;
        for (std::size_t p = 0; p < 6; ++p) vi.planes[p] = frustum_planes_[p];
        for (std::uint32_t c = 0; c < kShadowCascades; ++c) {
            vi.cascade_view_proj[c] = cascades_.view_proj[c];
            vi.cascade_texel[c] = cascades_.texel_world[c];
        }
        vi.shadow_texel_fraction = kShadowLodTexelFraction;
        vi.camera = view_.position;
        vi.lod_scale = proj_scale / std::max(settings_.vgeo_pixel_error, 0.05f);
        vi.render_width = render_width_;
        vi.render_height = render_height_;
        vi.current_hiz_levels = graph_built_.occlusion ? cull_hiz_level_count_ : 0u;
        vi.frustum = cull_enabled_;
        vi.occlusion = cull_enabled_ && graph_built_.occlusion && settings_.occlusion_culling;
        vi.shadows = shadows;
        vi.cascade_mask = cascade_mask_;
        vi.local_views = local_view_count_;
        vi.visibility = graph_built_.vgeo_visibility;
        vi.software = graph_built_.vgeo_software;
        vi.raster_view_proj = frame_.view_proj;
        vi.pixels_per_unit = lod_projection_scale(view_.fov_y, static_cast<float>(std::max(render_height_, 1u)));
        vi.software_pixels = settings_.vgeo_software_pixels;
        vgeo_.prepare(uniforms_, vi);
    }
    batches_.finish(batch_order_);
    const auto n = static_cast<std::uint32_t>(objects_.size());
    const std::uint32_t slots = batches_.total();  // entries per set (objects x levels used)
    overlay_info_.cull_objects = n;
    // Sets in use this frame: the fixed ones and this frame's point/spot light shadow views.
    const std::uint32_t sets = kSetLocal0 + local_view_count_;
    entries_alloc_ = entry_ring_.allocate(std::size_t{sets} * std::max(slots, 1u) * sizeof(std::uint32_t));
    if (!entries_alloc_) return;
    auto* entries = static_cast<std::uint32_t*>(entries_alloc_.cpu);

    if (gpu_draws_) {
        // GPU culling: the arguments (instance counts 0), the cull objects and CullData.
        args_alloc_ = args_ring_.allocate(std::size_t{sets} * batch_count * kArgsBytes);
        objects_alloc_ = object_ring_.allocate(std::size_t{n} * sizeof(gpu::CullObject));
        if (!args_alloc_ || !objects_alloc_ || !visibility_buffer_.valid() || n > visibility_capacity_) {
            args_alloc_ = {};
            return;
        }
        auto* args = static_cast<rhi::DrawIndexedIndirectArgs*>(args_alloc_.cpu);
        for (std::uint32_t s = 0; s < sets; ++s) {
            for (const std::uint32_t b : batches_.active()) {
                rhi::DrawIndexedIndirectArgs a;
                a.index_count = batch_info_[b].index_count;
                a.instance_count = 0;
                a.first_index = batch_info_[b].first_index;
                a.vertex_offset = 0;
                a.first_instance = s * slots + batches_.first(b);
                args[std::size_t{s} * batch_count + b] = a;
            }
        }
        auto* gpu_objects = static_cast<gpu::CullObject*>(objects_alloc_.cpu);
        for (std::uint32_t o = 0; o < n; ++o) {
            const CpuObject& c = objects_[o];
            gpu::CullObject g;
            g.bounds_min = c.bounds_min;
            g.entry = pack_draw_entry(c.instance, c.lod) | c.fade | (c.casts_shadows ? 0x80000000u : 0u);
            g.bounds_max = c.bounds_max;
            g.batch = pack_cull_batch(c.base_batch, c.lod, c.shadow_lods);
            gpu_objects[o] = g;
        }
        gpu::CullData cd{};
        cd.view_proj = frame_.unjittered_view_proj;
        for (std::size_t p = 0; p < frustum_planes_.size(); ++p) cd.planes[p] = frustum_planes_[p];
        for (std::uint32_t c = 0; c < kShadowCascades; ++c) cd.cascade_view_proj[c] = cascades_.view_proj[c];
        const std::uint32_t flags = (cull_enabled_ ? kCullFrustum : 0u) |
                                    (cull_enabled_ && graph_built_.occlusion && settings_.occlusion_culling
                                         ? kCullOcclusion
                                         : 0u) |
                                    (shadows ? kCullShadows : 0u);
        cd.counts = glm::uvec4(n, batch_count, flags, cascade_mask_);
        cd.hiz = glm::vec4(static_cast<float>(render_width_), static_cast<float>(render_height_),
                           static_cast<float>(cull_hiz_level_count_), 0.0f);
        cull_alloc_ = uniforms_.push(cd);
        DrawStatsSlot& st = draw_stats_[device_->frame_index()];
        st.args = warming_up_ ? nullptr : args;
        st.batch_count = batch_count;
        st.active.assign(batches_.active().begin(), batches_.active().end());
        return;
    }

    // CPU fallback: frustum and cascade tests here, entries written directly, plain
    // instanced draws with the CPU's counts.
    std::fill(cpu_counts_.begin(), cpu_counts_.end(), 0u);
    std::uint32_t triangles = 0, instances = 0, shadow_instances = 0;
    for (const CpuObject& c : objects_) {
        const std::uint32_t entry = pack_draw_entry(c.instance, c.lod) | c.fade;
        if (!cull_enabled_ || box_visible(frustum_planes_, c.bounds_min, c.bounds_max)) {
            std::uint32_t& cnt = cpu_counts_[std::size_t{kSetPrepass1} * batch_count + c.batch];
            entries[std::size_t{kSetPrepass1} * slots + batches_.first(c.batch) + cnt++] = entry;
            triangles += batch_info_[c.batch].index_count / 3;
            ++instances;
        }
        if (!c.casts_shadows) continue;
        // Point and spot light shadow views (README "Local light shadows"): the camera's level.
        for (std::uint32_t v = 0; v < local_view_count_; ++v) {
            const LocalShadowView& lv = local_views_[v];
            const glm::vec3 lp(lv.sphere);
            const glm::vec3 d = glm::max(glm::max(c.bounds_min - lp, lp - c.bounds_max), glm::vec3(0.0f));
            if (glm::dot(d, d) > lv.sphere.w * lv.sphere.w) continue;
            if (!box_visible(lv.planes, c.bounds_min, c.bounds_max)) continue;
            std::uint32_t& n = cpu_counts_[std::size_t{kSetLocal0 + v} * batch_count + c.batch];
            entries[std::size_t{kSetLocal0 + v} * slots + batches_.first(c.batch) + n] = entry;
            ++n;
        }
        if (!shadows) continue;
        for (std::uint32_t k = 0; k < kShadowCascades; ++k) {
            if ((cascade_mask_ >> k & 1u) == 0) continue;
            if (cull_enabled_ && !cascade_overlaps(cascades_, k, c.bounds_min, c.bounds_max)) continue;
            const std::uint32_t sb = c.base_batch + c.shadow_lods[k];
            std::uint32_t& cnt = cpu_counts_[std::size_t{kSetShadow0 + k} * batch_count + sb];
            entries[std::size_t{kSetShadow0 + k} * slots + batches_.first(sb) + cnt++] = entry;
            ++shadow_instances;
        }
    }
    std::uint32_t draws = 0, shadow_draws = 0;
    for (const std::uint32_t b : batches_.active()) {
        if (cpu_counts_[std::size_t{kSetPrepass1} * batch_count + b] > 0) ++draws;
        for (std::uint32_t k = 0; k < kShadowCascades; ++k) {
            if (cpu_counts_[std::size_t{kSetShadow0 + k} * batch_count + b] > 0) ++shadow_draws;
        }
    }
    overlay_info_.draws = draws;
    overlay_info_.instances = instances;
    overlay_info_.shadow_draws = shadow_draws;
    overlay_info_.shadow_instances = shadow_instances;
    triangles_drawn_ = triangles;
}

// ---- Recording ----------------------------------------------------------------------------------

void Renderer::bind_batch_pass(rhi::CommandList& cmd, BatchPass pass, std::uint32_t cascade,
                               const UniformRing::Allocation* local_view) {
    const Environment& env = lighting_environment();
    const bool ssao = graph_built_.ssao && ssao_params_;
    cmd.set_sampler(0, material_sampler_);
    if (pass == BatchPass::Shadow) {
        // A point or spot light's view (README "Local light shadows") or a sun cascade.
        const UniformRing::Allocation& sp = local_view != nullptr ? *local_view : shadow_allocs_[cascade];
        if (local_view != nullptr) {
            cmd.set_depth_bias(settings_.local_depth_bias, settings_.local_slope_bias, 0.0f);
        } else {
            cmd.set_depth_bias(settings_.depth_bias, settings_.slope_bias, 0.0f);
        }
        cmd.set_uniform_buffer(0, sp.buffer, sp.offset);
    } else {
        cmd.set_uniform_buffer(0, frame_alloc_.buffer, frame_alloc_.offset);
    }
    if (pass == BatchPass::Forward) {
        cmd.set_texture(5, env.irradiance_cube());
        cmd.set_texture(6, env.prefiltered_cube());
        cmd.set_texture(7, env.brdf_lut());
        cmd.set_texture(8, shadow_map_);
        cmd.set_texture(9, ssao ? ssao_blurred_ : white_linear_);
        cmd.set_texture(10, ssao_depth_.valid() ? ssao_depth_ : white_linear_);
        cmd.set_texture(11, fog_volume_texture());
        cmd.set_texture(12, graph_built_.contact && contact_shadows_.valid() ? contact_shadows_ : white_linear_);
        cmd.set_texture(14, cloud_shadow_texture());
        // Light probes (README "Light probes"): b5, t13 reflection cubes, t15 atlas.
        cmd.set_texture(13, probes_.reflection_cubes());
        cmd.set_texture(15, probe_irradiance_texture());
        // Baked lightmaps (Phase 10b): t16 irradiance, t17 direction.
        cmd.set_texture(16, lightmap_pages_.valid() ? lightmap_pages_.irradiance : dummy_lightmap_);
        cmd.set_texture(17, lightmap_pages_.valid() ? lightmap_pages_.direction : dummy_lightmap_);
        if (const UniformRing::Allocation& pl = probe_lighting(); pl) cmd.set_uniform_buffer(5, pl.buffer, pl.offset);
        // Point and spot light shadows (README "Local light shadows"): b6, t18.
        cmd.set_texture(18, local_shadow_map_);
        if (local_shadow_alloc_) cmd.set_uniform_buffer(6, local_shadow_alloc_.buffer, local_shadow_alloc_.offset);
        cmd.set_sampler(1, linear_clamp_);
        cmd.set_sampler(2, shadow_sampler_);
        cmd.set_sampler(3, data_sampler_);
    }
}

void Renderer::record_batches(rhi::CommandList& cmd, std::uint32_t set, BatchPass pass, std::uint32_t cascade,
                              const UniformRing::Allocation* local_view) {
    if (!instances_alloc_ || !entries_alloc_ || (gpu_draws_ && !args_alloc_)) return;
    const auto batch_count = static_cast<std::uint32_t>(batch_info_.size());
    const std::uint32_t slots = batches_.total();
    const bool ssr_targets = graph_built_.ssr;
    rhi::GraphicsPipelineHandle bound{};
    bool bound_valid = false;
    std::uint32_t bound_model = ~0u, last_material = ~0u;
    for (const std::uint32_t b : batches_.active()) {
        std::uint32_t count = 1;
        if (!gpu_draws_) {
            count = cpu_counts_[std::size_t{set} * batch_count + b];
            if (count == 0) continue;
        }
        const BatchInfo& bi = batch_info_[b];
        const GpuModel& model = models_[bi.model];
        const auto kind = static_cast<std::uint32_t>(bi.kind);
        const bool masked = masked_kind(kind);
        rhi::GraphicsPipelineHandle pipeline;
        switch (pass) {
            case BatchPass::Depth: pipeline = prepass_pipelines_[kind]; break;
            case BatchPass::Forward: pipeline = ssr_targets ? pbr_ssr_pipelines_[kind] : pbr_pipelines_[kind]; break;
            case BatchPass::Shadow: pipeline = masked ? shadow_masked_pipeline_ : shadow_pipeline_; break;
        }
        if (b < batch_fading_.size() && batch_fading_[b] != 0) {  // LOD cross-fade (LodCrossFade.h)
            if (pass == BatchPass::Depth) pipeline = prepass_dither_pipelines_[kind];
            if (pass == BatchPass::Shadow) pipeline = masked ? shadow_masked_dither_pipeline_ : shadow_dither_pipeline_;
        }
        if (!bound_valid || pipeline != bound) {
            bound = pipeline;
            bound_valid = true;
            bound_model = last_material = ~0u;
            cmd.set_pipeline(pipeline);
            cmd.set_storage_buffer(8, instances_alloc_.buffer, instances_alloc_.offset);
            cmd.set_storage_buffer(9, entries_alloc_.buffer, entries_alloc_.offset);
            bind_skinned_vertices(cmd);
            bind_batch_pass(cmd, pass, cascade, local_view);
        }
        if (bi.model != bound_model) {
            cmd.set_vertex_buffer(0, model.vertex_buffer);
            // Lightmap UVs (Phase 10b): read by vertex index in the forward pass.
            if (pass == BatchPass::Forward) cmd.set_storage_buffer(11, model.uv2_buffer.valid() ? model.uv2_buffer : dummy_uv2_, 0);
            cmd.set_index_buffer(model.index_buffer, rhi::IndexType::Uint32);
            bound_model = bi.model;
            last_material = ~0u;
        }
        if ((pass == BatchPass::Forward || masked) && bi.material != last_material) {
            bind_material(cmd, model, model.materials[bi.material], pass == BatchPass::Forward);
            last_material = bi.material;
        }
        if (gpu_draws_) {
            cmd.draw_indexed_indirect(args_alloc_.buffer,
                                      args_alloc_.offset + (std::size_t{set} * batch_count + b) * kArgsBytes);
        } else {
            cmd.draw_indexed(bi.index_count, count, bi.first_index, 0, set * slots + batches_.first(b));
        }
    }
}

void Renderer::record_virtual(rhi::CommandList& cmd, std::uint32_t set, BatchPass pass, std::uint32_t cascade,
                              const UniformRing::Allocation* local_view) {
    if (!vgeo_frame_ || !vgeo_.active() || !instances_alloc_) return;
    const bool ssr_targets = graph_built_.ssr;
    rhi::GraphicsPipelineHandle bound{};
    bool bound_valid = false;
    std::uint32_t bound_model = ~0u, last_material = ~0u;
    for (const std::uint32_t b : vg_batch_order_) {
        const VirtualBatch& vb = vg_batches_[b];
        const GpuModel& model = models_[vb.model];
        const auto kind = static_cast<std::uint32_t>(vb.kind);
        const bool masked = masked_kind(kind);
        rhi::GraphicsPipelineHandle pipeline;
        switch (pass) {
            case BatchPass::Depth: pipeline = vg_prepass_pipelines_[kind]; break;
            case BatchPass::Forward: pipeline = ssr_targets ? vg_pbr_ssr_pipelines_[kind] : vg_pbr_pipelines_[kind]; break;
            case BatchPass::Shadow: pipeline = masked ? vg_shadow_masked_pipeline_ : vg_shadow_pipeline_; break;
        }
        if (!bound_valid || pipeline != bound) {
            bound = pipeline;
            bound_valid = true;
            bound_model = last_material = ~0u;
            cmd.set_pipeline(pipeline);
            cmd.set_storage_buffer(8, instances_alloc_.buffer, instances_alloc_.offset);
            cmd.set_storage_buffer(9, vgeo_.entries(), 0);  // (instance, cluster) pairs
            bind_skinned_vertices(cmd);
            cmd.set_storage_buffer(13, vgeo_.clusters(), 0);
            bind_batch_pass(cmd, pass, cascade, local_view);
        }
        if (vb.model != bound_model) {
            cmd.set_storage_buffer(12, model.vertex_buffer, 0);
            cmd.set_storage_buffer(14, model.cluster_index_buffer, 0);
            if (pass == BatchPass::Forward) cmd.set_storage_buffer(11, model.uv2_buffer.valid() ? model.uv2_buffer : dummy_uv2_, 0);
            bound_model = vb.model;
            last_material = ~0u;
        }
        if ((pass == BatchPass::Forward || masked) && vb.material != last_material) {
            bind_material(cmd, model, model.materials[vb.material], pass == BatchPass::Forward);
            last_material = vb.material;
        }
        cmd.draw_indirect(vgeo_.args(), vgeo_.args_offset(set, b));
    }
}

// Visibility buffer (README "Virtual geometry", "Visibility buffer"): the large clusters of `set`
// into depth and the visibility buffer, one draw per batch (alpha-tested ones test their alpha).
void Renderer::record_visibility_raster(rhi::CommandList& cmd, std::uint32_t set, bool clear, std::uint32_t timing_slot) {
    ENGINE_PROFILE_SCOPE("Record visibility buffer raster");
    rhi::RenderPassDesc pass;
    pass.label = set == VirtualGeometry::kSetMain1 ? "Virtual geometry raster" : "Virtual geometry raster (phase 2)";
    pass.timing_slot = timing_slot;
    pass.color_count = 1;
    pass.colors[0] = {vg_visibility_, clear ? rhi::LoadOp::Clear : rhi::LoadOp::Load, rhi::StoreOp::Store, {0.0f, 0.0f, 0.0f, 0.0f}};
    pass.depth = {depth_, rhi::LoadOp::Load, rhi::StoreOp::Store, 0.0f};
    cmd.begin_render_pass(pass);
    if (vgeo_frame_ && vgeo_.visibility() && instances_alloc_) {
        rhi::GraphicsPipelineHandle bound{};
        bool bound_valid = false;
        std::uint32_t bound_model = ~0u, last_material = ~0u;
        for (const std::uint32_t b : vg_batch_order_) {
            const VirtualBatch& vb = vg_batches_[b];
            const GpuModel& model = models_[vb.model];
            const auto kind = static_cast<std::uint32_t>(vb.kind);
            const rhi::GraphicsPipelineHandle pipeline = vg_visibility_pipelines_[kind];
            if (!bound_valid || pipeline != bound) {
                bound = pipeline;
                bound_valid = true;
                bound_model = last_material = ~0u;
                cmd.set_pipeline(pipeline);
                cmd.set_storage_buffer(8, instances_alloc_.buffer, instances_alloc_.offset);
                cmd.set_storage_buffer(9, vgeo_.entries(), 0);
                bind_skinned_vertices(cmd);
                cmd.set_storage_buffer(13, vgeo_.clusters(), 0);
                bind_batch_pass(cmd, BatchPass::Depth, 0, nullptr);
            }
            if (vb.model != bound_model) {
                cmd.set_storage_buffer(12, model.vertex_buffer, 0);
                cmd.set_storage_buffer(14, model.cluster_index_buffer, 0);
                bound_model = vb.model;
                last_material = ~0u;
            }
            if (masked_kind(kind) && vb.material != last_material) {
                bind_material(cmd, model, model.materials[vb.material], false);
                last_material = vb.material;
            }
            cmd.draw_indirect(vgeo_.args(), vgeo_.args_offset(set, b));
        }
    }
    cmd.end_render_pass();
}

// The forward pass's share of the visibility buffer: per batch, its tiles' quads shade its pixels.
void Renderer::record_resolve(rhi::CommandList& cmd) {
    if (!vgeo_frame_ || !vgeo_.visibility() || !instances_alloc_ || !vg_visibility_.valid()) return;
    cmd.set_pipeline(graph_built_.ssr ? vg_resolve_ssr_pipeline_ : vg_resolve_pipeline_);
    cmd.set_storage_buffer(8, instances_alloc_.buffer, instances_alloc_.offset);
    cmd.set_storage_buffer(9, vgeo_.entries(), 0);
    bind_skinned_vertices(cmd);
    cmd.set_storage_buffer(13, vgeo_.clusters(), 0);
    cmd.set_storage_buffer(15, vgeo_.tile_list(), vgeo_.tile_list_offset());
    bind_batch_pass(cmd, BatchPass::Forward, 0, nullptr);
    cmd.set_texture(19, vg_visibility_);
    std::uint32_t bound_model = ~0u, last_material = ~0u;
    for (const std::uint32_t b : vg_batch_order_) {
        const VirtualBatch& vb = vg_batches_[b];
        const GpuModel& model = models_[vb.model];
        if (vb.model != bound_model) {
            cmd.set_storage_buffer(12, model.vertex_buffer, 0);
            cmd.set_storage_buffer(14, model.cluster_index_buffer, 0);
            cmd.set_storage_buffer(11, model.uv2_buffer.valid() ? model.uv2_buffer : dummy_uv2_, 0);
            bound_model = vb.model;
            last_material = ~0u;
        }
        if (vb.material != last_material) {
            bind_material(cmd, model, model.materials[vb.material], true);
            last_material = vb.material;
        }
        cmd.draw_indirect(vgeo_.tile_args(), vgeo_.tile_args_offset(b));
    }
}

void Renderer::record_cull_phase1(rhi::CommandList& cmd) {
    if (!gpu_draws_ || !args_alloc_ || !cull_alloc_) return;
    ENGINE_PROFILE_SCOPE("Record GPU culling");
    const auto n = static_cast<std::uint32_t>(objects_.size());
    // Vulkan: the arguments were last read as indirect arguments by an earlier frame's
    // passes in another region of the same buffer; the CPU wrote this frame's region.
    cmd.buffer_barrier(args_alloc_.buffer, rhi::ResourceState::IndirectArgument, rhi::ResourceState::ShaderWrite);
    cmd.buffer_barrier(entries_alloc_.buffer, rhi::ResourceState::ShaderRead, rhi::ResourceState::ShaderWrite);
    const bool skinning = skinning_active();
    if (skinning) {
        cmd.buffer_barrier(skinned_vertices_, rhi::ResourceState::ShaderRead, rhi::ResourceState::ShaderWrite);
    }
    cmd.begin_compute_pass("GPU culling (phase 1)", kTimingCull1);
    cmd.set_compute_pipeline(cull_phase1_pipeline_);
    cmd.set_uniform_buffer(0, cull_alloc_.buffer, cull_alloc_.offset);
    if (local_cull_alloc_) cmd.set_uniform_buffer(2, local_cull_alloc_.buffer, local_cull_alloc_.offset);
    cmd.set_texture(0, white_linear_);  // Hi-Z: phase 2 only
    cmd.set_storage_buffer(8, objects_alloc_.buffer, objects_alloc_.offset);
    cmd.set_storage_buffer(10, args_alloc_.buffer, args_alloc_.offset);
    cmd.set_storage_buffer(11, entries_alloc_.buffer, entries_alloc_.offset);
    cmd.set_storage_buffer(12, visibility_buffer_, 0);
    cmd.dispatch(groups_for(n, 64));
    // GPU skinning (README "Skinning") in the same encoder: an encoder of its own would depend
    // on nothing from the previous frame, and Metal would start it while earlier frames still
    // run; the frame's GPU time (command buffer start to end) then counts that overlap
    // (measured: 12 -> 26 ms per frame headless, for the same GPU busy time). Here it starts
    // when culling does, after the previous frame. Its cost is part of the culling time.
    if (skinning) record_skin_dispatches(cmd);
    cmd.end_compute_pass();
    cmd.buffer_barrier(args_alloc_.buffer, rhi::ResourceState::ShaderWrite, rhi::ResourceState::IndirectArgument);
    cmd.buffer_barrier(entries_alloc_.buffer, rhi::ResourceState::ShaderWrite, rhi::ResourceState::ShaderRead);
    if (skinning) {
        cmd.buffer_barrier(skinned_vertices_, rhi::ResourceState::ShaderWrite, rhi::ResourceState::ShaderRead);
    }
}

void Renderer::record_cull_hiz(rhi::CommandList& cmd, std::uint32_t level) {
    if (!gpu_draws_ || level >= cull_hiz_level_count_) return;
    cmd.begin_compute_pass("Hi-Z (culling)");
    cmd.set_compute_pipeline(cull_hiz_pipeline_);
    cmd.set_texture(0, level == 0 ? depth_ : cull_hiz_levels_[level - 1]);
    cmd.set_storage_texture(1, cull_hiz_levels_[level]);
    const std::uint32_t w = hiz_level_size(render_width_, level), h = hiz_level_size(render_height_, level);
    cmd.dispatch(groups_for(w, 8), groups_for(h, 8));
    cmd.end_compute_pass();
}

void Renderer::record_cull_phase2(rhi::CommandList& cmd) {
    if (!gpu_draws_ || !args_alloc_ || !cull_alloc_) return;
    const auto n = static_cast<std::uint32_t>(objects_.size());
    cmd.buffer_barrier(args_alloc_.buffer, rhi::ResourceState::IndirectArgument, rhi::ResourceState::ShaderWrite);
    cmd.buffer_barrier(entries_alloc_.buffer, rhi::ResourceState::ShaderRead, rhi::ResourceState::ShaderWrite);
    cmd.begin_compute_pass("GPU culling (phase 2)", kTimingCull2);
    cmd.set_compute_pipeline(cull_phase2_pipeline_);
    cmd.set_uniform_buffer(0, cull_alloc_.buffer, cull_alloc_.offset);
    cmd.set_texture(0, cull_hiz_);
    cmd.set_storage_buffer(8, objects_alloc_.buffer, objects_alloc_.offset);
    cmd.set_storage_buffer(10, args_alloc_.buffer, args_alloc_.offset);
    cmd.set_storage_buffer(11, entries_alloc_.buffer, entries_alloc_.offset);
    cmd.set_storage_buffer(12, visibility_buffer_, 0);
    cmd.dispatch(groups_for(n, 64));
    cmd.end_compute_pass();
    cmd.buffer_barrier(args_alloc_.buffer, rhi::ResourceState::ShaderWrite, rhi::ResourceState::IndirectArgument);
    cmd.buffer_barrier(entries_alloc_.buffer, rhi::ResourceState::ShaderWrite, rhi::ResourceState::ShaderRead);
}

void Renderer::record_depth_prepass2(rhi::CommandList& cmd) {
    ENGINE_PROFILE_SCOPE("Record depth prepass (phase 2)");
    rhi::RenderPassDesc pass;
    pass.label = "Depth prepass (phase 2)";
    pass.timing_slot = kTimingDepth2;
    pass.depth = {depth_, rhi::LoadOp::Load, rhi::StoreOp::Store, 0.0f};
    cmd.begin_render_pass(pass);
    record_batches(cmd, kSetPrepass2, BatchPass::Depth, 0);
    if (!graph_built_.vgeo_visibility) record_virtual(cmd, VirtualGeometry::kSetMain2, BatchPass::Depth, 0);
    if (graph_built_.vegetation) vegetation_.record_depth_late(cmd, frame_alloc_);  // README "Vegetation", "Hi-Z occlusion"
    cmd.end_render_pass();
}

void Renderer::record_contact_shadows(rhi::CommandList& cmd) {
    gpu::ContactShadowParams p;
    const float w = static_cast<float>(render_width_), h = static_cast<float>(render_height_);
    p.params = glm::vec4(settings_.contact_shadow_length, settings_.contact_shadow_thickness, 12.0f,
                         static_cast<float>(frame_counter_ % 1024));
    p.size = glm::vec4(w, h, 1.0f / w, 1.0f / h);
    const UniformRing::Allocation a = uniforms_.push(p);
    if (!a) return;
    cmd.begin_compute_pass("Contact shadows", kTimingContact);
    cmd.set_compute_pipeline(contact_pipeline_);
    cmd.set_uniform_buffer(0, frame_alloc_.buffer, frame_alloc_.offset);
    cmd.set_uniform_buffer(1, a.buffer, a.offset);
    cmd.set_texture(0, depth_);
    cmd.set_storage_texture(1, contact_shadows_);
    cmd.dispatch(groups_for(render_width_, 8), groups_for(render_height_, 8));
    cmd.end_compute_pass();
}

}  // namespace engine

namespace engine {

// ---- GPU skinning (Phase 8; README "Skinning") --------------------------------------------------

bool Renderer::resize_skinned_vertices(std::uint32_t capacity) {
    capacity = skinned_capacity_for(capacity);
    if (capacity <= skinned_vertex_capacity_ && skinned_buffers_[0].valid()) return true;
    skinned_vertex_capacity_ = 0;
    skinned_vertices_ = {};
    bool ok = true;
    for (std::uint32_t f = 0; f < skinned_buffers_.size(); ++f) {
        rhi::BufferHandle& b = skinned_buffers_[f];
        if (b.valid()) device_->destroy(b);  // kept alive for frames in flight
        b = {};
        if (f >= device_->frames_in_flight() || !ok) continue;
        rhi::BufferDesc d;
        d.size = std::size_t{capacity} * kSkinnedVertexBytes;
        d.usage = rhi::BufferUsage::Storage;
        d.memory = rhi::MemoryType::GpuOnly;
        d.debug_name = "Skinned vertices";
        b = device_->create_buffer(d);
        ok = b.valid();
    }
    if (!ok) {
        for (rhi::BufferHandle& b : skinned_buffers_) {
            if (b.valid()) device_->destroy(b);
            b = {};
        }
        ENGINE_LOG_ERROR("Renderer: skinned vertex buffers ({} vertices) failed", capacity);
        return false;
    }
    skinned_vertex_capacity_ = capacity;
    return true;
}

void Renderer::reserve_skinning(std::size_t vertices, std::size_t matrices) {
    if (vertices > skinned_vertex_capacity_ && resize_skinned_vertices(static_cast<std::uint32_t>(vertices))) {
        ENGINE_LOG_INFO("Renderer: skinned vertex buffers for {} vertices per frame ({:.1f} MB in all)",
                        skinned_vertex_capacity_,
                        static_cast<double>(std::size_t{device_->frames_in_flight()} * skinned_vertex_capacity_ *
                                            kSkinnedVertexBytes) /
                            (1024.0 * 1024.0));
    }
    const std::size_t bytes = 2 * matrices * sizeof(glm::mat4) + 256;
    if (bytes > skin_palette_ring_.capacity_per_frame()) {
        std::size_t size = std::max<std::size_t>(skin_palette_ring_.capacity_per_frame(), 4096);
        while (size < bytes) size *= 2;
        if (!skin_palette_ring_.resize(*device_, size)) ENGINE_LOG_ERROR("Renderer: skinning palette ring failed");
    }
}

void Renderer::add_skin_job(std::uint32_t model, const anim::SkinRange& range) {
    SkinWork w;
    w.model = model;
    w.job.output_first = skinned_vertices_used_;
    // Morph weights for every weight the GPU mesh's targets reference (else drawn unmorphed:
    // a hot reload in progress).
    const GpuModel& gm = models_[model];
    w.job.morph_offset = gm.morph_weight_count > 0 && range.morph_count >= gm.morph_weight_count ? range.morph_offset : ~0u;
    w.job.palette_offset = range.offset;
    w.job.palette_count = range.count;
    skinned_vertices_used_ += models_[model].skin_range.count();
    push_logged(skin_jobs_, w, "skinned instances");
}

void Renderer::drop_skinning() {
    skin_jobs_.clear();
    skinned_vertices_used_ = 0;
    skin_palettes_ = {};
    skin_morph_weights_ = {};
    for (FrameInstance& fi : instances_) {
        fi.skinned = false;
        fi.skin = glm::uvec4(0u);
    }
}

void Renderer::ensure_skinning_capacity() {
    if (skin_jobs_.empty() || skin_frame_ == nullptr) return;
    // More skinned vertices or matrices than ever before (spawned characters): grows x2, logged.
    if (skinned_vertices_used_ > skinned_vertex_capacity_) {
        std::size_t capacity = std::max<std::size_t>(skinned_vertex_capacity_, 4096);
        while (capacity < skinned_vertices_used_) capacity *= 2;
        ++frame_loop_growths_;
        ENGINE_LOG_WARN("Renderer: skinned vertex buffers grow to {} vertices per frame (allocates in the frame loop)",
                        capacity);
        if (!resize_skinned_vertices(static_cast<std::uint32_t>(capacity))) {
            drop_skinning();
            return;
        }
    }
    const std::size_t matrices = skin_frame_->matrices.size();
    // Morph weights share the ring (in matrix-sized units for the growth below).
    const std::size_t weight_matrices = (skin_frame_->morph_weights.size() + 15) / 16;
    if (2 * (matrices + weight_matrices) * sizeof(glm::mat4) + 512 > skin_palette_ring_.capacity_per_frame()) {
        ++frame_loop_growths_;
        ENGINE_LOG_WARN("Renderer: skinning palette ring grows for {} matrices (allocates in the frame loop)", matrices);
        reserve_skinning(0, matrices + weight_matrices);
    }
}

void Renderer::upload_skin_palettes() {
    skin_palettes_ = {};
    skin_morph_weights_ = {};
    skinned_vertices_ = skinned_buffers_[device_->frame_index() % skinned_buffers_.size()];
    if (skin_jobs_.empty() || skin_frame_ == nullptr) return;
    ENGINE_PROFILE_SCOPE("Skinning palettes");
    const std::size_t matrices = skin_frame_->matrices.size();
    const std::size_t bytes = matrices * sizeof(glm::mat4);
    skin_palettes_ = skin_palette_ring_.allocate(2 * bytes);
    if (!skin_palettes_ || !skinned_vertices_.valid() || skinned_vertices_used_ > skinned_vertex_capacity_) {
        drop_skinning();  // drawn in bind pose this frame (the ring logged the overflow)
        return;
    }
    auto* dst = static_cast<std::uint8_t*>(skin_palettes_.cpu);
    std::memcpy(dst, skin_frame_->matrices.data(), bytes);
    std::memcpy(dst + bytes, skin_frame_->previous_matrices.data(), bytes);
    // Morph weights: this frame's, then last frame's (motion vectors).
    const std::size_t weights = skin_frame_->morph_weights.size();
    if (weights > 0 && skin_frame_->previous_morph_weights.size() == weights) {
        const std::size_t wbytes = weights * sizeof(float);
        skin_morph_weights_ = skin_palette_ring_.allocate(2 * wbytes);
        if (skin_morph_weights_) {
            auto* w = static_cast<std::uint8_t*>(skin_morph_weights_.cpu);
            std::memcpy(w, skin_frame_->morph_weights.data(), wbytes);
            std::memcpy(w + wbytes, skin_frame_->previous_morph_weights.data(), wbytes);
        }
    }
    // One dispatch per model (its vertex and weight buffers), up to kSkinJobsPerDispatch instances each.
    std::sort(skin_jobs_.begin(), skin_jobs_.end(), [](const SkinWork& a, const SkinWork& b) {
        return a.model != b.model ? a.model < b.model : a.job.output_first < b.job.output_first;
    });
}

void Renderer::bind_skinned_vertices(rhi::CommandList& cmd) {
    // Read only by skinned instances (InstanceData::skin.w); always bound so that every
    // pipeline that declares it has a valid buffer.
    if (skinned_vertices_.valid()) {
        cmd.set_storage_buffer(10, skinned_vertices_, 0);
    } else {
        cmd.set_storage_buffer(10, instances_alloc_.buffer, instances_alloc_.offset);
    }
}

bool Renderer::skinning_active() const {
    return !skin_jobs_.empty() && skin_palettes_ && skinned_vertices_.valid() && skin_frame_ != nullptr;
}

// Inside an open compute pass: one dispatch per model (up to kSkinJobsPerDispatch instances).
void Renderer::record_skin_dispatches(rhi::CommandList& cmd) {
    ENGINE_PROFILE_SCOPE("Record skinning");
    const auto matrices = static_cast<std::uint32_t>(skin_frame_->matrices.size());
    const auto weights = static_cast<std::uint32_t>(skin_frame_->morph_weights.size());
    cmd.set_compute_pipeline(skin_pipeline_);
    cmd.set_storage_buffer(15, skin_palettes_.buffer, skin_palettes_.offset);
    cmd.set_storage_buffer(9, skinned_vertices_, 0);
    std::size_t i = 0;
    while (i < skin_jobs_.size()) {
        const std::uint32_t model = skin_jobs_[i].model;
        const GpuModel& m = models_[model];
        gpu::SkinDispatch d;
        std::uint32_t n = 0;
        while (i < skin_jobs_.size() && skin_jobs_[i].model == model && n < gpu::kSkinJobsPerDispatch) {
            d.jobs[n++] = skin_jobs_[i++].job;
        }
        d.counts = glm::uvec4(n, matrices, m.skin_range.first, m.skin_range.count());
        const bool morph = m.morph_weight_count > 0 && skin_morph_weights_;
        d.morph = glm::uvec4(morph ? 1u : 0u, weights, m.morph_weight_count, 0u);
        const UniformRing::Allocation a = uniforms_.push(d);
        if (!a || !m.skin_buffer.valid()) continue;
        cmd.set_uniform_buffer(1, a.buffer, a.offset);
        cmd.set_storage_buffer(13, m.vertex_buffer, 0);
        cmd.set_storage_buffer(14, m.skin_buffer, 0);
        // Morph targets (slots 8, 10, 11); without them any valid buffer (not read).
        cmd.set_storage_buffer(8, morph ? m.morph_vertex_buffer : m.skin_buffer, 0);
        cmd.set_storage_buffer(10, morph ? m.morph_delta_buffer : m.skin_buffer, 0);
        if (morph) {
            cmd.set_storage_buffer(11, skin_morph_weights_.buffer, skin_morph_weights_.offset);
        } else {
            cmd.set_storage_buffer(11, skin_palettes_.buffer, skin_palettes_.offset);
        }
        cmd.dispatch(groups_for(m.skin_range.count(), 64), n);
    }
}

// CPU culling: skinning is a pass of its own (with GPU culling it runs in culling phase 1's
// encoder; see record_cull_phase1).
void Renderer::record_skinning(rhi::CommandList& cmd) {
    if (!skinning_active()) return;
    // Vulkan: last read as vertex data by the frame that used this buffer before.
    cmd.buffer_barrier(skinned_vertices_, rhi::ResourceState::ShaderRead, rhi::ResourceState::ShaderWrite);
    cmd.begin_compute_pass("Skinning", kTimingSkinning);
    record_skin_dispatches(cmd);
    cmd.end_compute_pass();
    cmd.buffer_barrier(skinned_vertices_, rhi::ResourceState::ShaderWrite, rhi::ResourceState::ShaderRead);
}

}  // namespace engine
