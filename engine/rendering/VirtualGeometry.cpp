#include "rendering/VirtualGeometry.h"

#include <algorithm>
#include <cstring>

#include "assets/ClusterLod.h"
#include "core/Log.h"
#include "core/Profiler.h"
#include "rendering/DrawBatching.h"
#include "rendering/ShaderHotReload.h"

namespace engine {

namespace {

using S = rhi::ResourceState;

// vgeo_cull.slang: kLoopThreads = kLoopGroups * 64 threads loop over the lists.
constexpr std::uint32_t kLoopGroups = 256;
constexpr std::uint32_t kStateUints = 64;
// State counters (vgeo_cull.slang kSt*).
constexpr std::uint32_t kStQueue = 0;
constexpr std::uint32_t kStLeaves = 32;
constexpr std::uint32_t kStVisible = 33;
constexpr std::uint32_t kStRetry = 34;
constexpr std::uint32_t kStDropped = 35;
constexpr std::uint32_t kStTotal = 38;
constexpr std::uint32_t kStTested = 39;
constexpr std::uint32_t kStNodes = 40;
constexpr std::uint32_t kStMainTriangles = 41;
constexpr std::uint32_t kStShadowTriangles = 42;
constexpr std::uint32_t kStMainClusters = 43;
constexpr std::uint32_t kStSoftClusters = 44;
constexpr std::uint32_t kStSoftTriangles = 45;
constexpr std::uint32_t kMaxTreeDepth = 32;  // queue counters 0..31

constexpr std::uint32_t kFlagFrustum = 1;
constexpr std::uint32_t kFlagOcclusion = 2;
constexpr std::uint32_t kFlagHistory = 4;
constexpr std::uint32_t kFlagShadows = 8;

std::uint32_t groups_for(std::uint32_t n, std::uint32_t group) { return (n + group - 1) / group; }

}  // namespace

bool VirtualGeometry::init(rhi::Device& device, PipelineRegistry& r, rhi::Format depth_format) {
    ENGINE_PROFILE_FUNCTION();
    device_ = &device;
    frames_ = std::min(device.frames_in_flight(), rhi::kMaxFramesInFlight);
    const rhi::ShaderLibraryHandle lib = r.load(device, "vgeo_cull");
    if (!lib.valid()) return false;
    bool ok = true;
    auto add = [&](const char* entry, std::uint32_t size, rhi::ComputePipelineHandle& out) {
        rhi::ComputePipelineDesc c;
        c.compute = {lib, entry};
        c.thread_group_size = {size, 1, 1};
        c.debug_name = entry;
        ok = r.add(device, c, out) && ok;
    };
    add("vgClear", 64, clear_);
    add("vgSeed", 64, seed_);
    add("vgNodes", 64, nodes_pipeline_);
    add("vgClusters", 64, clusters_pipeline_);
    add("vgRetry", 64, retry_);
    add("vgScan", 256, scan_);
    add("vgScatter", 64, scatter_);
    // Visibility buffer (README "Virtual geometry", "Visibility buffer").
    const rhi::ShaderLibraryHandle raster = r.load(device, "vgeo_raster");
    const rhi::ShaderLibraryHandle tiles = r.load(device, "vgeo_tiles");
    const rhi::ShaderLibraryHandle merge = r.load(device, "vgeo_merge");
    if (!raster.valid() || !tiles.valid() || !merge.valid()) return false;
    auto add_in = [&](rhi::ShaderLibraryHandle l, const char* entry, std::uint32_t size, rhi::ComputePipelineHandle& out) {
        rhi::ComputePipelineDesc c;
        c.compute = {l, entry};
        c.thread_group_size = {size, 1, 1};
        c.debug_name = entry;
        ok = r.add(device, c, out) && ok;
    };
    add_in(raster, "vgSwClear", 64, sw_clear_);
    add_in(raster, "vgSwDepth", 128, sw_depth_);
    add_in(raster, "vgSwIds", 128, sw_ids_);
    add_in(tiles, "vgTileClear", 64, tile_clear_);
    add_in(tiles, "vgTileClassify", 32, tile_classify_);
    add_in(tiles, "vgTileScan", 256, tile_scan_);
    add_in(tiles, "vgTileScatter", 64, tile_scatter_);
    rhi::GraphicsPipelineDesc m;
    m.debug_name = "Virtual geometry merge";
    m.vertex = {merge, "vertexFullscreen"};
    m.fragment = {merge, "fragmentMerge"};
    m.cull_mode = rhi::CullMode::None;
    m.depth = {true, true, rhi::CompareOp::GreaterEqual};
    m.color_count = 1;
    m.color_formats[0] = rhi::Format::R32Uint;
    m.depth_format = depth_format;
    ok = r.add(device, m, merge_pipeline_) && ok;
    ok = object_ring_.init(device, 4096 * sizeof(gpu::VgObject) + 256, "Virtual geometry objects",
                           rhi::BufferUsage::Storage) &&
         ok;
    return ok;
}

void VirtualGeometry::shutdown() {
    if (device_ == nullptr) return;
    destroy_frame_buffers();
    destroy_history();
    destroy_screen();
    if (clusters_.valid()) device_->destroy(clusters_);
    if (nodes_.valid()) device_->destroy(nodes_);
    clusters_ = {};
    nodes_ = {};
    object_ring_.shutdown(*device_);
    batch_count_ = 0;
    device_ = nullptr;
}

std::uint32_t VirtualGeometry::work_uints() const {
    const std::uint64_t n = std::uint64_t{kStateUints} + 2ull * bin_count() + 4ull * capacity_.queue +
                            2ull * capacity_.leaves + 4ull * capacity_.visible + 2ull * capacity_.retry;
    return static_cast<std::uint32_t>(n);
}

bool VirtualGeometry::rebuild_scene(std::span<const VirtualGeometryData* const> models, std::span<ModelBase> bases,
                                    std::uint32_t batch_count, std::uint32_t max_tree_depth) {
    ENGINE_PROFILE_FUNCTION();
    if (device_ == nullptr) return false;
    if (clusters_.valid()) device_->destroy(clusters_);
    if (nodes_.valid()) device_->destroy(nodes_);
    clusters_ = {};
    nodes_ = {};
    batch_count_ = 0;
    scene_bytes_ = 0;
    std::vector<VirtualCluster> clusters;
    std::vector<VirtualNode> nodes;
    std::size_t cluster_total = 0, node_total = 0;
    for (const VirtualGeometryData* d : models) {
        if (d == nullptr) continue;
        cluster_total += d->clusters.size();
        node_total += d->nodes.size();
    }
    if (batch_count == 0 || cluster_total == 0) {
        destroy_frame_buffers();
        return true;
    }
    clusters.reserve(cluster_total);
    nodes.reserve(node_total);
    for (std::size_t m = 0; m < models.size(); ++m) {
        const VirtualGeometryData* d = models[m];
        if (m < bases.size()) bases[m] = {static_cast<std::uint32_t>(clusters.size()), static_cast<std::uint32_t>(nodes.size())};
        if (d == nullptr) continue;
        clusters.insert(clusters.end(), d->clusters.begin(), d->clusters.end());
        nodes.insert(nodes.end(), d->nodes.begin(), d->nodes.end());
    }
    rhi::BufferDesc cb;
    cb.size = clusters.size() * sizeof(VirtualCluster);
    cb.usage = rhi::BufferUsage::Storage;
    cb.debug_name = "Virtual geometry clusters";
    clusters_ = device_->create_buffer(cb, clusters.data());
    rhi::BufferDesc nb;
    nb.size = std::max<std::size_t>(nodes.size(), 1) * sizeof(VirtualNode);
    nb.usage = rhi::BufferUsage::Storage;
    nb.debug_name = "Virtual geometry nodes";
    const VirtualNode empty{};
    nodes_ = device_->create_buffer(nb, nodes.empty() ? &empty : static_cast<const void*>(nodes.data()));
    if (!clusters_.valid() || !nodes_.valid()) {
        ENGINE_LOG_ERROR("Virtual geometry: scene buffers ({} clusters, {} nodes) failed", clusters.size(), nodes.size());
        return false;
    }
    scene_bytes_ = cb.size + nb.size;
    batch_count_ = batch_count;
    tree_depth_ = std::min(max_tree_depth, kMaxTreeDepth);
    if (max_tree_depth > kMaxTreeDepth) {
        ENGINE_LOG_WARN("Virtual geometry: hierarchy depth {} exceeds {}; deeper nodes are not visited", max_tree_depth,
                        kMaxTreeDepth);
    }
    if (!create_frame_buffers()) {
        batch_count_ = 0;
        return false;
    }
    ENGINE_LOG_INFO("Virtual geometry: {} clusters, {} nodes, {} batches, hierarchy depth {} ({:.1f} MB scene, {:.1f} MB lists)",
                    clusters.size(), nodes.size(), batch_count, tree_depth_, static_cast<double>(scene_bytes_) / 1048576.0,
                    static_cast<double>(frame_bytes_ * frames_) / 1048576.0);
    return true;
}

bool VirtualGeometry::create_frame_buffers() {
    destroy_frame_buffers();
    const std::size_t work_bytes = std::size_t{work_uints()} * sizeof(std::uint32_t);
    const std::size_t args_bytes = std::size_t{std::max(bin_count(), 1u)} * kArgsBytes;
    const std::size_t entry_bytes = std::size_t{capacity_.visible} * kEntryUints * sizeof(std::uint32_t);
    bool ok = true;
    for (std::uint32_t f = 0; f < frames_; ++f) {
        rhi::BufferDesc w;
        w.size = work_bytes;
        w.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::CopySrc;
        w.debug_name = "Virtual geometry work";
        work_[f] = device_->create_buffer(w);
        rhi::BufferDesc a;
        a.size = args_bytes;
        a.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::Indirect;
        a.debug_name = "Virtual geometry draw arguments";
        args_[f] = device_->create_buffer(a);
        rhi::BufferDesc e;
        e.size = entry_bytes;
        e.usage = rhi::BufferUsage::Storage;
        e.debug_name = "Virtual geometry draw entries";
        entries_[f] = device_->create_buffer(e);
        rhi::BufferDesc rb;
        rb.size = kStateUints * sizeof(std::uint32_t);
        rb.usage = rhi::BufferUsage::CopyDst;
        rb.memory = rhi::MemoryType::Readback;
        rb.debug_name = "Virtual geometry counters";
        readback_[f] = device_->create_buffer(rb);
        readback_pending_[f] = false;
        ok = ok && work_[f].valid() && args_[f].valid() && entries_[f].valid() && readback_[f].valid();
    }
    frame_bytes_ = work_bytes + args_bytes + entry_bytes;
    if (!ok) {
        ENGINE_LOG_ERROR("Virtual geometry: per-frame lists ({:.1f} MB each) failed", static_cast<double>(frame_bytes_) / 1048576.0);
        destroy_frame_buffers();
    }
    return ok;
}

void VirtualGeometry::destroy_frame_buffers() {
    if (device_ == nullptr) return;
    for (std::uint32_t f = 0; f < rhi::kMaxFramesInFlight; ++f) {
        for (rhi::BufferHandle* b : {&work_[f], &args_[f], &entries_[f], &readback_[f]}) {
            if (b->valid()) device_->destroy(*b);  // released once the frames in flight are done
            *b = {};
        }
        readback_pending_[f] = false;
    }
    frame_bytes_ = 0;
}

void VirtualGeometry::ensure_history(std::uint32_t width, std::uint32_t height) {
    if (history_.valid() && width == history_width_ && height == history_height_) return;
    destroy_history();
    history_levels_count_ = hiz_level_count(width, height, kMaxHistoryLevels);
    rhi::TextureDesc d;
    d.width = hiz_level_size(width, 0);
    d.height = hiz_level_size(height, 0);
    d.mip_levels = history_levels_count_;
    d.format = rhi::Format::R32Float;
    d.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled;
    d.debug_name = "Virtual geometry Hi-Z (history)";
    history_ = device_->create_texture(d);
    bool ok = history_.valid();
    for (std::uint32_t m = 0; ok && m < history_levels_count_; ++m) {
        rhi::TextureViewDesc v;
        v.texture = history_;
        v.base_mip = m;
        v.debug_name = "Virtual geometry Hi-Z (history) level";
        history_levels_[m] = device_->create_texture_view(v);
        ok = history_levels_[m].valid();
    }
    if (!ok) {
        ENGINE_LOG_ERROR("Virtual geometry: history Hi-Z ({}x{}) failed; phase 1 occlusion is off", d.width, d.height);
        destroy_history();
        return;
    }
    history_width_ = width;
    history_height_ = height;
}

void VirtualGeometry::destroy_history() {
    if (device_ == nullptr) return;
    for (rhi::TextureHandle& v : history_levels_) {
        if (v.valid()) device_->destroy(v);
        v = {};
    }
    if (history_.valid()) device_->destroy(history_);
    history_ = {};
    history_levels_count_ = 0;
    history_width_ = history_height_ = 0;
    history_valid_ = false;
}

std::size_t VirtualGeometry::byte_size() const {
    std::size_t history = 0;
    for (std::uint32_t m = 0; m < history_levels_count_; ++m) {
        history += std::size_t{hiz_level_size(history_width_, m)} * hiz_level_size(history_height_, m) * 4;
    }
    return scene_bytes_ + frame_bytes_ * frames_ + history + screen_bytes_;
}

// ---- Per frame -----------------------------------------------------------------------------------

void VirtualGeometry::begin_frame() {
    objects_.clear();
    active_ = false;
    if (device_ == nullptr) return;
    frame_ = device_->frame_index() % std::max(frames_, 1u);
    object_ring_.begin_frame(device_->frame_index());
    if (!readback_pending_[frame_] || !readback_[frame_].valid()) return;
    readback_pending_[frame_] = false;
    const auto* c = static_cast<const std::uint32_t*>(device_->mapped_data(readback_[frame_]));
    if (c == nullptr) return;
    Stats s;
    s.valid = true;
    s.objects = readback_objects_[frame_];
    s.nodes = c[kStNodes];
    s.tested = c[kStTested];
    s.main_clusters = c[kStMainClusters];
    s.main_triangles = c[kStMainTriangles];
    s.shadow_triangles = c[kStShadowTriangles];
    s.retried = c[kStRetry];
    s.entries = c[kStTotal];
    s.dropped = c[kStDropped];
    s.soft_clusters = c[kStSoftClusters];
    s.soft_triangles = c[kStSoftTriangles];
    stats_ = s;
    if (s.dropped == 0) return;
    // A list overflowed (its entries were dropped, or drawn without the occlusion test): the
    // lists that ran out double, once per overflow (allocates in the frame loop: logged).
    Capacity next = capacity_;
    for (std::uint32_t l = 0; l < kMaxTreeDepth; ++l) {
        if (c[kStQueue + l] > next.queue) next.queue = std::max(next.queue * 2, c[kStQueue + l]);
    }
    if (c[kStLeaves] > next.leaves) next.leaves = std::max(next.leaves * 2, c[kStLeaves]);
    if (c[kStVisible] > next.visible) next.visible = std::max(next.visible * 2, c[kStVisible]);
    if (c[kStRetry] > next.retry) next.retry = std::max(next.retry * 2, c[kStRetry]);
    if (next.queue == capacity_.queue && next.leaves == capacity_.leaves && next.visible == capacity_.visible &&
        next.retry == capacity_.retry) {
        // The counters left are the last traversal's: an earlier one overflowed its queue or leaves.
        next.queue *= 2;
        next.leaves *= 2;
    }
    // Stay under 2 GB per buffer (uint offsets in the shaders).
    const Capacity previous = capacity_;
    capacity_ = next;
    if (std::uint64_t{work_uints()} * 4 >= (1ull << 31)) {
        capacity_ = previous;
        ENGINE_LOG_WARN("Virtual geometry: lists at their largest; {} entries dropped this frame", s.dropped);
        return;
    }
    ++growths_;
    ENGINE_LOG_WARN("Virtual geometry: lists grow (queue {}, leaves {}, visible {}, retry {}) after {} dropped entries; "
                    "allocates in the frame loop",
                    capacity_.queue, capacity_.leaves, capacity_.visible, capacity_.retry, s.dropped);
    if (!create_frame_buffers()) {
        capacity_ = previous;
        create_frame_buffers();
    }
}

bool VirtualGeometry::prepare(UniformRing& uniforms, const FrameInputs& in) {
    active_ = false;
    uniforms_ = &uniforms;
    if (!scene_ready() || objects_.empty() || !work_[frame_].valid()) return false;
    const std::size_t bytes = objects_.size() * sizeof(gpu::VgObject);
    if (bytes + 256 > object_ring_.capacity_per_frame()) {
        std::size_t size = std::max<std::size_t>(object_ring_.capacity_per_frame(), 4096);
        while (size < bytes + 256) size *= 2;
        ENGINE_LOG_WARN("Virtual geometry: object ring grows to {} objects (allocates in the frame loop)",
                        size / sizeof(gpu::VgObject));
        if (!object_ring_.resize(*device_, size)) return false;
        object_ring_.begin_frame(device_->frame_index());
    }
    objects_alloc_ = object_ring_.allocate(bytes);
    if (!objects_alloc_) return false;
    std::memcpy(objects_alloc_.cpu, objects_.data(), bytes);

    occlusion_ = in.occlusion && in.current_hiz_levels > 0;
    current_hiz_levels_ = in.current_hiz_levels;
    if (occlusion_) {
        ensure_history(in.render_width, in.render_height);
    } else {
        history_valid_ = false;
    }
    const bool history = occlusion_ && history_valid_ && history_.valid();

    gpu::VgCullData cd{};
    cd.view_proj = in.view_proj;
    cd.history_view_proj = history_view_proj_;
    for (std::size_t p = 0; p < 6; ++p) cd.planes[p] = in.planes[p];
    for (std::size_t c = 0; c < 4; ++c) cd.cascade_view_proj[c] = in.cascade_view_proj[c];
    cd.camera = glm::vec4(in.camera, in.lod_scale);
    cd.hiz = glm::vec4(static_cast<float>(in.render_width), static_cast<float>(in.render_height),
                       static_cast<float>(in.current_hiz_levels), static_cast<float>(history ? history_levels_count_ : 0));
    const std::uint32_t flags = (in.frustum ? kFlagFrustum : 0u) | (occlusion_ ? kFlagOcclusion : 0u) |
                                (history ? kFlagHistory : 0u) | (in.shadows ? kFlagShadows : 0u);
    cd.counts = glm::uvec4(static_cast<std::uint32_t>(objects_.size()), batch_count_, flags, in.shadows ? in.cascade_mask : 0u);
    const std::uint32_t bins = bin_count();
    std::uint32_t at = kStateUints;
    const std::uint32_t counts = at;
    at += bins;
    const std::uint32_t cursors = at;
    at += bins;
    const std::uint32_t queue = at;
    at += 4 * capacity_.queue;
    const std::uint32_t leaves = at;
    at += 2 * capacity_.leaves;
    const std::uint32_t visible = at;
    at += 4 * capacity_.visible;
    const std::uint32_t retry = at;
    cd.layout0 = glm::uvec4(counts, cursors, queue, capacity_.queue);
    cd.layout1 = glm::uvec4(leaves, capacity_.leaves, visible, capacity_.visible);
    cd.layout2 = glm::uvec4(retry, capacity_.retry, kSetLocal0, std::min(in.local_views, kMaxLocalViews));
    traversals_ = 1;
    traversal_ids_[0] = 0;
    for (std::uint32_t c = 0; c < 4; ++c) {
        const float texel = std::max(in.cascade_texel[c] * in.shadow_texel_fraction, 1e-6f);
        cd.cascade_lod[static_cast<int>(c)] = 1.0f / texel;
        if (in.shadows && (in.cascade_mask >> c & 1u) != 0) traversal_ids_[traversals_++] = 1 + c;
    }
    visibility_ = in.visibility && batch_count_ <= kMaxResolveBatches && ensure_screen(in.render_width, in.render_height);
    software_ = visibility_ && in.software && raster_batches_.size() == batch_count_;
    cd.raster_view_proj = in.raster_view_proj;
    cd.raster = glm::vec4(in.pixels_per_unit, in.software_pixels, software_ ? 1.0f : 0.0f, 0.0f);
    cull_alloc_ = uniforms.push(cd);
    if (!cull_alloc_) return false;
    frame_view_proj_ = in.view_proj;
    active_ = true;
    return true;
}

void VirtualGeometry::bind_common(rhi::CommandList& cmd, const UniformRing::Allocation& instances) const {
    cmd.set_uniform_buffer(0, cull_alloc_.buffer, cull_alloc_.offset);
    if (local_alloc_) cmd.set_uniform_buffer(2, local_alloc_.buffer, local_alloc_.offset);
    cmd.set_storage_buffer(8, instances.buffer, instances.offset);
    cmd.set_storage_buffer(9, objects_alloc_.buffer, objects_alloc_.offset);
    cmd.set_storage_buffer(10, nodes_, 0);
    cmd.set_storage_buffer(11, clusters_, 0);
    cmd.set_storage_buffer(12, work_[frame_], 0);
    cmd.set_storage_buffer(13, args_[frame_], 0);
    cmd.set_storage_buffer(14, entries_[frame_], 0);
}

void VirtualGeometry::record_phase1(rhi::CommandList& cmd, const UniformRing::Allocation& instances,
                                    const UniformRing::Allocation& local_cull, rhi::TextureHandle fallback,
                                    std::uint32_t timing_slot) {
    if (!active_) return;
    ENGINE_PROFILE_SCOPE("Record virtual geometry culling");
    local_alloc_ = local_cull;
    const rhi::BufferHandle work = work_[frame_];
    const rhi::TextureHandle history = history_valid_ && history_.valid() ? history_ : fallback;
    // Every dispatch is a compute pass of its own: Vulkan needs a buffer barrier between them.
    auto pass = [&](rhi::ComputePipelineHandle p, std::uint32_t groups, glm::uvec4 s, std::string_view label,
                    std::uint32_t timing) {
        gpu::VgStep sd;
        sd.step = s;
        const UniformRing::Allocation a = uniforms_->push(sd);
        if (!a) return;
        cmd.begin_compute_pass(label, timing);
        cmd.set_compute_pipeline(p);
        bind_common(cmd, instances);
        cmd.set_uniform_buffer(1, a.buffer, a.offset);
        cmd.set_texture(0, fallback);
        cmd.set_texture(1, history);
        cmd.dispatch(std::max(groups, 1u));
        cmd.end_compute_pass();
        cmd.buffer_barrier(work, S::ShaderWrite, S::ShaderWrite);
    };
    // Vulkan: an earlier frame copied the counters and drew from the lists of this slot.
    cmd.buffer_barrier(work, S::CopySrc, S::ShaderWrite);
    cmd.buffer_barrier(args_[frame_], S::IndirectArgument, S::ShaderWrite);
    cmd.buffer_barrier(entries_[frame_], S::ShaderRead, S::ShaderWrite);
    const auto objects = static_cast<std::uint32_t>(objects_.size());
    pass(clear_, kLoopGroups, glm::uvec4(0u), "Virtual geometry: clear", rhi::kNoTiming);
    // The camera's traversal, then each cascade's (its own, coarser cut).
    for (std::uint32_t t = 0; t < traversals_; ++t) {
        const std::uint32_t id = traversal_ids_[t];
        if (t > 0) pass(clear_, 1, glm::uvec4(1u, 0u, 0u, 0u), "Virtual geometry: next traversal", rhi::kNoTiming);
        pass(seed_, groups_for(objects, 64), glm::uvec4(0u, 1u, 0u, id), "Virtual geometry: roots", rhi::kNoTiming);
        for (std::uint32_t l = 0; l < tree_depth_; ++l) {
            pass(nodes_pipeline_, kLoopGroups, glm::uvec4(l, 1u, 0u, id), "Virtual geometry: nodes", rhi::kNoTiming);
        }
        pass(clusters_pipeline_, kLoopGroups, glm::uvec4(0u, 1u, 0u, id), "Virtual geometry: clusters", rhi::kNoTiming);
    }
    pass(scan_, 1, glm::uvec4(0u, 1u, 0u, bin_count()), "Virtual geometry: arguments", rhi::kNoTiming);
    cmd.buffer_barrier(args_[frame_], S::ShaderWrite, S::IndirectArgument);
    pass(scatter_, kLoopGroups, glm::uvec4(0u, 1u, 0u, 0u), "Virtual geometry: lists", timing_slot);
    cmd.buffer_barrier(entries_[frame_], S::ShaderWrite, S::ShaderRead);
    if (!occlusion_) {
        cmd.buffer_barrier(work, S::ShaderWrite, S::CopySrc);
        cmd.copy_buffer(work, 0, readback_[frame_], 0, kStateUints * sizeof(std::uint32_t));
        readback_pending_[frame_] = true;
        readback_objects_[frame_] = objects;
    }
}

void VirtualGeometry::record_phase2(rhi::CommandList& cmd, const UniformRing::Allocation& instances,
                                    rhi::TextureHandle current_hiz, rhi::TextureHandle fallback, std::uint32_t timing_slot) {
    if (!active_ || !occlusion_ || !current_hiz.valid()) return;
    ENGINE_PROFILE_SCOPE("Record virtual geometry culling (phase 2)");
    const rhi::BufferHandle work = work_[frame_];
    auto pass = [&](rhi::ComputePipelineHandle p, std::uint32_t groups, glm::uvec4 s, std::string_view label,
                    std::uint32_t timing) {
        gpu::VgStep sd;
        sd.step = s;
        const UniformRing::Allocation a = uniforms_->push(sd);
        if (!a) return;
        cmd.begin_compute_pass(label, timing);
        cmd.set_compute_pipeline(p);
        bind_common(cmd, instances);
        cmd.set_uniform_buffer(1, a.buffer, a.offset);
        cmd.set_texture(0, current_hiz);
        cmd.set_texture(1, fallback);
        cmd.dispatch(std::max(groups, 1u));
        cmd.end_compute_pass();
        cmd.buffer_barrier(work, S::ShaderWrite, S::ShaderWrite);
    };
    cmd.buffer_barrier(args_[frame_], S::IndirectArgument, S::ShaderWrite);
    cmd.buffer_barrier(entries_[frame_], S::ShaderRead, S::ShaderWrite);
    pass(retry_, kLoopGroups, glm::uvec4(0u, 2u, 0u, 0u), "Virtual geometry: retry", rhi::kNoTiming);
    pass(scan_, 1, glm::uvec4(0u, 2u, kSetMain2 * batch_count_, batch_count_), "Virtual geometry: arguments (phase 2)",
         rhi::kNoTiming);
    if (software_) {
        // The software rasterizer's phase 2 clusters, after everything so far.
        pass(scan_, 1, glm::uvec4(0u, 2u, kSetSoft2 * batch_count_, batch_count_),
             "Virtual geometry: software arguments (phase 2)", rhi::kNoTiming);
    }
    cmd.buffer_barrier(args_[frame_], S::ShaderWrite, S::IndirectArgument);
    pass(scatter_, kLoopGroups, glm::uvec4(0u, 2u, 0u, 0u), "Virtual geometry: lists (phase 2)", timing_slot);
    cmd.buffer_barrier(entries_[frame_], S::ShaderWrite, S::ShaderRead);
    cmd.buffer_barrier(work, S::ShaderWrite, S::CopySrc);
    cmd.copy_buffer(work, 0, readback_[frame_], 0, kStateUints * sizeof(std::uint32_t));
    readback_pending_[frame_] = true;
    readback_objects_[frame_] = static_cast<std::uint32_t>(objects_.size());
}

void VirtualGeometry::record_history(rhi::CommandList& cmd, rhi::TextureHandle depth,
                                     rhi::ComputePipelineHandle hiz_pipeline) {
    if (!active_ || !occlusion_ || !history_.valid()) {
        history_valid_ = false;
        return;
    }
    ENGINE_PROFILE_SCOPE("Record virtual geometry history Hi-Z");
    for (std::uint32_t m = 0; m < history_levels_count_; ++m) {
        cmd.barrier(history_levels_[m], S::ShaderRead, S::ShaderWrite);
        cmd.begin_compute_pass("Hi-Z (history)");
        cmd.set_compute_pipeline(hiz_pipeline);
        cmd.set_texture(0, m == 0 ? depth : history_levels_[m - 1]);
        cmd.set_storage_texture(1, history_levels_[m]);
        const std::uint32_t w = hiz_level_size(history_width_, m), h = hiz_level_size(history_height_, m);
        cmd.dispatch(groups_for(w, 8), groups_for(h, 8));
        cmd.end_compute_pass();
        cmd.barrier(history_levels_[m], S::ShaderWrite, S::ShaderRead);
    }
    history_valid_ = true;
    history_view_proj_ = frame_view_proj_;
}

// ---- Visibility buffer ---------------------------------------------------------------------------

bool VirtualGeometry::ensure_screen(std::uint32_t width, std::uint32_t height) {
    if (software_buffer_.valid() && width == screen_width_ && height == screen_height_ && tile_batches_ == batch_count_) return true;
    destroy_screen();
    const std::uint64_t pixels = std::uint64_t{width} * height;
    rhi::BufferDesc sb;
    sb.size = static_cast<std::size_t>(pixels * 2 * sizeof(std::uint32_t));
    sb.usage = rhi::BufferUsage::Storage;
    sb.debug_name = "Virtual geometry software raster";
    software_buffer_ = device_->create_buffer(sb);
    // Resolve tiles: (tile, batch) pairs, at most every tile once per batch up to 8 batches (more
    // distinct materials in most tiles drop pairs: counted, those tiles stay unshaded).
    const std::uint32_t tiles_x = (width + kTileSize - 1) / kTileSize, tiles_y = (height + kTileSize - 1) / kTileSize;
    tile_capacity_ = std::max(tiles_x * tiles_y * std::min(batch_count_, 8u), 1024u);
    auto align64 = [](std::uint32_t n) { return (n + 63u) & ~63u; };
    tile_pairs_uint_ = align64(2 * batch_count_ + 2);
    tile_list_uint_ = align64(tile_pairs_uint_ + 2 * tile_capacity_);
    const std::size_t tile_bytes = std::size_t{tile_list_uint_ + tile_capacity_} * sizeof(std::uint32_t);
    bool ok = software_buffer_.valid();
    for (std::uint32_t f = 0; ok && f < frames_; ++f) {
        rhi::BufferDesc w;
        w.size = tile_bytes;
        w.usage = rhi::BufferUsage::Storage;
        w.debug_name = "Virtual geometry resolve tiles";
        tile_work_[f] = device_->create_buffer(w);
        rhi::BufferDesc a;
        a.size = std::size_t{std::max(batch_count_, 1u)} * kArgsBytes;
        a.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::Indirect;
        a.debug_name = "Virtual geometry resolve arguments";
        tile_args_[f] = device_->create_buffer(a);
        ok = tile_work_[f].valid() && tile_args_[f].valid();
    }
    if (!ok) {
        ENGINE_LOG_ERROR("Virtual geometry: visibility buffer resources ({}x{}) failed; drawing without it", width, height);
        destroy_screen();
        return false;
    }
    screen_width_ = width;
    screen_height_ = height;
    tile_batches_ = batch_count_;
    screen_bytes_ = sb.size + (tile_bytes + std::size_t{std::max(batch_count_, 1u)} * kArgsBytes) * frames_;
    return true;
}

void VirtualGeometry::destroy_screen() {
    if (device_ == nullptr) return;
    if (software_buffer_.valid()) device_->destroy(software_buffer_);
    software_buffer_ = {};
    for (std::uint32_t f = 0; f < rhi::kMaxFramesInFlight; ++f) {
        if (tile_work_[f].valid()) device_->destroy(tile_work_[f]);
        if (tile_args_[f].valid()) device_->destroy(tile_args_[f]);
        tile_work_[f] = tile_args_[f] = {};
    }
    screen_width_ = screen_height_ = 0;
    tile_batches_ = 0;
    screen_bytes_ = 0;
}

void VirtualGeometry::record_software(rhi::CommandList& cmd, const UniformRing::Allocation& instances) {
    if (!software()) return;
    ENGINE_PROFILE_SCOPE("Record virtual geometry software raster");
    // Vulkan: the previous frame's merge read the buffer; the culling wrote the lists and arguments.
    cmd.buffer_barrier(software_buffer_, S::ShaderRead, S::ShaderWrite);
    cmd.buffer_barrier(args_[frame_], S::ShaderWrite, S::ShaderRead);
    cmd.buffer_barrier(work_[frame_], S::ShaderWrite, S::ShaderRead);
    cmd.begin_compute_pass("Virtual geometry: software clear");
    cmd.set_compute_pipeline(sw_clear_);
    cmd.set_uniform_buffer(0, cull_alloc_.buffer, cull_alloc_.offset);
    cmd.set_storage_buffer(15, software_buffer_, 0);
    cmd.dispatch(1024);
    cmd.end_compute_pass();
    cmd.buffer_barrier(software_buffer_, S::ShaderWrite, S::ShaderWrite);
    // Depth, then ids: one dispatch per batch and phase (the batch's model buffers), each of at most
    // 4096 groups (vgeo_cull.slang kSoftGroups; indirect: the culling's counts).
    for (const rhi::ComputePipelineHandle pipeline : {sw_depth_, sw_ids_}) {
        cmd.begin_compute_pass(pipeline == sw_depth_ ? "Virtual geometry: software depth" : "Virtual geometry: software ids");
        cmd.set_compute_pipeline(pipeline);
        cmd.set_uniform_buffer(0, cull_alloc_.buffer, cull_alloc_.offset);
        cmd.set_storage_buffer(8, instances.buffer, instances.offset);
        cmd.set_storage_buffer(9, entries_[frame_], 0);
        cmd.set_storage_buffer(10, args_[frame_], 0);
        cmd.set_storage_buffer(11, work_[frame_], 0);
        cmd.set_storage_buffer(13, clusters_, 0);
        cmd.set_storage_buffer(15, software_buffer_, 0);
        for (std::uint32_t b = 0; b < batch_count_; ++b) {
            const RasterBatch& rb = raster_batches_[b];
            if (!rb.vertices.valid() || !rb.cluster_indices.valid()) continue;
            cmd.set_storage_buffer(12, rb.vertices, 0);
            cmd.set_storage_buffer(14, rb.cluster_indices, 0);
            for (const std::uint32_t set : {kSetSoft1, kSetSoft2}) {
                if (set == kSetSoft2 && !occlusion_) continue;
                gpu::VgStep sd;
                sd.step = glm::uvec4(set * batch_count_ + b, rb.double_sided ? 1u : 0u, 0u, 0u);
                const UniformRing::Allocation a = uniforms_->push(sd);
                if (!a) continue;
                cmd.set_uniform_buffer(1, a.buffer, a.offset);
                cmd.dispatch_indirect(args_[frame_], args_offset(set, b));
            }
        }
        cmd.end_compute_pass();
        cmd.buffer_barrier(software_buffer_, S::ShaderWrite, pipeline == sw_depth_ ? S::ShaderWrite : S::ShaderRead);
    }
}

void VirtualGeometry::record_merge(rhi::CommandList& cmd, rhi::TextureHandle depth, rhi::TextureHandle visibility,
                                   std::uint32_t timing_slot) {
    if (!software()) return;
    gpu::VgMergeData md;
    md.size = glm::uvec4(screen_width_, screen_height_, screen_width_ * screen_height_, 0u);
    const UniformRing::Allocation a = uniforms_->push(md);
    if (!a) return;
    rhi::RenderPassDesc pass;
    pass.label = "Virtual geometry merge";
    pass.timing_slot = timing_slot;
    pass.color_count = 1;
    pass.colors[0] = {visibility, rhi::LoadOp::Load, rhi::StoreOp::Store, {}};
    pass.depth = {depth, rhi::LoadOp::Load, rhi::StoreOp::Store, 0.0f};
    cmd.begin_render_pass(pass);
    cmd.set_pipeline(merge_pipeline_);
    cmd.set_uniform_buffer(0, a.buffer, a.offset);
    cmd.set_storage_buffer(8, software_buffer_, 0);
    cmd.draw(3);
    cmd.end_render_pass();
}

void VirtualGeometry::record_tiles(rhi::CommandList& cmd, rhi::TextureHandle visibility, std::uint32_t timing_slot) {
    if (!visibility_ || !active_) return;
    ENGINE_PROFILE_SCOPE("Record virtual geometry resolve tiles");
    const std::uint32_t tiles_x = (screen_width_ + kTileSize - 1) / kTileSize;
    const std::uint32_t tiles_y = (screen_height_ + kTileSize - 1) / kTileSize;
    gpu::VgTileData td;
    td.size = glm::uvec4(screen_width_, screen_height_, tiles_x, batch_count_);
    td.layout = glm::uvec4(tile_pairs_uint_, tile_list_uint_, tile_capacity_, 0u);
    const UniformRing::Allocation a = uniforms_->push(td);
    if (!a) return;
    const rhi::BufferHandle work = tile_work_[frame_];
    // Vulkan: an earlier frame drew from this slot's tiles and arguments.
    cmd.buffer_barrier(work, S::ShaderRead, S::ShaderWrite);
    cmd.buffer_barrier(tile_args_[frame_], S::IndirectArgument, S::ShaderWrite);
    auto pass = [&](rhi::ComputePipelineHandle p, std::uint32_t gx, std::uint32_t gy, std::string_view label,
                    std::uint32_t timing = rhi::kNoTiming) {
        cmd.begin_compute_pass(label, timing);
        cmd.set_compute_pipeline(p);
        cmd.set_uniform_buffer(0, a.buffer, a.offset);
        cmd.set_texture(0, visibility);
        cmd.set_storage_buffer(8, work, 0);
        cmd.set_storage_buffer(9, entries_[frame_], 0);
        cmd.set_storage_buffer(10, tile_args_[frame_], 0);
        cmd.dispatch(gx, gy);
        cmd.end_compute_pass();
        cmd.buffer_barrier(work, S::ShaderWrite, S::ShaderWrite);
    };
    pass(tile_clear_, groups_for(2 * batch_count_ + 2, 64), 1, "Virtual geometry: tile clear");
    pass(tile_classify_, tiles_x, tiles_y, "Virtual geometry: tile classify");
    pass(tile_scan_, 1, 1, "Virtual geometry: tile arguments");
    pass(tile_scatter_, kLoopGroups, 1, "Virtual geometry: tile lists", timing_slot);
    cmd.buffer_barrier(work, S::ShaderWrite, S::ShaderRead);
    cmd.buffer_barrier(tile_args_[frame_], S::ShaderWrite, S::IndirectArgument);
}

}  // namespace engine
