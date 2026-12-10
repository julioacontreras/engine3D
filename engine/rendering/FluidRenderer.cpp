#include "rendering/FluidRenderer.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "core/Log.h"
#include "core/Profiler.h"

namespace engine {
namespace {

// Mirrors of shaders/include/fluid_common.slang.
constexpr std::uint32_t kStateSize = 320;
constexpr std::uint32_t kStateDispatch = 8;
constexpr std::uint32_t kStateDraw = 12;
constexpr std::uint32_t kStateBodies = 32;
constexpr std::uint32_t kGroup = 128;
constexpr std::uint32_t kScanBlock = 1024;
constexpr float kImpulseScale = 1000.0f;
constexpr std::uint32_t kColumnStride = 5;  // water columns (fluid_common.slang)
constexpr float kColumnVelScale = 1000.0f;
// Thickness splats are spheres of twice the particle radius; this keeps each one's integral at
// the spacing^3 of water it stands for (8 r^3 / (0.8 pi (2r)^3)).
// The depth splats' radius in particle radii (the surface's sphere; see fluid_splat.slang).
constexpr float kSurfaceSplat = 1.7f;
constexpr float kThicknessScale = 8.0f / (0.8f * 3.14159265f * 8.0f);
// Anisotropic splats: the ellipsoid's radius per unit axis scale, in particle radii.
constexpr float kAnisoSplat = 1.25f;
constexpr std::uint32_t kDrawAnisotropic = 1u, kDrawCullInterior = 2u;  // FluidDraw.offsets.w (fluid_draw.slang)
// Float4s per particle in the work buffer: two particle arrays of three, two predictions,
// vorticity, lambda / density, three anisotropy arrays.
constexpr std::uint32_t kWorkFloat4s = 13;
constexpr std::uint32_t kMaxOccupancy = 16384;  // coarse cells of the buoyancy readback

struct DrawGpu {
    glm::vec4 particle, absorption, scatter, thickness, spray;
    glm::uvec4 offsets;
    glm::vec4 surface;
};
struct SmoothGpu {
    glm::vec4 params;
    glm::ivec4 direction;
    glm::ivec4 rect;
};

std::uint32_t groups_for(std::uint32_t n, std::uint32_t g) { return (n + g - 1) / g; }

}  // namespace

// FluidSimParams in include/fluid_common.slang.
struct FluidRenderer::SimParams {
    glm::vec4 domain_min, domain_max, grid_origin;
    glm::uvec4 grid_dims;
    glm::vec4 solver, solver2, step, gravity, ground, foam;
    glm::uvec4 counts, work, work2, grid, input, spawn, scan, columns;
};
static_assert(sizeof(glm::vec4) * 10 + sizeof(glm::uvec4) * 9 == 304);

bool FluidRenderer::init(rhi::Device& device, PipelineRegistry& r, const Formats& f) {
    ENGINE_PROFILE_FUNCTION();
    device_ = &device;
    frames_in_flight_ = device.frames_in_flight();
    // Development overrides (README "Development overrides"): measure the simulation and the
    // drawing apart.
    if (const char* e = std::getenv("ENGINE_FLUID_DRAW"); e != nullptr && e[0] == '0') draw_enabled_ = false;
    if (const char* e = std::getenv("ENGINE_FLUID_SIM"); e != nullptr && e[0] == '0') sim_enabled_ = false;
    // ENGINE_FLUID_ANISOTROPIC=0: spheres whatever the scene says; ENGINE_FLUID_CULL_INTERIOR=0:
    // every particle into the depth and the shadow (to measure them).
    if (const char* e = std::getenv("ENGINE_FLUID_ANISOTROPIC"); e != nullptr && e[0] == '0') aniso_enabled_ = false;
    if (const char* e = std::getenv("ENGINE_FLUID_CULL_INTERIOR"); e != nullptr && e[0] == '0') cull_interior_ = false;
    const rhi::ShaderLibraryHandle sim = r.load(device, "fluid_simulate");
    const rhi::ShaderLibraryHandle splat = r.load(device, "fluid_splat");
    const rhi::ShaderLibraryHandle smooth = r.load(device, "fluid_smooth");
    const rhi::ShaderLibraryHandle copy = r.load(device, "fluid_copy");
    const rhi::ShaderLibraryHandle comp = r.load(device, "fluid_composite");
    if (!sim.valid() || !splat.valid() || !smooth.valid() || !copy.valid() || !comp.valid()) return false;
    bool ok = true;
    auto compute = [&](std::string_view entry, std::uint32_t threads, rhi::ComputePipelineHandle& out) {
        rhi::ComputePipelineDesc c;
        c.compute = {sim, entry};
        c.thread_group_size = {threads, 1, 1};
        c.debug_name = entry;
        ok = r.add(device, c, out) && ok;
    };
    compute("fluidBegin", 64, begin_);
    compute("fluidSpawnArgs", 1, spawn_args_);
    compute("fluidSpawn", 64, spawn_);
    compute("fluidPredict", kGroup, predict_);
    compute("fluidScanBlocks", 512, scan_blocks_);
    compute("fluidScanSums", 512, scan_sums_);
    compute("fluidScanAdd", 256, scan_add_);
    compute("fluidReorder", kGroup, reorder_);
    compute("fluidCount", 1, count_);
    compute("fluidNeighbours", kGroup, neighbours_);
    compute("fluidLambda", kGroup, lambda_);
    compute("fluidDelta", kGroup, delta_);
    compute("fluidVorticity", kGroup, vorticity_);
    compute("fluidFinish", kGroup, finish_);
    compute("fluidStats", 64, stats_pipeline_);
    compute("fluidColumns", 64, columns_pipeline_);
    compute("fluidExport", kGroup, export_);
    compute("fluidOccupancy", 64, occupancy_pipeline_);
    {
        rhi::ComputePipelineDesc c;
        c.compute = {smooth, "fluidSmooth"};
        c.thread_group_size = {8, 8, 1};
        c.debug_name = "Fluid smoothing";
        ok = r.add(device, c, smooth_) && ok;
    }
    rhi::GraphicsPipelineDesc d;
    d.debug_name = "Fluid depth";
    d.vertex = {splat, "fluidDepthVertex"};
    d.fragment = {splat, "fluidDepthFragment"};
    d.cull_mode = rhi::CullMode::None;
    d.depth = {true, true, rhi::CompareOp::Greater};
    d.depth_format = kZBufferFormat;
    d.color_count = 2;
    d.color_formats[0] = kDepthFormat;
    d.color_formats[1] = kMotionFormat;
    ok = r.add(device, d, depth_pipeline_) && ok;
    rhi::GraphicsPipelineDesc s;
    s.debug_name = "Fluid shadow";
    s.vertex = {splat, "fluidShadowVertex"};
    s.fragment = {splat, "fluidShadowFragment"};
    s.cull_mode = rhi::CullMode::None;
    s.depth = {true, true, rhi::CompareOp::GreaterEqual};
    s.depth_bias = true;
    s.depth_format = f.shadow;
    ok = r.add(device, s, shadow_pipeline_) && ok;
    rhi::GraphicsPipelineDesc t;
    t.debug_name = "Fluid thickness";
    t.vertex = {splat, "fluidThicknessVertex"};
    t.fragment = {splat, "fluidThicknessFragment"};
    t.cull_mode = rhi::CullMode::None;
    t.color_count = 1;
    t.color_formats[0] = kThicknessFormat;
    t.blend[0] = {true, rhi::BlendFactor::One, rhi::BlendFactor::One, rhi::BlendOp::Add,
                  rhi::BlendFactor::One, rhi::BlendFactor::One, rhi::BlendOp::Add, 0xF};
    ok = r.add(device, t, thickness_pipeline_) && ok;
    rhi::GraphicsPipelineDesc cp;
    cp.debug_name = "Fluid scene copy";
    cp.vertex = {copy, "fluidCopyVertex"};
    cp.fragment = {copy, "fluidCopyFragment"};
    cp.cull_mode = rhi::CullMode::None;
    cp.color_count = 2;
    cp.color_formats[0] = kCopyColorFormat;
    cp.color_formats[1] = kCopyDepthFormat;
    ok = r.add(device, cp, copy_pipeline_) && ok;
    for (std::uint32_t s = 0; s < 2; ++s) {
        rhi::GraphicsPipelineDesc c;
        c.debug_name = s == 0 ? "Fluid surface" : "Fluid surface (SSR)";
        c.vertex = {comp, "fluidFullscreenVertex"};
        c.fragment = {comp, s == 0 ? "fluidComposite" : "fluidCompositeSsr"};
        c.cull_mode = rhi::CullMode::None;
        c.depth = {true, true, rhi::CompareOp::GreaterEqual};
        c.depth_format = f.depth;
        c.color_count = s == 0 ? 2 : 4;
        c.color_formats[0] = f.hdr;
        c.color_formats[1] = f.motion;
        c.color_formats[2] = f.ssr_normal;
        c.color_formats[3] = f.ssr_reflection;
        ok = r.add(device, c, composite_pipeline_[s]) && ok;
        rhi::GraphicsPipelineDesc sp = c;
        sp.debug_name = s == 0 ? "Fluid spray" : "Fluid spray (SSR)";
        sp.vertex = {comp, "fluidSprayVertex"};
        sp.fragment = {comp, "fluidSprayFragment"};
        sp.depth = {true, false, rhi::CompareOp::GreaterEqual};
        sp.blend[0] = {true, rhi::BlendFactor::One, rhi::BlendFactor::OneMinusSrcAlpha, rhi::BlendOp::Add,
                       rhi::BlendFactor::One, rhi::BlendFactor::OneMinusSrcAlpha, rhi::BlendOp::Add, 0xF};
        for (std::uint32_t k = 1; k < sp.color_count; ++k) sp.blend[k].write_mask = 0;
        ok = r.add(device, sp, spray_pipeline_[s]) && ok;
    }
    if (!ok) return false;

    const std::uint16_t quad[6] = {0, 1, 2, 2, 1, 3};
    rhi::BufferDesc bd;
    bd.size = sizeof(quad);
    bd.usage = rhi::BufferUsage::Index;
    bd.debug_name = "Fluid quad indices";
    quad_indices_ = device.create_buffer(bd, quad);
    rhi::TextureDesc td;
    td.width = td.height = 2;
    td.format = rhi::Format::R32Float;
    td.usage = rhi::TextureUsage::Sampled;
    td.debug_name = "Fluid ground (none)";
    const float zeros[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const rhi::TextureMipData mip{zeros, 0};
    dummy_ground_ = device.create_texture(td, std::span<const rhi::TextureMipData>(&mip, 1));
    if (!quad_indices_.valid() || !dummy_ground_.valid()) return false;
    if (!params_ring_.init(device, 256 * 1024, "Fluid simulation parameters", rhi::BufferUsage::Uniform)) return false;
    if (!input_ring_.init(device, 32 * 1024, "Fluid frame input", rhi::BufferUsage::Storage)) return false;
    return true;
}

void FluidRenderer::release_pool() {
    if (device_ == nullptr) return;
    auto release = [&](auto& h) {
        if (h.valid()) device_->destroy(h);
        h = {};
    };
    release(work_);
    release(grid_buffer_);
    release(stats_buffer_);
    release(ground_);
    committed_ = false;
    capacity_ = 0;
    gpu_bytes_ = 0;
    slots_ = {};
}

void FluidRenderer::shutdown(rhi::Device& device) {
    if (device_ == nullptr) return;
    release_pool();
    params_ring_.shutdown(device);
    input_ring_.shutdown(device);
    if (quad_indices_.valid()) device.destroy(quad_indices_);
    if (dummy_ground_.valid()) device.destroy(dummy_ground_);
    quad_indices_ = {};
    dummy_ground_ = {};
    device_ = nullptr;
}

// ---- Scene commit ----------------------------------------------------------------------------

void FluidRenderer::commit(const RenderFluidAsset& asset) {
    ENGINE_PROFILE_FUNCTION();
    if (device_ == nullptr) return;
    release_pool();
    if (!asset.enabled) return;
    std::string error;
    if (!fluid::validate(asset.desc, error)) {
        ENGINE_LOG_ERROR("Fluid: {}; no fluid", error);
        return;
    }
    desc_ = asset.desc;
    origin_ = asset.origin;
    grid_ = fluid::grid_layout(desc_);
    rest_ = fluid::rest_lattice(fluid::spacing(desc_), fluid::kernel_radius(desc_));
    capacity_ = desc_.max_particles;

    const std::uint32_t elements = grid_.cells + 1;
    grid_count_ = kStateSize;
    grid_start_ = grid_count_ + elements;
    grid_sums_ = grid_start_ + elements + 1;
    grid_rank_ = grid_sums_ + kScanBlock;
    grid_nbr_count_ = grid_rank_ + 2u * capacity_;
    grid_nbr_ = grid_nbr_count_ + capacity_;
    // The neighbour lists are in blocks of 32 particles (fluid_simulate.slang neighbourBase).
    grid_columns_ = grid_nbr_ + fluid::kMaxNeighbours * ((capacity_ + 31u) & ~31u);
    columns_ = grid_.dims.x * grid_.dims.z;
    const std::size_t grid_uints = std::size_t{grid_columns_} + std::size_t{columns_} * kColumnStride;
    // The occupancy for buoyancy: blocks of occupancy_k_^3 cells, at most kMaxOccupancy of them.
    occupancy_k_ = 1;
    for (;;) {
        occupancy_dims_ = (grid_.dims + occupancy_k_ - 1u) / occupancy_k_;
        if (occupancy_dims_.x * occupancy_dims_.y * occupancy_dims_.z <= kMaxOccupancy) break;
        ++occupancy_k_;
    }
    occupancy_ = occupancy_dims_.x * occupancy_dims_.y * occupancy_dims_.z;
    // Per frame slot: the state block, then the water columns (256-byte aligned for buffer offsets).
    stats_stride_ = (kStatsBytes + columns_ * kColumnStride * 4u + occupancy_ * 4u + 255u) & ~255u;

    rhi::BufferDesc bd;
    bd.size = std::size_t{capacity_} * kWorkFloat4s * sizeof(glm::vec4);
    bd.usage = rhi::BufferUsage::Storage;
    bd.debug_name = "Fluid particles";
    work_ = device_->create_buffer(bd);
    // Zeroed: no particles, empty cells, no draw.
    const std::vector<std::uint32_t> zeros(grid_uints, 0u);
    bd.size = grid_uints * sizeof(std::uint32_t);
    bd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::Indirect;
    bd.debug_name = "Fluid grid and state";
    grid_buffer_ = device_->create_buffer(bd, zeros.data());
    bd.size = std::size_t{stats_stride_} * frames_in_flight_;
    bd.usage = rhi::BufferUsage::Storage;
    bd.memory = rhi::MemoryType::Readback;
    bd.debug_name = "Fluid statistics";
    stats_buffer_ = device_->create_buffer(bd);
    if (!work_.valid() || !grid_buffer_.valid() || !stats_buffer_.valid()) {
        ENGINE_LOG_ERROR("Fluid: buffers for {} particles could not be created; no fluid", capacity_);
        release_pool();
        return;
    }
    gpu_bytes_ = std::uint64_t{capacity_} * kWorkFloat4s * 16u + grid_uints * 4u + std::uint64_t{stats_stride_} * frames_in_flight_;

    ground_samples_ = 0;
    if (asset.ground && asset.ground->valid() && desc_.collide_terrain) {
        const fluid::GroundGrid& g = *asset.ground;
        rhi::TextureDesc td;
        td.width = td.height = g.samples;
        td.format = rhi::Format::R32Float;
        td.usage = rhi::TextureUsage::Sampled;
        td.debug_name = "Fluid ground heights";
        const rhi::TextureMipData mip{g.heights.data(), 0};
        ground_ = device_->create_texture(td, std::span<const rhi::TextureMipData>(&mip, 1));
        if (ground_.valid()) {
            ground_samples_ = g.samples;
            ground_spacing_ = g.spacing;
            ground_origin_ = g.origin;
            gpu_bytes_ += std::uint64_t{g.samples} * g.samples * 4u;
        }
    }
    current_ = 0;
    generation_ = ~0ull;
    committed_ = true;
    ENGINE_LOG_INFO("Fluid: pool of {} particles (radius {:.3f} m), grid {}x{}x{} cells of {:.3f} m, {:.1f} MB GPU{}",
                    capacity_, desc_.particle_radius, grid_.dims.x, grid_.dims.y, grid_.dims.z, grid_.cell,
                    static_cast<double>(gpu_bytes_) / (1024.0 * 1024.0), ground_samples_ > 0 ? ", terrain floor" : "");
}

// ---- Per frame -------------------------------------------------------------------------------

void FluidRenderer::set(const RenderFluid& f) {
    fluid_ = f;
    have_frame_ = committed_ && f.enabled && f.desc != nullptr;
    if (!have_frame_) return;
    if (f.generation != generation_) {
        generation_ = f.generation;
        clear_pending_ = true;
        slots_ = {};
    }
    if (f.frame.clear) clear_pending_ = true;
}

void FluidRenderer::prepare(UniformRing& uniforms, const FrameInputs& in) {
    stats_ = {};
    visible_ = false;
    input_alloc_ = draw_alloc_ = {};
    shadow_allocs_ = {};
    if (!committed_) return;
    ENGINE_PROFILE_SCOPE("Fluid prepare");
    frame_index_ = in.frame_index;
    frame_dt_ = std::max(in.frame_dt, 1e-4f);
    simulate_ = in.simulate;
    render_width_ = in.render_width;
    render_height_ = in.render_height;
    surface_scale_ = in.half_surface ? 2u : 1u;
    surface_width_ = std::max(render_width_ / surface_scale_, 1u);
    surface_height_ = std::max(render_height_ / surface_scale_, 1u);
    proj_y_ = in.proj_y;

    // Statistics of the frame that last used this slot (it has finished: begin_frame waited).
    SlotInfo& slot = slots_[frame_index_ % rhi::kMaxFramesInFlight];
    if (slot.valid && slot.generation == generation_ && have_frame_) {
        const auto* st = static_cast<const std::uint32_t*>(device_->mapped_data(stats_buffer_));
        if (st != nullptr) {
            st += std::size_t{frame_index_} * (stats_stride_ / 4u);
            stats_.count = st[0];
            stats_.dropped = st[1];
            stats_.spray = st[3];
            if (fluid_.feedback != nullptr) {
                fluid::FluidFeedback& fb = *fluid_.feedback;
                fb.valid = true;
                fb.generation = generation_;
                ++fb.frame;
                fb.count = st[0];
                fb.dropped = st[1];
                fb.spray = st[3];
                float top = 0.0f;
                std::memcpy(&top, &st[4], sizeof(float));
                fb.top = origin_.y + desc_.bounds_min.y + top;
                // The water columns (the surface for floating bodies).
                fb.columns_x = grid_.dims.x;
                fb.columns_z = grid_.dims.z;
                fb.column_cell = grid_.cell;
                fb.column_origin = glm::vec2(origin_.x + grid_.origin.x, origin_.z + grid_.origin.z);
                fb.column_floor = origin_.y + desc_.bounds_min.y;
                if (fb.columns.size() != columns_) fb.columns.assign(columns_, fluid::WaterColumn{});  // once per scene
                const std::uint32_t* col = st + kStateSize;
                for (std::uint32_t c = 0; c < columns_; ++c, col += kColumnStride) {
                    fluid::WaterColumn& w = fb.columns[c];
                    w.count = col[1];
                    if (w.count == 0) {
                        w = {};
                        continue;
                    }
                    float top = 0.0f;
                    std::memcpy(&top, &col[0], sizeof(float));
                    w.top = fb.column_floor + top;
                    const float inv = 1.0f / (static_cast<float>(w.count) * kColumnVelScale);
                    w.velocity = glm::vec3(static_cast<float>(static_cast<std::int32_t>(col[2])),
                                           static_cast<float>(static_cast<std::int32_t>(col[3])),
                                           static_cast<float>(static_cast<std::int32_t>(col[4]))) *
                                 inv;
                }
                // The water per coarse cell (FluidBuoyancy.h).
                fb.occupancy_dims = occupancy_dims_;
                fb.occupancy_cell = grid_.cell * static_cast<float>(occupancy_k_);
                fb.occupancy_origin = origin_ + grid_.origin;
                if (fb.occupancy.size() != occupancy_) fb.occupancy.assign(occupancy_, 0.0f);  // once per scene
                {
                    const float s3 = fluid::spacing(desc_) * fluid::spacing(desc_) * fluid::spacing(desc_);
                    const float c3 = fb.occupancy_cell * fb.occupancy_cell * fb.occupancy_cell;
                    const float scale = s3 / c3;
                    const std::uint32_t* occ = st + kStateSize + columns_ * kColumnStride;
                    for (std::uint32_t c = 0; c < occupancy_; ++c) fb.occupancy[c] = static_cast<float>(occ[c]) * scale;
                }
                fb.body_count = slot.bodies;
                for (std::uint32_t k = 0; k < slot.bodies; ++k) {
                    const std::uint32_t* b = st + kStateBodies + 4u * slot.slot[k];
                    fb.body_ids[k] = slot.ids[k];
                    fb.body_impulses[k] = glm::vec3(static_cast<float>(static_cast<std::int32_t>(b[0])),
                                                    static_cast<float>(static_cast<std::int32_t>(b[1])),
                                                    static_cast<float>(static_cast<std::int32_t>(b[2]))) /
                                          kImpulseScale;
                }
            }
        }
    }
    slot.valid = false;
    if (!have_frame_) return;

    params_ring_.begin_frame(frame_index_);
    input_ring_.begin_frame(frame_index_);

    // ---- This frame's input: shapes, drains, impulses, spawns per step ---------------------------
    const fluid::FluidFrame& fr = fluid_.frame;
    const fluid::FluidDesc& live = *fluid_.desc;
    // Only the shapes whose bounds reach into the domain (a particle is inside it, so it can only
    // touch a shape that comes within a radius of it): the session exports by bounding sphere,
    // which keeps long ground and wall boxes beside the domain that no particle can reach, and
    // every shape costs each particle a signed distance at the prediction and in every iteration.
    shapes_ = 0;
    if (desc_.collide_bodies) {
        const float r = desc_.particle_radius;
        const glm::vec3 dlo = origin_ + desc_.bounds_min - r, dhi = origin_ + desc_.bounds_max + r;
        const std::size_t n = std::min<std::size_t>(fluid_.shapes.size(), fluid::kMaxShapes);
        for (std::size_t i = 0; i < n; ++i) {
            const fluid::CollisionShape& s = fluid_.shapes[i];
            const glm::mat3 m = glm::mat3_cast(s.rotation);
            glm::vec3 extent;
            if (s.type == fluid::ShapeType::Sphere) {
                extent = glm::vec3(s.size.x);
            } else if (s.type == fluid::ShapeType::Capsule) {
                extent = glm::abs(m[1]) * s.size.y + s.size.x;
            } else {
                extent = glm::abs(m[0]) * s.size.x + glm::abs(m[1]) * s.size.y + glm::abs(m[2]) * s.size.z;
            }
            const glm::vec3 lo = s.position - extent, hi = s.position + extent;
            if (glm::any(glm::greaterThan(lo, dhi)) || glm::any(glm::lessThan(hi, dlo))) continue;
            shape_index_[shapes_++] = static_cast<std::uint8_t>(i);
        }
    }
    stats_.shapes = shapes_;
    drains_ = static_cast<std::uint32_t>(std::min<std::size_t>(live.drains.size(), fluid::kMaxDrains));
    impulses_ = static_cast<std::uint32_t>(std::min<std::size_t>(fr.impulses.size(), fluid::kMaxImpulses));
    const std::uint32_t steps = simulate_ ? fr.steps : 0u;
    step_batch_offset_ = {};
    step_batches_ = {};
    step_particles_ = {};
    std::uint32_t batches = 0;
    for (const fluid::SpawnBatch& b : fr.spawns) {
        if (steps == 0 || batches == fluid::kMaxSpawnBatches) break;
        const std::uint32_t s = std::min(b.d.y, steps - 1);
        ++step_batches_[s];
        ++batches;
    }
    shape_offset_ = 0;
    drain_offset_ = shape_offset_ + shapes_ * 5u;
    impulse_offset_ = drain_offset_ + drains_ * 2u;
    std::uint32_t batch_offset = impulse_offset_ + impulses_ * 2u;
    for (std::uint32_t s = 0; s < fluid::kMaxStepsPerFrame; ++s) {
        step_batch_offset_[s] = batch_offset;
        batch_offset += step_batches_[s] * 4u;
    }
    const std::uint32_t float4s = std::max(batch_offset, 1u);
    input_alloc_ = input_ring_.allocate(std::size_t{float4s} * sizeof(glm::vec4));
    if (!input_alloc_) return;
    auto* data = static_cast<glm::vec4*>(input_alloc_.cpu);
    slot.bodies = 0;
    for (std::uint32_t i = 0; i < shapes_; ++i) {
        const fluid::CollisionShape& s = fluid_.shapes[shape_index_[i]];
        std::memcpy(data + shape_offset_ + i * 5u, &s, sizeof(s));
        // The last word (CollisionShape::friction, unused by the solver) carries the shape's
        // bounding radius, so particles far from it skip its signed distance (fluid_simulate.slang).
        data[shape_offset_ + i * 5u + 4u].w = s.type == fluid::ShapeType::Sphere    ? s.size.x
                                              : s.type == fluid::ShapeType::Capsule ? s.size.x + s.size.y
                                                                                    : glm::length(s.size);
        if (s.dynamic != 0u && desc_.coupling > 0.0f) {
            slot.ids[slot.bodies] = s.id;
            slot.slot[slot.bodies] = static_cast<std::uint8_t>(i);
            ++slot.bodies;
        }
    }
    for (std::uint32_t i = 0; i < drains_; ++i) {
        const fluid::Drain& d = live.drains[i];
        data[drain_offset_ + 2u * i] = glm::vec4(origin_ + d.min, d.enabled ? 1.0f : 0.0f);
        data[drain_offset_ + 2u * i + 1u] = glm::vec4(origin_ + d.max, 0.0f);
    }
    for (std::uint32_t i = 0; i < impulses_; ++i) {
        data[impulse_offset_ + 2u * i] = fr.impulses[i].center_radius;
        data[impulse_offset_ + 2u * i + 1u] = fr.impulses[i].velocity;
    }
    {
        std::array<std::uint32_t, fluid::kMaxStepsPerFrame> written{};
        std::uint32_t n = 0;
        for (const fluid::SpawnBatch& b : fr.spawns) {
            if (steps == 0 || n == batches) break;
            ++n;
            const std::uint32_t s = std::min(b.d.y, steps - 1);
            fluid::SpawnBatch out = b;
            out.c.w = step_particles_[s];  // first particle, relative to the step
            step_particles_[s] += b.d.x;
            std::memcpy(data + step_batch_offset_[s] + 4u * written[s], &out, sizeof(out));
            ++written[s];
        }
    }

    // ---- Screen rectangle of the domain -----------------------------------------------------------
    const glm::vec3 lo = origin_ + desc_.bounds_min, hi = origin_ + desc_.bounds_max;
    glm::vec2 mn(1e9f), mx(-1e9f);
    bool behind = false;
    float depth_min = 1e9f, depth_max = 0.0f;  // view depth of the domain (shadow cascades)
    for (std::uint32_t c = 0; c < 8; ++c) {
        const glm::vec3 p((c & 1) ? hi.x : lo.x, (c & 2) ? hi.y : lo.y, (c & 4) ? hi.z : lo.z);
        const glm::vec4 clip = in.view_proj * glm::vec4(p, 1.0f);
        depth_min = std::min(depth_min, std::max(clip.w, 0.0f));
        depth_max = std::max(depth_max, clip.w);
        if (clip.w < 1e-3f) {
            behind = true;
            break;
        }
        const glm::vec2 ndc = glm::vec2(clip) / clip.w;
        mn = glm::min(mn, ndc);
        mx = glm::max(mx, ndc);
    }
    const auto w = static_cast<float>(render_width_), h = static_cast<float>(render_height_);
    if (behind) {
        rect_ = glm::ivec4(0, 0, static_cast<int>(render_width_), static_cast<int>(render_height_));
    } else {
        // ndc y up -> pixels y down; a margin for the splats' size and the filter.
        const float margin = 16.0f;
        const float x0 = (mn.x * 0.5f + 0.5f) * w - margin, x1 = (mx.x * 0.5f + 0.5f) * w + margin;
        const float y0 = (0.5f - mx.y * 0.5f) * h - margin, y1 = (0.5f - mn.y * 0.5f) * h + margin;
        rect_ = glm::ivec4(static_cast<int>(std::clamp(std::floor(x0), 0.0f, w)),
                           static_cast<int>(std::clamp(std::floor(y0), 0.0f, h)),
                           static_cast<int>(std::clamp(std::ceil(x1), 0.0f, w)),
                           static_cast<int>(std::clamp(std::ceil(y1), 0.0f, h)));
    }
    visible_ = rect_.z > rect_.x && rect_.w > rect_.y && draw_enabled_;

    // ---- Draw uniforms (the array the simulation leaves the latest state in) ---------------------
    const std::uint32_t substeps = std::max(desc_.substeps, 1u) * steps;
    const std::uint32_t final_array = current_ ^ (substeps & 1u);
    const fluid::FluidLook& look = live.look;
    DrawGpu dg{};
    dg.particle = glm::vec4(desc_.particle_radius, std::clamp(fluid_.alpha, 0.0f, 1.0f), frame_dt_, kThicknessScale);
    const glm::vec3 color = glm::clamp(look.color, glm::vec3(0.002f), glm::vec3(1.0f));
    dg.absorption = glm::vec4(-glm::log(color) / std::clamp(look.clarity, 0.05f, 20.0f), std::clamp(look.refraction, 0.0f, 2.0f));
    dg.scatter = glm::vec4(glm::max(look.scatter, glm::vec3(0.0f)), std::clamp(look.foam, 0.0f, 1.0f));
    const float tw = static_cast<float>(std::max(render_width_ / 2, 1u)), th = static_cast<float>(std::max(render_height_ / 2, 1u));
    dg.thickness = glm::vec4(tw, th, 1.0f / tw, 1.0f / th);
    dg.spray = glm::vec4(fluid::kSprayDensity, 0.8f, kSurfaceSplat, kAnisoSplat);
    const std::uint32_t flags = (look.anisotropic && aniso_enabled_ ? kDrawAnisotropic : 0u) |
                                (cull_interior_ ? kDrawCullInterior : 0u);
    dg.offsets = glm::uvec4(array_offset(final_array), capacity_, 10u * capacity_, flags);
    dg.surface = glm::vec4(static_cast<float>(surface_scale_), static_cast<float>(surface_width_),
                           static_cast<float>(surface_height_), 0.0f);
    draw_alloc_ = uniforms.push(dg);
    if (!draw_alloc_) visible_ = false;
    // Sun shadows: discs facing the sun (fluid_splat.slang FluidShadowPass).
    if (in.shadows && visible_) {
        const glm::vec3 l = glm::normalize(in.sun_direction);
        const glm::vec3 ref = std::abs(l.y) < 0.99f ? glm::vec3(0.0f, 1.0f, 0.0f) : glm::vec3(1.0f, 0.0f, 0.0f);
        const glm::vec3 right = glm::normalize(glm::cross(ref, l));
        const glm::vec3 up = glm::cross(l, right);
        struct ShadowGpu {
            glm::mat4 light_view_proj;
            glm::vec4 right, up, back;
        };
        // Only the cascades whose view-depth range overlaps the domain's (its shadow falls
        // near it, within about its own size), with room for the cascades' blend band.
        const float reach = glm::length(hi - lo);
        for (std::size_t c = 0; c < shadow_allocs_.size(); ++c) {
            const float start = c == 0 ? 0.0f : in.cascade_split_far[c - 1] * 0.85f;
            const float end = in.cascade_split_far[c];
            if (depth_max + reach < start || depth_min - reach > end) continue;
            shadow_allocs_[c] = uniforms.push(ShadowGpu{in.cascade_view_proj[c], glm::vec4(right, kShadowOpacity),
                                                        glm::vec4(up, 0.0f), glm::vec4(l, 0.0f)});
        }
    }
}

void FluidRenderer::fill_base(SimParams& p) const {
    const glm::vec3 lo = origin_ + desc_.bounds_min, hi = origin_ + desc_.bounds_max;
    const fluid::FluidDesc& live = *fluid_.desc;
    const float h = fluid::kernel_radius(desc_);
    const float dt = fluid_.frame.step_seconds / static_cast<float>(std::max(desc_.substeps, 1u));
    p.domain_min = glm::vec4(lo, desc_.particle_radius);
    p.domain_max = glm::vec4(hi, desc_.container == fluid::Container::Open ? 1.0f : 0.0f);
    p.grid_origin = glm::vec4(origin_ + grid_.origin, grid_.cell);
    p.grid_dims = glm::uvec4(grid_.dims, grid_.cells);
    p.solver = glm::vec4(h, 1.0f / rest_.density_sum, fluid::kRelaxation * rest_.gradient_sum,
                         fluid::kScorrK / rest_.gradient_sum);
    p.solver2 = glm::vec4(fluid::poly6(fluid::kScorrDq * fluid::kScorrDq * h * h, h),
                          -0.1f * std::clamp(live.cohesion, 0.0f, 1.0f), std::clamp(live.viscosity, 0.0f, 0.5f),
                          std::clamp(live.vorticity, 0.0f, 2.0f));
    p.step = glm::vec4(dt, std::clamp(live.friction, 0.0f, 1.0f), fluid::particle_mass(desc_),
                       std::max(live.coupling, 0.0f));
    p.gravity = glm::vec4(live.gravity, fluid::kMaxSpeed);
    p.ground = ground_samples_ > 0 ? glm::vec4(ground_origin_, ground_spacing_, static_cast<float>(ground_samples_))
                                   : glm::vec4(0.0f);
    p.foam = glm::vec4(std::exp(-fluid::kFoamDecay * dt), 6.0f, fluid::kSprayDensity, fluid_.alpha);
    p.counts = glm::uvec4(capacity_, shapes_, 0u, 0u);
    p.work2 = glm::uvec4(8u * capacity_, 9u * capacity_, 10u * capacity_, 0u);
    p.grid = glm::uvec4(grid_count_, grid_start_, grid_sums_, grid_rank_);
    p.input = glm::uvec4(shape_offset_, 0u, impulse_offset_, drain_offset_);
    p.spawn = glm::uvec4(0u, 0u, drains_, 0u);
    const std::uint32_t elements = grid_.cells + 1;
    p.scan = glm::uvec4(elements, groups_for(elements, kScanBlock), grid_nbr_, grid_nbr_count_);
    p.columns = glm::uvec4(grid_columns_, kStateSize, columns_, 0u);
}

void FluidRenderer::compute_pass(rhi::CommandList& cmd, std::string_view label, rhi::ComputePipelineHandle pipeline,
                                 const UniformRing::Allocation& params, std::uint32_t groups, bool indirect,
                                 std::uint32_t timing_slot) {
    using S = rhi::ResourceState;
    // Vulkan: every pass reads what the previous one wrote (Metal tracks these itself).
    cmd.buffer_barrier(work_, S::ShaderWrite, S::ShaderWrite);
    cmd.buffer_barrier(grid_buffer_, S::ShaderWrite, indirect ? S::IndirectArgument : S::ShaderWrite);
    cmd.begin_compute_pass(label, timing_slot);
    cmd.set_compute_pipeline(pipeline);
    cmd.set_uniform_buffer(0, params.buffer, params.offset);
    cmd.set_texture(0, ground_.valid() ? ground_ : dummy_ground_);
    cmd.set_storage_buffer(8, work_, 0);
    cmd.set_storage_buffer(9, grid_buffer_, 0);
    cmd.set_storage_buffer(10, input_alloc_.buffer, input_alloc_.offset);
    cmd.set_storage_buffer(11, stats_buffer_, std::size_t{frame_index_} * stats_stride_);
    if (indirect) {
        cmd.dispatch_indirect(grid_buffer_, kStateDispatch * sizeof(std::uint32_t));
    } else {
        cmd.dispatch(std::max(groups, 1u));
    }
    cmd.end_compute_pass();
    if (indirect) cmd.buffer_barrier(grid_buffer_, S::IndirectArgument, S::ShaderWrite);
    ++stats_.passes;
    if (pass_hook) pass_hook(label);
}

void FluidRenderer::record_simulation(rhi::CommandList& cmd, std::uint32_t timing_slot, std::uint32_t start_slot) {
    if (!have_frame_ || !simulate_ || !input_alloc_ || !sim_enabled_) return;
    const fluid::FluidFrame& fr = fluid_.frame;
    if (fr.steps == 0 && !clear_pending_) return;
    ENGINE_PROFILE_SCOPE("Record fluid simulation");
    cmd.push_debug_group("Fluid simulation");
    SimParams base{};
    fill_base(base);
    auto push = [&](const SimParams& p) { return params_ring_.push(p); };

    SimParams p = base;
    p.spawn.w = clear_pending_ ? 1u : 0u;
    UniformRing::Allocation a = push(p);
    if (!a) {
        cmd.pop_debug_group();
        return;
    }
    compute_pass(cmd, "Fluid begin", begin_, a, 1, false, start_slot);
    clear_pending_ = false;

    const std::uint32_t substeps = std::max(desc_.substeps, 1u);
    const std::uint32_t iterations = std::max(desc_.iterations, 1u);
    std::uint32_t cur = current_;
    std::uint32_t last_timed = 0;
    const std::uint32_t total = fr.steps * substeps;
    for (std::uint32_t s = 0; s < fr.steps; ++s) {
        if (step_particles_[s] > 0) {
            p = base;
            p.work = glm::uvec4(array_offset(cur), 0u, 0u, 0u);
            p.input.y = step_batch_offset_[s];
            p.spawn.x = step_batches_[s];
            p.spawn.y = step_particles_[s];
            if (!(a = push(p))) break;
            compute_pass(cmd, "Fluid spawn arguments", spawn_args_, a, 1, false);
            compute_pass(cmd, "Fluid spawn", spawn_, a, groups_for(step_particles_[s], 64), false);
        }
        for (std::uint32_t j = 0; j < substeps; ++j) {
            const std::uint32_t other = cur ^ 1u;
            const std::uint32_t pred0 = 6u * capacity_, pred1 = 7u * capacity_;
            p = base;
            p.work = glm::uvec4(array_offset(cur), array_offset(other), pred0, pred1);
            p.counts.z = (s == 0 && j == 0) ? impulses_ : 0u;
            p.counts.w = j == 0 ? 1u : 0u;
            if (!(a = push(p))) break;
            compute_pass(cmd, "Fluid predict", predict_, a, 0, true);
            compute_pass(cmd, "Fluid scan (blocks)", scan_blocks_, a, base.scan.y, false);
            compute_pass(cmd, "Fluid scan (sums)", scan_sums_, a, 1, false);
            compute_pass(cmd, "Fluid scan (add)", scan_add_, a, groups_for(base.scan.x, 256), false);
            compute_pass(cmd, "Fluid reorder", reorder_, a, 0, true);
            compute_pass(cmd, "Fluid count", count_, a, 1, false);
            cur = other;
            // The sorted predictions are in pred1; iterations alternate pred1 <-> pred0.
            std::uint32_t pin = pred1, pout = pred0;
            p = base;
            p.work = glm::uvec4(array_offset(cur), 0u, pin, pout);
            if (!(a = push(p))) break;
            // The neighbour search also solves the first iteration's density.
            compute_pass(cmd, "Fluid neighbours", neighbours_, a, 0, true);
            for (std::uint32_t it = 0; it < iterations; ++it) {
                p = base;
                p.work = glm::uvec4(array_offset(cur), 0u, pin, pout);
                if (!(a = push(p))) break;
                if (it > 0) compute_pass(cmd, "Fluid density", lambda_, a, 0, true);
                compute_pass(cmd, "Fluid position correction", delta_, a, 0, true);
                std::swap(pin, pout);
            }
            p = base;
            p.work = glm::uvec4(array_offset(cur), 0u, pin, pout);
            ++last_timed;
            const bool last = last_timed == total;
            // The last substep of the frame fills the water columns (2) and computes the surface's
            // ellipsoids and the interior particles from its neighbours (4).
            p.counts.w = last ? 6u : 0u;
            if (!(a = push(p))) break;
            compute_pass(cmd, "Fluid vorticity", vorticity_, a, 0, true);
            compute_pass(cmd, "Fluid velocity", finish_, a, 0, true, last ? timing_slot : rhi::kNoTiming);
        }
    }
    current_ = cur;
    p = base;
    if (!(a = push(p))) {
        cmd.pop_debug_group();
        return;
    }
    compute_pass(cmd, "Fluid statistics", stats_pipeline_, a, 1, false);
    compute_pass(cmd, "Fluid water columns", columns_pipeline_, a, groups_for(columns_ * kColumnStride, 64), false);
    p = base;
    p.spawn = glm::uvec4(occupancy_k_, kStateSize + columns_ * kColumnStride, occupancy_, 0u);
    if ((a = push(p))) compute_pass(cmd, "Fluid occupancy", occupancy_pipeline_, a, groups_for(occupancy_, 64), false);
    SlotInfo& slot = slots_[frame_index_ % rhi::kMaxFramesInFlight];
    slot.valid = true;
    slot.generation = generation_;
    cmd.pop_debug_group();
}

void FluidRenderer::record_export(rhi::CommandList& cmd, rhi::BufferHandle readback) {
    if (!committed_) return;
    SimParams p{};
    if (fluid_.desc == nullptr) return;
    fill_base(p);
    p.work = glm::uvec4(array_offset(current_), 0u, 0u, 0u);
    const UniformRing::Allocation a = params_ring_.push(p);
    if (!a) return;
    using S = rhi::ResourceState;
    cmd.buffer_barrier(work_, S::ShaderWrite, S::ShaderRead);
    cmd.begin_compute_pass("Fluid export");
    cmd.set_compute_pipeline(export_);
    cmd.set_uniform_buffer(0, a.buffer, a.offset);
    cmd.set_texture(0, ground_.valid() ? ground_ : dummy_ground_);
    cmd.set_storage_buffer(8, work_, 0);
    cmd.set_storage_buffer(9, grid_buffer_, 0);
    cmd.set_storage_buffer(10, input_alloc_ ? input_alloc_.buffer : work_, input_alloc_ ? input_alloc_.offset : 0);
    cmd.set_storage_buffer(11, readback, 0);
    cmd.dispatch(groups_for(capacity_, kGroup));
    cmd.end_compute_pass();
}

bool FluidRenderer::draw_ready() const { return have_frame_ && visible_ && draw_alloc_; }

glm::ivec4 FluidRenderer::surface_rect() const {
    if (surface_scale_ == 1u) return rect_;
    const int k = static_cast<int>(surface_scale_);
    return glm::ivec4(rect_.x / k, rect_.y / k, std::min((rect_.z + k - 1) / k, static_cast<int>(surface_width_)),
                      std::min((rect_.w + k - 1) / k, static_cast<int>(surface_height_)));
}

void FluidRenderer::record_shadow(rhi::CommandList& cmd, std::uint32_t cascade, float depth_bias, float slope_bias) {
    if (!draw_ready() || cascade >= shadow_allocs_.size() || !shadow_allocs_[cascade]) return;
    const UniformRing::Allocation& s = shadow_allocs_[cascade];
    cmd.push_debug_group("Fluid shadow");
    cmd.set_pipeline(shadow_pipeline_);
    cmd.set_depth_bias(depth_bias, slope_bias, 0.0f);
    cmd.set_uniform_buffer(1, draw_alloc_.buffer, draw_alloc_.offset);
    cmd.set_uniform_buffer(2, s.buffer, s.offset);
    cmd.set_storage_buffer(8, work_, 0);
    cmd.set_index_buffer(quad_indices_, rhi::IndexType::Uint16);
    cmd.draw_indexed_indirect(grid_buffer_, kStateDraw * sizeof(std::uint32_t));
    cmd.pop_debug_group();
}

void FluidRenderer::record_depth(rhi::CommandList& cmd, const UniformRing::Allocation& frame,
                                 rhi::TextureHandle scene_depth, rhi::TextureHandle depth_out,
                                 rhi::TextureHandle motion_out, rhi::TextureHandle zbuffer) {
    if (!draw_ready() || !frame) return;
    rhi::RenderPassDesc pass;
    pass.label = "Fluid depth";
    pass.color_count = 2;
    pass.colors[0] = {depth_out, rhi::LoadOp::Clear, rhi::StoreOp::Store, {0.0f, 0.0f, 0.0f, 0.0f}};
    pass.colors[1] = {motion_out, rhi::LoadOp::Clear, rhi::StoreOp::Store, {0.0f, 0.0f, 0.0f, 0.0f}};
    pass.depth = {zbuffer, rhi::LoadOp::Clear, rhi::StoreOp::DontCare, 0.0f};
    cmd.begin_render_pass(pass);
    cmd.set_pipeline(depth_pipeline_);
    const glm::ivec4 sr = surface_rect();
    cmd.set_scissor({sr.x, sr.y, static_cast<std::uint32_t>(sr.z - sr.x), static_cast<std::uint32_t>(sr.w - sr.y)});
    cmd.set_uniform_buffer(0, frame.buffer, frame.offset);
    cmd.set_uniform_buffer(1, draw_alloc_.buffer, draw_alloc_.offset);
    cmd.set_texture(0, scene_depth);
    cmd.set_storage_buffer(8, work_, 0);
    cmd.set_index_buffer(quad_indices_, rhi::IndexType::Uint16);
    cmd.draw_indexed_indirect(grid_buffer_, kStateDraw * sizeof(std::uint32_t));
    cmd.end_render_pass();
}

void FluidRenderer::record_thickness(rhi::CommandList& cmd, const UniformRing::Allocation& frame,
                                     rhi::TextureHandle scene_depth, rhi::TextureHandle thickness_out) {
    if (!draw_ready() || !frame) return;
    rhi::RenderPassDesc pass;
    pass.label = "Fluid thickness";
    pass.color_count = 1;
    pass.colors[0] = {thickness_out, rhi::LoadOp::Clear, rhi::StoreOp::Store, {0.0f, 0.0f, 0.0f, 0.0f}};
    cmd.begin_render_pass(pass);
    cmd.set_pipeline(thickness_pipeline_);
    const int x0 = rect_.x / 2, y0 = rect_.y / 2;
    const int x1 = std::min((rect_.z + 1) / 2, static_cast<int>(std::max(render_width_ / 2, 1u)));
    const int y1 = std::min((rect_.w + 1) / 2, static_cast<int>(std::max(render_height_ / 2, 1u)));
    cmd.set_scissor({x0, y0, static_cast<std::uint32_t>(std::max(x1 - x0, 1)), static_cast<std::uint32_t>(std::max(y1 - y0, 1))});
    cmd.set_uniform_buffer(0, frame.buffer, frame.offset);
    cmd.set_uniform_buffer(1, draw_alloc_.buffer, draw_alloc_.offset);
    cmd.set_texture(0, scene_depth);
    cmd.set_storage_buffer(8, work_, 0);
    cmd.set_index_buffer(quad_indices_, rhi::IndexType::Uint16);
    cmd.draw_indexed_indirect(grid_buffer_, kStateDraw * sizeof(std::uint32_t));
    cmd.end_render_pass();
}

void FluidRenderer::record_smooth(rhi::CommandList& cmd, std::uint32_t direction, rhi::TextureHandle in,
                                  rhi::TextureHandle out, std::uint32_t timing_slot) {
    if (!draw_ready()) return;
    SmoothGpu s{};
    const float smoothing = std::clamp(fluid_.desc->look.smoothing, 0.25f, 3.0f);
    // In surface pixels (half resolution: half the radius in pixels, the same in metres).
    const float pixels_per_metre = proj_y_ * static_cast<float>(surface_height_) * 0.5f;
    s.params = glm::vec4(smoothing * 4.0f * desc_.particle_radius, pixels_per_metre, 48.0f / static_cast<float>(surface_scale_),
                         4.0f * desc_.particle_radius);
    s.direction = glm::ivec4(direction == 0 ? 1 : 0, direction == 0 ? 0 : 1, static_cast<int>(surface_width_),
                             static_cast<int>(surface_height_));
    const glm::ivec4 sr = surface_rect();
    s.rect = sr;
    const UniformRing::Allocation a = params_ring_.push(s);
    if (!a) return;
    cmd.begin_compute_pass(direction == 0 ? "Fluid smoothing (x)" : "Fluid smoothing (y)", timing_slot);
    cmd.set_compute_pipeline(smooth_);
    cmd.set_uniform_buffer(0, a.buffer, a.offset);
    cmd.set_texture(0, in);
    cmd.set_storage_texture(1, out);
    cmd.dispatch(groups_for(static_cast<std::uint32_t>(std::max(sr.z - sr.x, 1)), 8),
                 groups_for(static_cast<std::uint32_t>(std::max(sr.w - sr.y, 1)), 8));
    cmd.end_compute_pass();
}

void FluidRenderer::record_copy(rhi::CommandList& cmd, rhi::TextureHandle hdr, rhi::TextureHandle depth,
                                rhi::TextureHandle color_out, rhi::TextureHandle depth_out) {
    if (!draw_ready()) return;
    rhi::RenderPassDesc pass;
    pass.label = "Fluid scene copy";
    pass.color_count = 2;
    pass.colors[0] = {color_out, rhi::LoadOp::DontCare, rhi::StoreOp::Store, {}};
    pass.colors[1] = {depth_out, rhi::LoadOp::DontCare, rhi::StoreOp::Store, {}};
    cmd.begin_render_pass(pass);
    cmd.set_pipeline(copy_pipeline_);
    cmd.set_scissor({rect_.x, rect_.y, static_cast<std::uint32_t>(rect_.z - rect_.x),
                     static_cast<std::uint32_t>(rect_.w - rect_.y)});
    cmd.set_texture(0, hdr);
    cmd.set_texture(1, depth);
    cmd.draw(3);
    cmd.end_render_pass();
}

void FluidRenderer::record_composite(rhi::CommandList& cmd, const UniformRing::Allocation& frame,
                                     const LightingBindings& l, rhi::TextureHandle hdr, rhi::TextureHandle motion,
                                     rhi::TextureHandle depth, rhi::TextureHandle ssr_normal,
                                     rhi::TextureHandle ssr_reflection, rhi::TextureHandle smoothed,
                                     rhi::TextureHandle thickness, rhi::TextureHandle particle_motion,
                                     rhi::TextureHandle copy_color, rhi::TextureHandle copy_depth,
                                     std::uint32_t timing_slot) {
    if (!draw_ready() || !frame) return;
    const bool ssr = ssr_normal.valid();
    rhi::RenderPassDesc pass;
    pass.label = "Fluid";
    pass.timing_slot = timing_slot;
    pass.color_count = ssr ? 4 : 2;
    pass.colors[0] = {hdr, rhi::LoadOp::Load, rhi::StoreOp::Store, {}};
    pass.colors[1] = {motion, rhi::LoadOp::Load, rhi::StoreOp::Store, {}};
    if (ssr) {
        pass.colors[2] = {ssr_normal, rhi::LoadOp::Load, rhi::StoreOp::Store, {}};
        pass.colors[3] = {ssr_reflection, rhi::LoadOp::Load, rhi::StoreOp::Store, {}};
    }
    pass.depth = {depth, rhi::LoadOp::Load, rhi::StoreOp::Store, 0.0f};
    cmd.begin_render_pass(pass);
    const rhi::ScissorRect scissor{rect_.x, rect_.y, static_cast<std::uint32_t>(rect_.z - rect_.x),
                                   static_cast<std::uint32_t>(rect_.w - rect_.y)};
    auto bind = [&] {
        cmd.set_scissor(scissor);
        cmd.set_uniform_buffer(0, frame.buffer, frame.offset);
        cmd.set_uniform_buffer(1, draw_alloc_.buffer, draw_alloc_.offset);
        cmd.set_texture(0, smoothed);
        cmd.set_texture(1, thickness);
        cmd.set_texture(2, particle_motion);
        cmd.set_texture(3, copy_color);
        cmd.set_texture(4, copy_depth);
        cmd.set_texture(5, l.irradiance);
        cmd.set_texture(6, l.prefiltered);
        cmd.set_texture(7, l.shadow_map);
        cmd.set_texture(8, l.fog);
        cmd.set_texture(9, l.cloud_shadow);
        cmd.set_texture(10, l.probe_atlas.valid() ? l.probe_atlas : l.cloud_shadow);
        if (l.probes) cmd.set_uniform_buffer(2, l.probes.buffer, l.probes.offset);
        cmd.set_sampler(0, l.linear_clamp);
        cmd.set_sampler(1, l.shadow);
        cmd.set_storage_buffer(8, work_, 0);
    };
    cmd.set_pipeline(composite_pipeline_[ssr ? 1 : 0]);
    bind();
    cmd.draw(3);
    cmd.set_pipeline(spray_pipeline_[ssr ? 1 : 0]);
    bind();
    cmd.set_index_buffer(quad_indices_, rhi::IndexType::Uint16);
    cmd.draw_indexed_indirect(grid_buffer_, kStateDraw * sizeof(std::uint32_t));
    cmd.end_render_pass();
}

}  // namespace engine
