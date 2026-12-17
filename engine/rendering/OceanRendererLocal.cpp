// The ocean's local detail (README "Ocean", "Wakes, shores, caustics and light shafts"): the
// camera-centred wake simulation, the water depth from the terrain and the caustics texture
// (ocean_local.slang), recorded before the waves each frame. The surface (ocean.slang) samples
// them: wakes and shore waves move the vertices and add foam, caustics light shallow floors and
// what the camera sees under water, where they also drive the light shafts.

#include <algorithm>
#include <cmath>
#include <cstring>

#include "core/Log.h"
#include "core/Profiler.h"
#include "rendering/OceanRenderer.h"

#include "assets/Image.h"

namespace engine {
namespace {

using LocalParamsGpu = OceanRenderer::LocalParamsGpu;
static_assert(sizeof(LocalParamsGpu) % 16 == 0);

constexpr float kWakeSpeed = 2.2f;          // m/s: how fast wake waves spread
constexpr float kWakeStep = 1.0f / 60.0f;    // s: the wave equation's fixed step
constexpr float kWakeDamping = 5.0f;        // s: their energy lasts about this long
constexpr float kWakeFoamLife = 4.0f;       // s: long enough for a trail behind a boat
constexpr float kWakeChurnLife = 1.5f;      // s: the propeller's churn
constexpr float kCausticsDepthA = 1.5f;     // m: the two depths the caustics are focused for
constexpr float kCausticsDepthB = 4.0f;
constexpr float kShoreWavePeriod = 6.0f;    // s
constexpr float kShoreWaveStart = 7.0f;     // m: depth where the shore waves appear
constexpr std::uint32_t kGroups = OceanRenderer::kLocalSize / 8;

}  // namespace

glm::vec4 OceanRenderer::wake_params(float dt, float strength) {
    // The wave equation steps with a fixed time step, whatever the frame time: its leapfrog
    // scheme assumes equal steps, and a frame time that alternates (24 / 33 ms when the GPU is
    // shared) pumps the checkerboard mode by parametric resonance until it fills the grid with
    // spikes and crest foam. At low frame rates the wake waves simply run a little slower.
    // Foam decay, emission and the current's advection use the real dt.
    const float courant = std::min(std::pow(kWakeSpeed * kWakeStep / kWakeTexel, 2.0f), 0.45f);
    return glm::vec4(courant, std::exp(-kWakeStep / kWakeDamping), std::exp(-dt / kWakeFoamLife),
                     0.08f * std::clamp(strength, 0.0f, 2.0f));
}

float OceanRenderer::wake_churn_decay(float dt) { return std::exp(-dt / kWakeChurnLife); }

std::uint32_t OceanRenderer::pick_wake_sources(std::span<const RenderOceanWake> wakes, glm::vec3 camera, glm::vec2 corner,
                                               float extent, float min_radius, LocalParamsGpu& p) {
    // The nearest kMaxWakeSources of those inside the grid: a bounded max-heap of distances
    // (fixed arrays, no allocation), so a thousand floating bodies cost a few microseconds.
    struct Pick {
        float d2;
        std::uint32_t index;
    };
    std::array<Pick, kMaxWakeSources> heap{};
    std::uint32_t n = 0;
    auto less = [](const Pick& a, const Pick& b) { return a.d2 < b.d2; };
    for (std::size_t i = 0; i < wakes.size(); ++i) {
        const RenderOceanWake& w = wakes[i];
        const glm::vec2 local = glm::vec2(w.position.x, w.position.z) - corner;
        if (local.x < -w.radius || local.y < -w.radius || local.x > extent + w.radius || local.y > extent + w.radius) continue;
        const glm::vec2 d(w.position.x - camera.x, w.position.z - camera.z);
        const Pick pick{glm::dot(d, d), static_cast<std::uint32_t>(i)};
        if (n < kMaxWakeSources) {
            heap[n++] = pick;
            std::push_heap(heap.begin(), heap.begin() + n, less);
        } else if (pick.d2 < heap[0].d2) {
            std::pop_heap(heap.begin(), heap.begin() + n, less);
            heap[n - 1] = pick;
            std::push_heap(heap.begin(), heap.begin() + n, less);
        }
    }
    // In the order of the list (stable from frame to frame).
    std::sort(heap.begin(), heap.begin() + n, [](const Pick& a, const Pick& b) { return a.index < b.index; });
    for (std::uint32_t k = 0; k < n; ++k) {
        const RenderOceanWake& w = wakes[heap[k].index];
        p.sources[k * 2] = glm::vec4(w.position, std::max(w.radius, min_radius));
        p.sources[k * 2 + 1] = glm::vec4(w.velocity, std::clamp(w.strength, 0.0f, 4.0f));
    }
    return n;
}

bool OceanRenderer::init_local(rhi::Device& device, PipelineRegistry& r) {
    const rhi::ShaderLibraryHandle lib = r.load(device, "ocean_local");
    if (!lib.valid()) return false;
    bool ok = true;
    rhi::ComputePipelineDesc c;
    c.thread_group_size = {8, 8, 1};
    c.compute = {lib, "oceanWake"};
    c.debug_name = "Ocean wakes";
    ok = r.add(device, c, wake_pipeline_) && ok;
    c.compute = {lib, "oceanShore"};
    c.debug_name = "Ocean water depth";
    ok = r.add(device, c, shore_pipeline_) && ok;
    c.compute = {lib, "oceanCaustics"};
    c.debug_name = "Ocean caustics";
    ok = r.add(device, c, caustics_pipeline_) && ok;
    if (!ok) return false;

    rhi::TextureDesc td;
    td.width = td.height = kLocalSize;
    td.format = rhi::Format::RGBA16Float;
    td.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled;
    for (auto& w : wake_) {
        td.debug_name = "Ocean wakes";
        w = device.create_texture(td);
        if (!w.valid()) return false;
    }
    td.debug_name = "Ocean water depth";
    shore_ = device.create_texture(td);
    td.debug_name = "Ocean caustics";
    td.mip_levels = mip_level_count(kLocalSize, kLocalSize);
    caustics_ = device.create_texture(td);
    if (!shore_.valid() || !caustics_.valid()) return false;
    rhi::TextureViewDesc v;
    v.texture = caustics_;
    v.debug_name = "Ocean caustics mip 0";
    caustics_mip0_ = device.create_texture_view(v);
    rhi::TextureDesc hd;
    hd.width = hd.height = 1;
    hd.format = rhi::Format::R32Float;
    hd.usage = rhi::TextureUsage::Sampled;
    hd.debug_name = "Ocean no terrain";
    const float zero = 0.0f;
    const rhi::TextureMipData zero_data{&zero, sizeof(float)};
    dummy_heights_ = device.create_texture(hd, std::span(&zero_data, 1));
    rhi::SamplerDesc sd;
    sd.address_u = sd.address_v = sd.address_w = rhi::AddressMode::ClampToEdge;
    sd.debug_name = "Ocean local clamp";
    local_clamp_ = device.create_sampler(sd);
    if (!caustics_mip0_.valid() || !dummy_heights_.valid() || !local_clamp_.valid()) return false;
    const std::uint64_t layer = std::uint64_t{kLocalSize} * kLocalSize * 8;  // RGBA16F
    gpu_bytes_ += layer * 3 + layer * 4 / 3;
    return true;
}

void OceanRenderer::shutdown_local(rhi::Device& device) {
    auto release = [&](auto& h) {
        if (h.valid()) device.destroy(h);
        h = {};
    };
    for (auto& w : wake_) release(w);
    release(shore_);
    release(caustics_mip0_);
    release(caustics_);
    release(dummy_heights_);
    release(local_clamp_);
}

rhi::BufferHandle OceanRenderer::initialize_local(rhi::CommandList& cmd) {
    // Defined contents for every local texture: still water, open sea, flat caustics (the
    // derivatives are flat at load time).
    using S = rhi::ResourceState;
    rhi::BufferDesc pd;
    pd.size = sizeof(LocalParamsGpu);
    pd.usage = rhi::BufferUsage::Uniform;
    pd.memory = rhi::MemoryType::Upload;
    pd.debug_name = "Ocean local init parameters";
    const rhi::BufferHandle params = device_->create_buffer(pd);
    if (!params.valid()) return {};
    LocalParamsGpu init{};
    init.wake_shift.w = 1;  // reset: still water
    init.caustics = glm::vec4(ocean::kCascadeSize[2], ocean::kCascadeSize[2] / static_cast<float>(kLocalSize),
                              kCausticsDepthA, kCausticsDepthB);
    std::memcpy(device_->mapped_data(params), &init, sizeof(init));
    auto run = [&](rhi::ComputePipelineHandle p, rhi::TextureHandle texture, rhi::TextureHandle out, const char* label) {
        cmd.barrier(texture, S::Undefined, S::ShaderWrite);
        cmd.begin_compute_pass(label);
        cmd.set_compute_pipeline(p);
        cmd.set_uniform_buffer(0, params, 0);
        cmd.set_texture(0, dummy_heights_);  // not read (reset)
        cmd.set_texture(1, dummy_heights_);
        cmd.set_texture(2, derivatives_[0]);
        cmd.set_sampler(0, local_clamp_);
        cmd.set_storage_texture(3, out);
        cmd.dispatch(kGroups, kGroups);
        cmd.end_compute_pass();
    };
    run(wake_pipeline_, wake_[0], wake_[0], "Ocean wakes (clear)");
    run(wake_pipeline_, wake_[1], wake_[1], "Ocean wakes (clear)");
    run(shore_pipeline_, shore_, shore_, "Ocean water depth (open sea)");
    run(caustics_pipeline_, caustics_, caustics_mip0_, "Ocean caustics (flat)");
    for (rhi::TextureHandle t : {wake_[0], wake_[1], shore_}) cmd.barrier(t, S::ShaderWrite, S::ShaderRead);
    cmd.barrier(caustics_, S::ShaderWrite, S::CopyDst);
    cmd.generate_mips(caustics_);
    cmd.barrier(caustics_, S::CopyDst, S::ShaderRead);
    return params;
}

OceanRenderer::LocalUniforms OceanRenderer::prepare_local(UniformRing& uniforms, const FrameInputs& in) {
    LocalUniforms u;
    local_alloc_ = {};
    wake_source_count_ = 0;
    const ocean::OceanLook& look = ocean_.desc.look;
    const bool reset = in.reset_history || foam_reset_;
    LocalParamsGpu p{};

    // Wakes: the grid's corner in whole texels (it scrolls with the camera).
    const float extent = kWakeTexel * static_cast<float>(kLocalSize);
    const auto wx = static_cast<std::int64_t>(std::floor(in.camera.x / kWakeTexel)) - kLocalSize / 2;
    const auto wz = static_cast<std::int64_t>(std::floor(in.camera.z / kWakeTexel)) - kLocalSize / 2;
    const std::int64_t sx = wx - wake_origin_x_, sz = wz - wake_origin_z_;
    const bool wake_jump = !have_wake_origin_ || std::abs(sx) >= kLocalSize || std::abs(sz) >= kLocalSize;
    const bool wake_reset = reset || wake_reset_ || wake_jump;
    wake_origin_x_ = wx;
    wake_origin_z_ = wz;
    have_wake_origin_ = true;
    wake_reset_ = false;
    const glm::vec2 wake_corner(static_cast<float>(wx) * kWakeTexel, static_cast<float>(wz) * kWakeTexel);
    const float dt = std::clamp(in.dt, 0.0f, 0.05f);
    p.wake_origin = glm::vec4(wake_corner, kWakeTexel, dt);
    p.wake_params = wake_params(dt, look.wakes);
    const std::uint32_t count =
        look.wakes > 0.0f ? pick_wake_sources(ocean_.wakes, in.camera, wake_corner, extent, kWakeTexel, p) : 0u;
    wake_source_count_ = count;
    p.wake_shift = glm::ivec4(static_cast<int>(sx), static_cast<int>(sz), static_cast<int>(count), wake_reset ? 1 : 0);
    // No current on the ocean (flow_field.w = 0): the wakes stay where they were made.
    p.flow_size = glm::vec4(0.0f);
    p.vortex_time = glm::vec4(static_cast<float>(std::fmod(ocean_.time, 1024.0)), wake_churn_decay(dt), 0.0f, 0.0f);

    // Water depth: recomputed when its grid moved, the terrain or the sea level changed.
    const rhi::TextureHandle heights = in.terrain_heights.valid() && in.terrain_samples > 1 ? in.terrain_heights : rhi::TextureHandle{};
    const auto hx = static_cast<std::int64_t>(std::floor(in.camera.x / kShoreTexel)) - kLocalSize / 2;
    const auto hz = static_cast<std::int64_t>(std::floor(in.camera.z / kShoreTexel)) - kLocalSize / 2;
    const std::uint64_t terrain_id = heights.valid() ? (std::uint64_t{heights.index} << 32 | heights.generation) : 0;
    shore_due_ = shore_due_ || hx != shore_origin_x_ || hz != shore_origin_z_ || terrain_id != shore_terrain_id_ ||
                 ocean_.sea_level != shore_sea_level_;
    shore_origin_x_ = hx;
    shore_origin_z_ = hz;
    shore_terrain_id_ = terrain_id;
    shore_sea_level_ = ocean_.sea_level;
    terrain_heights_ = heights.valid() ? heights : dummy_heights_;
    const glm::vec2 shore_corner(static_cast<float>(hx) * kShoreTexel, static_cast<float>(hz) * kShoreTexel);
    p.shore_origin = glm::vec4(shore_corner, kShoreTexel, ocean_.sea_level);
    if (heights.valid()) {
        p.terrain = glm::vec4(in.terrain_origin.x, in.terrain_origin.z, in.terrain_origin.y, in.terrain_spacing);
        p.terrain_size = glm::vec4(static_cast<float>(in.terrain_samples),
                                   in.terrain_spacing * static_cast<float>(in.terrain_samples - 1), 0.0f, 0.0f);
    }
    const float tile = ocean::kCascadeSize[2];
    p.caustics = glm::vec4(tile, tile / static_cast<float>(kLocalSize), kCausticsDepthA, kCausticsDepthB);
    local_alloc_ = uniforms.push(p);

    // The surface's view of it.
    if (look.wakes > 0.0f) u.wake = glm::vec4(wake_corner, kWakeTexel, 1.0f / extent);
    if (heights.valid()) u.shore_frame = glm::vec4(shore_corner, kShoreTexel, 1.0f / (kShoreTexel * static_cast<float>(kLocalSize)));
    const float shore = std::clamp(look.shore_waves, 0.0f, 2.0f);
    if (heights.valid() && shore > 0.0f) {
        u.shore_wave = glm::vec4((0.05f + 0.1f * wave_height_) * shore, 2.0f * 3.14159265f / kShoreWavePeriod,
                                 kShoreWaveStart, 1.0f);
    }
    u.caustics = glm::vec4(1.0f / tile, 0.8f * std::clamp(look.caustics, 0.0f, 2.0f), kCausticsDepthA, kCausticsDepthB);
    u.shafts = glm::vec4(std::clamp(look.light_shafts, 0.0f, 2.0f), 8.0f, 30.0f, 0.0f);
    return u;
}

void OceanRenderer::record_local(rhi::CommandList& cmd, std::uint32_t timing_slot) {
    if (!local_alloc_) return;
    ENGINE_PROFILE_SCOPE("Record ocean local detail");
    using S = rhi::ResourceState;
    const std::uint32_t dcur = static_cast<std::uint32_t>(sim_frame_ % 2);  // this frame's derivatives
    // The last local pass carries the timing slot (charged from the end of the waves' pass, so
    // it covers every local pass).
    const bool wakes = ocean_.desc.look.wakes > 0.0f;
    const bool caustics = ocean_.desc.look.caustics > 0.0f || ocean_.desc.look.light_shafts > 0.0f;
    const std::uint32_t wake_slot = !shore_due_ && !caustics ? timing_slot : rhi::kNoTiming;
    const std::uint32_t shore_slot = !caustics ? timing_slot : rhi::kNoTiming;
    auto bind = [&](rhi::ComputePipelineHandle p, rhi::TextureHandle wake_in, rhi::TextureHandle out) {
        cmd.set_compute_pipeline(p);
        cmd.set_uniform_buffer(0, local_alloc_.buffer, local_alloc_.offset);
        cmd.set_texture(0, wake_in);
        cmd.set_texture(1, terrain_heights_);
        cmd.set_texture(2, derivatives_[dcur]);
        cmd.set_texture(4, wake_in);  // the terrain water's flow slot: not read (no current on the ocean)
        cmd.set_sampler(0, local_clamp_);
        cmd.set_storage_texture(3, out);
    };
    if (wakes) {
        const std::uint32_t prev = wake_current_;
        wake_current_ ^= 1u;
        cmd.barrier(wake_[wake_current_], S::ShaderRead, S::ShaderWrite);
        cmd.begin_compute_pass("Ocean wakes", wake_slot);
        bind(wake_pipeline_, wake_[prev], wake_[wake_current_]);
        cmd.dispatch(kGroups, kGroups);
        cmd.end_compute_pass();
        cmd.barrier(wake_[wake_current_], S::ShaderWrite, S::ShaderRead);
    }
    if (shore_due_) {
        shore_due_ = false;
        cmd.barrier(shore_, S::ShaderRead, S::ShaderWrite);
        cmd.begin_compute_pass("Ocean water depth", shore_slot);
        bind(shore_pipeline_, wake_[wake_current_], shore_);
        cmd.dispatch(kGroups, kGroups);
        cmd.end_compute_pass();
        cmd.barrier(shore_, S::ShaderWrite, S::ShaderRead);
    }
    if (caustics) {
        cmd.barrier(caustics_, S::ShaderRead, S::ShaderWrite);
        cmd.begin_compute_pass("Ocean caustics", timing_slot);
        bind(caustics_pipeline_, wake_[wake_current_], caustics_mip0_);
        cmd.dispatch(kGroups, kGroups);
        cmd.end_compute_pass();
        cmd.barrier(caustics_, S::ShaderWrite, S::CopyDst);
        cmd.generate_mips(caustics_);
        cmd.barrier(caustics_, S::CopyDst, S::ShaderRead);
    }
}

}  // namespace engine
