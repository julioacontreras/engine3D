#include "rendering/OceanRenderer.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "assets/Image.h"
#include "core/Log.h"
#include "core/Profiler.h"

namespace engine {
namespace {

constexpr std::uint32_t kCells = 32;  // grid cells per node side
constexpr std::uint32_t kN = ocean::kGpuResolution;
constexpr std::uint32_t kMaxLevel = 12;  // node sizes node0 * 2^0 .. node0 * 2^12 (8 m .. 32 km at medium)

using SimParamsGpu = OceanRenderer::SimParamsGpu;
// OceanUniforms in include/ocean_common.slang.
struct UniformsGpu {
    glm::vec4 camera, prev_camera, grid, sizes;
    glm::vec4 offsets[2];
    glm::vec4 anchor, deep_color, absorption, foam_color, shore;
    glm::vec4 variance[12];
    glm::vec4 refraction, shallow_color, wind, foam;
    glm::vec4 wake, shore_frame, shore_wave, caustics, shafts;
};
static_assert(sizeof(SimParamsGpu) % 16 == 0);
static_assert(sizeof(UniformsGpu) % 16 == 0);

std::uint32_t groups_for(std::uint32_t n, std::uint32_t g) { return (n + g - 1) / g; }

struct LodSettings {
    float lod = 2.0f;     // split distance in node sizes
    float node0 = 8.0f;   // smallest node (m): 32 cells
};
LodSettings lod_settings(ocean::Quality q) {
    switch (q) {
        case ocean::Quality::Low: return {1.5f, 16.0f};
        case ocean::Quality::High: return {3.0f, 8.0f};
        case ocean::Quality::Medium: break;
    }
    return {2.0f, 8.0f};
}

}  // namespace

bool OceanRenderer::init(rhi::Device& device, PipelineRegistry& r, const Formats& f) {
    ENGINE_PROFILE_FUNCTION();
    device_ = &device;
    const rhi::ShaderLibraryHandle draw = r.load(device, "ocean");
    const rhi::ShaderLibraryHandle copy = r.load(device, "ocean_copy");
    const rhi::ShaderLibraryHandle sim = r.load(device, "ocean_simulate");
    const rhi::ShaderLibraryHandle textures = r.load(device, "ocean_textures", false);
    if (!draw.valid() || !copy.valid() || !sim.valid() || !textures.valid()) return false;
    bool ok = true;
    rhi::GraphicsPipelineDesc d;
    d.debug_name = "Ocean";
    d.vertex = {draw, "oceanVertexMain"};
    d.fragment = {draw, "oceanForward"};
    d.cull_mode = rhi::CullMode::None;  // wave backs at grazing angles
    d.depth = {true, true, rhi::CompareOp::GreaterEqual};
    d.depth_format = f.depth;
    d.color_count = 2;
    d.color_formats[0] = f.hdr;
    d.color_formats[1] = f.motion;
    // Premultiplied over the scene: the shoreline fades into the ground.
    d.blend[0] = {true, rhi::BlendFactor::One, rhi::BlendFactor::OneMinusSrcAlpha, rhi::BlendOp::Add,
                  rhi::BlendFactor::One, rhi::BlendFactor::OneMinusSrcAlpha, rhi::BlendOp::Add, 0xF};
    ok = r.add(device, d, draw_pipeline_) && ok;
    rhi::GraphicsPipelineDesc ds = d;
    ds.debug_name = "Ocean (SSR)";
    ds.fragment = {draw, "oceanForwardSsr"};
    ds.color_count = 4;
    ds.color_formats[2] = f.ssr_normal;
    ds.color_formats[3] = f.ssr_reflection;
    ok = r.add(device, ds, draw_ssr_pipeline_) && ok;
    // Under water: full-screen multiply (transmittance) and add (in-scattered light), one pair
    // per attachment set (the surface pass with or without the SSR targets).
    for (std::uint32_t v = 0; v < 2; ++v) {
        for (std::uint32_t k = 0; k < 2; ++k) {
            rhi::GraphicsPipelineDesc u = v == 0 ? d : ds;
            u.debug_name = k == 0 ? "Ocean under water (transmittance)" : "Ocean under water (scattering)";
            u.vertex = {draw, "oceanUnderwaterVertex"};
            u.fragment = {draw, k == 0 ? "oceanUnderwaterTransmittance" : "oceanUnderwaterScatter"};
            u.depth = {false, false, rhi::CompareOp::Always};
            u.blend[0] = k == 0 ? rhi::BlendState{true, rhi::BlendFactor::Zero, rhi::BlendFactor::SrcColor, rhi::BlendOp::Add,
                                                  rhi::BlendFactor::Zero, rhi::BlendFactor::One, rhi::BlendOp::Add, 0x7}
                                : rhi::BlendState{true, rhi::BlendFactor::One, rhi::BlendFactor::One, rhi::BlendOp::Add,
                                                  rhi::BlendFactor::Zero, rhi::BlendFactor::One, rhi::BlendOp::Add, 0x7};
            for (std::uint32_t t = 1; t < u.color_count; ++t) u.blend[t].write_mask = 0;
            ok = r.add(device, u, underwater_pipelines_[v][k]) && ok;
        }
    }
    rhi::GraphicsPipelineDesc rp;
    rp.debug_name = "Ocean refraction source";
    rp.vertex = {copy, "vertexMain"};
    rp.fragment = {copy, "fragmentMain"};
    rp.cull_mode = rhi::CullMode::None;
    rp.color_count = 2;
    rp.color_formats[0] = kRefractionColorFormat;
    rp.color_formats[1] = kRefractionDepthFormat;
    ok = r.add(device, rp, refraction_pipeline_) && ok;
    rhi::ComputePipelineDesc c;
    c.thread_group_size = {kN, 1, 1};
    c.compute = {sim, "oceanFftRows"};
    c.debug_name = "Ocean FFT rows";
    ok = r.add(device, c, rows_pipeline_) && ok;
    c.compute = {sim, "oceanFftColumns"};
    c.debug_name = "Ocean FFT columns";
    ok = r.add(device, c, columns_pipeline_) && ok;
    c.thread_group_size = {8, 8, 1};
    c.compute = {sim, "oceanGerstner"};
    c.debug_name = "Ocean Gerstner waves";
    ok = r.add(device, c, gerstner_pipeline_) && ok;
    c.compute = {textures, "generateFoam"};
    c.debug_name = "Ocean foam texture";
    ok = r.add(device, c, foam_pipeline_) && ok;
    if (!ok || !init_local(device, r)) return false;

    // The node grid: kCells x kCells cells, split along the diagonal (i, j) -> (i + 1, j + 1).
    std::vector<std::uint16_t> indices;
    indices.reserve(std::size_t{kCells} * kCells * 6);
    const std::uint32_t side = kCells + 1;
    for (std::uint32_t j = 0; j < kCells; ++j) {
        for (std::uint32_t i = 0; i < kCells; ++i) {
            const auto v00 = static_cast<std::uint16_t>(j * side + i);
            const auto v10 = static_cast<std::uint16_t>(v00 + 1);
            const auto v01 = static_cast<std::uint16_t>(v00 + side);
            const auto v11 = static_cast<std::uint16_t>(v01 + 1);
            indices.insert(indices.end(), {v00, v01, v11, v00, v11, v10});
        }
    }
    grid_index_count_ = static_cast<std::uint32_t>(indices.size());
    rhi::BufferDesc bd;
    bd.size = indices.size() * sizeof(std::uint16_t);
    bd.usage = rhi::BufferUsage::Index;
    bd.debug_name = "Ocean grid indices";
    grid_indices_ = device.create_buffer(bd, indices.data());
    bd.size = std::size_t{ocean::kCascades} * kN * kN * 2 * sizeof(glm::vec4);
    bd.usage = rhi::BufferUsage::Storage;
    bd.debug_name = "Ocean FFT data";
    fft_buffer_ = device.create_buffer(bd);
    const std::size_t fft_bytes = bd.size;
    bd.size = std::size_t{ocean::kCascades} * kN * kN * sizeof(float);
    bd.debug_name = "Ocean foam";
    foam_buffer_ = device.create_buffer(bd);
    if (!grid_indices_.valid() || !fft_buffer_.valid() || !foam_buffer_.valid()) return false;

    rhi::TextureDesc td;
    td.width = td.height = kN;
    td.array_layers = ocean::kCascades;
    td.type = rhi::TextureType::Texture2DArray;
    td.mip_levels = mip_level_count(kN, kN);
    td.format = rhi::Format::RGBA16Float;
    td.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled;
    auto mip0 = [&](rhi::TextureHandle t) {
        rhi::TextureViewDesc v;
        v.texture = t;
        v.type = rhi::TextureType::Texture2DArray;
        v.layer_count = ocean::kCascades;
        v.debug_name = "Ocean mip 0";
        return device.create_texture_view(v);
    };
    for (std::uint32_t i = 0; i < kDisplacementRing; ++i) {
        td.debug_name = "Ocean displacement";
        displacement_[i] = device.create_texture(td);
        if (!displacement_[i].valid()) return false;
        displacement_mip0_[i] = mip0(displacement_[i]);
        if (!displacement_mip0_[i].valid()) return false;
    }
    for (std::uint32_t i = 0; i < 2; ++i) {
        td.debug_name = "Ocean derivatives";
        derivatives_[i] = device.create_texture(td);
        if (!derivatives_[i].valid()) return false;
        derivatives_mip0_[i] = mip0(derivatives_[i]);
        if (!derivatives_mip0_[i].valid()) return false;
    }
    const std::uint64_t array_bytes = std::uint64_t{kN} * kN * 8 * ocean::kCascades * 4 / 3;
    gpu_bytes_ = array_bytes * (kDisplacementRing + 2) + fft_bytes + bd.size;

    rhi::TextureDesc fd;
    fd.width = fd.height = kFoamTextureSize;
    fd.mip_levels = mip_level_count(kFoamTextureSize, kFoamTextureSize);
    fd.format = rhi::Format::RGBA8Unorm;
    fd.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled;
    fd.debug_name = "Ocean foam texture";
    foam_texture_ = device.create_texture(fd);
    if (!foam_texture_.valid()) return false;
    rhi::TextureViewDesc fv;
    fv.texture = foam_texture_;
    fv.debug_name = "Ocean foam texture mip 0";
    const rhi::TextureHandle foam0 = device.create_texture_view(fv);
    if (!foam0.valid()) return false;
    gpu_bytes_ += std::uint64_t{kFoamTextureSize} * kFoamTextureSize * 4 * 4 / 3;

    rhi::SamplerDesc sd;
    sd.max_anisotropy = 8.0f;
    sd.debug_name = "Ocean sampler";
    ocean_sampler_ = device.create_sampler(sd);
    if (!ocean_sampler_.valid() ||
        !node_ring_.init(device, kMaxNodes * sizeof(NodeGpu) + 256, "Ocean nodes", rhi::BufferUsage::Storage)) {
        return false;
    }

    // Load-time GPU work: the foam texture, and defined (flat) contents for every wave texture
    // so the first frames can read any of them; everything ends in ShaderRead.
    using S = rhi::ResourceState;
    rhi::CommandList& cmd = device.begin_immediate();
    cmd.barrier(foam_texture_, S::Undefined, S::ShaderWrite);
    cmd.begin_compute_pass("Ocean foam texture");
    cmd.set_compute_pipeline(foam_pipeline_);
    cmd.set_storage_texture(0, foam0);
    cmd.dispatch(groups_for(kFoamTextureSize, 8), groups_for(kFoamTextureSize, 8));
    cmd.end_compute_pass();
    cmd.barrier(foam_texture_, S::ShaderWrite, S::CopyDst);
    cmd.generate_mips(foam_texture_);
    cmd.barrier(foam_texture_, S::CopyDst, S::ShaderRead);
    rhi::BufferDesc pd;
    pd.size = sizeof(SimParamsGpu);
    pd.usage = rhi::BufferUsage::Uniform;
    pd.memory = rhi::MemoryType::Upload;
    pd.debug_name = "Ocean init parameters";
    const rhi::BufferHandle params = device.create_buffer(pd);
    if (!params.valid()) return false;
    SimParamsGpu flat{};
    for (std::uint32_t i = 0; i < ocean::kCascades; ++i) flat.sizes[static_cast<int>(i)] = ocean::kCascadeSize[i];
    flat.time = glm::vec4(0.0f, 0.0f, 0.0f, 1.0f);  // foam reset
    flat.foam = glm::vec4(0.0f, 1.0f, 0.0f, 1.0f);  // calm
    flat.foam_threshold = glm::vec4(-1.0f);
    flat.counts = glm::uvec4(kN, 8u, 0u, 0u);
    std::memcpy(device.mapped_data(params), &flat, sizeof(flat));
    for (std::uint32_t i = 0; i < kDisplacementRing; ++i) {
        const std::uint32_t di = i % 2;
        cmd.barrier(displacement_[i], S::Undefined, S::ShaderWrite);
        if (i < 2) cmd.barrier(derivatives_[di], S::Undefined, S::ShaderWrite);
        if (i >= 2) cmd.barrier(derivatives_[di], S::ShaderRead, S::ShaderWrite);
        cmd.begin_compute_pass("Ocean initial waves");
        cmd.set_compute_pipeline(gerstner_pipeline_);
        cmd.set_uniform_buffer(0, params, 0);
        cmd.set_storage_buffer(8, fft_buffer_, 0);
        cmd.set_storage_buffer(9, foam_buffer_, 0);
        cmd.set_storage_texture(0, displacement_mip0_[i]);
        cmd.set_storage_texture(1, derivatives_mip0_[di]);
        cmd.dispatch(groups_for(kN, 8), groups_for(kN, 8), ocean::kCascades);
        cmd.end_compute_pass();
        for (rhi::TextureHandle t : {displacement_[i], derivatives_[di]}) {
            cmd.barrier(t, S::ShaderWrite, S::CopyDst);
            cmd.generate_mips(t);
            cmd.barrier(t, S::CopyDst, S::ShaderRead);
        }
    }
    const rhi::BufferHandle local_params = initialize_local(cmd);
    double ms = 0.0;
    const bool submitted = device.submit_immediate(&ms);
    device.destroy(params);
    if (local_params.valid()) device.destroy(local_params);
    device.destroy(foam0);
    ENGINE_LOG_INFO("Ocean: foam texture and wave textures initialized, {:.1f} ms GPU; {:.1f} MB of ocean GPU memory", ms,
                    static_cast<double>(gpu_bytes_) / (1024.0 * 1024.0));
    return submitted;
}

void OceanRenderer::shutdown(rhi::Device& device) {
    if (device_ == nullptr) return;
    node_ring_.shutdown(device);
    shutdown_local(device);
    auto release = [&](auto& h) {
        if (h.valid()) device.destroy(h);
        h = {};
    };
    for (auto& t : displacement_mip0_) release(t);
    for (auto& t : displacement_) release(t);
    for (auto& t : derivatives_mip0_) release(t);
    for (auto& t : derivatives_) release(t);
    release(foam_texture_);
    release(ocean_sampler_);
    release(grid_indices_);
    release(fft_buffer_);
    release(foam_buffer_);
    device_ = nullptr;  // pipelines belong to the registry
}

// ---- Per frame -----------------------------------------------------------------------------------

void OceanRenderer::update_waves() {
    spectrum_ = ocean::make_spectrum_params(waves_);
    variance_ = ocean::slope_variance_table(spectrum_);
    wave_height_ = ocean::significant_wave_height(spectrum_);
    foam_ = ocean::foam_thresholds(spectrum_, waves_.wind_speed, foam_amount_);
    gerstner_ = {};
    if (waves_.model == ocean::WaveModel::Gerstner) {
        for (std::uint32_t c = 0; c < ocean::kCascades; ++c) gerstner_[c] = ocean::gerstner_waves(spectrum_, c);
    }
}

OceanRenderer::SimParamsGpu OceanRenderer::sim_params(const ocean::SpectrumParams& spectrum,
                                                     const ocean::FoamThresholds& foam, const GerstnerTable& gerstner,
                                                     double wrapped, double dt, bool reset, std::uint32_t current) {
    SimParamsGpu s{};
    s.spectrum = glm::vec4(spectrum.alpha, spectrum.peak_omega, spectrum.gamma, spectrum.scale);
    s.wind = glm::vec4(spectrum.wind, spectrum.spread, spectrum.choppiness);
    for (std::uint32_t c = 0; c < ocean::kCascades; ++c) {
        const ocean::Band b = ocean::cascade_band(c);
        s.sizes[static_cast<int>(c)] = b.size;
        s.band_min[static_cast<int>(c)] = b.k_min;
        s.band_max[static_cast<int>(c)] = b.k_max;
    }
    s.sizes.w = ocean::kOmegaStep;
    s.time = glm::vec4(static_cast<float>(wrapped), static_cast<float>(wrapped / ocean::kRepeatSeconds),
                       static_cast<float>(dt), reset ? 1.0f : 0.0f);
    // Foam: the Jacobian below which crests fold (more foam_amount = more crests count), and
    // how long foam lingers (about 2.5 s).
    s.foam = glm::vec4(0.0f, 0.0f, 0.4f, spectrum.calm ? 1.0f : 0.0f);
    s.foam_threshold = glm::vec4(foam.threshold[0], foam.threshold[1], foam.threshold[2], 0.0f);
    s.foam_gain = glm::vec4(foam.gain[0], foam.gain[1], foam.gain[2], 0.0f);
    s.counts = glm::uvec4(kN, 8u, spectrum.seed, current);
    for (std::uint32_t c = 0; c < ocean::kCascades; ++c) {
        for (std::uint32_t w = 0; w < ocean::kGerstnerWaves; ++w) {
            const ocean::GerstnerWave& g = gerstner[c][w];
            const std::size_t i = (std::size_t{c} * ocean::kGerstnerWaves + w) * 2;
            s.gerstner[i] = glm::vec4(g.k, g.amplitude, static_cast<float>(g.quantum));
            s.gerstner[i + 1] = glm::vec4(g.phase, 0.0f, 0.0f, 0.0f);
        }
    }
    return s;
}

void OceanRenderer::set(const RenderOcean& o) {
    enabled_ = o.enabled && device_ != nullptr;
    if (!enabled_) return;
    ocean_ = o;
    if (!have_waves_ || o.desc.waves != waves_ || o.desc.look.foam_amount != foam_amount_) {
        waves_ = o.desc.waves;
        foam_amount_ = o.desc.look.foam_amount;
        update_waves();
        have_waves_ = true;
    }
    if (o.generation != generation_) {
        generation_ = o.generation;
        foam_reset_ = true;
        have_previous_ = false;
        last_time_ = o.time;
        ENGINE_LOG_INFO("Ocean: sea level {:.2f} m, wind {:.1f} m/s toward {:.0f} degrees, fetch {:.0f} km, {} waves, "
                        "significant wave height {:.2f} m",
                        o.sea_level, waves_.wind_speed, waves_.wind_direction, waves_.fetch / 1000.0f,
                        waves_.model == ocean::WaveModel::Fft ? "FFT" : "Gerstner", wave_height_);
    }
}

void OceanRenderer::select_nodes(const FrameInputs& in, float lod, float node0) {
    const glm::vec3 cam = in.camera;
    const float sea = ocean_.sea_level;
    // Vertical extent of the waves (culling, the morph metric's vertical term) and how far
    // the choppy displacement moves a vertex sideways.
    const float amplitude = std::max(wave_height_ * 0.9f, 0.25f);
    const float margin = amplitude * (1.0f + spectrum_.choppiness);
    const float dy = std::max(0.0f, std::abs(cam.y - sea) - amplitude);
    const double root = static_cast<double>(node0) * static_cast<double>(1u << kMaxLevel);
    const auto rx = static_cast<std::int64_t>(std::floor(cam.x / root));
    const auto rz = static_cast<std::int64_t>(std::floor(cam.z / root));
    struct Item {
        std::uint32_t level;
        std::int64_t x, z;
    };
    std::array<Item, 256> stack{};
    std::size_t top = 0;
    for (std::int64_t b = -1; b <= 1; ++b) {
        for (std::int64_t a = -1; a <= 1; ++a) stack[top++] = {kMaxLevel, rx + a, rz + b};
    }
    auto* nodes = static_cast<NodeGpu*>(nodes_alloc_.cpu);
    selected_ = visible_ = 0;
    while (top > 0) {
        const Item it = stack[--top];
        const double size = static_cast<double>(node0) * static_cast<double>(1u << it.level);
        const double x0 = static_cast<double>(it.x) * size, z0 = static_cast<double>(it.z) * size;
        const double dx = std::max({x0 - cam.x, 0.0, static_cast<double>(cam.x) - (x0 + size)});
        const double dz = std::max({z0 - cam.z, 0.0, static_cast<double>(cam.z) - (z0 + size)});
        const double d = std::sqrt(dx * dx + dz * dz + static_cast<double>(dy) * dy);
        if (it.level > 0 && d < lod * size && top + 4 <= stack.size()) {
            for (std::int64_t k = 0; k < 4; ++k) stack[top++] = {it.level - 1, 2 * it.x + (k & 1), 2 * it.z + (k >> 1)};
            continue;
        }
        ++selected_;
        const auto fx = static_cast<float>(x0), fz = static_cast<float>(z0), fs = static_cast<float>(size);
        const glm::vec3 lo(fx - margin, sea - amplitude, fz - margin);
        const glm::vec3 hi(fx + fs + margin, sea + amplitude, fz + fs + margin);
        if (in.frustum_culling && !box_visible(in.planes, lo, hi)) continue;
        if (visible_ == kMaxNodes) continue;
        NodeGpu& n = nodes[visible_++];
        n.rect = glm::vec4(fx, fz, fs, static_cast<float>(it.level));
        // Morph toward the next coarser level over the last 30% before the parent's split
        // distance; the roots have no coarser level.
        const float end = it.level < kMaxLevel ? lod * 2.0f * fs : 0.0f;
        n.morph = glm::vec4(end * 0.7f, end, 0.0f, 0.0f);
    }
}

void OceanRenderer::prepare(UniformRing& uniforms, const FrameInputs& in) {
    nodes_alloc_ = sim_alloc_ = uniforms_alloc_ = {};
    selected_ = visible_ = 0;
    if (!enabled_) return;
    ENGINE_PROFILE_SCOPE("Ocean prepare");
    node_ring_.begin_frame(in.frame_index);
    const LodSettings ls = lod_settings(ocean_.desc.quality);
    const float amplitude = std::max(wave_height_ * 0.9f, 0.25f);
    const float dy = std::max(0.0f, std::abs(in.camera.y - ocean_.sea_level) - amplitude);
    const glm::vec4 camera(in.camera, dy);
    if (!have_previous_ || in.reset_history) previous_camera_ = camera;

    nodes_alloc_ = node_ring_.allocate(kMaxNodes * sizeof(NodeGpu));
    if (!nodes_alloc_) return;
    select_nodes(in, ls.lod, ls.node0);

    // Simulation: rotate the displacement textures (this frame writes one that no frame in
    // flight reads), unless the motion history restarts.
    const bool history = have_previous_ && !in.reset_history && !foam_reset_;
    const std::uint32_t next = (current_ + 1) % kDisplacementRing;
    previous_ = history ? current_ : next;
    current_ = next;
    ++sim_frame_;

    double wrapped = std::fmod(ocean_.time, ocean::kRepeatSeconds);
    if (wrapped < 0.0) wrapped += ocean::kRepeatSeconds;
    const double dt = foam_reset_ ? 0.0 : std::clamp(ocean_.time - last_time_, 0.0, 0.1);
    last_time_ = ocean_.time;
    const SimParamsGpu s = sim_params(spectrum_, foam_, gerstner_, wrapped, dt, foam_reset_, current_);
    sim_alloc_ = uniforms.push(s);

    // Draw uniforms. The anchor (near the camera, in steps of 4 km) keeps texture coordinates
    // small; each cascade gets the anchor's offset within its tile (double precision here).
    const double ax = std::round(static_cast<double>(in.camera.x) / 4096.0) * 4096.0;
    const double az = std::round(static_cast<double>(in.camera.z) / 4096.0) * 4096.0;
    auto offset = [&](std::uint32_t c, double a) {
        const double size = ocean::kCascadeSize[c];
        double o = std::fmod(a, size);
        if (o < 0.0) o += size;
        return static_cast<float>(o);
    };
    const ocean::OceanLook& look = ocean_.desc.look;
    const float amount = std::clamp(look.foam_amount, 0.0f, 1.0f);
    UniformsGpu u{};
    u.camera = camera;
    u.prev_camera = previous_camera_;
    // A vertex's spacing grows with its distance: about distance / (lod x cells) metres.
    u.grid = glm::vec4(static_cast<float>(kCells), 1.0f / static_cast<float>(kCells), ocean_.sea_level,
                       1.0f / (ls.lod * static_cast<float>(kCells)));
    u.sizes = glm::vec4(ocean::kCascadeSize[0], ocean::kCascadeSize[1], ocean::kCascadeSize[2], 0.0f);
    u.offsets[0] = glm::vec4(offset(0, ax), offset(0, az), offset(1, ax), offset(1, az));
    u.offsets[1] = glm::vec4(offset(2, ax), offset(2, az), 0.0f, 0.0f);
    u.anchor = glm::vec4(static_cast<float>(ax), static_cast<float>(az), static_cast<float>(wrapped), 0.0f);
    u.deep_color = glm::vec4(look.deep_color, std::clamp(look.subsurface, 0.0f, 2.0f));
    const float clarity = std::clamp(look.clarity, 0.5f, 50.0f);
    const glm::vec3 shallow = glm::clamp(look.shallow_color, glm::vec3(0.005f), glm::vec3(1.0f));
    u.absorption = glm::vec4(-glm::log(shallow) / clarity, std::clamp(look.refraction, 0.0f, 2.0f));
    u.foam_color = glm::vec4(look.foam_color, amount);
    u.shore = glm::vec4(std::clamp(look.shore_foam, 0.0f, 1.0f), variance_.unresolved, wave_height_, 1.0f);
    for (std::uint32_t c = 0; c <= ocean::kCascades; ++c) {
        for (std::uint32_t m = 0; m < ocean::kVarianceMips; ++m) {
            const float v = c < ocean::kCascades ? variance_.lost[c][m] : variance_.detail[m];
            u.variance[c * 3 + m / 4][static_cast<int>(m % 4)] = v;
        }
    }
    const auto rw = static_cast<float>(in.refraction_width), rh = static_cast<float>(in.refraction_height);
    u.refraction = glm::vec4(rw, rh, 1.0f / rw, 1.0f / rh);
    u.shallow_color = glm::vec4(shallow, 0.0f);
    u.wind = glm::vec4(spectrum_.wind, ocean::kDetailScale, 0.0f);
    u.foam = glm::vec4(foam_.total_threshold, foam_.total_gain, 0.0f, 0.0f);
    FrameInputs local_in = in;
    local_in.dt = static_cast<float>(dt);
    const LocalUniforms lu = prepare_local(uniforms, local_in);
    u.wake = lu.wake;
    u.shore_frame = lu.shore_frame;
    u.shore_wave = lu.shore_wave;
    u.caustics = lu.caustics;
    u.shafts = lu.shafts;
    uniforms_alloc_ = uniforms.push(u);
    previous_camera_ = camera;
    have_previous_ = true;
    foam_reset_ = false;
    if (!sim_alloc_ || !uniforms_alloc_) visible_ = 0;
}

void OceanRenderer::record_simulation(rhi::CommandList& cmd, std::uint32_t timing_slot, std::uint32_t local_slot) {
    if (!enabled_ || !sim_alloc_) return;
    ENGINE_PROFILE_SCOPE("Record ocean simulation");
    using S = rhi::ResourceState;
    const std::uint32_t dcur = static_cast<std::uint32_t>(sim_frame_ % 2);
    const bool gerstner = waves_.model == ocean::WaveModel::Gerstner;
    if (!gerstner) {
        cmd.buffer_barrier(fft_buffer_, S::ShaderRead, S::ShaderWrite);
        cmd.begin_compute_pass("Ocean FFT rows");
        cmd.set_compute_pipeline(rows_pipeline_);
        cmd.set_uniform_buffer(0, sim_alloc_.buffer, sim_alloc_.offset);
        cmd.set_storage_buffer(8, fft_buffer_, 0);
        cmd.dispatch(1, kN, ocean::kCascades);
        cmd.end_compute_pass();
        cmd.buffer_barrier(fft_buffer_, S::ShaderWrite, S::ShaderRead);
    }
    cmd.barrier(displacement_[current_], S::ShaderRead, S::ShaderWrite);
    cmd.barrier(derivatives_[dcur], S::ShaderRead, S::ShaderWrite);
    cmd.begin_compute_pass(gerstner ? "Ocean Gerstner waves" : "Ocean FFT columns", timing_slot);
    cmd.set_compute_pipeline(gerstner ? gerstner_pipeline_ : columns_pipeline_);
    cmd.set_uniform_buffer(0, sim_alloc_.buffer, sim_alloc_.offset);
    cmd.set_storage_buffer(8, fft_buffer_, 0);
    cmd.set_storage_buffer(9, foam_buffer_, 0);
    cmd.set_storage_texture(0, displacement_mip0_[current_]);
    cmd.set_storage_texture(1, derivatives_mip0_[dcur]);
    if (gerstner) {
        cmd.dispatch(groups_for(kN, 8), groups_for(kN, 8), ocean::kCascades);
    } else {
        cmd.dispatch(1, kN, ocean::kCascades);
    }
    cmd.end_compute_pass();
    for (rhi::TextureHandle t : {displacement_[current_], derivatives_[dcur]}) {
        cmd.barrier(t, S::ShaderWrite, S::CopyDst);
        cmd.generate_mips(t);
        cmd.barrier(t, S::CopyDst, S::ShaderRead);
    }
    // Local detail after the waves (the caustics read this frame's derivatives).
    record_local(cmd, local_slot);
}

void OceanRenderer::record_refraction(rhi::CommandList& cmd, const UniformRing::Allocation& frame, rhi::TextureHandle hdr,
                                      rhi::TextureHandle depth, rhi::TextureHandle color_out,
                                      rhi::TextureHandle depth_out, rhi::SamplerHandle linear_clamp) {
    if (!enabled_ || (visible_ == 0 && !ocean_.camera_underwater) || !frame) return;
    rhi::RenderPassDesc pass;
    pass.label = "Ocean refraction source";
    pass.color_count = 2;
    pass.colors[0] = {color_out, rhi::LoadOp::DontCare, rhi::StoreOp::Store, {}};
    pass.colors[1] = {depth_out, rhi::LoadOp::DontCare, rhi::StoreOp::Store, {}};
    cmd.begin_render_pass(pass);
    cmd.set_pipeline(refraction_pipeline_);
    cmd.set_uniform_buffer(0, frame.buffer, frame.offset);
    cmd.set_texture(0, hdr);
    cmd.set_texture(1, depth);
    cmd.set_sampler(0, linear_clamp);
    cmd.draw(3);
    cmd.end_render_pass();
}

void OceanRenderer::record_draw(rhi::CommandList& cmd, const UniformRing::Allocation& frame, const LightingBindings& l,
                                rhi::TextureHandle refraction_color, rhi::TextureHandle refraction_depth, bool ssr) {
    if (!enabled_ || (visible_ == 0 && !ocean_.camera_underwater) || !frame || !uniforms_alloc_ || !nodes_alloc_) return;
    const std::uint32_t dcur = static_cast<std::uint32_t>(sim_frame_ % 2);
    cmd.push_debug_group("Ocean");
    cmd.set_pipeline(ssr ? draw_ssr_pipeline_ : draw_pipeline_);
    cmd.set_uniform_buffer(0, frame.buffer, frame.offset);
    cmd.set_uniform_buffer(1, uniforms_alloc_.buffer, uniforms_alloc_.offset);
    cmd.set_texture(0, displacement_[current_]);
    cmd.set_texture(1, derivatives_[dcur]);
    cmd.set_texture(2, foam_texture_);
    cmd.set_texture(3, refraction_color);
    cmd.set_texture(4, refraction_depth);
    cmd.set_texture(5, l.irradiance);
    cmd.set_texture(6, l.prefiltered);
    cmd.set_texture(7, l.brdf_lut);
    cmd.set_texture(8, l.shadow_map);
    cmd.set_texture(9, l.ssao);
    cmd.set_texture(10, l.ssao_depth);
    cmd.set_texture(11, l.fog);
    cmd.set_texture(12, l.contact);
    cmd.set_texture(14, l.cloud_shadow);
    cmd.set_texture(13, displacement_[previous_]);
    cmd.set_texture(15, wake_[wake_current_]);
    cmd.set_texture(16, shore_);
    cmd.set_texture(17, caustics_);
    if (l.probes && l.probe_atlas.valid()) {
        cmd.set_uniform_buffer(5, l.probes.buffer, l.probes.offset);
        cmd.set_texture(19, l.probe_atlas);
    }
    cmd.set_sampler(0, ocean_sampler_);
    cmd.set_sampler(1, l.linear_clamp);
    cmd.set_sampler(2, l.shadow);
    cmd.set_sampler(3, l.data);
    cmd.set_storage_buffer(8, nodes_alloc_.buffer, nodes_alloc_.offset);
    cmd.set_index_buffer(grid_indices_, rhi::IndexType::Uint16);
    if (visible_ > 0) cmd.draw_indexed(grid_index_count_, visible_);
    if (ocean_.camera_underwater) {
        // The bindings stay (same library and layout); only the pipeline changes.
        for (std::uint32_t k = 0; k < 2; ++k) {
            cmd.set_pipeline(underwater_pipelines_[ssr ? 1 : 0][k]);
            cmd.set_uniform_buffer(0, frame.buffer, frame.offset);
            cmd.set_uniform_buffer(1, uniforms_alloc_.buffer, uniforms_alloc_.offset);
            cmd.set_texture(4, refraction_depth);
            cmd.set_texture(5, l.irradiance);
            cmd.set_texture(6, l.prefiltered);
            cmd.set_texture(8, l.shadow_map);
            cmd.set_texture(17, caustics_);
            cmd.set_sampler(0, ocean_sampler_);
            cmd.set_sampler(1, l.linear_clamp);
            cmd.set_sampler(2, l.shadow);
            cmd.draw(3);
        }
    }
    cmd.pop_debug_group();
}

}  // namespace engine
