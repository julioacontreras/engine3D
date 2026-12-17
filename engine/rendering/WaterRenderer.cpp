#include "rendering/WaterRenderer.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>

#include "assets/Image.h"
#include "core/Time.h"
#include "core/Log.h"
#include "core/Profiler.h"

namespace engine {
namespace {

constexpr std::uint32_t kCells = 32;  // grid cells per node side (as the ocean)
constexpr std::uint32_t kN = ocean::kGpuResolution;
constexpr std::uint32_t kMaxLevel = 12;
constexpr float kCausticsDepthA = 1.0f;  // m: the two depths the caustics are focused for (shallower than the sea's)
constexpr float kCausticsDepthB = 3.0f;
constexpr float kFlowPeriod = 1.6f;      // s: one phase of the flow map
constexpr float kWakeMaxCurrent = 15.0f;  // m/s: the fastest current that carries the wakes
constexpr float kFlowMaxSpeed = 5.0f;    // m/s: faster water moves its detail no faster (less stretching)
constexpr float kNoGround = 1.0e4f;      // m: beds at or above this are outside every terrain (session: 30000)
constexpr float kFoamLife = 7.0f;        // s: carried foam fades over about this long

// WaterUniforms in water.slang.
struct UniformsGpu {
    glm::vec4 camera, prev_camera, grid, field, field_size, sizes;
    glm::vec4 offsets[2];
    glm::vec4 anchor, deep_color, absorption, foam_color, shallow_color, foam, refraction, wind, flow, quality, wake,
        caustics, shafts;
    glm::vec4 variance[12];
    glm::vec4 vortex[kRenderWaterVortices];
    glm::vec4 funnel[kRenderWaterVortices / 4];
    glm::uvec4 counts;
};
// WaterGridParams in water_simulate.slang.
struct GridParamsGpu {
    glm::uvec4 rect, size;
    glm::vec4 grid, origin;
    glm::vec4 vortex[kRenderWaterVortices];
    glm::uvec4 counts;
};
static_assert(sizeof(UniformsGpu) % 16 == 0);
static_assert(sizeof(GridParamsGpu) % 16 == 0);
static_assert(kRenderWaterVortices == 16, "water.slang and water_simulate.slang hold 16 vortices");

std::uint32_t groups_for(std::uint32_t n, std::uint32_t g) { return (n + g - 1) / g; }

// IEEE half from float, round to nearest; tiny values flush to zero, large ones clamp (the
// velocities and wetness the renderer packs are well inside the range).
std::uint16_t to_half(float v) {
#if defined(__aarch64__) || defined(_M_ARM64)
    // One instruction (FCVT) on arm64; rounds to nearest, overflows to infinity: clamp first.
    return std::bit_cast<std::uint16_t>(static_cast<__fp16>(std::clamp(v, -65504.0f, 65504.0f)));
#else
    const std::uint32_t f = std::bit_cast<std::uint32_t>(v);
    const std::uint32_t sign = (f >> 16) & 0x8000u;
    const int e = static_cast<int>((f >> 23) & 0xFFu) - 127 + 15;
    if (e <= 0) return static_cast<std::uint16_t>(sign);
    if (e >= 31) return static_cast<std::uint16_t>(sign | 0x7BFFu);
    const std::uint32_t h = sign | (static_cast<std::uint32_t>(e) << 10) | ((f & 0x7FFFFFu) >> 13);
    const std::uint32_t round = (f >> 12) & 1u;  // the first dropped bit
    return static_cast<std::uint16_t>(std::min<std::uint32_t>(h + round, sign | 0x7BFFu));
#endif
}

struct Lod {
    float lod;      // split distance in node sizes
    float spacing;  // vertex spacing of the finest nodes, in grid cells
    std::uint32_t window;  // texels uploaded around the camera (per side)
    std::uint32_t band;    // rows of the sweep per frame
    std::uint32_t cascades;  // wind-wave cascades in the detail (the finest first)
};
Lod lod_settings(int q) {
    switch (q) {
        case 0: return {1.5f, 1.0f, 256, 16, 1};
        case 2: return {3.0f, 0.25f, 512, 128, 3};
        default: break;
    }
    return {2.0f, 0.5f, 320, 32, 2};
}

}  // namespace

bool WaterRenderer::init(rhi::Device& device, PipelineRegistry& r, const Formats& f, rhi::TextureHandle foam_texture) {
    ENGINE_PROFILE_FUNCTION();
    device_ = &device;
    foam_texture_ = foam_texture;
    const rhi::ShaderLibraryHandle draw = r.load(device, "water");
    const rhi::ShaderLibraryHandle grid = r.load(device, "water_simulate");
    const rhi::ShaderLibraryHandle copy = r.load(device, "ocean_copy");
    const rhi::ShaderLibraryHandle sim = r.load(device, "ocean_simulate");
    const rhi::ShaderLibraryHandle local = r.load(device, "ocean_local");
    if (!draw.valid() || !grid.valid() || !copy.valid() || !sim.valid() || !local.valid()) return false;
    bool ok = true;
    rhi::GraphicsPipelineDesc d;
    d.debug_name = "Terrain water";
    d.vertex = {draw, "waterVertexMain"};
    d.fragment = {draw, "waterForward"};
    d.cull_mode = rhi::CullMode::None;  // the surface seen from below
    d.depth = {true, true, rhi::CompareOp::GreaterEqual};
    d.depth_format = f.depth;
    d.color_count = 2;
    d.color_formats[0] = f.hdr;
    d.color_formats[1] = f.motion;
    d.blend[0] = {true, rhi::BlendFactor::One, rhi::BlendFactor::OneMinusSrcAlpha, rhi::BlendOp::Add,
                  rhi::BlendFactor::One, rhi::BlendFactor::OneMinusSrcAlpha, rhi::BlendOp::Add, 0xF};
    ok = r.add(device, d, draw_pipeline_) && ok;
    rhi::GraphicsPipelineDesc ds = d;
    ds.debug_name = "Terrain water (SSR)";
    ds.fragment = {draw, "waterForwardSsr"};
    ds.color_count = 4;
    ds.color_formats[2] = f.ssr_normal;
    ds.color_formats[3] = f.ssr_reflection;
    ok = r.add(device, ds, draw_ssr_pipeline_) && ok;
    for (std::uint32_t v = 0; v < 2; ++v) {
        for (std::uint32_t k = 0; k < 2; ++k) {
            rhi::GraphicsPipelineDesc u = v == 0 ? d : ds;
            u.debug_name = k == 0 ? "Terrain water under water (transmittance)" : "Terrain water under water (scattering)";
            u.vertex = {draw, "waterUnderwaterVertex"};
            u.fragment = {draw, k == 0 ? "waterUnderwaterTransmittance" : "waterUnderwaterScatter"};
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
    rp.debug_name = "Terrain water refraction source";
    rp.vertex = {copy, "vertexMain"};
    rp.fragment = {copy, "fragmentMain"};
    rp.cull_mode = rhi::CullMode::None;
    rp.color_count = 2;
    rp.color_formats[0] = OceanRenderer::kRefractionColorFormat;
    rp.color_formats[1] = OceanRenderer::kRefractionDepthFormat;
    ok = r.add(device, rp, refraction_pipeline_) && ok;
    rhi::ComputePipelineDesc c;
    c.thread_group_size = {8, 8, 1};
    auto compute = [&](rhi::ShaderLibraryHandle lib, const char* entry, const char* name, rhi::ComputePipelineHandle& out) {
        c.compute = {lib, entry};
        c.debug_name = name;
        ok = r.add(device, c, out) && ok;
    };
    compute(grid, "waterUpload", "Terrain water upload", upload_pipeline_);
    compute(grid, "waterSurface", "Terrain water surface", surface_pipeline_);
    compute(grid, "waterSurfaceMip", "Terrain water surface mip", mip_pipeline_);
    compute(grid, "waterFoam", "Terrain water foam", foam_pipeline_);
    compute(sim, "oceanGerstner", "Terrain water flat waves", gerstner_pipeline_);
    compute(local, "oceanWake", "Terrain water wakes", wake_pipeline_);
    compute(local, "oceanCaustics", "Terrain water caustics", caustics_pipeline_);
    c.thread_group_size = {kN, 1, 1};
    compute(sim, "oceanFftRows", "Terrain water FFT rows", rows_pipeline_);
    compute(sim, "oceanFftColumns", "Terrain water FFT columns", columns_pipeline_);
    if (!ok) return false;

    // The node grid (as the ocean's): kCells x kCells cells, split along the diagonal.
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
    bd.debug_name = "Terrain water grid indices";
    grid_indices_ = device.create_buffer(bd, indices.data());
    bd.size = std::size_t{ocean::kCascades} * kN * kN * 2 * sizeof(glm::vec4);
    bd.usage = rhi::BufferUsage::Storage;
    bd.debug_name = "Terrain water FFT data";
    fft_buffer_ = device.create_buffer(bd);
    gpu_bytes_ = bd.size;
    bd.size = std::size_t{ocean::kCascades} * kN * kN * sizeof(float);
    bd.debug_name = "Terrain water wave foam";
    foam_buffer_ = device.create_buffer(bd);
    gpu_bytes_ += bd.size;
    const float zeros[4] = {};
    bd.size = sizeof(zeros);
    bd.debug_name = "Terrain water (none)";
    dummy_buffer_ = device.create_buffer(bd, zeros);
    if (!grid_indices_.valid() || !fft_buffer_.valid() || !foam_buffer_.valid() || !dummy_buffer_.valid()) return false;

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
        v.debug_name = "Terrain water waves mip 0";
        return device.create_texture_view(v);
    };
    for (std::uint32_t i = 0; i < 2; ++i) {
        td.debug_name = "Terrain water wave displacement";
        displacement_[i] = device.create_texture(td);
        td.debug_name = "Terrain water wave derivatives";
        derivatives_[i] = device.create_texture(td);
        if (!displacement_[i].valid() || !derivatives_[i].valid()) return false;
        displacement_mip0_[i] = mip0(displacement_[i]);
        derivatives_mip0_[i] = mip0(derivatives_[i]);
        if (!displacement_mip0_[i].valid() || !derivatives_mip0_[i].valid()) return false;
    }
    gpu_bytes_ += std::uint64_t{kN} * kN * 8 * ocean::kCascades * 4 / 3 * 4;
    rhi::TextureDesc ld;
    ld.width = ld.height = kLocalSize;
    ld.format = rhi::Format::RGBA16Float;
    ld.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled;
    for (auto& w : wake_) {
        ld.debug_name = "Terrain water wakes";
        w = device.create_texture(ld);
        if (!w.valid()) return false;
    }
    ld.debug_name = "Terrain water caustics";
    ld.mip_levels = mip_level_count(kLocalSize, kLocalSize);
    caustics_ = device.create_texture(ld);
    if (!caustics_.valid()) return false;
    rhi::TextureViewDesc cv;
    cv.texture = caustics_;
    cv.debug_name = "Terrain water caustics mip 0";
    caustics_mip0_ = device.create_texture_view(cv);
    if (!caustics_mip0_.valid()) return false;
    gpu_bytes_ += std::uint64_t{kLocalSize} * kLocalSize * 8 * 2 + std::uint64_t{kLocalSize} * kLocalSize * 8 * 4 / 3;

    rhi::SamplerDesc sd;
    sd.max_anisotropy = 8.0f;
    sd.debug_name = "Terrain water sampler";
    water_sampler_ = device.create_sampler(sd);
    rhi::SamplerDesc cd;
    cd.address_u = cd.address_v = cd.address_w = rhi::AddressMode::ClampToEdge;
    cd.debug_name = "Terrain water clamp";
    clamp_sampler_ = device.create_sampler(cd);
    if (!water_sampler_.valid() || !clamp_sampler_.valid() ||
        !node_ring_.init(device, kMaxNodes * sizeof(NodeGpu) + 256, "Terrain water nodes", rhi::BufferUsage::Storage)) {
        return false;
    }

    // Load-time GPU work: defined (flat) contents for the wave textures, still wakes, flat
    // caustics; everything ends in ShaderRead.
    using S = rhi::ResourceState;
    rhi::BufferDesc pd;
    pd.size = sizeof(OceanRenderer::SimParamsGpu) + 256 + sizeof(OceanRenderer::LocalParamsGpu);
    pd.usage = rhi::BufferUsage::Uniform;
    pd.memory = rhi::MemoryType::Upload;
    pd.debug_name = "Terrain water init parameters";
    const rhi::BufferHandle params = device.create_buffer(pd);
    if (!params.valid()) return false;
    OceanRenderer::SimParamsGpu flat{};
    for (std::uint32_t i = 0; i < ocean::kCascades; ++i) flat.sizes[static_cast<int>(i)] = ocean::kCascadeSize[i];
    flat.time = glm::vec4(0.0f, 0.0f, 0.0f, 1.0f);
    flat.foam = glm::vec4(0.0f, 1.0f, 0.0f, 1.0f);
    flat.foam_threshold = glm::vec4(-1.0f);
    flat.counts = glm::uvec4(kN, 8u, 0u, 0u);
    auto* bytes = static_cast<std::uint8_t*>(device.mapped_data(params));
    std::memcpy(bytes, &flat, sizeof(flat));
    const std::size_t local_offset = (sizeof(flat) + 255) / 256 * 256;
    OceanRenderer::LocalParamsGpu lp{};
    lp.wake_shift.w = 1;
    lp.caustics = glm::vec4(ocean::kCascadeSize[2], ocean::kCascadeSize[2] / static_cast<float>(kLocalSize), kCausticsDepthA,
                            kCausticsDepthB);
    std::memcpy(bytes + local_offset, &lp, sizeof(lp));
    rhi::CommandList& cmd = device.begin_immediate();
    for (std::uint32_t i = 0; i < 2; ++i) {
        cmd.barrier(displacement_[i], S::Undefined, S::ShaderWrite);
        cmd.barrier(derivatives_[i], S::Undefined, S::ShaderWrite);
        cmd.begin_compute_pass("Terrain water flat waves");
        cmd.set_compute_pipeline(gerstner_pipeline_);
        cmd.set_uniform_buffer(0, params, 0);
        cmd.set_storage_buffer(8, fft_buffer_, 0);
        cmd.set_storage_buffer(9, foam_buffer_, 0);
        cmd.set_storage_texture(0, displacement_mip0_[i]);
        cmd.set_storage_texture(1, derivatives_mip0_[i]);
        cmd.dispatch(groups_for(kN, 8), groups_for(kN, 8), ocean::kCascades);
        cmd.end_compute_pass();
        for (rhi::TextureHandle t : {displacement_[i], derivatives_[i]}) {
            cmd.barrier(t, S::ShaderWrite, S::CopyDst);
            cmd.generate_mips(t);
            cmd.barrier(t, S::CopyDst, S::ShaderRead);
        }
    }
    auto run = [&](rhi::ComputePipelineHandle p, rhi::TextureHandle texture, rhi::TextureHandle out, const char* label) {
        cmd.barrier(texture, S::Undefined, S::ShaderWrite);
        cmd.begin_compute_pass(label);
        cmd.set_compute_pipeline(p);
        cmd.set_uniform_buffer(0, params, local_offset);
        cmd.set_texture(0, caustics_);  // not read (reset); any float texture
        cmd.set_texture(1, caustics_);
        cmd.set_texture(2, derivatives_[0]);
        cmd.set_sampler(0, clamp_sampler_);
        cmd.set_storage_texture(3, out);
        cmd.dispatch(groups_for(kLocalSize, 8), groups_for(kLocalSize, 8));
        cmd.end_compute_pass();
    };
    run(wake_pipeline_, wake_[0], wake_[0], "Terrain water wakes (clear)");
    run(wake_pipeline_, wake_[1], wake_[1], "Terrain water wakes (clear)");
    for (rhi::TextureHandle t : {wake_[0], wake_[1]}) cmd.barrier(t, S::ShaderWrite, S::ShaderRead);
    run(caustics_pipeline_, caustics_, caustics_mip0_, "Terrain water caustics (flat)");
    cmd.barrier(caustics_, S::ShaderWrite, S::CopyDst);
    cmd.generate_mips(caustics_);
    cmd.barrier(caustics_, S::CopyDst, S::ShaderRead);
    double ms = 0.0;
    const bool submitted = device.submit_immediate(&ms);
    device.destroy(params);
    ENGINE_LOG_INFO("Terrain water: renderer ready, {:.1f} ms GPU init; {:.1f} MB of wave and wake textures", ms,
                    static_cast<double>(gpu_bytes_) / (1024.0 * 1024.0));
    return submitted;
}

void WaterRenderer::shutdown(rhi::Device& device) {
    if (device_ == nullptr) return;
    destroy_grid(device);
    node_ring_.shutdown(device);
    auto release = [&](auto& h) {
        if (h.valid()) device.destroy(h);
        h = {};
    };
    for (auto& t : displacement_mip0_) release(t);
    for (auto& t : displacement_) release(t);
    for (auto& t : derivatives_mip0_) release(t);
    for (auto& t : derivatives_) release(t);
    for (auto& t : wake_) release(t);
    release(caustics_mip0_);
    release(caustics_);
    release(water_sampler_);
    release(clamp_sampler_);
    release(grid_indices_);
    release(fft_buffer_);
    release(foam_buffer_);
    release(dummy_buffer_);
    device_ = nullptr;  // pipelines belong to the registry; the foam texture to the ocean
}

void WaterRenderer::destroy_grid(rhi::Device& device) {
    auto release = [&](auto& h) {
        if (h.valid()) device.destroy(h);
        h = {};
    };
    for (auto& t : surface_mips_) release(t);
    release(surface_);
    release(raw_);
    release(flow_);
    for (auto& b : carried_) release(b);
    release(wetness_buffer_);
    upload_ring_.shutdown(device);
    grid_bytes_ = 0;
    tex_w_ = tex_h_ = 0;
}

// ---- Water start -------------------------------------------------------------------------------

bool WaterRenderer::create_grid(const RenderWater& w) {
    ENGINE_PROFILE_FUNCTION();
    rhi::Device& device = *device_;
    if (tex_w_ != 0) {
        device.wait_idle();  // the old grid may still be read by frames in flight (water start: not steady state)
        destroy_grid(device);
    }
    grid_x_ = w.cells_x;
    grid_z_ = w.cells_z;
    downsample_ = std::max<std::uint32_t>(1u, (std::max(grid_x_, grid_z_) + kMaxTextureSize - 1) / kMaxTextureSize);
    tex_w_ = (grid_x_ + downsample_ - 1) / downsample_;
    tex_h_ = (grid_z_ + downsample_ - 1) / downsample_;
    texel_ = w.cell_size * static_cast<float>(downsample_);
    const std::size_t texels = std::size_t{tex_w_} * tex_h_;

    // Coarse map: blocks and their pyramid.
    blocks_x_ = (tex_w_ + kBlock - 1) / kBlock;
    blocks_z_ = (tex_h_ + kBlock - 1) / kBlock;
    std::size_t total = 0;
    pyramid_levels_ = 0;
    for (std::uint32_t bx = blocks_x_, bz = blocks_z_;; bx = (bx + 1) / 2, bz = (bz + 1) / 2) {
        level_offset_[pyramid_levels_] = static_cast<std::uint32_t>(total);
        level_size_[pyramid_levels_] = glm::uvec2(bx, bz);
        total += std::size_t{bx} * bz;
        ++pyramid_levels_;
        if ((bx == 1 && bz == 1) || pyramid_levels_ == level_offset_.size()) break;
    }
    blocks_.assign(total, Block{});

    // The whole grid, packed once (also fills the blocks).
    std::vector<std::uint32_t> packed(texels * 4);
    pack(Rect{0, 0, tex_w_, tex_h_}, packed.data());
    rebuild_pyramid();
    std::vector<glm::vec2> raw(texels);
    std::vector<std::uint16_t> flow(texels * 4);
    std::vector<float> wet(texels), zeros(texels, 0.0f);
    for (std::size_t i = 0; i < texels; ++i) {
        const std::uint32_t* p = &packed[i * 4];
        raw[i] = glm::vec2(std::bit_cast<float>(p[0]), std::bit_cast<float>(p[1]));
        flow[i * 4 + 0] = static_cast<std::uint16_t>(p[2] & 0xFFFFu);
        flow[i * 4 + 1] = static_cast<std::uint16_t>(p[2] >> 16);
        flow[i * 4 + 2] = to_half(raw[i].y);
        flow[i * 4 + 3] = to_half(std::bit_cast<float>(p[3]));
        wet[i] = std::bit_cast<float>(p[3]);
    }
    rhi::TextureDesc td;
    td.width = tex_w_;
    td.height = tex_h_;
    td.usage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled;
    td.format = rhi::Format::RG32Float;
    td.debug_name = "Terrain water grid";
    const rhi::TextureMipData raw_data{raw.data(), 0};
    raw_ = device.create_texture(td, std::span(&raw_data, 1));
    td.format = rhi::Format::RGBA16Float;
    td.debug_name = "Terrain water flow";
    const rhi::TextureMipData flow_data{flow.data(), 0};
    flow_ = device.create_texture(td, std::span(&flow_data, 1));
    surface_mip_count_ = std::min(kSurfaceMips, mip_level_count(tex_w_, tex_h_));
    td.format = rhi::Format::RGBA32Float;
    td.mip_levels = surface_mip_count_;
    td.debug_name = "Terrain water surface";
    surface_ = device.create_texture(td);
    if (!raw_.valid() || !flow_.valid() || !surface_.valid()) return false;
    for (std::uint32_t m = 0; m < surface_mip_count_; ++m) {
        rhi::TextureViewDesc v;
        v.texture = surface_;
        v.base_mip = m;
        v.debug_name = "Terrain water surface level";
        surface_mips_[m] = device.create_texture_view(v);
        if (!surface_mips_[m].valid()) return false;
    }
    rhi::BufferDesc bd;
    bd.size = texels * sizeof(float);
    bd.usage = rhi::BufferUsage::Storage;
    bd.debug_name = "Terrain water wetness";
    wetness_buffer_ = device.create_buffer(bd, wet.data());
    bd.debug_name = "Terrain water carried foam";
    for (auto& b : carried_) b = device.create_buffer(bd, zeros.data());
    if (!wetness_buffer_.valid() || !carried_[0].valid() || !carried_[1].valid()) return false;

    // The upload ring: the most texels a frame packs (the high preset's window and band).
    const Lod most = lod_settings(2);
    const std::size_t window = std::size_t{std::min(most.window, tex_w_) + kBlock} * (std::min(most.window, tex_h_) + kBlock);
    const std::size_t per_frame = std::min(texels, window + std::size_t{most.band + kBlock} * tex_w_) * 16 + 4096;
    if (!upload_ring_.init(device, per_frame, "Terrain water upload", rhi::BufferUsage::Storage)) return false;
    grid_bytes_ = texels * (8 + 8 + 16 * 4 / 3 + 4 + 8) + per_frame * rhi::kMaxFramesInFlight;
    surface_full_ = true;
    band_row_ = 0;
    ENGINE_LOG_INFO("Terrain water: {} x {} cells of {:.2f} m on the GPU as {} x {} texels (1/{}), {:.1f} MB; uploads up "
                    "to {:.2f} MB a frame",
                    grid_x_, grid_z_, w.cell_size, tex_w_, tex_h_, downsample_,
                    static_cast<double>(grid_bytes_) / (1024.0 * 1024.0), static_cast<double>(per_frame) / (1024.0 * 1024.0));
    return true;
}

void WaterRenderer::pack(const Rect& r, std::uint32_t* out) {
    const float min_depth = water_.min_depth;
    const std::uint32_t k = downsample_;
    const float inv = 1.0f / static_cast<float>(k * k);
    const float* depth = water_.depth.data();
    const float* bed = water_.bed.data();
    const glm::vec2* velocity = water_.velocity.data();
    const float* wetness = water_.wetness.data();
    // The blocks the rectangle covers (its edges are on block boundaries, or the grid's), bounded
    // while packing: `out` is upload memory (possibly write-combined), never read back.
    const std::uint32_t bx0 = r.x / kBlock, bz0 = r.y / kBlock;
    const std::uint32_t bx1 = std::min((r.x + r.w + kBlock - 1) / kBlock, blocks_x_);
    const std::uint32_t bz1 = std::min((r.y + r.h + kBlock - 1) / kBlock, blocks_z_);
    for (std::uint32_t bz = bz0; bz < bz1; ++bz) {
        for (std::uint32_t bx = bx0; bx < bx1; ++bx) blocks_[std::size_t{bz} * blocks_x_ + bx] = Block{1e30f, -1e30f, false};
    }
    for (std::uint32_t ty = r.y; ty < r.y + r.h; ++ty) {
        std::uint32_t* row = out + std::size_t{ty - r.y} * r.w * 4;
        Block* blocks = blocks_.data() + std::size_t{ty / kBlock} * blocks_x_;
        for (std::uint32_t i = 0; i < r.w; ++i) {
            float b, d, wt;
            glm::vec2 v;
            if (k == 1) {
                const std::size_t c = std::size_t{ty} * grid_x_ + r.x + i;
                b = bed[c];
                d = depth[c];
                v = velocity[c];
                wt = wetness[c];
            } else {
                // Cells outside every terrain carry the session's dry bed (30 km up): average the
                // bed over the cells with ground only.
                float nb = 0.0f;
                b = d = wt = 0.0f;
                v = glm::vec2(0.0f);
                for (std::uint32_t y = 0; y < k; ++y) {
                    const std::uint32_t cy = std::min(ty * k + y, grid_z_ - 1);
                    for (std::uint32_t x = 0; x < k; ++x) {
                        const std::size_t c = std::size_t{cy} * grid_x_ + std::min((r.x + i) * k + x, grid_x_ - 1);
                        if (bed[c] < kNoGround) {
                            b += bed[c];
                            nb += 1.0f;
                        }
                        d += depth[c];
                        v += velocity[c];
                        wt += wetness[c];
                    }
                }
                b = nb > 0.0f ? b / nb : bed[std::size_t{std::min(ty * k, grid_z_ - 1)} * grid_x_ + std::min((r.x + i) * k, grid_x_ - 1)];
                d *= inv;
                v *= inv;
                wt *= inv;
            }
            row[i * 4 + 0] = std::bit_cast<std::uint32_t>(b);
            row[i * 4 + 1] = std::bit_cast<std::uint32_t>(d);
            row[i * 4 + 2] = std::uint32_t{to_half(v.x)} | (std::uint32_t{to_half(v.y)} << 16);
            row[i * 4 + 3] = std::bit_cast<std::uint32_t>(wt);
            if (d > min_depth && b < kNoGround) {  // wet, and on some terrain
                Block& blk = blocks[(r.x + i) / kBlock];
                const float s = b + d;
                blk.wet = true;
                blk.lo = std::min(blk.lo, s);
                blk.hi = std::max(blk.hi, s);
            }
        }
    }
    for (std::uint32_t bz = bz0; bz < bz1; ++bz) {
        for (std::uint32_t bx = bx0; bx < bx1; ++bx) {
            Block& blk = blocks_[std::size_t{bz} * blocks_x_ + bx];
            if (!blk.wet) blk.lo = blk.hi = 0.0f;
        }
    }
}

void WaterRenderer::rebuild_pyramid() {
    for (std::uint32_t l = 1; l < pyramid_levels_; ++l) {
        const glm::uvec2 fine = level_size_[l - 1], size = level_size_[l];
        for (std::uint32_t z = 0; z < size.y; ++z) {
            for (std::uint32_t x = 0; x < size.x; ++x) {
                Block b;
                b.lo = 1e30f;
                b.hi = -1e30f;
                for (std::uint32_t j = 0; j < 2; ++j) {
                    for (std::uint32_t i = 0; i < 2; ++i) {
                        const std::uint32_t fx = x * 2 + i, fz = z * 2 + j;
                        if (fx >= fine.x || fz >= fine.y) continue;
                        const Block& f = blocks_[level_offset_[l - 1] + std::size_t{fz} * fine.x + fx];
                        if (!f.wet) continue;
                        b.wet = true;
                        b.lo = std::min(b.lo, f.lo);
                        b.hi = std::max(b.hi, f.hi);
                    }
                }
                if (!b.wet) b.lo = b.hi = 0.0f;
                blocks_[level_offset_[l] + std::size_t{z} * size.x + x] = b;
            }
        }
    }
    const Block& top = blocks_[level_offset_[pyramid_levels_ - 1]];
    level_lo_ = top.wet ? top.lo : 0.0f;
    level_hi_ = top.wet ? top.hi : 0.0f;
}

const WaterRenderer::Block& WaterRenderer::block(std::uint32_t level, std::uint32_t bx, std::uint32_t bz) const {
    const glm::uvec2 size = level_size_[level];
    return blocks_[level_offset_[level] + std::size_t{std::min(bz, size.y - 1)} * size.x + std::min(bx, size.x - 1)];
}

// ---- Per frame -----------------------------------------------------------------------------------

void WaterRenderer::update_waves() {
    spectrum_ = ocean::make_spectrum_params(waves_);
    variance_ = ocean::slope_variance_table(spectrum_);
    wave_height_ = ocean::significant_wave_height(spectrum_);
    foam_ = ocean::foam_thresholds(spectrum_, waves_.wind_speed, foam_amount_);
}

void WaterRenderer::set(const RenderWater& w) {
    const std::size_t cells = std::size_t{w.cells_x} * w.cells_z;
    enabled_ = w.enabled && device_ != nullptr && cells > 0 && w.depth.size() >= cells && w.bed.size() >= cells &&
               w.velocity.size() >= cells && w.wetness.size() >= cells && w.cell_size > 0.0f;
    if (!enabled_) return;
    water_ = w;
    ocean::WaveDesc waves = w.desc.waves;
    waves.model = ocean::WaveModel::Fft;  // the GPU runs the FFT (Gerstner has too few waves for a lake)
    if (!have_waves_ || waves != waves_ || w.desc.look.foam_amount != foam_amount_) {
        waves_ = waves;
        foam_amount_ = w.desc.look.foam_amount;
        update_waves();
        have_waves_ = true;
    }
    const bool new_grid = w.cells_x != grid_x_ || w.cells_z != grid_z_ || tex_w_ == 0 ||
                          w.cell_size * static_cast<float>(downsample_) != texel_;
    if (w.generation != generation_ || new_grid) {
        generation_ = w.generation;
        if (!create_grid(w)) {
            ENGINE_LOG_ERROR("Terrain water: could not create the grid textures ({} x {} cells)", w.cells_x, w.cells_z);
            destroy_grid(*device_);
            enabled_ = false;
            return;
        }
        uploaded_revision_ = w.revision;
        reset_ = true;
        have_previous_ = false;
        have_wake_origin_ = false;
        last_time_ = w.time;
        ENGINE_LOG_INFO("Terrain water: wind {:.1f} m/s toward {:.0f} degrees, fetch {:.1f} km, significant wave height "
                        "{:.2f} m; level {:.1f}..{:.1f} m",
                        waves_.wind_speed, waves_.wind_direction, waves_.fetch / 1000.0f, wave_height_, level_lo_, level_hi_);
    }
}

void WaterRenderer::select_nodes(const FrameInputs& in, float lod, float node0, std::uint32_t max_level, float dy) {
    const glm::vec3 cam = in.camera;
    const glm::vec2 origin = water_.origin;
    const float extent_x = texel_ * static_cast<float>(tex_w_), extent_z = texel_ * static_cast<float>(tex_h_);
    // Vertical margins: wind waves, wakes, the deepest funnel.
    float funnel = 0.0f;
    for (std::uint32_t k = 0; k < water_.vortex_count && k < kRenderWaterVortices; ++k) {
        funnel = std::max(funnel, water_.vortices[k].max_funnel);
    }
    const float above = std::max(wave_height_, 0.1f) + 0.6f;
    const float below = above + funnel;
    struct Item {
        std::uint32_t level;
        std::uint32_t x, z;
    };
    std::array<Item, 256> stack{};
    std::size_t top = 0;
    const double root = static_cast<double>(node0) * static_cast<double>(1u << max_level);
    const auto roots_x = static_cast<std::uint32_t>(std::ceil(extent_x / root));
    const auto roots_z = static_cast<std::uint32_t>(std::ceil(extent_z / root));
    for (std::uint32_t b = 0; b < roots_z && top < stack.size(); ++b) {
        for (std::uint32_t a = 0; a < roots_x && top < stack.size(); ++a) stack[top++] = {max_level, a, b};
    }
    auto* nodes = static_cast<NodeGpu*>(nodes_alloc_.cpu);
    std::uint32_t selected = 0, visible = 0;
    const float block_size = texel_ * static_cast<float>(kBlock);
    while (top > 0) {
        const Item it = stack[--top];
        const double size = static_cast<double>(node0) * static_cast<double>(1u << it.level);
        const double x0 = static_cast<double>(origin.x) + static_cast<double>(it.x) * size;
        const double z0 = static_cast<double>(origin.y) + static_cast<double>(it.z) * size;
        // The water under the node, from the coarse map (dilated by a block: vertices just
        // outside the wet blocks continue the level under the shore).
        const auto fs = static_cast<float>(size);
        const float lx0 = static_cast<float>(x0) - origin.x - block_size, lz0 = static_cast<float>(z0) - origin.y - block_size;
        const float lx1 = lx0 + fs + 2.0f * block_size, lz1 = lz0 + fs + 2.0f * block_size;
        if (lx0 >= extent_x || lz0 >= extent_z || lx1 <= 0.0f || lz1 <= 0.0f) continue;
        const float span_blocks = (fs + 2.0f * block_size) / block_size;
        std::uint32_t level = 0;
        while (level + 1 < pyramid_levels_ && static_cast<float>(1u << (level + 1)) * 2.0f <= span_blocks) ++level;
        const float level_block = block_size * static_cast<float>(1u << level);
        const auto bx0 = static_cast<std::uint32_t>(std::max(lx0, 0.0f) / level_block);
        const auto bz0 = static_cast<std::uint32_t>(std::max(lz0, 0.0f) / level_block);
        const auto bx1 = static_cast<std::uint32_t>(std::min(lx1, extent_x - 1e-3f) / level_block);
        const auto bz1 = static_cast<std::uint32_t>(std::min(lz1, extent_z - 1e-3f) / level_block);
        bool wet = false;
        float lo = 1e30f, hi = -1e30f;
        for (std::uint32_t bz = bz0; bz <= bz1; ++bz) {
            for (std::uint32_t bx = bx0; bx <= bx1; ++bx) {
                const Block& b = block(level, bx, bz);
                if (!b.wet) continue;
                wet = true;
                lo = std::min(lo, b.lo);
                hi = std::max(hi, b.hi);
            }
        }
        if (!wet) continue;
        const double dx = std::max({x0 - cam.x, 0.0, static_cast<double>(cam.x) - (x0 + size)});
        const double dz = std::max({z0 - cam.z, 0.0, static_cast<double>(cam.z) - (z0 + size)});
        const double d = std::sqrt(dx * dx + dz * dz + static_cast<double>(dy) * dy);
        if (it.level > 0 && d < lod * size && top + 4 <= stack.size()) {
            for (std::uint32_t k = 0; k < 4; ++k) stack[top++] = {it.level - 1, 2 * it.x + (k & 1), 2 * it.z + (k >> 1)};
            continue;
        }
        ++selected;
        const glm::vec3 bmin(static_cast<float>(x0), lo - below, static_cast<float>(z0));
        const glm::vec3 bmax(static_cast<float>(x0) + fs, hi + above, static_cast<float>(z0) + fs);
        if (in.frustum_culling && !box_visible(in.planes, bmin, bmax)) continue;
        if (visible == kMaxNodes) continue;
        NodeGpu& n = nodes[visible++];
        n.rect = glm::vec4(static_cast<float>(x0), static_cast<float>(z0), fs, static_cast<float>(it.level));
        const float end = it.level < max_level ? lod * 2.0f * fs : 0.0f;
        const float spacing = fs / static_cast<float>(kCells);
        const float mip = std::clamp(std::floor(std::log2(std::max(spacing / texel_, 1.0f))), 0.0f,
                                     static_cast<float>(surface_mip_count_ - 1));
        n.morph = glm::vec4(end * 0.7f, end, mip, 0.0f);
    }
    stats_.selected_nodes = selected;
    stats_.visible_nodes = visible;
}

void WaterRenderer::prepare(UniformRing& uniforms, const FrameInputs& in) {
    nodes_alloc_ = sim_alloc_ = local_alloc_ = uniforms_alloc_ = surface_params_ = foam_params_ = {};
    upload_data_ = {};
    upload_params_ = {};
    mip_params_ = {};
    rect_count_ = 0;
    simulate_ = false;
    const double pack_ms = stats_.pack_ms;
    stats_ = {};
    stats_.pack_ms = pack_ms;
    if (!enabled_ || tex_w_ == 0) return;
    ENGINE_PROFILE_SCOPE("Terrain water prepare");
    node_ring_.begin_frame(in.frame_index);
    upload_ring_.begin_frame(in.frame_index);
    const int quality = std::min(static_cast<int>(water_.desc.quality), std::clamp(in.render_quality, 0, 2));
    const Lod ls = lod_settings(quality);
    const water::WaterLook& look = water_.desc.look;
    stats_.texture_width = tex_w_;
    stats_.texture_height = tex_h_;
    stats_.downsample = downsample_;

    // ---- Upload what the simulation changed --------------------------------------------------
    if (water_.revision != uploaded_revision_) {
        ENGINE_PROFILE_SCOPE("Terrain water pack");
        const std::int64_t t0 = Clock::now_ns();
        const std::uint32_t window = ls.window;
        if (std::size_t{tex_w_} * tex_h_ <= std::size_t{window} * window + std::size_t{ls.band} * tex_w_) {
            rects_[rect_count_++] = Rect{0, 0, tex_w_, tex_h_};
        } else {
            // A window around the camera, on block boundaries.
            const float cx = (in.camera.x - water_.origin.x) / texel_, cz = (in.camera.z - water_.origin.y) / texel_;
            auto span = [&](float c, std::uint32_t size) {
                const std::uint32_t w = std::min(window, size);
                float start = std::clamp(c - static_cast<float>(w) * 0.5f, 0.0f, static_cast<float>(size - w));
                std::uint32_t s = static_cast<std::uint32_t>(start) / kBlock * kBlock;
                std::uint32_t e = std::min((static_cast<std::uint32_t>(start) + w + kBlock - 1) / kBlock * kBlock, size);
                return glm::uvec2(s, e - s);
            };
            const glm::uvec2 sx = span(cx, tex_w_), sz = span(cz, tex_h_);
            rects_[rect_count_++] = Rect{sx.x, sz.x, sx.y, sz.y};
            // A band of rows sweeping the grid.
            if (band_row_ >= tex_h_) band_row_ = 0;
            const std::uint32_t rows = std::min((ls.band + kBlock - 1) / kBlock * kBlock, tex_h_ - band_row_);
            rects_[rect_count_++] = Rect{0, band_row_, tex_w_, rows};
            band_row_ += rows;
        }
        bool ok = true;
        for (std::uint32_t i = 0; i < rect_count_ && ok; ++i) {
            const Rect& r = rects_[i];
            upload_data_[i] = upload_ring_.allocate(std::size_t{r.w} * r.h * 16);
            ok = static_cast<bool>(upload_data_[i]);
            if (ok) pack(r, static_cast<std::uint32_t*>(upload_data_[i].cpu));
        }
        if (ok) {
            rebuild_pyramid();
            uploaded_revision_ = water_.revision;
            for (std::uint32_t i = 0; i < rect_count_; ++i) stats_.uploaded_texels += rects_[i].w * rects_[i].h;
        } else {
            rect_count_ = 0;  // try again next frame (the ring is sized for the largest preset: not expected)
        }
        stats_.pack_ms = static_cast<double>(Clock::now_ns() - t0) * 1e-6;
    }

    // ---- Grid passes' parameters ---------------------------------------------------------------
    double dt = reset_ ? 0.0 : std::clamp(water_.time - last_time_, 0.0, 0.1);
    last_time_ = water_.time;
    GridParamsGpu gp{};
    // w: the highest bed the surface texture keeps (dry cells sink below it, never to the
    // session's 30 km "no ground" bed).
    gp.size = glm::uvec4(tex_w_, tex_h_, tex_w_, std::bit_cast<std::uint32_t>(level_hi_ + 2.0f));
    gp.grid = glm::vec4(water_.min_depth, texel_, static_cast<float>(dt), 1.0f / kFoamLife);
    gp.origin = glm::vec4(water_.origin, std::clamp(look.flow_foam, 0.0f, 1.0f), reset_ ? 1.0f : 0.0f);
    std::uint32_t vortices = 0;
    for (std::uint32_t k = 0; k < water_.vortex_count && k < kRenderWaterVortices; ++k) {
        const RenderWaterVortex& v = water_.vortices[k];
        if (v.circulation == 0.0f) continue;
        gp.vortex[vortices++] = glm::vec4(v.center, v.circulation, v.core_radius);
    }
    gp.counts = glm::uvec4(vortices, 0u, 0u, 0u);
    for (std::uint32_t i = 0; i < rect_count_; ++i) {
        gp.rect = glm::uvec4(rects_[i].x, rects_[i].y, rects_[i].w, rects_[i].h);
        upload_params_[i] = uniforms.push(gp);
    }
    if (rect_count_ > 0 || surface_full_) {
        // The surface over the union of what changed, one texel wider (its dry texels look at
        // their neighbours), then every coarser level.
        Rect u{0, 0, tex_w_, tex_h_};
        if (!surface_full_) {
            std::uint32_t x0 = tex_w_, z0 = tex_h_, x1 = 0, z1 = 0;
            for (std::uint32_t i = 0; i < rect_count_; ++i) {
                x0 = std::min(x0, rects_[i].x);
                z0 = std::min(z0, rects_[i].y);
                x1 = std::max(x1, rects_[i].x + rects_[i].w);
                z1 = std::max(z1, rects_[i].y + rects_[i].h);
            }
            x0 = x0 > 0 ? x0 - 1 : 0;
            z0 = z0 > 0 ? z0 - 1 : 0;
            x1 = std::min(x1 + 1, tex_w_);
            z1 = std::min(z1 + 1, tex_h_);
            u = Rect{x0, z0, x1 - x0, z1 - z0};
        }
        gp.rect = glm::uvec4(u.x, u.y, u.w, u.h);
        surface_params_ = uniforms.push(gp);
        for (std::uint32_t m = 1; m < surface_mip_count_; ++m) {
            GridParamsGpu mp = gp;
            const std::uint32_t fw = std::max(tex_w_ >> (m - 1), 1u), fh = std::max(tex_h_ >> (m - 1), 1u);
            mp.size = glm::uvec4(std::max(tex_w_ >> m, 1u), std::max(tex_h_ >> m, 1u), fw, fh);
            mip_params_[m] = uniforms.push(mp);
        }
    }
    carried_on_ = quality > 0 && look.flow_foam > 0.0f;
    if (carried_on_) {
        gp.rect = glm::uvec4(0u, 0u, tex_w_, tex_h_);
        foam_params_ = uniforms.push(gp);
    }

    // ---- Wind waves (the ocean's FFT, the water's own spectrum) ---------------------------------
    double wrapped = std::fmod(water_.time, ocean::kRepeatSeconds);
    if (wrapped < 0.0) wrapped += ocean::kRepeatSeconds;
    ++sim_frame_;
    const std::uint32_t current = static_cast<std::uint32_t>(sim_frame_ % 2);
    const OceanRenderer::GerstnerTable no_gerstner{};
    sim_alloc_ = uniforms.push(OceanRenderer::sim_params(spectrum_, foam_, no_gerstner, wrapped, dt, reset_, current));

    // ---- Wakes and caustics (ocean_local.slang) -------------------------------------------------
    OceanRenderer::LocalParamsGpu lp{};
    const float extent = kWakeTexel * static_cast<float>(kLocalSize);
    const auto wx = static_cast<std::int64_t>(std::floor(in.camera.x / kWakeTexel)) - kLocalSize / 2;
    const auto wz = static_cast<std::int64_t>(std::floor(in.camera.z / kWakeTexel)) - kLocalSize / 2;
    const std::int64_t sx = wx - wake_origin_x_, sz = wz - wake_origin_z_;
    const bool wake_jump = !have_wake_origin_ || std::abs(sx) >= kLocalSize || std::abs(sz) >= kLocalSize;
    const bool wake_reset = in.reset_history || reset_ || wake_jump;
    wake_origin_x_ = wx;
    wake_origin_z_ = wz;
    have_wake_origin_ = true;
    const glm::vec2 wake_corner(static_cast<float>(wx) * kWakeTexel, static_cast<float>(wz) * kWakeTexel);
    lp.wake_origin = glm::vec4(wake_corner, kWakeTexel, std::clamp(static_cast<float>(dt), 0.0f, 0.05f));
    lp.wake_params = OceanRenderer::wake_params(std::clamp(static_cast<float>(dt), 0.0f, 0.05f), look.wakes);
    wakes_on_ = look.wakes > 0.0f;
    const std::uint32_t sources =
        wakes_on_ ? OceanRenderer::pick_wake_sources(water_.wakes, in.camera, wake_corner, extent, kWakeTexel, lp) : 0u;
    stats_.wake_sources = sources;
    lp.wake_shift = glm::ivec4(static_cast<int>(sx), static_cast<int>(sz), static_cast<int>(sources), wake_reset ? 1 : 0);
    // The current carries the wakes: the flow texture (xy m/s) and the whirlpools.
    lp.flow_field = glm::vec4(water_.origin, 1.0f / texel_, 1.0f);
    lp.flow_size = glm::vec4(kWakeMaxCurrent, 0.0f, 1.0f / static_cast<float>(tex_w_), 1.0f / static_cast<float>(tex_h_));
    {
        std::uint32_t n = 0;
        for (std::uint32_t k = 0; k < water_.vortex_count && k < kRenderWaterVortices && n < 16; ++k) {
            const RenderWaterVortex& v = water_.vortices[k];
            if (v.circulation == 0.0f) continue;
            lp.vortex[n++] = glm::vec4(v.center, v.circulation, std::max(v.core_radius, 0.1f));
        }
        lp.flow_size.y = static_cast<float>(n);
    }
    lp.vortex_time = glm::vec4(static_cast<float>(std::fmod(water_.time, 1024.0)),
                               OceanRenderer::wake_churn_decay(std::clamp(static_cast<float>(dt), 0.0f, 0.05f)), 0.0f, 0.0f);
    const float tile = ocean::kCascadeSize[2];
    lp.caustics = glm::vec4(tile, tile / static_cast<float>(kLocalSize), kCausticsDepthA, kCausticsDepthB);
    caustics_on_ = quality > 0 && look.caustics > 0.0f;
    local_alloc_ = uniforms.push(lp);

    // ---- Draw ------------------------------------------------------------------------------------
    const float dy = std::max({0.0f, in.camera.y - level_hi_, level_lo_ - in.camera.y});
    const glm::vec4 camera(in.camera, dy);
    if (!have_previous_ || in.reset_history) previous_camera_ = camera;
    nodes_alloc_ = node_ring_.allocate(kMaxNodes * sizeof(NodeGpu));
    const float spacing = std::max(water_.cell_size * ls.spacing, 0.25f);
    const float node0 = spacing * static_cast<float>(kCells);
    const float extent_max = texel_ * static_cast<float>(std::max(tex_w_, tex_h_));
    std::uint32_t max_level = 0;
    while (max_level < kMaxLevel && node0 * static_cast<float>(1u << max_level) < extent_max) ++max_level;
    if (nodes_alloc_) select_nodes(in, ls.lod, node0, max_level, dy);

    const double ax = std::round(static_cast<double>(in.camera.x) / 4096.0) * 4096.0;
    const double az = std::round(static_cast<double>(in.camera.z) / 4096.0) * 4096.0;
    auto offset = [&](std::uint32_t c, double a) {
        const double size = ocean::kCascadeSize[c];
        double o = std::fmod(a, size);
        if (o < 0.0) o += size;
        return static_cast<float>(o);
    };
    UniformsGpu u{};
    u.camera = camera;
    u.prev_camera = previous_camera_;
    u.grid = glm::vec4(static_cast<float>(kCells), 1.0f / static_cast<float>(kCells), 1.0f / (ls.lod * static_cast<float>(kCells)),
                       static_cast<float>(surface_mip_count_ - 1));
    u.field = glm::vec4(water_.origin, texel_, 1.0f / texel_);
    u.field_size = glm::vec4(static_cast<float>(tex_w_), static_cast<float>(tex_h_), 1.0f / static_cast<float>(tex_w_),
                             1.0f / static_cast<float>(tex_h_));
    u.sizes = glm::vec4(ocean::kCascadeSize[0], ocean::kCascadeSize[1], ocean::kCascadeSize[2], water_.min_depth);
    u.offsets[0] = glm::vec4(offset(0, ax), offset(0, az), offset(1, ax), offset(1, az));
    u.offsets[1] = glm::vec4(offset(2, ax), offset(2, az), 0.0f, 0.0f);
    const double game_time = std::fmod(water_.time, 1024.0);
    u.anchor = glm::vec4(static_cast<float>(ax), static_cast<float>(az), static_cast<float>(wrapped), static_cast<float>(game_time));
    u.deep_color = glm::vec4(look.deep_color, std::clamp(look.subsurface, 0.0f, 2.0f));
    const float clarity = std::clamp(look.clarity, 0.5f, 50.0f);
    const glm::vec3 shallow = glm::clamp(look.shallow_color, glm::vec3(0.005f), glm::vec3(1.0f));
    u.absorption = glm::vec4(-glm::log(shallow) / clarity, std::clamp(look.refraction, 0.0f, 2.0f));
    u.foam_color = glm::vec4(look.foam_color, std::clamp(look.foam_amount, 0.0f, 1.0f));
    u.shallow_color = glm::vec4(shallow, std::clamp(look.shore_foam, 0.0f, 1.0f));
    u.foam = glm::vec4(foam_.total_threshold, foam_.total_gain, std::clamp(look.flow_foam, 0.0f, 1.0f), wave_height_);
    const auto rw = static_cast<float>(in.refraction_width), rh = static_cast<float>(in.refraction_height);
    u.refraction = glm::vec4(rw, rh, 1.0f / rw, 1.0f / rh);
    u.wind = glm::vec4(spectrum_.wind, ocean::kDetailScale, 0.0f);
    const double periods = water_.time / static_cast<double>(kFlowPeriod);
    const double whole = std::floor(periods);
    u.flow = glm::vec4(kFlowPeriod, static_cast<float>(periods - whole), static_cast<float>(std::fmod(whole, 4096.0)), kFlowMaxSpeed);
    u.quality = glm::vec4(static_cast<float>(ls.cascades), 1.0f, carried_on_ ? 1.0f : 0.0f, caustics_on_ ? 1.0f : 0.0f);
    if (wakes_on_) u.wake = glm::vec4(wake_corner, kWakeTexel, 1.0f / extent);
    u.caustics = glm::vec4(1.0f / tile, caustics_on_ ? 0.8f * std::clamp(look.caustics, 0.0f, 2.0f) : 0.0f, kCausticsDepthA,
                           kCausticsDepthB);
    // The surface above the camera (the underwater view), from the grid at the camera.
    float surface_y = level_hi_;
    {
        const float fx = (in.camera.x - water_.origin.x) / water_.cell_size, fz = (in.camera.z - water_.origin.y) / water_.cell_size;
        if (fx >= 0.0f && fz >= 0.0f && fx < static_cast<float>(grid_x_) && fz < static_cast<float>(grid_z_)) {
            const std::size_t c = static_cast<std::size_t>(fz) * grid_x_ + static_cast<std::size_t>(fx);
            if (water_.depth[c] > water_.min_depth) surface_y = water_.bed[c] + water_.depth[c];
        }
    }
    u.shafts = glm::vec4(quality > 0 ? 1.0f : 0.0f, quality == 2 ? 16.0f : 8.0f, 25.0f, surface_y - in.camera.y);
    for (std::uint32_t c = 0; c <= ocean::kCascades; ++c) {
        for (std::uint32_t m = 0; m < ocean::kVarianceMips; ++m) {
            const float v = c < ocean::kCascades ? variance_.lost[c][m] : variance_.detail[m];
            u.variance[c * 3 + m / 4][static_cast<int>(m % 4)] = v;
        }
    }
    vortices = 0;
    for (std::uint32_t k = 0; k < water_.vortex_count && k < kRenderWaterVortices; ++k) {
        const RenderWaterVortex& v = water_.vortices[k];
        if (v.circulation == 0.0f) continue;
        u.vortex[vortices] = glm::vec4(v.center, v.circulation, std::max(v.core_radius, 0.1f));
        u.funnel[vortices / 4][static_cast<int>(vortices % 4)] = std::max(v.max_funnel, 0.0f);
        ++vortices;
    }
    u.counts = glm::uvec4(vortices, 0u, 0u, 0u);
    uniforms_alloc_ = uniforms.push(u);
    previous_camera_ = camera;
    have_previous_ = true;
    simulate_ = sim_alloc_ && local_alloc_ && (!carried_on_ || foam_params_);
    if (!uniforms_alloc_ || !nodes_alloc_) stats_.visible_nodes = 0;
}

void WaterRenderer::record_simulation(rhi::CommandList& cmd, std::uint32_t timing_slot) {
    if (!enabled_ || !simulate_ || tex_w_ == 0) return;
    ENGINE_PROFILE_SCOPE("Record terrain water simulation");
    using S = rhi::ResourceState;
    // The upload: unpack the texels of this frame into the grid textures and the wetness.
    if (rect_count_ > 0) {
        cmd.barrier(raw_, S::ShaderRead, S::ShaderWrite);
        cmd.barrier(flow_, S::ShaderRead, S::ShaderWrite);
        cmd.buffer_barrier(wetness_buffer_, S::ShaderRead, S::ShaderWrite);
        for (std::uint32_t i = 0; i < rect_count_; ++i) {
            if (!upload_params_[i] || !upload_data_[i]) continue;
            cmd.begin_compute_pass("Terrain water upload");
            cmd.set_compute_pipeline(upload_pipeline_);
            cmd.set_uniform_buffer(0, upload_params_[i].buffer, upload_params_[i].offset);
            cmd.set_storage_buffer(8, upload_data_[i].buffer, upload_data_[i].offset);
            cmd.set_storage_buffer(10, wetness_buffer_, 0);
            cmd.set_storage_texture(3, raw_);
            cmd.set_storage_texture(4, flow_);
            cmd.dispatch(groups_for(rects_[i].w, 8), groups_for(rects_[i].h, 8));
            cmd.end_compute_pass();
        }
        cmd.barrier(raw_, S::ShaderWrite, S::ShaderRead);
        cmd.barrier(flow_, S::ShaderWrite, S::ShaderRead);
        cmd.buffer_barrier(wetness_buffer_, S::ShaderWrite, S::ShaderRead);
    }
    // The surface and its levels.
    if (surface_params_) {
        cmd.barrier(surface_mips_[0], S::ShaderRead, S::ShaderWrite);
        cmd.begin_compute_pass("Terrain water surface");
        cmd.set_compute_pipeline(surface_pipeline_);
        cmd.set_uniform_buffer(0, surface_params_.buffer, surface_params_.offset);
        cmd.set_texture(0, raw_);
        cmd.set_storage_texture(5, surface_mips_[0]);
        const glm::uvec4 r = static_cast<const GridParamsGpu*>(surface_params_.cpu)->rect;
        cmd.dispatch(groups_for(r.z, 8), groups_for(r.w, 8));
        cmd.end_compute_pass();
        for (std::uint32_t m = 1; m < surface_mip_count_; ++m) {
            cmd.barrier(surface_mips_[m - 1], S::ShaderWrite, S::ShaderRead);
            if (!mip_params_[m]) continue;
            cmd.barrier(surface_mips_[m], S::ShaderRead, S::ShaderWrite);
            cmd.begin_compute_pass("Terrain water surface level");
            cmd.set_compute_pipeline(mip_pipeline_);
            cmd.set_uniform_buffer(0, mip_params_[m].buffer, mip_params_[m].offset);
            cmd.set_texture(2, surface_mips_[m - 1]);
            cmd.set_storage_texture(5, surface_mips_[m]);
            const glm::uvec4 size = static_cast<const GridParamsGpu*>(mip_params_[m].cpu)->size;
            cmd.dispatch(groups_for(size.x, 8), groups_for(size.y, 8));
            cmd.end_compute_pass();
        }
        cmd.barrier(surface_mips_[surface_mip_count_ - 1], S::ShaderWrite, S::ShaderRead);
        surface_full_ = false;
    }
    // Foam carried by the flow.
    if (carried_on_ && foam_params_) {
        const std::uint32_t prev = carried_current_;
        carried_current_ ^= 1u;
        cmd.buffer_barrier(carried_[carried_current_], S::ShaderRead, S::ShaderWrite);
        cmd.begin_compute_pass("Terrain water foam");
        cmd.set_compute_pipeline(foam_pipeline_);
        cmd.set_uniform_buffer(0, foam_params_.buffer, foam_params_.offset);
        cmd.set_texture(1, flow_);
        cmd.set_texture(2, surface_);
        cmd.set_sampler(0, clamp_sampler_);
        cmd.set_storage_buffer(11, carried_[prev], 0);
        cmd.set_storage_buffer(12, carried_[carried_current_], 0);
        cmd.dispatch(groups_for(tex_w_, 8), groups_for(tex_h_, 8));
        cmd.end_compute_pass();
        cmd.buffer_barrier(carried_[carried_current_], S::ShaderWrite, S::ShaderRead);
    }
    // Wind waves.
    const std::uint32_t cur = static_cast<std::uint32_t>(sim_frame_ % 2);
    cmd.buffer_barrier(fft_buffer_, S::ShaderRead, S::ShaderWrite);
    cmd.begin_compute_pass("Terrain water FFT rows");
    cmd.set_compute_pipeline(rows_pipeline_);
    cmd.set_uniform_buffer(0, sim_alloc_.buffer, sim_alloc_.offset);
    cmd.set_storage_buffer(8, fft_buffer_, 0);
    cmd.dispatch(1, kN, ocean::kCascades);
    cmd.end_compute_pass();
    cmd.buffer_barrier(fft_buffer_, S::ShaderWrite, S::ShaderRead);
    cmd.barrier(displacement_[cur], S::ShaderRead, S::ShaderWrite);
    cmd.barrier(derivatives_[cur], S::ShaderRead, S::ShaderWrite);
    const bool last_is_waves = !wakes_on_ && !caustics_on_;
    cmd.begin_compute_pass("Terrain water FFT columns", last_is_waves ? timing_slot : rhi::kNoTiming);
    cmd.set_compute_pipeline(columns_pipeline_);
    cmd.set_uniform_buffer(0, sim_alloc_.buffer, sim_alloc_.offset);
    cmd.set_storage_buffer(8, fft_buffer_, 0);
    cmd.set_storage_buffer(9, foam_buffer_, 0);
    cmd.set_storage_texture(0, displacement_mip0_[cur]);
    cmd.set_storage_texture(1, derivatives_mip0_[cur]);
    cmd.dispatch(1, kN, ocean::kCascades);
    cmd.end_compute_pass();
    for (rhi::TextureHandle t : {displacement_[cur], derivatives_[cur]}) {
        cmd.barrier(t, S::ShaderWrite, S::CopyDst);
        cmd.generate_mips(t);
        cmd.barrier(t, S::CopyDst, S::ShaderRead);
    }
    // Wakes and caustics.
    auto bind = [&](rhi::ComputePipelineHandle p, rhi::TextureHandle wake_in, rhi::TextureHandle out) {
        cmd.set_compute_pipeline(p);
        cmd.set_uniform_buffer(0, local_alloc_.buffer, local_alloc_.offset);
        cmd.set_texture(0, wake_in);
        cmd.set_texture(1, caustics_);  // the terrain heights of the ocean's shore pass: not read here
        cmd.set_texture(2, derivatives_[cur]);
        cmd.set_texture(4, flow_);  // the current that carries the wakes
        cmd.set_sampler(0, clamp_sampler_);
        cmd.set_storage_texture(3, out);
    };
    if (wakes_on_) {
        const std::uint32_t prev = wake_current_;
        wake_current_ ^= 1u;
        cmd.barrier(wake_[wake_current_], S::ShaderRead, S::ShaderWrite);
        cmd.begin_compute_pass("Terrain water wakes", !caustics_on_ ? timing_slot : rhi::kNoTiming);
        bind(wake_pipeline_, wake_[prev], wake_[wake_current_]);
        cmd.dispatch(groups_for(kLocalSize, 8), groups_for(kLocalSize, 8));
        cmd.end_compute_pass();
        cmd.barrier(wake_[wake_current_], S::ShaderWrite, S::ShaderRead);
    }
    if (caustics_on_) {
        cmd.barrier(caustics_, S::ShaderRead, S::ShaderWrite);
        cmd.begin_compute_pass("Terrain water caustics", timing_slot);
        bind(caustics_pipeline_, wake_[wake_current_], caustics_mip0_);
        cmd.dispatch(groups_for(kLocalSize, 8), groups_for(kLocalSize, 8));
        cmd.end_compute_pass();
        cmd.barrier(caustics_, S::ShaderWrite, S::CopyDst);
        cmd.generate_mips(caustics_);
        cmd.barrier(caustics_, S::CopyDst, S::ShaderRead);
    }
    reset_ = false;
}

void WaterRenderer::record_refraction(rhi::CommandList& cmd, const UniformRing::Allocation& frame, rhi::TextureHandle hdr,
                                      rhi::TextureHandle depth, rhi::TextureHandle color_out, rhi::TextureHandle depth_out,
                                      rhi::SamplerHandle linear_clamp) {
    if (!needs_refraction() || !frame) return;
    rhi::RenderPassDesc pass;
    pass.label = "Terrain water refraction source";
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

void WaterRenderer::record_draw(rhi::CommandList& cmd, const UniformRing::Allocation& frame, const LightingBindings& l,
                                rhi::TextureHandle refraction_color, rhi::TextureHandle refraction_depth, bool ssr) {
    if (!needs_refraction() || !frame || !uniforms_alloc_ || !nodes_alloc_ || tex_w_ == 0) return;
    const std::uint32_t cur = static_cast<std::uint32_t>(sim_frame_ % 2);
    cmd.push_debug_group("Terrain water");
    auto bind = [&]() {
        cmd.set_uniform_buffer(0, frame.buffer, frame.offset);
        cmd.set_uniform_buffer(1, uniforms_alloc_.buffer, uniforms_alloc_.offset);
        cmd.set_texture(0, surface_);
        cmd.set_texture(1, flow_);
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
        cmd.set_texture(13, displacement_[cur]);
        cmd.set_texture(14, l.cloud_shadow);
        cmd.set_texture(15, wake_[wake_current_]);
        cmd.set_texture(16, derivatives_[cur]);
        cmd.set_texture(17, caustics_);
        if (l.probes && l.probe_atlas.valid()) {
            cmd.set_uniform_buffer(5, l.probes.buffer, l.probes.offset);
            cmd.set_texture(19, l.probe_atlas);
        }
        cmd.set_sampler(0, water_sampler_);
        cmd.set_sampler(1, l.linear_clamp);
        cmd.set_sampler(2, l.shadow);
        cmd.set_sampler(3, l.data);
        cmd.set_storage_buffer(8, nodes_alloc_.buffer, nodes_alloc_.offset);
        cmd.set_storage_buffer(9, carried_on_ ? carried_[carried_current_] : dummy_buffer_, 0);
    };
    if (stats_.visible_nodes > 0) {
        cmd.set_pipeline(ssr ? draw_ssr_pipeline_ : draw_pipeline_);
        bind();
        cmd.set_index_buffer(grid_indices_, rhi::IndexType::Uint16);
        cmd.draw_indexed(grid_index_count_, stats_.visible_nodes);
    }
    if (water_.camera_underwater) {
        for (std::uint32_t k = 0; k < 2; ++k) {
            cmd.set_pipeline(underwater_pipelines_[ssr ? 1 : 0][k]);
            bind();
            cmd.draw(3);
        }
    }
    cmd.pop_debug_group();
}

WaterRenderer::Wetness WaterRenderer::wetness() const {
    Wetness w;
    if (!enabled_ || !wetness_buffer_.valid() || water_.desc.look.wetness <= 0.0f) return w;
    w.buffer = wetness_buffer_;
    w.rect = glm::vec4(water_.origin, 1.0f / texel_, std::clamp(water_.desc.look.wetness, 0.0f, 1.0f));
    w.size = glm::uvec4(tex_w_, tex_h_, 0u, 0u);
    return w;
}

}  // namespace engine
