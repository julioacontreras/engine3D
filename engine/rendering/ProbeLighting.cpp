#include "rendering/ProbeLighting.h"

#include <glm/gtc/packing.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>

#include "assets/GltfLoader.h"  // MeshVertex
#include "core/Time.h"
#include "core/Log.h"
#include "core/Profiler.h"

namespace engine {
namespace {

using S = rhi::ResourceState;

constexpr std::uint32_t kProbeRelocate = 1u, kProbeClassify = 2u, kProbeRelearn = 4u;
constexpr std::uint32_t kFastSweeps = 4;          // first sweeps of a volume blend with at most 0.5
constexpr std::uint32_t kCaptureAfterSweeps = 3;  // reflection captures wait for the volume to converge
constexpr std::uint32_t kFrozenCaptureDelay = 30;  // frames a baked volume's scene waits before capturing
constexpr std::uint32_t kPrefilterSamples = 64;
constexpr float kSunRecaptureDegrees = 2.0f;
constexpr float kSunRecaptureChange = 0.1f;

std::uint32_t groups(std::uint32_t n, std::uint32_t g) { return (n + g - 1) / g; }

float next_random(std::uint32_t& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return static_cast<float>(state >> 8) * (1.0f / 16777216.0f);
}

}  // namespace

bool ProbeLighting::init(rhi::Device& device, PipelineRegistry& pipelines, const IblShared& ibl, rhi::Format hdr_format,
                         rhi::Format depth_format, std::uint32_t max_instances) {
    ENGINE_PROFILE_FUNCTION();
    device_ = &device;
    ibl_ = &ibl;
    supported_ = device.supports_ray_tracing();
    instances_.reserve(max_instances);

    // Stand-ins the lit passes bind when the scene has no volume or reflection probes.
    const std::array<std::uint16_t, 4 * 6> zeros{};
    rhi::TextureDesc td;
    td.format = rhi::Format::RGBA16Float;
    td.usage = rhi::TextureUsage::Sampled;
    td.debug_name = "Probe atlas (none)";
    const rhi::TextureMipData mip{zeros.data(), 0};
    dummy_atlas_ = device.create_texture(td, std::span<const rhi::TextureMipData>(&mip, 1));
    td.type = rhi::TextureType::TextureCubeArray;
    td.array_layers = 6;
    td.debug_name = "Reflection probes (none)";
    dummy_cubes_ = device.create_texture(td);
    rhi::SamplerDesc sd;
    sd.address_u = sd.address_v = sd.address_w = rhi::AddressMode::ClampToEdge;
    sd.mip_filter = rhi::Filter::Linear;
    sd.debug_name = "Probes (linear clamp)";
    linear_clamp_ = device.create_sampler(sd);
    if (!dummy_atlas_.valid() || !dummy_cubes_.valid() || !linear_clamp_.valid()) return false;
    auto compute = [](rhi::ShaderLibraryHandle lib, std::string_view entry, std::string_view name, std::uint32_t gx,
                      std::uint32_t gy) {
        rhi::ComputePipelineDesc d;
        d.compute = {lib, entry};
        d.thread_group_size = {gx, gy, 1};
        d.debug_name = name;
        return d;
    };
    rhi::GraphicsPipelineDesc gd;
    gd.debug_name = "Light probe spheres";
    gd.cull_mode = rhi::CullMode::None;
    gd.depth = {true, false, rhi::CompareOp::GreaterEqual};
    gd.depth_format = depth_format;
    gd.color_count = 1;
    gd.color_formats[0] = hdr_format;
    if (!supported_) {
        // Without ray tracing a baked volume (Phase 10b bake files) still lights the scene: frozen,
        // gathered and sampled like on a GPU that traces (README "Light probes", "Without ray
        // tracing"). Nothing is traced: no updates, no reflection captures.
        const rhi::ShaderLibraryHandle debug = pipelines.load(device, "probe_debug");
        const rhi::ShaderLibraryHandle gather = pipelines.load(device, "probe_gather");
        bool ok = debug.valid() && gather.valid();
        if (ok) {
            ok = pipelines.add(device, compute(gather, "gatherProbes", "Light probes (gather)", 8, 8), gather_pipeline_);
            gd.vertex = {debug, "vertexMain"};
            gd.fragment = {debug, "fragmentMain"};
            ok = pipelines.add(device, gd, debug_pipeline_) && ok;
        }
        ENGINE_LOG_INFO("Light probes: this GPU has no ray tracing; baked probe volumes {}, dynamic volumes and "
                        "reflection probes are off",
                        ok ? "are used" : "are off too (pipelines missing)");
        return true;
    }
    if (!scene_.init(device, pipelines, max_instances)) return false;
    const rhi::ShaderLibraryHandle trace = pipelines.load(device, "probe_trace");
    const rhi::ShaderLibraryHandle blend = pipelines.load(device, "probe_blend");
    const rhi::ShaderLibraryHandle debug = pipelines.load(device, "probe_debug");
    const rhi::ShaderLibraryHandle gather = pipelines.load(device, "probe_gather");
    if (!trace.valid() || !blend.valid() || !debug.valid() || !gather.valid()) return false;
    bool ok = pipelines.add(device, compute(trace, "traceProbes", "Light probes (trace)", 64, 1), trace_pipeline_);
    ok = pipelines.add(device, compute(trace, "captureReflection", "Reflection probe capture", 8, 8), capture_pipeline_) && ok;
    ok = pipelines.add(device, compute(blend, "blendProbes", "Light probes (blend)", 256, 1), blend_pipeline_) && ok;
    ok = pipelines.add(device, compute(blend, "clearAtlas", "Light probes (clear)", 8, 8), clear_pipeline_) && ok;
    ok = pipelines.add(device, compute(blend, "resetProbes", "Light probes (reset)", 256, 1), reset_pipeline_) && ok;
    ok = pipelines.add(device, compute(gather, "gatherProbes", "Light probes (gather)", 8, 8), gather_pipeline_) && ok;
    // Lightmap bakes (Phase 10b): compiled at init like the rest (a bake is not the frame loop,
    // but the runtime never creates pipelines on first use).
    ok = pipelines.add(device, compute(trace, "bakeLightmap", "Lightmap bake", 64, 1), bake_pipeline_) && ok;
    gd.vertex = {debug, "vertexMain"};
    gd.fragment = {debug, "fragmentMain"};
    ok = pipelines.add(device, gd, debug_pipeline_) && ok;
    if (ok) warm_up();
    return ok;
}

void ProbeLighting::warm_up() {
    // Metal compiles the ray query kernels' final code at their first dispatch (measured 114 ms
    // of GPU time in Sponza's first frame on a cold shader cache): run every probe pass once on a
    // one-triangle scene at init, so the first frame of a scene with probes, and an asynchronous
    // switch to one, does not hitch.
    ENGINE_PROFILE_FUNCTION();
    rhi::Device& device = *device_;
    const std::int64_t start = Clock::now_ns();
    std::array<MeshVertex, 3> vertices{};
    vertices[0].position = glm::vec3(-1.0f, 0.0f, -1.0f);
    vertices[1].position = glm::vec3(1.0f, 0.0f, -1.0f);
    vertices[2].position = glm::vec3(0.0f, 0.0f, 1.0f);
    for (MeshVertex& v : vertices) v.normal = glm::vec3(0.0f, 1.0f, 0.0f);
    const std::array<std::uint32_t, 3> indices = {0, 2, 1};
    rhi::BufferDesc bd;
    bd.size = sizeof(vertices);
    bd.usage = rhi::BufferUsage::Vertex | rhi::BufferUsage::CopySrc | rhi::BufferUsage::AccelerationStructureInput;
    bd.debug_name = "Probe warm-up vertices";
    const rhi::BufferHandle vb = device.create_buffer(bd, vertices.data());
    bd.size = sizeof(indices);
    bd.usage = rhi::BufferUsage::Index | rhi::BufferUsage::CopySrc | rhi::BufferUsage::AccelerationStructureInput;
    bd.debug_name = "Probe warm-up indices";
    const rhi::BufferHandle ib = device.create_buffer(bd, indices.data());
    const std::array<RayTracedScene::Geometry, 1> geometry = {RayTracedScene::Geometry{0, 3, 0, false, true}};
    const rhi::AccelerationStructureHandle blas =
        RayTracedScene::create_model_blas(device, vb, 3, ib, geometry, "Probe warm-up");
    rhi::TextureDesc td;
    td.format = rhi::Format::RGBA16Float;
    td.type = rhi::TextureType::TextureCube;
    td.array_layers = 6;
    td.usage = rhi::TextureUsage::Sampled;
    td.debug_name = "Probe warm-up sky";
    const rhi::TextureHandle sky = device.create_texture(td);
    rhi::TextureDesc dd;
    dd.width = dd.height = 8;
    dd.format = rhi::Format::R32Float;
    dd.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::Storage;
    dd.debug_name = "Probe warm-up depth";
    const rhi::TextureHandle depth = device.create_texture(dd);
    dd.width = dd.height = 4;
    dd.format = rhi::Format::RGBA16Float;
    dd.debug_name = "Probe warm-up gather";
    const rhi::TextureHandle gather = device.create_texture(dd);
    UniformRing uniforms;
    if (!vb.valid() || !ib.valid() || !blas.valid() || !sky.valid() || !depth.valid() || !gather.valid() ||
        !uniforms.init(device, 64 * 1024, "Probe warm-up uniforms")) {
        ENGINE_LOG_WARN("Light probes: warm-up skipped (resource creation failed)");
    } else {
        {
            rhi::CommandList& cmd = device.begin_immediate();
            cmd.build_bottom_level(blas);
            device.submit_immediate();
        }
        RayTracedScene::Material material;
        material.base_color = material.emissive = material.metallic_roughness = dummy_atlas_;
        material.masked = true;
        const std::array<RayTracedScene::Material, 1> materials = {material};
        RayTracedScene::ModelView view;
        view.vertex_buffer = vb;
        view.index_buffer = ib;
        view.vertex_count = 3;
        view.index_count = 3;
        view.blas = blas;
        view.geometries = geometry;
        view.materials = materials;
        RenderLightProbes setup;
        setup.volume = true;
        setup.center = glm::vec3(0.0f, 1.0f, 0.0f);
        setup.desc.size = glm::vec3(2.0f);
        setup.desc.spacing = glm::vec3(2.0f);
        setup.reflection_probes.push_back({probes::ReflectionProbeDesc{}, glm::vec3(0.0f, 1.0f, 0.0f)});
        commit(setup, std::span(&view, 1));
        const std::array<RayTracedScene::Instance, 1> instances = {RayTracedScene::Instance{0, glm::mat4(1.0f)}};
        // Volume sweeps until the capture starts (after kCaptureAfterSweeps), then its 5 steps.
        for (int f = 0; f < 12; ++f) {
            uniforms.begin_frame(0);
            FrameInputs in;
            in.uniforms = &uniforms;
            in.frame = uniforms.push(gpu::FrameData{});
            in.sky_cube = sky;
            in.instances = instances;
            in.settings.gather = true;
            prepare(in);
            gpu::SsaoParams ssao{};
            ssao.size = glm::vec4(8.0f, 8.0f, 0.125f, 0.125f);
            const UniformRing::Allocation ssao_alloc = uniforms.push(ssao);
            rhi::CommandList& cmd = device.begin_immediate();
            record(cmd, rhi::kNoTiming, rhi::kNoTiming, rhi::kNoTiming);
            cmd.barrier(gather, rhi::ResourceState::Undefined, rhi::ResourceState::ShaderWrite);
            record_gather(cmd, ssao_alloc, depth, gather, 8, 8, rhi::kNoTiming);
            device.submit_immediate();
        }
        commit(RenderLightProbes{}, {});
    }
    device.wait_idle();
    uniforms.shutdown(device);
    for (rhi::TextureHandle t : {sky, depth, gather}) {
        if (t.valid()) device.destroy(t);
    }
    if (blas.valid()) device.destroy(blas);
    if (vb.valid()) device.destroy(vb);
    if (ib.valid()) device.destroy(ib);
    ENGINE_LOG_INFO("Light probes: pipelines warmed up in {:.1f} ms", static_cast<double>(Clock::now_ns() - start) * 1e-6);
}

void ProbeLighting::shutdown() {
    if (device_ == nullptr) return;
    destroy_volume();
    destroy_reflections();
    scene_.shutdown(*device_);
    for (rhi::TextureHandle* t : {&dummy_atlas_, &dummy_cubes_}) {
        if (t->valid()) device_->destroy(*t);
        *t = {};
    }
    if (linear_clamp_.valid()) device_->destroy(linear_clamp_);
    linear_clamp_ = {};
    device_ = nullptr;
}

void ProbeLighting::destroy_volume() {
    if (device_ == nullptr) return;
    if (atlas_.valid()) device_->destroy(atlas_);
    if (rays_.valid()) device_->destroy(rays_);
    atlas_ = {};
    rays_ = {};
    volume_ready_ = false;
    atlas_cleared_ = false;
    frozen_ = false;
    atlas_layout_ = {};
    // The volumes' descriptions and grids stay (configure_grids() keeps them); their progress goes.
    for (Volume& v : volumes_) {
        v.schedule.reset(0);
        v.updates_done = 0;
        v.relearn_until = 0;
    }
}

void ProbeLighting::destroy_reflections() {
    if (device_ == nullptr) return;
    for (ReflectionState& r : reflection_) {
        for (rhi::TextureHandle& v : r.views) {
            if (v.valid()) device_->destroy(v);
        }
    }
    reflection_.clear();
    if (reflection_upload_.valid()) device_->destroy(reflection_upload_);
    reflection_upload_ = {};
    reflection_upload_pending_ = false;
    for (rhi::TextureHandle* t : {&capture_view_, &capture_cube_, &cubes_}) {
        if (t->valid()) device_->destroy(*t);
        *t = {};
    }
    capture_probe_ = ~0u;
    capture_step_ = 0;
}

void ProbeLighting::restart() {
    frozen_capture_delay_ = kFrozenCaptureDelay;
    if (!frozen_) {  // a baked volume keeps its state (the warm-up never updated it)
        atlas_cleared_ = false;
        for (Volume& v : volumes_) {
            v.updates_done = 0;
            v.relearn_until = 0;
            v.schedule.reset(v.grid.count());
        }
    }
    if (supported_) {  // without ray tracing the cubes are a bake's: nothing to capture again
        for (ReflectionState& r : reflection_) {
            r.captured = false;
            r.pending = true;
        }
    }
    capture_probe_ = ~0u;
    capture_step_ = 0;
}

void ProbeLighting::commit(const RenderLightProbes& probes, std::span<const RayTracedScene::ModelView> models,
                           const lightmap::BakedProbes* baked, bool trace_always,
                           const lightmap::BakedReflections* baked_reflections) {
    ENGINE_PROFILE_FUNCTION();
    if (device_ == nullptr) return;
    destroy_volume();
    destroy_reflections();
    volumes_.clear();
    volume_requested_ = probes.volume;
    volume_auto_ = false;
    if (probes.volume) {
        Volume& v = volumes_.emplace_back();
        v.desc = probes.desc;
        v.center = probes.center;
        for (const RenderProbeVolume& m : probes.more_volumes) {
            if (volumes_.size() >= gpu::kMaxProbeVolumes) break;
            Volume& o = volumes_.emplace_back();
            o.desc = m.desc;
            o.center = m.center;
        }
        for (std::size_t i = 0; i < volumes_.size(); ++i) {
            Volume& o = volumes_[i];
            o.source = static_cast<std::uint32_t>(i);
            const bool sized = o.desc.size.x > 0.0f && o.desc.size.y > 0.0f && o.desc.size.z > 0.0f;
            // A volume that follows needs a size of its own (not the static geometry's bounds).
            o.follows = !o.desc.follow.empty();
            if (o.follows && !sized) {
                o.desc.size = glm::vec3(probes::kFollowDefaultSize[0], probes::kFollowDefaultSize[1],
                                        probes::kFollowDefaultSize[2]);
            }
            o.automatic = !o.follows && !sized;
            volume_auto_ = volume_auto_ || o.automatic;
        }
    }
    baked_ = baked != nullptr && baked->valid ? baked : nullptr;
    const bool any = probes.volume || !probes.reflection_probes.empty() || trace_always;
    if (!any) {
        scene_.clear(*device_);
        volume_requested_ = false;
        return;
    }
    if (!supported_) {
        // The baked volume's own grid (it was baked for this scene; an automatic volume's bounds
        // would need the traced scene's instances).
        const bool baked_volume = probes.volume && baked_ != nullptr && gather_pipeline_.valid() &&
                                  baked_->more.size() + 1 == volumes_.size();
        if (baked_volume) {
            for (std::size_t i = 0; i < volumes_.size(); ++i) {
                probes::GridLayout& g = volumes_[i].grid;
                g.origin = i == 0 ? baked_->origin : baked_->more[i - 1].origin;
                g.spacing = i == 0 ? baked_->spacing : baked_->more[i - 1].spacing;
                g.counts = i == 0 ? baked_->counts : baked_->more[i - 1].counts;
            }
            if (!configure_grids() || !frozen_) {
                destroy_volume();
                volume_requested_ = false;
            }
        } else {
            volume_requested_ = false;
        }
        const bool reflections = !probes.reflection_probes.empty() && baked_reflections != nullptr &&
                                 baked_reflections->valid && create_reflections(probes, baked_reflections);
        ENGINE_LOG_WARN("Light probes: this GPU has no ray tracing: {}{}",
                        volume_requested_ ? "the baked probe volume lights the scene (frozen)"
                        : probes.volume   ? "the volume is off (no bake: engine <game> --bake-lighting on a GPU "
                                            "that traces), sky light only"
                                          : "no volume",
                        probes.reflection_probes.empty() ? ""
                        : reflections                    ? "; the baked reflection probes are used"
                                                         : "; reflection probes are off (no bake for these probes)");
        return;
    }
    if (!scene_.commit(*device_, models)) {
        if (probes.volume || !probes.reflection_probes.empty()) {
            ENGINE_LOG_WARN("Light probes: no static geometry to trace; probes are off");
        }
        volume_requested_ = false;
        return;
    }
    if (volume_requested_ && !volume_auto_ && !configure_volumes(nullptr, nullptr)) volume_requested_ = false;
    create_reflections(probes, nullptr);
}

bool ProbeLighting::create_reflections(const RenderLightProbes& probes, const lightmap::BakedReflections* baked) {
    // Reflection probes, in blend order (higher priority, then smaller boxes first).
    const std::size_t n = std::min<std::size_t>(probes.reflection_probes.size(), probes::kMaxReflectionProbes);
    if (probes.reflection_probes.size() > n) {
        ENGINE_LOG_WARN("Reflection probes: {} in the scene, the first {} are used", probes.reflection_probes.size(), n);
    }
    if (n == 0) return false;
    std::array<probes::BlendProbe, probes::kMaxReflectionProbes> blend{};
    for (std::size_t i = 0; i < n; ++i) {
        const RenderReflectionProbe& p = probes.reflection_probes[i];
        blend[i] = {p.position - p.desc.size * 0.5f, p.position + p.desc.size * 0.5f, p.desc.fade, p.desc.priority};
    }
    std::array<std::uint32_t, probes::kMaxReflectionProbes> order{};
    probes::blend_order(std::span(blend.data(), n), std::span(order.data(), n));
    const auto count = static_cast<std::uint32_t>(n);
    if (baked != nullptr) {
        bool match = baked->probes.size() == n && baked->size == kCaptureSize && baked->mips == kReflectionMips;
        for (std::uint32_t k = 0; match && k < count; ++k) {
            const RenderReflectionProbe& p = probes.reflection_probes[order[k]];
            match = glm::all(glm::lessThan(glm::abs(baked->probes[k].position - p.position), glm::vec3(1e-3f))) &&
                    glm::all(glm::lessThan(glm::abs(baked->probes[k].size - p.desc.size), glm::vec3(1e-3f)));
        }
        if (!match) {
            ENGINE_LOG_WARN("Reflection probes: the bake's cubes were made for other probes (bake the lighting again)");
            return false;
        }
    }
    rhi::TextureDesc td;
    td.width = td.height = kCaptureSize;
    td.mip_levels = kReflectionMips;
    td.array_layers = 6 * count;
    td.type = rhi::TextureType::TextureCubeArray;
    td.format = rhi::Format::RGBA16Float;
    td.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::Storage;
    td.debug_name = "Reflection probes";
    cubes_ = device_->create_texture(td);
    if (baked == nullptr) {
        td.mip_levels = kCaptureMips;
        td.array_layers = 6;
        td.type = rhi::TextureType::TextureCube;
        td.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::Storage | rhi::TextureUsage::RenderTarget;
        td.debug_name = "Reflection probe capture";
        capture_cube_ = device_->create_texture(td);
    }
    if (!cubes_.valid() || (baked == nullptr && !capture_cube_.valid())) {
        ENGINE_LOG_ERROR("Reflection probes: texture creation failed; they are off");
        destroy_reflections();
        return false;
    }
    if (baked == nullptr) {
        rhi::TextureViewDesc vd;
        vd.texture = capture_cube_;
        vd.type = rhi::TextureType::Texture2DArray;
        vd.layer_count = 6;
        vd.debug_name = "Reflection probe capture (faces)";
        capture_view_ = device_->create_texture_view(vd);
    }
    reflection_.resize(n);
    for (std::uint32_t k = 0; k < count; ++k) {
        ReflectionState& r = reflection_[k];
        const RenderReflectionProbe& src = probes.reflection_probes[order[k]];
        r.desc = src.desc;
        r.position = src.position;
        r.source = order[k];
        r.serial = 0;
        r.pending = baked == nullptr;
        r.captured = baked != nullptr;
        for (std::uint32_t m = 0; m < kReflectionMips; ++m) {
            rhi::TextureViewDesc v;
            v.texture = cubes_;
            v.type = rhi::TextureType::Texture2DArray;
            v.base_mip = m;
            v.base_layer = 6 * k;
            v.layer_count = 6;
            v.debug_name = "Reflection probe mip";
            r.views[m] = device_->create_texture_view(v);
        }
    }
    capture_serial_ = 0;
    if (baked != nullptr) {
        // The bake's cubes, copied in the first probe pass: one 256-byte-aligned image per mip,
        // probe and face in an Upload buffer (destroyed after the copy; the RHI defers it).
        std::size_t bytes = 0;
        for (std::uint32_t m = 0; m < kReflectionMips; ++m) {
            const std::size_t w = kCaptureSize >> m;
            bytes += (w * w * 8 + 255) / 256 * 256 * 6 * count;
        }
        rhi::BufferDesc bd;
        bd.size = bytes;
        bd.usage = rhi::BufferUsage::CopySrc;
        bd.memory = rhi::MemoryType::Upload;
        bd.debug_name = "Reflection probes (baked upload)";
        reflection_upload_ = device_->create_buffer(bd);
        auto* dst = reflection_upload_.valid() ? static_cast<std::uint8_t*>(device_->mapped_data(reflection_upload_))
                                               : nullptr;
        if (dst == nullptr) {
            ENGINE_LOG_ERROR("Reflection probes: the baked cubes could not be staged; they are off");
            if (reflection_upload_.valid()) device_->destroy(reflection_upload_);
            reflection_upload_ = {};
            destroy_reflections();
            return false;
        }
        std::size_t offset = 0, src = 0;
        for (std::uint32_t m = 0; m < kReflectionMips; ++m) {
            const std::size_t w = kCaptureSize >> m;
            for (std::uint32_t i = 0; i < 6 * count; ++i) {
                std::memcpy(dst + offset, baked->texels.data() + src, w * w * 8);
                src += w * w * 4;
                offset += (w * w * 8 + 255) / 256 * 256;
            }
        }
        reflection_upload_pending_ = true;
        ENGINE_LOG_INFO("Reflection probes: {} baked cubes ({}x{}, {} mips) loaded instead of captured", count,
                        kCaptureSize, kCaptureSize, kReflectionMips);
        return true;
    }
    ENGINE_LOG_INFO("Reflection probes: {} ({}x{} cubes, {} mips), captured by ray tracing over 5 frames each", count,
                    kCaptureSize, kCaptureSize, kReflectionMips);
    return true;
}

std::uint32_t ProbeLighting::total_probes() const {
    std::uint32_t n = 0;
    for (const Volume& v : volumes_) n += v.grid.count();
    return n;
}

const probes::LightProbeVolumeDesc& ProbeLighting::primary_desc() const {
    static const probes::LightProbeVolumeDesc defaults;
    return volumes_.empty() ? defaults : volumes_.front().desc;
}

std::uint64_t ProbeLighting::volume_sweeps() const {
    std::uint64_t sweeps = ~0ull;
    for (const Volume& v : volumes_) {
        if (v.grid.count() > 0) sweeps = std::min(sweeps, v.updates_done / v.grid.count());
    }
    return sweeps == ~0ull ? 0 : sweeps;
}

bool ProbeLighting::configure_volumes(const glm::vec3* static_min, const glm::vec3* static_max) {
    for (Volume& v : volumes_) {
        if (v.automatic) {
            if (static_min == nullptr) return false;
            v.grid = probes::make_grid(*static_min, *static_max, v.desc.spacing, v.desc.max_probes);
        } else {
            v.grid = probes::make_grid(v.center - v.desc.size * 0.5f, v.center + v.desc.size * 0.5f, v.desc.spacing,
                                       v.desc.max_probes);
        }
        if (v.follows && v.grid.count() > 0) {
            // On the world lattice of its spacing, centred on the entity until a target moves it.
            v.anchor = probes::follow_anchor(v.center, v.grid.spacing, v.grid.counts, glm::ivec3(0), false);
            v.grid.origin = glm::vec3(v.anchor) * v.grid.spacing;
            v.pending_count = 0;
        }
    }
    return configure_grids();
}

bool ProbeLighting::configure_grids() {
    destroy_volume();
    // Volumes without a probe drop out.
    std::erase_if(volumes_, [](const Volume& v) {
        if (v.grid.count() > 0) return false;
        const glm::vec3 min = v.grid.extent_min(), max = v.grid.extent_max();
        ENGINE_LOG_WARN("Light probes: the volume [{:.1f} {:.1f} {:.1f}] .. [{:.1f} {:.1f} {:.1f}] holds no probe; off",
                        min.x, min.y, min.z, max.x, max.y, max.z);
        return true;
    });
    if (volumes_.empty()) return false;
    std::uint32_t base = 0;
    ray_capacity_probes_ = 0;
    std::uint32_t max_rays = probes::kMinRaysPerProbe;
    for (Volume& v : volumes_) {
        const std::uint32_t count = v.grid.count();
        v.base = base;
        base += count;
        v.desc.rays_per_probe = std::clamp((v.desc.rays_per_probe + 31) / 32 * 32, probes::kMinRaysPerProbe,
                                           probes::kMaxRaysPerProbe);
        max_rays = std::max(max_rays, v.desc.rays_per_probe);
        v.budget = v.desc.probes_per_frame > 0 ? v.desc.probes_per_frame
                                               : probes::automatic_budget(count, v.desc.rays_per_probe);
        // update_rate and the overlay scale up to x4.
        ray_capacity_probes_ = std::max(ray_capacity_probes_, std::min(count, v.budget * 4));
        v.schedule.reset(count);
        v.updates_done = 0;
        v.relearn_until = 0;
    }
    const std::uint32_t count = base;
    atlas_layout_ = probes::make_atlas(count);
    rhi::TextureDesc td;
    td.width = atlas_layout_.width;
    td.height = atlas_layout_.height;
    td.format = rhi::Format::RGBA16Float;
    td.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::Storage;
    td.debug_name = "Light probe atlas";
    atlas_ = device_->create_texture(td);
    if (supported_) {  // without ray tracing only a baked (frozen) volume exists: no rays
        rhi::BufferDesc bd;
        bd.size = std::size_t{ray_capacity_probes_} * max_rays * 16;
        bd.usage = rhi::BufferUsage::Storage;
        bd.debug_name = "Light probe rays";
        rays_ = device_->create_buffer(bd);
    }
    if (!atlas_.valid() || (supported_ && !rays_.valid())) {
        ENGINE_LOG_ERROR("Light probes: atlas or ray buffer creation failed; the volume is off");
        destroy_volume();
        return false;
    }
    // Blend order of the lit passes (higher priority, then the smaller volume).
    {
        std::array<probes::BlendVolume, gpu::kMaxProbeVolumes> b{};
        const std::size_t n = std::min<std::size_t>(volumes_.size(), gpu::kMaxProbeVolumes);
        for (std::size_t i = 0; i < n; ++i) b[i] = {volumes_[i].grid, 1.0f, volumes_[i].desc.priority, true};
        volume_blend_order(std::span(b.data(), n), std::span(blend_order_.data(), n));
    }
    volume_ready_ = true;
    atlas_cleared_ = false;
    frozen_ = false;
    // A bake's state for these very grids (Phase 10b): start from it and never update.
    const auto same = [](const glm::uvec3& c, const glm::vec3& o, const glm::vec3& s, const probes::GridLayout& g) {
        return c == g.counts && glm::all(glm::lessThan(glm::abs(o - g.origin), glm::vec3(1e-3f))) &&
               glm::all(glm::lessThan(glm::abs(s - g.spacing), glm::vec3(1e-3f)));
    };
    // A volume that follows is never baked (it moves): its scene's bake is not used.
    const bool any_follows = std::any_of(volumes_.begin(), volumes_.end(), [](const Volume& v) { return v.follows; });
    bool baked_match = !any_follows && baked_ != nullptr && baked_->more.size() + 1 == volumes_.size() &&
                       same(baked_->counts, baked_->origin, baked_->spacing, volumes_[0].grid) &&
                       baked_->width == atlas_layout_.width && baked_->height == atlas_layout_.height &&
                       baked_->texels.size() == std::size_t{baked_->width} * baked_->height * 4;
    for (std::size_t i = 1; baked_match && i < volumes_.size(); ++i) {
        const lightmap::BakedProbes::Grid& g = baked_->more[i - 1];
        baked_match = same(g.counts, g.origin, g.spacing, volumes_[i].grid);
    }
    if (baked_match) {
        device_->destroy(atlas_);
        const rhi::TextureMipData mip{baked_->texels.data(), 0};
        atlas_ = device_->create_texture(td, std::span(&mip, 1));
        if (atlas_.valid()) {
            atlas_cleared_ = true;
            frozen_ = true;
            frozen_capture_delay_ = kFrozenCaptureDelay;
            for (Volume& v : volumes_) v.updates_done = std::uint64_t{v.grid.count()} * 64;  // converged
            ENGINE_LOG_INFO("Light probes: the volumes' baked state is used (frozen: no probe rays at run time)");
        } else {
            atlas_ = device_->create_texture(td);
        }
    } else if (baked_ != nullptr) {
        ENGINE_LOG_WARN("Light probes: the bake's probe volumes were made for other grids (bake the lighting again); "
                        "the volumes update as usual");
    }
    for (const Volume& v : volumes_) {
        const probes::GridLayout& g = v.grid;
        ENGINE_LOG_INFO("Light probes: {} x {} x {} = {} probes from [{:.2f} {:.2f} {:.2f}], spacing {:.2f} x {:.2f} x "
                        "{:.2f} m, priority {}, {} rays, {} probes per frame (a sweep every {} frames)",
                        g.counts.x, g.counts.y, g.counts.z, g.count(), g.origin.x, g.origin.y, g.origin.z, g.spacing.x,
                        g.spacing.y, g.spacing.z, v.desc.priority, v.desc.rays_per_probe, v.budget,
                        v.schedule.frames_per_sweep(v.budget));
    }
    ENGINE_LOG_INFO("Light probes: {} volume(s), {} probes, atlas {}x{} ({:.1f} MB)", volumes_.size(), count,
                    atlas_layout_.width, atlas_layout_.height,
                    static_cast<double>(atlas_layout_.width) * atlas_layout_.height * 8.0 / (1024.0 * 1024.0));
    return true;
}

gpu::ProbeVolume ProbeLighting::gpu_volume(const Volume& vol, bool on, float intensity_scale) const {
    gpu::ProbeVolume v{};
    const probes::GridLayout& g = vol.grid;
    const std::uint32_t count = g.count();
    const float min_spacing = std::min({g.spacing.x, g.spacing.y, g.spacing.z});
    v.origin = glm::vec4(g.origin, on ? 1.0f : 0.0f);
    v.spacing = glm::vec4(g.spacing, min_spacing);
    v.counts = glm::uvec4(g.counts, count);
    v.atlas = glm::uvec4(atlas_layout_.columns, atlas_layout_.depth_y, atlas_layout_.data_y, atlas_layout_.width);
    v.atlas_size = glm::vec4(1.0f / static_cast<float>(atlas_layout_.width),
                             1.0f / static_cast<float>(atlas_layout_.height), vol.desc.intensity * intensity_scale,
                             0.5f * min_spacing);
    const std::uint64_t sweeps = count > 0 ? vol.updates_done / count : 0;
    float hysteresis = std::clamp(vol.desc.hysteresis, 0.0f, 0.995f);
    if (sweeps < kFastSweeps) hysteresis = std::min(hysteresis, 0.5f);
    v.params = glm::vec4(vol.desc.bias, 1.5f * glm::length(g.spacing), hysteresis, 0.0f);
    const glm::uvec3 scroll = vol.follows ? probes::scroll_of(vol.anchor, g.counts) : glm::uvec3(0u);
    v.base = glm::uvec4(vol.base, scroll);
    return v;
}

void ProbeLighting::follow(Volume& v, const glm::vec3& target, UniformRing& uniforms) {
    const glm::uvec3 counts = v.grid.counts;
    const glm::ivec3 to = probes::follow_anchor(target, v.grid.spacing, counts, v.anchor, true);
    if (to == v.anchor) return;
    const probes::EnteringLayers entering = probes::entering_layers(v.anchor, to, counts);
    v.anchor = to;
    v.grid.origin = glm::vec3(to) * v.grid.spacing;
    ++follow_serial_;
    const auto reset = [&](const glm::uvec4& range, const glm::uvec4& slab) {
        if (v.reset_count >= v.resets.size() || range.y == 0) return;
        gpu::ProbeTraceParams p{};
        p.range = range;
        p.slab = slab;
        const UniformRing::Allocation a = uniforms.push(p);
        if (!a) return;
        v.resets[v.reset_count] = a;
        v.reset_probes[v.reset_count] = range.y;
        ++v.reset_count;
        stats_.entered += range.y;
    };
    if (entering.everything) {
        // Moved by the grid's size or more (a teleport): every probe starts over, fast at first.
        v.reset_count = 0;
        v.pending_count = 0;
        v.updates_done = 0;
        v.relearn_until = 0;
        v.schedule.reset(v.grid.count());
        reset(glm::uvec4(0u, v.grid.count(), 0u, v.grid.count()), glm::uvec4(0u));
        return;
    }
    for (std::uint32_t k = 0; k < entering.count; ++k) {
        const probes::Slab& s = entering.slabs[k];
        const std::uint32_t n = probes::slab_probes(s, to, counts);
        const auto first_layer = static_cast<std::uint32_t>(std::max<std::int64_t>(s.first, to[s.axis]) - to[s.axis]);
        reset(glm::uvec4(0u, n, 0u, n), glm::uvec4(s.axis + 1u, first_layer, 0u, 0u));
        // Traced ahead of the round robin; when too many wait, the oldest is dropped (its probes stay
        // unlit until the round robin reaches them: the lit passes skip unlit probes).
        if (v.pending_count == Volume::kMaxPending) {
            std::copy(v.pending.begin() + 1, v.pending.end(), v.pending.begin());
            std::copy(v.pending_done.begin() + 1, v.pending_done.end(), v.pending_done.begin());
            --v.pending_count;
        }
        v.pending[v.pending_count] = s;
        v.pending_done[v.pending_count] = 0;
        ++v.pending_count;
    }
}

std::uint32_t ProbeLighting::following_boxes(std::span<glm::vec3> mins, std::span<glm::vec3> maxs) const {
    std::uint32_t n = 0;
    if (!volume_ready_) return 0;
    for (const Volume& v : volumes_) {
        if (!v.follows || n >= mins.size() || n >= maxs.size()) continue;
        mins[n] = v.grid.extent_min();
        maxs[n] = v.grid.extent_max();
        ++n;
    }
    return n;
}

void ProbeLighting::prepare(const FrameInputs& in) {
    uniforms_ = in.uniforms;
    frame_alloc_ = in.frame;
    frame_index_ = in.frame_index;
    sky_cube_ = in.sky_cube;
    trace_this_frame_ = false;
    reset_this_frame_ = false;
    capture_this_frame_ = false;
    lighting_data_ = {};
    lighting_data_.reflection.y = kReflectionMips;
    const probes::ProbeControl defaults;
    const probes::ProbeControl& control = in.control != nullptr ? *in.control : defaults;
    stats_ = {};
    for (Volume& v : volumes_) {
        v.trace_this_frame = false;
        v.lighting = {};
        v.update_count = 0;
        v.reset_count = 0;
    }

    if (supported_ && scene_.active()) {
        // An automatic volume: the static geometry's bounds, known from the first frame's instances.
        if (volume_requested_ && volume_auto_ && !volume_ready_ && in.has_static_bounds) {
            ENGINE_LOG_INFO("Light probes: automatic volume from the static geometry (created at the first frame)");
            if (!configure_volumes(&in.static_min, &in.static_max)) volume_requested_ = false;
        }
        instances_.assign(in.instances.begin(), in.instances.end());
    }

    const std::uint32_t count = volume_ready_ ? total_probes() : 0u;
    const bool volume_on = volume_ready_ && in.settings.enabled && control.enabled;
    // Volumes that follow the camera or an entity move first (this frame's grids; the layers that
    // entered are reset before any probe pass reads them).
    if (volume_ready_ && supported_ && scene_.active() && !frozen_) {
        for (Volume& v : volumes_) {
            if (!v.follows) continue;
            if (probes::follows_camera(v.desc)) {
                if (in.has_camera) follow(v, in.camera, *in.uniforms);
            } else if (v.source < probes::kMaxProbeVolumes && control.follow_target[v.source].w > 0.0f) {
                follow(v, glm::vec3(control.follow_target[v.source]), *in.uniforms);
            }
        }
    }
    show_spheres_ = in.settings.show_probes && volume_ready_;
    sphere_mode_ = in.settings.sphere_mode;
    if (volume_ready_) {
        const auto n = static_cast<std::uint32_t>(std::min<std::size_t>(volumes_.size(), gpu::kMaxProbeVolumes));
        for (std::uint32_t i = 0; i < n; ++i) {
            lighting_data_.volumes[i] = gpu_volume(volumes_[blend_order_[i]], volume_on, control.intensity);
        }
        lighting_data_.volume_info.x = volume_on ? n : 0u;
        lighting_data_.volume = gpu_volume(volumes_[0], volume_on, control.intensity);
        stats_.probes = count;
        stats_.spacing = lighting_data_.volume.spacing.w;
    }

    // Static geometry changed in a region (ProbeControl::changed_serial).
    const bool region_changed = control.changed_serial != changed_serial_;
    changed_serial_ = control.changed_serial;
    const auto overlaps = [&](const glm::vec3& lo, const glm::vec3& hi) {
        return glm::all(glm::lessThanEqual(control.changed_min, hi)) && glm::all(glm::lessThanEqual(lo, control.changed_max));
    };
    if (volume_on && scene_.active() && !frozen_) {
        const bool relight = control.relight_serial != relight_serial_;
        relight_serial_ = control.relight_serial;
        const float scale = std::clamp(control.update_rate, 0.0f, 4.0f) * std::clamp(in.settings.budget_scale, 0.0f, 4.0f);
        // Every volume updates its own budget each frame: one trace and blend dispatch each, two for a
        // volume that follows while layers that entered wait (those first, then the round robin).
        for (Volume& vol : volumes_) {
            const std::uint32_t vcount = vol.grid.count();
            if (relight || (region_changed && overlaps(vol.grid.origin, vol.grid.extent_max()))) {
                vol.relearn_until = vol.updates_done + vcount;
            }
            const std::uint32_t rays = vol.desc.rays_per_probe;
            const auto budget = std::min({ray_capacity_probes_, vcount,
                                          static_cast<std::uint32_t>(std::lround(static_cast<double>(vol.budget) * scale))});
            if (budget == 0) continue;
            gpu::ProbeTraceParams p{};
            p.params = glm::vec4(1.0e4f, in.sky_scale, std::min(3.0f, static_cast<float>(in.sky_mips) - 1.0f),
                                 std::clamp(vol.desc.bounce, 0.0f, 1.0f));
            p.flags = glm::uvec4(in.light_count, static_cast<std::uint32_t>(in.frame_number), 3u, 0u);
            const std::uint32_t blend_flags = (vol.desc.relocate ? kProbeRelocate : 0u) |
                                              (vol.desc.classify ? kProbeClassify : 0u) |
                                              (vol.updates_done < vol.relearn_until ? kProbeRelearn : 0u);
            const auto add_update = [&](const probes::UpdateRange& range, std::uint32_t total, const glm::uvec4& slab) {
                const glm::mat3 rot = probes::random_rotation(next_random(rng_), next_random(rng_), next_random(rng_));
                // Rows of the rotation (glm is column-major).
                p.rotation0 = glm::vec4(rot[0][0], rot[1][0], rot[2][0], 0.0f);
                p.rotation1 = glm::vec4(rot[0][1], rot[1][1], rot[2][1], 0.0f);
                p.rotation2 = glm::vec4(rot[0][2], rot[1][2], rot[2][2], 0.0f);
                p.range = glm::uvec4(range.first, range.count, rays, total);
                p.slab = slab;
                trace_params_ = p;  // the reflection captures start from it
                Volume::Update& u = vol.updates[vol.update_count];
                u.range = range;
                u.trace = in.uniforms->push(p);
                gpu::ProbeTraceParams b = p;
                b.flags.w = blend_flags;
                u.blend = in.uniforms->push(b);
                if (!u.trace || !u.blend) return false;
                ++vol.update_count;
                vol.updates_done += range.count;
                stats_.updated += range.count;
                stats_.rays += range.count * rays;
                return true;
            };
            std::uint32_t left = budget;
            // Layers that entered a following volume, oldest first: up to 3/4 of the budget (the round
            // robin keeps refreshing the probes that stayed).
            while (vol.follows && vol.pending_count > 0) {
                const probes::Slab& s = vol.pending[0];
                const std::uint32_t n = probes::slab_probes(s, vol.anchor, vol.grid.counts);
                const std::uint32_t done = vol.pending_done[0];
                if (done >= n) {
                    std::copy(vol.pending.begin() + 1, vol.pending.begin() + vol.pending_count, vol.pending.begin());
                    std::copy(vol.pending_done.begin() + 1, vol.pending_done.begin() + vol.pending_count,
                              vol.pending_done.begin());
                    --vol.pending_count;
                    continue;
                }
                const std::uint32_t take = std::min(n - done, std::max(1u, budget - budget / 4));
                const auto first_layer =
                    static_cast<std::uint32_t>(std::max<std::int64_t>(s.first, vol.anchor[s.axis]) - vol.anchor[s.axis]);
                if (add_update({done, take}, n, glm::uvec4(s.axis + 1u, first_layer, 0u, 0u))) {
                    vol.pending_done[0] = done + take;
                    left -= std::min(left, take);
                    stats_.entering += take;
                }
                break;
            }
            if (left > 0) add_update(vol.schedule.next(left), vcount, glm::uvec4(0u));
            vol.trace_this_frame = vol.update_count > 0;
            trace_this_frame_ = trace_this_frame_ || vol.trace_this_frame;
            stats_.frames_per_sweep = std::max(stats_.frames_per_sweep, vol.schedule.frames_per_sweep(budget));
        }
    }

    // Reflection probes: captures pending (load, Lua, the sun moved) run one at a time. Without ray
    // tracing the cubes are a bake's (never captured).
    if (!reflection_.empty() && scene_.active()) {
        const bool all = control.capture_serial != capture_serial_;
        capture_serial_ = control.capture_serial;
        bool any_captured = false;
        for (ReflectionState& r : reflection_) {
            const std::uint32_t s = control.probe_capture_serial[std::min(r.source, probes::kMaxReflectionProbes - 1)];
            if (all || s != r.serial || in.settings.recapture) r.pending = true;
            if (region_changed && overlaps(r.position - 0.5f * r.desc.size, r.position + 0.5f * r.desc.size)) {
                r.pending = true;
            }
            r.serial = s;
            any_captured = any_captured || r.captured;
        }
        if (any_captured) {
            const float c = glm::dot(glm::normalize(in.sun_direction), glm::normalize(captured_sun_dir_));
            const float change = glm::length(in.sun_color - captured_sun_color_) /
                                 std::max(glm::length(captured_sun_color_), 1e-3f);
            if (c < std::cos(glm::radians(kSunRecaptureDegrees)) || change > kSunRecaptureChange) {
                for (ReflectionState& r : reflection_) r.pending = true;
                captured_sun_dir_ = in.sun_direction;
                captured_sun_color_ = in.sun_color;
            }
        }
        const std::uint64_t sweeps = volume_sweeps();
        // A frozen (baked) volume is converged from the start; its captures still wait a few frames so
        // they do not land on the scene's first frames (first use of its textures and pipelines).
        if (frozen_ && frozen_capture_delay_ > 0) --frozen_capture_delay_;
        const bool volume_converged =
            !volume_requested_ || !volume_on || (frozen_ ? frozen_capture_delay_ == 0 : sweeps >= kCaptureAfterSweeps);
        if (capture_probe_ == ~0u && volume_converged && in.settings.reflections) {
            for (std::uint32_t i = 0; i < reflection_.size(); ++i) {
                if (!reflection_[i].pending) continue;
                capture_probe_ = i;
                capture_step_ = 0;
                reflection_[i].pending = false;
                if (!any_captured) {
                    captured_sun_dir_ = in.sun_direction;
                    captured_sun_color_ = in.sun_color;
                }
                break;
            }
        }
        capture_this_frame_ = capture_probe_ != ~0u;
        if (capture_this_frame_) {
            trace_params_.params = glm::vec4(1.0e4f, in.sky_scale, 0.0f, std::clamp(primary_desc().bounce, 0.0f, 1.0f));
            trace_params_.flags.x = in.light_count;
        }
    }
    if (!reflection_.empty() && (scene_.active() || !supported_)) {
        const auto n = static_cast<std::uint32_t>(reflection_.size());
        for (std::uint32_t i = 0; i < n; ++i) {
            const ReflectionState& r = reflection_[i];
            gpu::ReflectionProbe& g = lighting_data_.probes[i];
            g.box_min = glm::vec4(r.position - r.desc.size * 0.5f, std::max(r.desc.fade, 0.0f));
            g.box_max = glm::vec4(r.position + r.desc.size * 0.5f, r.desc.intensity);
            g.capture = glm::vec4(r.position, static_cast<float>(i));
            g.params = glm::vec4(r.desc.parallax ? 1.0f : 0.0f, r.captured ? 1.0f : 0.0f, 0.0f, 0.0f);
            if (r.captured) ++stats_.captured;
        }
        lighting_data_.reflection.x = in.settings.reflections ? n : 0u;
        stats_.reflection_probes = n;
    }
    lighting_data_.reflection.z = in.settings.gather && lighting_data_.volume_info.x > 0u ? 1u : 0u;
    lighting_alloc_ = in.uniforms->push(lighting_data_);
    // The probe passes of each volume see it as `volume` (and every volume for multi-bounce).
    for (Volume& vol : volumes_) {
        if (!vol.trace_this_frame && vol.reset_count == 0 && !show_spheres_) continue;
        gpu::ProbeLightingData d = lighting_data_;
        d.volume = gpu_volume(vol, volume_on, control.intensity);
        vol.lighting = in.uniforms->push(d);
        if (!vol.lighting) {
            vol.trace_this_frame = false;
            vol.reset_count = 0;
        }
        reset_this_frame_ = reset_this_frame_ || vol.reset_count > 0;
    }
}

void ProbeLighting::record_gather(rhi::CommandList& cmd, const UniformRing::Allocation& ssao,
                                  rhi::TextureHandle linear_depth, rhi::TextureHandle output, std::uint32_t width,
                                  std::uint32_t height, std::uint32_t timing_slot) const {
    if (lighting_data_.reflection.z == 0 || !ssao || !frame_alloc_ || !lighting_alloc_) return;
    cmd.begin_compute_pass("Light probes (gather)", timing_slot);
    cmd.set_compute_pipeline(gather_pipeline_);
    cmd.set_uniform_buffer(0, frame_alloc_.buffer, frame_alloc_.offset);
    cmd.set_uniform_buffer(1, ssao.buffer, ssao.offset);
    cmd.set_uniform_buffer(2, lighting_alloc_.buffer, lighting_alloc_.offset);
    cmd.set_texture(0, linear_depth);
    cmd.set_texture(1, atlas_);
    cmd.set_sampler(0, linear_clamp_);
    cmd.set_storage_texture(2, output);
    cmd.dispatch(groups((width + 1) / 2, 8), groups((height + 1) / 2, 8), 1);
    cmd.end_compute_pass();
}

void ProbeLighting::record(rhi::CommandList& cmd, std::uint32_t trace_timing_slot, std::uint32_t timing_slot,
                           std::uint32_t capture_timing_slot) {
    if (reflection_upload_pending_ && reflection_upload_.valid() && cubes_.valid()) {
        // A bake's cubes (no ray tracing): copied once, then the staging buffer goes.
        reflection_upload_pending_ = false;
        const auto count = static_cast<std::uint32_t>(reflection_.size());
        cmd.barrier(cubes_, S::Undefined, S::CopyDst);
        std::size_t offset = 0;
        for (std::uint32_t m = 0; m < kReflectionMips; ++m) {
            const std::uint32_t w = kCaptureSize >> m;
            for (std::uint32_t layer = 0; layer < 6 * count; ++layer) {
                cmd.copy_buffer_to_texture(reflection_upload_, offset, std::size_t{w} * 8, cubes_, m, layer, 0, w);
                offset += (std::size_t{w} * w * 8 + 255) / 256 * 256;
            }
        }
        cmd.barrier(cubes_, S::CopyDst, S::ShaderRead);
        device_->destroy(reflection_upload_);  // deferred by the RHI until this frame has finished
        reflection_upload_ = {};
    }
    if (!trace_this_frame_ && !capture_this_frame_ && !reset_this_frame_) return;
    if (!lighting_alloc_ || !frame_alloc_) return;
    ENGINE_PROFILE_SCOPE("Record light probes");
    cmd.push_debug_group("Light probes");
    if (!scene_.record(cmd, frame_index_, instances_, *uniforms_)) {
        cmd.pop_debug_group();
        return;
    }
    if ((trace_this_frame_ || reset_this_frame_) && volume_ready_) {
        if (!atlas_cleared_) {
            // A new atlas: every probe starts "fresh" (state 0, no light).
            cmd.barrier(atlas_, S::Undefined, S::ShaderWrite);
            cmd.begin_compute_pass("Light probes (clear)");
            cmd.set_compute_pipeline(clear_pipeline_);
            cmd.set_storage_texture(0, atlas_);
            cmd.dispatch(groups(atlas_layout_.width, 8), groups(atlas_layout_.height, 8), 1);
            cmd.end_compute_pass();
            cmd.barrier(atlas_, S::ShaderWrite, S::ShaderRead);
            atlas_cleared_ = true;
        }
        // One trace and blend per volume (the ray buffer is reused: each blend reads it before the
        // next trace writes it).
        for (const Volume& vol : volumes_) {
            if (!vol.lighting) continue;
            // Layers that entered a following volume: their slots start over (README "Light probes",
            // "Volumes that follow").
            for (std::uint32_t r = 0; r < vol.reset_count; ++r) {
                cmd.barrier(atlas_, S::ShaderRead, S::ShaderWrite);
                cmd.begin_compute_pass("Light probes (reset)");
                cmd.set_compute_pipeline(reset_pipeline_);
                cmd.set_uniform_buffer(1, vol.resets[r].buffer, vol.resets[r].offset);
                cmd.set_uniform_buffer(2, vol.lighting.buffer, vol.lighting.offset);
                cmd.set_storage_texture(0, atlas_);
                cmd.dispatch(vol.reset_probes[r], 1, 1);
                cmd.end_compute_pass();
                cmd.barrier(atlas_, S::ShaderWrite, S::ShaderRead);
            }
            if (!vol.trace_this_frame) continue;
            const std::uint32_t rays = vol.desc.rays_per_probe;
            for (std::uint32_t k = 0; k < vol.update_count; ++k) {
                const Volume::Update& u = vol.updates[k];
                cmd.buffer_barrier(rays_, S::ShaderRead, S::ShaderWrite);
                cmd.begin_compute_pass("Light probes (trace)", trace_timing_slot);
                cmd.set_compute_pipeline(trace_pipeline_);
                cmd.set_uniform_buffer(0, frame_alloc_.buffer, frame_alloc_.offset);
                cmd.set_uniform_buffer(1, u.trace.buffer, u.trace.offset);
                cmd.set_uniform_buffer(2, vol.lighting.buffer, vol.lighting.offset);
                scene_.bind(cmd);
                cmd.set_texture(1, atlas_);
                cmd.set_texture(2, sky_cube_);
                cmd.set_sampler(0, linear_clamp_);
                cmd.set_storage_buffer(13, rays_, 0);
                cmd.dispatch(groups(u.range.count * rays, 64), 1, 1);
                cmd.end_compute_pass();
                cmd.buffer_barrier(rays_, S::ShaderWrite, S::ShaderRead);
                cmd.barrier(atlas_, S::ShaderRead, S::ShaderWrite);
                cmd.begin_compute_pass("Light probes (blend)", timing_slot);
                cmd.set_compute_pipeline(blend_pipeline_);
                cmd.set_uniform_buffer(1, u.blend.buffer, u.blend.offset);
                cmd.set_uniform_buffer(2, vol.lighting.buffer, vol.lighting.offset);
                cmd.set_storage_buffer(13, rays_, 0);
                cmd.set_storage_texture(0, atlas_);
                cmd.dispatch(u.range.count, 1, 1);
                cmd.end_compute_pass();
                cmd.barrier(atlas_, S::ShaderWrite, S::ShaderRead);
                // Only the first pair carries the timing slots (a timing slot is written once per frame).
                trace_timing_slot = timing_slot = rhi::kNoTiming;
            }
        }
    }
    if (capture_this_frame_) record_capture_step(cmd, capture_timing_slot);
    cmd.pop_debug_group();
}

void ProbeLighting::record_capture_step(rhi::CommandList& cmd, std::uint32_t timing_slot) {
    if (capture_probe_ >= reflection_.size()) return;
    ReflectionState& r = reflection_[capture_probe_];
    if (capture_step_ <= 2) {
        // Trace two faces per frame from the probe into the capture cube's mip 0.
        gpu::ProbeTraceParams p = trace_params_;
        p.capture = glm::vec4(r.position, static_cast<float>(kCaptureSize));
        p.flags.w = capture_step_ * 2;
        const UniformRing::Allocation a = uniforms_->push(p);
        if (!a) return;
        if (capture_step_ == 0) cmd.barrier(capture_view_, S::Undefined, S::ShaderWrite);
        cmd.begin_compute_pass("Reflection probe capture", timing_slot);
        cmd.set_compute_pipeline(capture_pipeline_);
        cmd.set_uniform_buffer(0, frame_alloc_.buffer, frame_alloc_.offset);
        cmd.set_uniform_buffer(1, a.buffer, a.offset);
        cmd.set_uniform_buffer(2, lighting_alloc_.buffer, lighting_alloc_.offset);
        scene_.bind(cmd);
        cmd.set_texture(1, atlas());
        cmd.set_texture(2, sky_cube_);
        cmd.set_sampler(0, linear_clamp_);
        cmd.set_storage_texture(3, capture_view_);
        cmd.dispatch(kCaptureSize / 8, kCaptureSize / 8, 2);
        cmd.end_compute_pass();
        if (capture_step_ == 2) {
            cmd.barrier(capture_cube_, S::ShaderWrite, S::CopyDst);
            cmd.generate_mips(capture_cube_);
            cmd.barrier(capture_cube_, S::CopyDst, S::ShaderRead);
        }
        ++capture_step_;
        return;
    }
    // Prefilter (GGX, filtered importance sampling) into the probe's cube: mips 0-1, then 2-5.
    const std::uint32_t first = capture_step_ == 3 ? 0u : 2u;
    const std::uint32_t last = capture_step_ == 3 ? 2u : kReflectionMips;
    for (std::uint32_t m = first; m < last; ++m) cmd.barrier(r.views[m], r.captured ? S::ShaderRead : S::Undefined, S::ShaderWrite);
    cmd.begin_compute_pass("Reflection probe prefilter", timing_slot);
    cmd.set_compute_pipeline(ibl_->prefilter);
    cmd.set_sampler(0, ibl_->sampler);
    cmd.set_texture(0, capture_cube_);
    for (std::uint32_t m = first; m < last; ++m) {
        const std::uint32_t size = std::max(1u, kCaptureSize >> m);
        cmd.set_storage_texture(1, r.views[m]);
        for (std::uint32_t f = 0; f < 6; ++f) {
            gpu::IblParams p{};
            p.sizes = glm::uvec4(size, kCaptureSize, m == 0 ? 1u : kPrefilterSamples, kCaptureMips);
            p.values = glm::vec4(static_cast<float>(m) / static_cast<float>(kReflectionMips - 1), 0.0f, 0.0f, 0.0f);
            p.region = glm::uvec4(f, 0u, 0u, 0u);
            const UniformRing::Allocation a = uniforms_->push(p);
            if (!a) break;
            cmd.set_uniform_buffer(0, a.buffer, a.offset);
            cmd.dispatch(groups(size, 8), groups(size, 8), 1);
        }
    }
    cmd.end_compute_pass();
    for (std::uint32_t m = first; m < last; ++m) cmd.barrier(r.views[m], S::ShaderWrite, S::ShaderRead);
    if (capture_step_ == 4) {
        if (!r.captured) {
            ENGINE_LOG_DEBUG("Reflection probe {} captured at ({:.1f}, {:.1f}, {:.1f})", r.source, r.position.x,
                             r.position.y, r.position.z);
        }
        r.captured = true;
        capture_probe_ = ~0u;
        capture_step_ = 0;
    } else {
        ++capture_step_;
    }
}

void ProbeLighting::record_debug(rhi::CommandList& cmd, const UniformRing::Allocation& frame) const {
    if (!show_spheres_ || !volume_ready_ || !debug_pipeline_.valid() || uniforms_ == nullptr || !lighting_alloc_) return;
    cmd.set_pipeline(debug_pipeline_);
    cmd.set_uniform_buffer(0, frame.buffer, frame.offset);
    cmd.set_texture(0, atlas_);
    cmd.set_sampler(0, linear_clamp_);
    for (const Volume& vol : volumes_) {
        if (!vol.lighting) continue;
        gpu::ProbeDebugParams d{};
        const glm::vec3& s = vol.grid.spacing;
        d.params = glm::vec4(0.12f * std::min({s.x, s.y, s.z}), static_cast<float>(sphere_mode_), 0.0f, 0.0f);
        const UniformRing::Allocation a = uniforms_->push(d);
        if (!a) return;
        cmd.set_uniform_buffer(1, a.buffer, a.offset);
        cmd.set_uniform_buffer(2, vol.lighting.buffer, vol.lighting.offset);
        cmd.draw(6, vol.grid.count(), 0, 0);
    }
}

// ---- Lightmap bake (Phase 10b) ------------------------------------------------------------------

bool ProbeLighting::record_bake(rhi::CommandList& cmd, UniformRing& uniforms, const UniformRing::Allocation& frame,
                                const BakeBatch& batch) {
    if (!supported_ || !scene_.active() || !frame || !batch.texels.valid() || !batch.sums.valid()) return false;
    // The top-level structure of the last prepared frame's static instances (frame slot 0: the
    // caller waited for the GPU).
    if (!scene_.record(cmd, 0, instances_, uniforms)) return false;
    gpu::ProbeTraceParams p{};
    p.range = glm::uvec4(batch.first_texel, batch.texel_count, 0u, 0u);
    p.params = glm::vec4(1.0e4f, batch.sky_scale, 0.0f, 0.0f);
    p.flags = glm::uvec4(batch.light_count, batch.first_sample, 0u, 0u);
    const bool tail = batch.probe_tail && volume_ready_ && lighting_data_.volume_info.x > 0u;
    p.rotation0 = glm::vec4(static_cast<float>(batch.samples), static_cast<float>(batch.bounces),
                            batch.full ? 1.0f : 0.0f, tail ? 1.0f : 0.0f);
    const UniformRing::Allocation params = uniforms.push(p);
    gpu::ProbeLightingData lighting = lighting_data_;
    lighting.reflection = glm::uvec4(0u, kReflectionMips, 0u, 0u);
    const UniformRing::Allocation lighting_alloc = uniforms.push(lighting);
    if (!params || !lighting_alloc) return false;
    cmd.begin_compute_pass("Lightmap bake");
    cmd.set_compute_pipeline(bake_pipeline_);
    cmd.set_uniform_buffer(0, frame.buffer, frame.offset);
    cmd.set_uniform_buffer(1, params.buffer, params.offset);
    cmd.set_uniform_buffer(2, lighting_alloc.buffer, lighting_alloc.offset);
    scene_.bind(cmd);
    cmd.set_texture(1, atlas());
    cmd.set_texture(2, batch.sky_cube);
    cmd.set_sampler(0, linear_clamp_);
    cmd.set_storage_buffer(13, batch.sums, 0);
    cmd.set_storage_buffer(15, batch.texels, 0);
    cmd.dispatch(groups(batch.texel_count, 64), 1, 1);
    cmd.end_compute_pass();
    return true;
}

bool ProbeLighting::read_reflections(lightmap::BakedReflections& out, const ReadLayer& read) {
    out = lightmap::BakedReflections{};
    if (reflection_.empty() || !cubes_.valid() || !read) return false;
    for (const ReflectionState& r : reflection_) {
        if (!r.captured) return false;
    }
    const auto count = static_cast<std::uint32_t>(reflection_.size());
    out.size = kCaptureSize;
    out.mips = kReflectionMips;
    for (const ReflectionState& r : reflection_) out.probes.push_back({r.position, r.desc.size});
    std::vector<glm::vec4> layer;
    for (std::uint32_t m = 0; m < kReflectionMips; ++m) {
        const std::uint32_t w = kCaptureSize >> m;
        for (std::uint32_t k = 0; k < count; ++k) {
            for (std::uint32_t f = 0; f < 6; ++f) {
                if (!read(reflection_[k].views[m], w, f, layer) || layer.size() != std::size_t{w} * w) return false;
                for (const glm::vec4& t : layer) {
                    for (int c = 0; c < 4; ++c) out.texels.push_back(glm::packHalf1x16(t[c]));
                }
            }
        }
    }
    out.valid = true;
    return true;
}

bool ProbeLighting::read_volume(lightmap::BakedProbes& out) {
    out = lightmap::BakedProbes{};
    if (!volume_ready_ || !atlas_.valid()) return false;
    rhi::Device& device = *device_;
    const std::uint32_t w = atlas_layout_.width, h = atlas_layout_.height;
    const std::size_t pitch = (std::size_t{w} * 8 + 255) / 256 * 256;
    rhi::BufferDesc bd;
    bd.size = pitch * h;
    bd.usage = rhi::BufferUsage::CopyDst;
    bd.memory = rhi::MemoryType::Readback;
    bd.debug_name = "Light probe atlas readback";
    const rhi::BufferHandle buffer = device.create_buffer(bd);
    if (!buffer.valid()) return false;
    device.wait_idle();
    rhi::CommandList& cmd = device.begin_immediate();
    cmd.barrier(atlas_, S::ShaderRead, S::CopySrc);
    cmd.copy_texture_to_buffer(atlas_, buffer, 0, pitch);
    cmd.barrier(atlas_, S::CopySrc, S::ShaderRead);
    const bool ok = device.submit_immediate();
    const auto* src = static_cast<const std::uint8_t*>(device.mapped_data(buffer));
    if (ok && src != nullptr) {
        out.texels.resize(std::size_t{w} * h * 4);
        for (std::uint32_t y = 0; y < h; ++y) std::memcpy(&out.texels[std::size_t{y} * w * 4], src + pitch * y, std::size_t{w} * 8);
        out.valid = true;
        out.width = w;
        out.height = h;
        out.counts = volumes_[0].grid.counts;
        out.origin = volumes_[0].grid.origin;
        out.spacing = volumes_[0].grid.spacing;
        for (std::size_t i = 1; i < volumes_.size(); ++i) {
            out.more.push_back({volumes_[i].grid.counts, volumes_[i].grid.origin, volumes_[i].grid.spacing});
        }
    }
    device.destroy(buffer);
    return out.valid;
}

}  // namespace engine

