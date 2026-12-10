#include "rendering/RayTracedScene.h"

#include <algorithm>
#include <bit>
#include <cstring>

#include "core/Log.h"
#include "core/Profiler.h"
#include "rendering/ShaderTypes.h"

namespace engine {
namespace {

constexpr std::uint32_t kGeometryDoubleSided = 1u;
constexpr std::uint32_t kGeometryMasked = 2u;
// Combined buffer regions start at multiples of 256 bytes (copy_buffer) and whole vertices.
constexpr std::uint64_t kVertexAlign = 768;  // lcm(256, 48)
constexpr std::uint64_t kIndexAlign = 256;
constexpr std::uint32_t kMaxMaterials = 2048;  // albedo array layers

std::uint64_t align_up(std::uint64_t v, std::uint64_t a) { return (v + a - 1) / a * a; }

}  // namespace

rhi::AccelerationStructureHandle RayTracedScene::create_model_blas(rhi::Device& device, rhi::BufferHandle vertex_buffer,
                                                                   std::uint32_t vertex_count,
                                                                   rhi::BufferHandle index_buffer,
                                                                   std::span<const Geometry> geometries,
                                                                   std::string_view label) {
    if (!device.supports_ray_tracing() || geometries.empty()) return {};
    std::vector<rhi::RayTracingGeometry> g;
    g.reserve(geometries.size());
    for (const Geometry& in : geometries) {
        rhi::RayTracingGeometry r;
        r.vertex_buffer = vertex_buffer;
        r.vertex_stride = kVertexStride;
        r.vertex_count = vertex_count;
        r.index_buffer = index_buffer;
        r.index_offset = std::size_t{in.first_index} * 4;
        r.triangle_count = in.index_count / 3;
        r.opaque = !in.masked;
        if (r.triangle_count > 0) g.push_back(r);
    }
    if (g.empty()) return {};
    rhi::BottomLevelDesc d;
    d.geometries = g.data();
    d.geometry_count = static_cast<std::uint32_t>(g.size());
    d.debug_name = label;
    return device.create_bottom_level(d);
}

bool RayTracedScene::init(rhi::Device& device, PipelineRegistry& pipelines, std::uint32_t max_instances) {
    ENGINE_PROFILE_FUNCTION();
    device_ = &device;
    max_instances_ = std::max(max_instances, 1u);
    if (!device.supports_ray_tracing()) return true;  // nothing to trace with; probes stay off
    const rhi::ShaderLibraryHandle lib = pipelines.load(device, "probe_materials");
    if (!lib.valid()) return false;
    rhi::ComputePipelineDesc cd;
    cd.compute = {lib, "buildMaterial"};
    cd.thread_group_size = {8, 8, 1};
    cd.debug_name = "Ray tracing materials";
    if (!pipelines.add(device, cd, material_pipeline_)) return false;
    rhi::SamplerDesc sd;
    sd.address_u = sd.address_v = sd.address_w = rhi::AddressMode::Repeat;
    sd.debug_name = "Ray tracing albedo (repeat)";
    repeat_sampler_ = device.create_sampler(sd);
    if (!instance_ring_.init(device, std::size_t{max_instances_} * 48 + 256, "Ray tracing instance records",
                             rhi::BufferUsage::Storage)) {
        return false;
    }
    tlas_instances_.reserve(max_instances_);
    return repeat_sampler_.valid();
}

void RayTracedScene::shutdown(rhi::Device& device) {
    clear(device);
    instance_ring_.shutdown(device);
    if (repeat_sampler_.valid()) device.destroy(repeat_sampler_);
    repeat_sampler_ = {};
    material_pipeline_ = {};  // owned by the pipeline registry
}

void RayTracedScene::clear(rhi::Device& device) {
    if (tlas_.valid()) device.destroy(tlas_);
    for (rhi::BufferHandle* b : {&vertices_, &indices_, &geometries_, &materials_}) {
        if (b->valid()) device.destroy(*b);
        *b = {};
    }
    if (albedo_.valid()) device.destroy(albedo_);
    tlas_ = {};
    albedo_ = {};
    models_.clear();
    pending_materials_.clear();
    needs_init_ = false;
    built_ = false;
    instance_count_ = 0;
    triangles_ = 0;
    gpu_bytes_ = 0;
}

bool RayTracedScene::commit(rhi::Device& device, std::span<const ModelView> views) {
    ENGINE_PROFILE_FUNCTION();
    clear(device);
    if (!device.supports_ray_tracing() || !material_pipeline_.valid()) return false;

    // Layout of the combined buffers, the geometry records and the materials.
    std::vector<glm::uvec4> records;
    std::vector<rhi::AccelerationStructureHandle> blas;
    std::uint64_t vertex_bytes = 0, index_bytes = 0;
    models_.resize(views.size());
    for (std::size_t m = 0; m < views.size(); ++m) {
        const ModelView& v = views[m];
        CommittedModel& c = models_[m];
        if (!v.blas.valid() || v.geometries.empty() || v.vertex_count == 0 || v.index_count == 0) continue;
        if (pending_materials_.size() + v.materials.size() > kMaxMaterials) {
            ENGINE_LOG_WARN("Ray tracing scene: more than {} materials; later models are not traced", kMaxMaterials);
            break;
        }
        c.vertex_buffer = v.vertex_buffer;
        c.index_buffer = v.index_buffer;
        c.vertex_offset = vertex_bytes = align_up(vertex_bytes, kVertexAlign);
        c.index_offset = index_bytes = align_up(index_bytes, kIndexAlign);
        c.vertex_bytes = std::uint64_t{v.vertex_count} * kVertexStride;
        c.index_bytes = std::uint64_t{v.index_count} * 4;
        vertex_bytes += c.vertex_bytes;
        index_bytes += c.index_bytes;
        c.blas_index = static_cast<std::uint32_t>(blas.size());
        blas.push_back(v.blas);
        c.first_geometry = static_cast<std::uint32_t>(records.size());
        const auto material_base = static_cast<std::uint32_t>(pending_materials_.size());
        const auto record_of = [&](const Geometry& g) {
            const std::uint32_t flags = (g.double_sided ? kGeometryDoubleSided : 0u) | (g.masked ? kGeometryMasked : 0u);
            return glm::uvec4(static_cast<std::uint32_t>(c.index_offset / 4) + g.first_index,
                              static_cast<std::uint32_t>(c.vertex_offset / kVertexStride),
                              material_base +
                                  std::min<std::uint32_t>(g.material, static_cast<std::uint32_t>(v.materials.size()) - 1u),
                              flags);
        };
        for (const Geometry& g : v.geometries) {
            if (g.index_count < 3) continue;  // skipped by create_model_blas too
            records.push_back(record_of(g));
            triangles_ += g.index_count / 3;
        }
        // Mesh parts (mesh_renderer.mesh): their own bottom levels over the same combined vertices
        // and indices; records in their build order (no geometry is copied).
        c.parts.assign(v.parts.size(), glm::uvec2(~0u, 0u));
        for (std::size_t k = 0; k < v.parts.size(); ++k) {
            const Part& part = v.parts[k];
            if (!part.blas.valid() || part.geometries.empty()) continue;
            c.parts[k] = glm::uvec2(static_cast<std::uint32_t>(blas.size()), static_cast<std::uint32_t>(records.size()));
            blas.push_back(part.blas);
            for (const std::uint32_t gi : part.geometries) {
                if (gi < v.geometries.size() && v.geometries[gi].index_count >= 3) records.push_back(record_of(v.geometries[gi]));
            }
        }
        for (const Material& mat : v.materials) {
            pending_materials_.push_back({mat, static_cast<std::uint32_t>(pending_materials_.size())});
        }
    }
    if (blas.empty() || pending_materials_.empty()) {
        clear(device);
        return false;
    }

    rhi::BufferDesc bd;
    bd.size = vertex_bytes;
    bd.usage = rhi::BufferUsage::Storage | rhi::BufferUsage::CopyDst;
    bd.debug_name = "Ray tracing vertices";
    vertices_ = device.create_buffer(bd);
    bd.size = index_bytes;
    bd.debug_name = "Ray tracing indices";
    indices_ = device.create_buffer(bd);
    bd.size = records.size() * sizeof(glm::uvec4);
    bd.usage = rhi::BufferUsage::Storage;
    bd.memory = rhi::MemoryType::Upload;
    bd.debug_name = "Ray tracing geometry records";
    geometries_ = device.create_buffer(bd);
    bd.size = pending_materials_.size() * 2 * sizeof(glm::vec4);
    bd.memory = rhi::MemoryType::GpuOnly;
    bd.debug_name = "Ray tracing material records";
    materials_ = device.create_buffer(bd);
    rhi::TextureDesc td;
    td.width = td.height = kAlbedoSize;
    td.mip_levels = kAlbedoMips;
    td.array_layers = static_cast<std::uint32_t>(pending_materials_.size());
    td.type = rhi::TextureType::Texture2DArray;
    td.format = rhi::Format::RGBA16Float;
    td.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::Storage | rhi::TextureUsage::RenderTarget;
    td.debug_name = "Ray tracing albedo layers";
    albedo_ = device.create_texture(td);
    rhi::TopLevelDesc tl;
    tl.max_instances = max_instances_;
    tl.bottom_levels = blas.data();
    tl.bottom_level_count = static_cast<std::uint32_t>(blas.size());
    tl.debug_name = "Ray tracing scene";
    tlas_ = device.create_top_level(tl);
    if (!vertices_.valid() || !indices_.valid() || !geometries_.valid() || !materials_.valid() || !albedo_.valid() ||
        !tlas_.valid()) {
        ENGINE_LOG_ERROR("Ray tracing scene: resource creation failed; light probes are off");
        clear(device);
        return false;
    }
    std::memcpy(device.mapped_data(geometries_), records.data(), records.size() * sizeof(glm::uvec4));
    needs_init_ = true;
    gpu_bytes_ = vertex_bytes + index_bytes + bd.size + records.size() * sizeof(glm::uvec4) +
                 pending_materials_.size() * kAlbedoSize * kAlbedoSize * 8 * 4 / 3 +
                 device.acceleration_structure_bytes(tlas_);
    for (rhi::AccelerationStructureHandle b : blas) gpu_bytes_ += device.acceleration_structure_bytes(b);
    ENGINE_LOG_INFO("Ray tracing scene: {} structures (models, mesh parts), {} geometries, {} triangles, {} materials, {:.1f} MB on the GPU",
                    blas.size(), records.size(), triangles_, pending_materials_.size(),
                    static_cast<double>(gpu_bytes_) / (1024.0 * 1024.0));
    return true;
}

bool RayTracedScene::record(rhi::CommandList& cmd, std::uint32_t frame_index, std::span<const Instance> instances,
                            UniformRing& uniforms) {
    built_ = false;
    if (!tlas_.valid()) return false;
    using S = rhi::ResourceState;
    if (needs_init_) {
        ENGINE_PROFILE_SCOPE("Ray tracing scene init");
        for (const CommittedModel& m : models_) {
            if (m.blas_index == ~0u) continue;
            cmd.copy_buffer(m.vertex_buffer, 0, vertices_, m.vertex_offset, m.vertex_bytes);
            cmd.copy_buffer(m.index_buffer, 0, indices_, m.index_offset, m.index_bytes);
        }
        cmd.buffer_barrier(vertices_, S::CopyDst, S::ShaderRead);
        cmd.buffer_barrier(indices_, S::CopyDst, S::ShaderRead);
        cmd.barrier(albedo_, S::Undefined, S::ShaderWrite);
        cmd.begin_compute_pass("Ray tracing materials");
        cmd.set_compute_pipeline(material_pipeline_);
        cmd.set_storage_texture(3, albedo_);
        cmd.set_storage_buffer(14, materials_, 0);
        cmd.set_sampler(0, repeat_sampler_);
        for (const PendingMaterial& p : pending_materials_) {
            gpu::ProbeMaterialBuild b{};
            b.info = glm::uvec4(p.layer, kAlbedoSize, p.material.masked ? 1u : 0u, 0u);
            b.base_color = p.material.base_color_factor;
            b.emissive = glm::vec4(p.material.emissive_factor, p.material.alpha_cutoff);
            b.params = glm::vec4(p.material.metallic, 0.0f, 0.0f, 0.0f);
            const UniformRing::Allocation a = uniforms.push(b);
            if (!a) break;
            cmd.set_uniform_buffer(0, a.buffer, a.offset);
            cmd.set_texture(0, p.material.base_color);
            cmd.set_texture(1, p.material.emissive);
            cmd.set_texture(2, p.material.metallic_roughness);
            cmd.dispatch(kAlbedoSize / 8, kAlbedoSize / 8, 1);
        }
        cmd.end_compute_pass();
        cmd.buffer_barrier(materials_, S::ShaderWrite, S::ShaderRead);
        cmd.barrier(albedo_, S::ShaderWrite, S::CopyDst);
        cmd.generate_mips(albedo_);
        cmd.barrier(albedo_, S::CopyDst, S::ShaderRead);
        needs_init_ = false;
    }

    // This frame's instances: the top-level structure and the records the hits read.
    instance_ring_.begin_frame(frame_index);
    tlas_instances_.clear();
    const std::size_t n = std::min<std::size_t>(instances.size(), max_instances_);
    if (instances.size() > max_instances_ && !warned_instances_) {
        warned_instances_ = true;
        ENGINE_LOG_WARN("Ray tracing scene: {} static instances, only {} are traced", instances.size(), max_instances_);
    }
    instances_alloc_ = instance_ring_.allocate(std::max<std::size_t>(n, 1) * 3 * sizeof(glm::vec4));
    if (!instances_alloc_) return false;
    auto* rows = static_cast<glm::vec4*>(instances_alloc_.cpu);
    for (std::size_t i = 0; i < n; ++i) {
        const Instance& in = instances[i];
        if (in.model >= models_.size() || models_[in.model].blas_index == ~0u) continue;
        const CommittedModel& m = models_[in.model];
        std::uint32_t blas_index = m.blas_index, first_geometry = m.first_geometry;
        if (in.part != ~0u) {
            if (in.part >= m.parts.size() || m.parts[in.part].x == ~0u) continue;
            blas_index = m.parts[in.part].x;
            first_geometry = m.parts[in.part].y;
        }
        const glm::mat4& w = in.world;
        const auto id = static_cast<std::uint32_t>(tlas_instances_.size());
        rhi::RayTracingInstance& r = tlas_instances_.emplace_back();
        for (int row = 0; row < 3; ++row) {
            for (int col = 0; col < 4; ++col) r.transform[static_cast<std::size_t>(row * 4 + col)] = w[col][row];
        }
        r.blas_index = blas_index;
        r.user_id = id;
        r.mask = 0x01;
        const glm::mat3 upper(w);
        const float det = glm::determinant(upper);
        const glm::mat3 normal = std::abs(det) > 1e-12f ? glm::transpose(glm::inverse(upper)) : upper;
        // Rows of the normal matrix (glm is column-major: row r = (m[0][r], m[1][r], m[2][r])).
        glm::vec4* out = rows + std::size_t{id} * 3;
        out[0] = glm::vec4(normal[0][0], normal[1][0], normal[2][0], std::bit_cast<float>(first_geometry));
        out[1] = glm::vec4(normal[0][1], normal[1][1], normal[2][1], det < 0.0f ? -1.0f : 1.0f);
        out[2] = glm::vec4(normal[0][2], normal[1][2], normal[2][2], 0.0f);
    }
    instance_count_ = static_cast<std::uint32_t>(tlas_instances_.size());
    if (tlas_instances_.empty()) return false;
    cmd.build_top_level(tlas_, tlas_instances_);
    built_ = true;
    return true;
}

void RayTracedScene::bind(rhi::CommandList& cmd) const {
    cmd.set_texture(0, albedo_);
    cmd.set_sampler(1, repeat_sampler_);
    cmd.set_storage_buffer(8, vertices_, 0);
    cmd.set_storage_buffer(9, indices_, 0);
    cmd.set_storage_buffer(10, geometries_, 0);
    cmd.set_acceleration_structure(11, tlas_);
    cmd.set_storage_buffer(12, instances_alloc_.buffer, instances_alloc_.offset);
    cmd.set_storage_buffer(14, materials_, 0);
}

}  // namespace engine
