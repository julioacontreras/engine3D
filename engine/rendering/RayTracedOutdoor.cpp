// Terrain and vegetation in the ray tracing scene (Phase 10a; RayTracedOutdoor.h).

#include "rendering/RayTracedOutdoor.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <format>
#include <string>

#include <glm/gtc/matrix_transform.hpp>

#include "assets/GltfLoader.h"
#include "core/Log.h"
#include "core/Profiler.h"
#include "core/Time.h"
#include "simulation/TerrainHeightfield.h"

namespace engine {
namespace {

float smooth(float edge0, float edge1, float x) {
    const float t = std::clamp((x - edge0) / std::max(edge1 - edge0, 1e-6f), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

std::uint8_t to_srgb8(float linear) {
    const float c = std::clamp(linear, 0.0f, 1.0f);
    const float s = c <= 0.0031308f ? c * 12.92f : 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f;
    return static_cast<std::uint8_t>(std::lround(s * 255.0f));
}

// The layers' mean colours (terrain_textures.slang's generators, averaged by eye over their
// noise) blended by the material's rules (terrain.slang: rock by slope, snow by height, dirt
// patches and the beach): the albedo a ray sees from far away.
glm::vec3 terrain_albedo(const terrain::TerrainMaterial& m, float height_fraction, float height_above_base,
                         float slope_degrees, float noise) {
    const glm::vec3 grass = glm::vec3(0.10f, 0.15f, 0.04f) * m.grass_tint;
    const glm::vec3 dirt = glm::vec3(0.11f, 0.085f, 0.055f) * m.dirt_tint;
    const glm::vec3 rock = glm::vec3(0.20f, 0.19f, 0.17f) * m.rock_tint;
    const glm::vec3 snow = glm::vec3(0.82f, 0.86f, 0.92f) * m.snow_tint;
    glm::vec3 c = glm::mix(grass, dirt, std::clamp(m.dirt_amount * (0.5f + noise), 0.0f, 1.0f) * 0.5f);
    if (m.beach_height > 0.0f) c = glm::mix(dirt, c, smooth(m.beach_height - 0.5f, m.beach_height + 0.5f, height_above_base));
    c = glm::mix(c, rock, smooth(m.rock_slope - m.rock_blend, m.rock_slope + m.rock_blend, slope_degrees));
    const float snow_w = smooth(m.snow_height - m.snow_blend, m.snow_height + m.snow_blend, height_fraction);
    return glm::mix(c, snow, snow_w);
}

std::uint32_t env_uint(const char* name, std::uint32_t fallback) {
    const char* e = std::getenv(name);
    if (e == nullptr || *e == 0) return fallback;
    return static_cast<std::uint32_t>(std::strtoul(e, nullptr, 10));
}

}  // namespace

glm::mat4 vegetation_instance_world(const vegetation::Instance& i) {
    // Columns: the rotated model axes (vegRotate of +X, +Y, +Z) times the scale.
    const float s = std::sin(i.yaw), c = std::cos(i.yaw);
    const glm::vec3 u = glm::normalize(glm::vec3(i.tilt_x, 1.0f, i.tilt_z));
    const glm::vec3 k(u.z, 0.0f, -u.x);
    const auto rotate = [&](const glm::vec3& v) {
        const glm::vec3 r(c * v.x + s * v.z, v.y, -s * v.x + c * v.z);
        return r * u.y + glm::cross(k, r) + k * (glm::dot(k, r) / (1.0f + u.y));
    };
    glm::mat4 m(1.0f);
    m[0] = glm::vec4(rotate(glm::vec3(1.0f, 0.0f, 0.0f)) * i.scale, 0.0f);
    m[1] = glm::vec4(rotate(glm::vec3(0.0f, 1.0f, 0.0f)) * i.scale, 0.0f);
    m[2] = glm::vec4(rotate(glm::vec3(0.0f, 0.0f, 1.0f)) * i.scale, 0.0f);
    m[3] = glm::vec4(i.position, 1.0f);
    return m;
}

RayTracedOutdoor::Budget RayTracedOutdoor::budget_from_environment() {
    Budget b;
    b.terrain_cells = std::min(env_uint("ENGINE_RT_TERRAIN_CELLS", b.terrain_cells), 2048u);
    b.vegetation_instances = std::min(env_uint("ENGINE_RT_VEGETATION", b.vegetation_instances), RayTracedScene::kMaxInstances);
    return b;
}

void RayTracedOutdoor::clear(rhi::Device& device) {
    if (blas_.valid()) device.destroy(blas_);
    if (vertices_.valid()) device.destroy(vertices_);
    if (indices_.valid()) device.destroy(indices_);
    if (albedo_.valid()) device.destroy(albedo_);
    blas_ = {};
    vertices_ = {};
    indices_ = {};
    albedo_ = {};
    vertex_count_ = index_count_ = 0;
    vegetation_.clear();
    sources_.clear();
    candidates_.clear();
    order_.clear();
    focus_.clear();
    static_focus_ = 0;
    moving_count_ = 0;
    gpu_bytes_ = 0;
}

bool RayTracedOutdoor::build_terrain(rhi::Device& device, const terrain::TerrainHeightfield& h, const glm::vec3& origin,
                                     const terrain::TerrainMaterial& material, std::uint32_t cells,
                                     rhi::TextureHandle white_srgb, rhi::TextureHandle white_linear) {
    ENGINE_PROFILE_FUNCTION();
    if (blas_.valid()) device.destroy(blas_);
    if (vertices_.valid()) device.destroy(vertices_);
    if (indices_.valid()) device.destroy(indices_);
    if (albedo_.valid()) device.destroy(albedo_);
    blas_ = {};
    vertices_ = indices_ = {};
    albedo_ = {};
    gpu_bytes_ = 0;
    if (!device.supports_ray_tracing() || cells == 0 || h.samples < 2 || h.size <= 0.0f) return false;
    const std::uint32_t n = std::min(cells, h.samples - 1);  // cells per side
    const std::uint32_t side = n + 1;
    const float cell = h.size / static_cast<float>(n);
    std::vector<MeshVertex> vertices(std::size_t{side} * side);
    for (std::uint32_t j = 0; j < side; ++j) {
        for (std::uint32_t i = 0; i < side; ++i) {
            const float x = static_cast<float>(i) * cell, z = static_cast<float>(j) * cell;
            MeshVertex& v = vertices[std::size_t{j} * side + i];
            v.position = glm::vec3(x, h.height_at(x, z), z);
            v.normal = h.normal_at(x, z);
            v.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
            v.uv = glm::vec2(x / h.size, z / h.size);
        }
    }
    // Cells split along (i, j) - (i + 1, j + 1); counter-clockwise seen from above (front faces up:
    // probes under the ground see back faces and turn off).
    std::vector<std::uint32_t> indices;
    indices.reserve(std::size_t{n} * n * 6);
    for (std::uint32_t j = 0; j < n; ++j) {
        for (std::uint32_t i = 0; i < n; ++i) {
            const std::uint32_t a = j * side + i, b = a + 1, c = a + side, d = c + 1;
            indices.insert(indices.end(), {a, d, b, a, c, d});
        }
    }
    const rhi::BufferUsage usage = rhi::BufferUsage::AccelerationStructureInput | rhi::BufferUsage::CopySrc |
                                   rhi::BufferUsage::Storage;
    rhi::BufferDesc vb;
    vb.size = vertices.size() * sizeof(MeshVertex);
    vb.usage = usage;
    vb.debug_name = "Ray traced terrain vertices";
    vertices_ = device.create_buffer(vb, vertices.data());
    rhi::BufferDesc ib;
    ib.size = indices.size() * sizeof(std::uint32_t);
    ib.usage = usage;
    ib.debug_name = "Ray traced terrain indices";
    indices_ = device.create_buffer(ib, indices.data());

    // Albedo over the whole terrain (the material build resamples it to the scene's albedo layer).
    constexpr std::uint32_t kAlbedo = 256;
    std::vector<std::uint32_t> texels(std::size_t{kAlbedo} * kAlbedo);
    const float range = std::max(h.max_height - h.min_height, 1e-3f);
    const float height = std::max(h.shape.height, range);
    for (std::uint32_t j = 0; j < kAlbedo; ++j) {
        for (std::uint32_t i = 0; i < kAlbedo; ++i) {
            const float x = (static_cast<float>(i) + 0.5f) / kAlbedo * h.size;
            const float z = (static_cast<float>(j) + 0.5f) / kAlbedo * h.size;
            const float y = h.height_at(x, z);
            const glm::vec3 nrm = h.normal_at(x, z);
            const float slope = glm::degrees(std::acos(std::clamp(nrm.y, -1.0f, 1.0f)));
            const float noise = 0.5f + 0.5f * std::sin(x * 0.071f + 1.7f * std::sin(z * 0.053f));
            const glm::vec3 a = terrain_albedo(material, y / height, y, slope, noise);
            texels[std::size_t{j} * kAlbedo + i] = std::uint32_t{to_srgb8(a.r)} | (std::uint32_t{to_srgb8(a.g)} << 8) |
                                                  (std::uint32_t{to_srgb8(a.b)} << 16) | 0xFF000000u;
        }
    }
    rhi::TextureDesc td;
    td.width = td.height = kAlbedo;
    td.format = rhi::Format::RGBA8Srgb;
    td.debug_name = "Ray traced terrain albedo";
    const rhi::TextureMipData mip{texels.data(), 0};
    albedo_ = device.create_texture(td, std::span(&mip, 1));
    if (!vertices_.valid() || !indices_.valid() || !albedo_.valid()) {
        ENGINE_LOG_WARN("Ray tracing scene: the terrain's buffers could not be created; rays do not see the terrain");
        clear(device);
        return false;
    }
    vertex_count_ = static_cast<std::uint32_t>(vertices.size());
    index_count_ = static_cast<std::uint32_t>(indices.size());
    origin_ = origin;
    cells_ = n;
    geometry_ = {};
    geometry_.first_index = 0;
    geometry_.index_count = index_count_;
    geometry_.material = 0;
    material_ = {};
    material_.base_color = albedo_;
    material_.emissive = white_srgb;
    material_.metallic_roughness = white_linear;
    material_.emissive_factor = glm::vec3(0.0f);
    blas_ = RayTracedScene::create_model_blas(device, vertices_, vertex_count_, indices_, std::span(&geometry_, 1),
                                              "Ray traced terrain");
    if (!blas_.valid()) {
        ENGINE_LOG_WARN("Ray tracing scene: the terrain's bottom-level structure could not be created");
        clear(device);
        return false;
    }
    rhi::CommandList& cmd = device.begin_immediate();
    cmd.build_bottom_level(blas_);
    if (!device.submit_immediate()) {
        ENGINE_LOG_WARN("Ray tracing scene: the terrain's bottom-level build failed");
        clear(device);
        return false;
    }
    gpu_bytes_ = vb.size + ib.size + std::uint64_t{kAlbedo} * kAlbedo * 4;
    ENGINE_LOG_INFO("Ray tracing scene: terrain {} x {} cells ({:.1f} m), {} triangles, {:.1f} MB of mesh and albedo "
                    "(and its bottom-level structure)",
                    n, n, cell, index_count_ / 3, static_cast<double>(gpu_bytes_) / (1024.0 * 1024.0));
    return true;
}

RayTracedScene::ModelView RayTracedOutdoor::terrain_view() const {
    RayTracedScene::ModelView v;
    if (!blas_.valid()) return v;
    v.vertex_buffer = vertices_;
    v.index_buffer = indices_;
    v.vertex_count = vertex_count_;
    v.index_count = index_count_;
    v.blas = blas_;
    v.geometries = std::span(&geometry_, 1);
    v.materials = std::span(&material_, 1);
    return v;
}

glm::mat4 RayTracedOutdoor::terrain_world() const { return glm::translate(glm::mat4(1.0f), origin_); }

void RayTracedOutdoor::select_vegetation(const RenderVegetation& veg,
                                         const std::function<std::uint32_t(RenderModelId)>& model_index,
                                         std::span<const Box> focus, std::uint32_t budget) {
    ENGINE_PROFILE_FUNCTION();
    vegetation_.clear();
    sources_.clear();
    candidates_.clear();
    order_.clear();
    focus_.clear();
    static_focus_ = 0;
    moving_count_ = 0;
    budget_ = budget;
    if (!veg.enabled || budget == 0) return;
    glm::vec3 centre(0.0f);
    std::size_t total = 0;
    for (const RenderVegetationLayer& layer : veg.layers) {
        if (!layer.instances || !layer.desc.casts_shadows) continue;  // small plants that cast no shadow are not traced
        for (const vegetation::Instance& i : *layer.instances) centre += i.position;
        total += layer.instances->size();
    }
    if (total == 0) return;
    centre_ = centre / static_cast<float>(total);
    candidates_.reserve(total);
    for (const RenderVegetationLayer& layer : veg.layers) {
        if (!layer.instances || !layer.desc.casts_shadows) continue;  // small plants that cast no shadow are not traced
        const std::uint32_t model = model_index(layer.model);
        if (model == ~0u) continue;
        sources_.push_back(layer.instances);
        for (const vegetation::Instance& i : *layer.instances) candidates_.push_back({i.position, model, &i});
    }
    // Storage for refocus (no allocation while the scene runs).
    order_.reserve(candidates_.size());
    focus_.reserve(focus.size() + kMaxMoving);
    focus_.assign(focus.begin(), focus.end());
    static_focus_ = focus_.size();
    vegetation_.reserve(std::min<std::size_t>(budget, candidates_.size()));
    choose(focus_, true);
}

void RayTracedOutdoor::choose(std::span<const Box> focus, bool log) {
    // Distance to the nearest focus box (0 inside one); without boxes, to the instances' centre.
    const auto distance = [&](const glm::vec3& p) {
        if (focus.empty()) return glm::length(p - centre_);
        float best = 3.4e38f;
        for (const Box& b : focus) best = std::min(best, glm::length(glm::max(glm::max(b.min - p, p - b.max), glm::vec3(0.0f))));
        return best;
    };
    order_.resize(candidates_.size());  // within the capacity reserved at the commit
    for (std::size_t i = 0; i < candidates_.size(); ++i) {
        order_[i] = {distance(candidates_[i].position), static_cast<std::uint32_t>(i)};
    }
    const std::size_t keep = std::min<std::size_t>(budget_, order_.size());
    if (keep < order_.size()) {
        std::nth_element(order_.begin(), order_.begin() + static_cast<std::ptrdiff_t>(keep), order_.end(),
                         [](const auto& a, const auto& b) { return a.first < b.first; });
    }
    vegetation_.clear();
    float farthest = 0.0f;
    for (std::size_t k = 0; k < keep; ++k) {
        const Candidate& c = candidates_[order_[k].second];
        vegetation_.push_back({c.model, vegetation_instance_world(*c.instance)});
        farthest = std::max(farthest, order_[k].first);
    }
    if (log) {
        ENGINE_LOG_INFO("Ray tracing scene: {} of {} vegetation instances traced (nearest to the probes first{})", keep,
                        candidates_.size(), keep > 0 ? std::format(", out to {:.0f} m", farthest) : std::string());
    }
}

bool RayTracedOutdoor::refocus(std::span<const Box> moving, float min_move) {
    if (candidates_.empty() || budget_ == 0) return false;
    const std::size_t n = std::min(moving.size(), kMaxMoving);
    bool moved = n != moving_count_;
    for (std::size_t i = 0; i < n && !moved; ++i) {
        const glm::vec3 size = moving[i].max - moving[i].min;
        const float threshold = std::max(min_move, 0.25f * std::min(size.x, size.z));
        const glm::vec3 c = 0.5f * (moving[i].min + moving[i].max);
        moved = glm::length(c - moving_centres_[i]) > threshold;
    }
    if (!moved) return false;
    ENGINE_PROFILE_SCOPE("Ray tracing scene: vegetation refocus");
    focus_.resize(static_focus_);
    for (std::size_t i = 0; i < n; ++i) {
        focus_.push_back(moving[i]);
        moving_centres_[i] = 0.5f * (moving[i].min + moving[i].max);
    }
    moving_count_ = n;
    const std::int64_t start = Clock::now_ns();
    choose(focus_, false);
    ++refocus_count_;
    ENGINE_LOG_DEBUG("Ray tracing scene: vegetation chosen again around the moving probes ({} of {} candidates, {:.2f} ms)",
                     vegetation_.size(), candidates_.size(), static_cast<double>(Clock::now_ns() - start) * 1e-6);
    return true;
}

}  // namespace engine
