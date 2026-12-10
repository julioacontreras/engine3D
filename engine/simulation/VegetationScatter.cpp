#include "simulation/VegetationScatter.h"

#include <algorithm>
#include <cmath>

#include "simulation/TerrainHeightfield.h"

namespace engine::vegetation {
namespace {

float smoothstep(float a, float b, float x) {
    const float t = std::clamp((x - a) / (b - a), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

std::uint32_t hash(std::uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

std::uint32_t hash3(std::uint32_t a, std::uint32_t b, std::uint32_t c) {
    return hash(a * 0x8da6b343u ^ hash(b * 0xd8163841u ^ hash(c + 0x9e3779b9u)));
}

float unit(std::uint32_t h) { return static_cast<float>(h >> 8) * (1.0f / 16777216.0f); }

// Smooth value noise in [0, 1] (groves and clearings).
float grove_noise(float x, float y, std::uint32_t seed) {
    const float fx = std::floor(x), fy = std::floor(y);
    const auto ix = static_cast<std::uint32_t>(static_cast<std::int32_t>(fx));
    const auto iy = static_cast<std::uint32_t>(static_cast<std::int32_t>(fy));
    auto s = [](float t) { return t * t * (3.0f - 2.0f * t); };
    const float tx = s(x - fx), ty = s(y - fy);
    const float a = unit(hash3(ix, iy, seed)), b = unit(hash3(ix + 1, iy, seed));
    const float c = unit(hash3(ix, iy + 1, seed)), d = unit(hash3(ix + 1, iy + 1, seed));
    const float top = a + (b - a) * tx, bottom = c + (d - c) * tx;
    return top + (bottom - top) * ty;
}

}  // namespace

std::uint32_t surface_from_name(std::string_view name) {
    if (name == "grass") return kGrass;
    if (name == "dirt") return kDirt;
    if (name == "rock") return kRock;
    if (name == "snow") return kSnow;
    return 0;
}

const char* surface_name(std::uint32_t bit) {
    switch (bit) {
        case kGrass: return "grass";
        case kDirt: return "dirt";
        case kRock: return "rock";
        case kSnow: return "snow";
        default: return "?";
    }
}

float SurfaceWeights::of(std::uint32_t mask) const {
    float s = 0.0f;
    if (mask & kGrass) s += grass;
    if (mask & kDirt) s += dirt;
    if (mask & kRock) s += rock;
    if (mask & kSnow) s += snow;
    return s;
}

SurfaceWeights surface_weights(const terrain::TerrainMaterial& m, float h, const glm::vec3& normal, float min_height,
                               float max_height, float vertical_scale) {
    // shaders/terrain.slang (terrainLayerWeights) with its noise terms at 0 and the large-scale
    // occlusion at 1; TerrainRenderer::prepare packs the same uniforms.
    const float height = std::max(vertical_scale, 1.0f);
    const float slope_cos = normal.y;
    const float h01 = std::clamp((h - min_height) / std::max(max_height - min_height, 1.0f), 0.0f, 1.0f);
    const float rock_angle = glm::radians(std::clamp(m.rock_slope, 5.0f, 85.0f));
    const float rock_blend = std::sin(rock_angle) * glm::radians(std::clamp(m.rock_blend, 0.5f, 30.0f)) * 0.5f;
    const float rock_cos = std::cos(rock_angle) + 0.1f * smoothstep(0.5f, 0.9f, h01);
    const float rock = 1.0f - smoothstep(rock_cos - rock_blend, rock_cos + rock_blend, slope_cos);
    const float snow_line = m.snow_height * height;
    const float snow_width = std::max(m.snow_blend * height, 0.5f);
    const float snow = smoothstep(snow_line - snow_width, snow_line + snow_width, h) * smoothstep(0.62f, 0.8f, slope_cos);
    const float amount = std::clamp(m.dirt_amount, 0.0f, 1.0f);
    float dirt = smoothstep(1.0f - amount, 1.25f - amount, 0.5f);
    dirt = std::max(dirt, (1.0f - smoothstep(rock_cos + 0.01f, rock_cos + 0.05f, slope_cos)) * 0.55f);
    if (m.beach_height > 0.0f) dirt = std::max(dirt, 1.0f - smoothstep(m.beach_height - 0.8f, m.beach_height + 0.8f, h));
    SurfaceWeights w;
    w.snow = snow;
    w.rock = rock * (1.0f - snow);
    w.dirt = dirt * (1.0f - w.snow - w.rock);
    w.grass = 1.0f - w.dirt - w.rock - w.snow;
    return w;
}

bool layer_allows(const ModelLayer& layer, const Site& site, const WaterLine& water) {
    const float slope = glm::degrees(std::acos(std::clamp(site.normal.y, -1.0f, 1.0f)));
    if (slope < layer.slope.x || slope > layer.slope.y) return false;
    if (site.height < layer.height.x || site.height > layer.height.y) return false;
    if (water.has_sea && site.world_height < water.sea_level + layer.water_margin) return false;
    if (water.beach_height > 0.0f && site.height < water.beach_height + layer.water_margin) return false;
    // The allowed layers must cover most of the ground there.
    return site.surfaces.of(layer.surfaces) >= 0.5f;
}

float cell_size(const ModelLayer& layer) {
    if (layer.spacing > 0.0f) return std::max(layer.spacing, 0.25f);
    if (layer.density <= 0.0f) return 0.0f;
    return std::max(1.0f / std::sqrt(layer.density), 0.25f);
}

LayerResult scatter_layer(const ScatterInput& in, const ModelLayer& layer, std::uint32_t layer_index) {
    LayerResult r;
    const terrain::TerrainHeightfield* t = in.heights;
    const float cluster = std::clamp(layer.cluster, 0.0f, 1.0f);
    float c = cell_size(layer);
    if (t == nullptr || c <= 0.0f || layer.density <= 0.0f) return r;
    // Groves need room above the mean density: with clustering, candidates are 1 + cluster times
    // denser (keep <= 1 / (1 + cluster)), so a grove can hold up to (1 + cluster) x the density.
    if (layer.spacing <= 0.0f && cluster > 0.0f) c = std::max(c / std::sqrt(1.0f + cluster), 0.25f);
    const auto cells = static_cast<std::uint32_t>(std::ceil(t->size / c));
    const float keep = std::min(layer.density * c * c, 1.0f);
    const float cluster_size = std::max(layer.cluster_size, 1.0f);
    const std::uint32_t seed = hash3(in.seed, layer.seed, layer_index + 1u);
    const float vertical_scale = t->shape.height;
    const float align = std::clamp(layer.align, 0.0f, 1.0f);
    const float scale_lo = std::min(layer.scale.x, layer.scale.y), scale_hi = std::max(layer.scale.x, layer.scale.y);
    // A rough reservation: the share of cells kept before the rules.
    r.instances.reserve(std::min<std::size_t>(static_cast<std::size_t>(static_cast<double>(cells) * cells * keep * 0.6) + 16,
                                              kMaxInstancesPerLayer));
    for (std::uint32_t j = 0; j < cells; ++j) {
        for (std::uint32_t i = 0; i < cells; ++i) {
            ++r.candidates;
            const std::uint32_t h0 = hash3(i, j, seed);
            const float x = (static_cast<float>(i) + 0.1f + 0.8f * unit(hash(h0 ^ 0x1u))) * c;
            const float z = (static_cast<float>(j) + 0.1f + 0.8f * unit(hash(h0 ^ 0x2u))) * c;
            if (x > t->size || z > t->size) continue;
            float p = keep;
            if (cluster > 0.0f) {
                const float g = grove_noise(x / cluster_size, z / cluster_size, seed ^ 0x5bd1e995u) * 0.7f +
                                grove_noise(x / (cluster_size * 0.37f), z / (cluster_size * 0.37f), seed ^ 0x27d4eb2fu) * 0.3f;
                p *= 1.0f + cluster * (2.0f * smoothstep(0.32f, 0.68f, g) - 1.0f);
            }
            if (unit(h0) >= p) continue;
            if (t->hole_at(x, z)) continue;  // terrain holes: no ground
            Site s;
            s.height = t->height_at(x, z);
            s.world_height = in.origin.y + s.height;
            s.normal = t->normal_at(x, z);
            s.surfaces = surface_weights(in.material, s.height, s.normal, t->min_height, t->max_height, vertical_scale);
            if (!layer_allows(layer, s, in.water)) continue;
            if (r.instances.size() >= kMaxInstancesPerLayer) {
                r.truncated = true;
                continue;
            }
            Instance inst;
            inst.scale = scale_lo + (scale_hi - scale_lo) * unit(hash(h0 ^ 0x3u));
            inst.yaw = unit(hash(h0 ^ 0x4u)) * 6.2831853f;
            const glm::vec3 up = glm::normalize(glm::mix(glm::vec3(0.0f, 1.0f, 0.0f), s.normal, align));
            inst.tilt_x = up.x / std::max(up.y, 0.2f);
            inst.tilt_z = up.z / std::max(up.y, 0.2f);
            inst.position = in.origin + glm::vec3(x, s.height - layer.sink * inst.scale, z);
            inst.seed = hash(h0 ^ 0x5u);
            r.instances.push_back(inst);
        }
    }
    return r;
}

}  // namespace engine::vegetation
