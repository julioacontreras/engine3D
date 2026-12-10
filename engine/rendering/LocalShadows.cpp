#include "rendering/LocalShadows.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include <glm/gtc/matrix_transform.hpp>

#include "rendering/Camera.h"

namespace engine {
namespace {

std::uint64_t mix64(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

std::uint64_t float_bits(float v) {
    std::uint32_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

bool sphere_visible(const FrustumPlanes& planes, const glm::vec3& c, float r) {
    for (const glm::vec4& p : planes) {
        if (glm::dot(glm::vec3(p), c) + p.w < -r) return false;
    }
    return true;
}

bool box_touches_sphere(const glm::vec3& bmin, const glm::vec3& bmax, const glm::vec3& c, float r) {
    const glm::vec3 d = glm::max(glm::max(bmin - c, c - bmax), glm::vec3(0.0f));
    return glm::dot(d, d) <= r * r;
}

// Cube face directions and up vectors (+X -X +Y -Y +Z -Z). The shader picks the face by the
// major axis of (point - light) with the same order.
constexpr std::array<glm::vec3, 6> kFaceDir = {glm::vec3(1, 0, 0),  glm::vec3(-1, 0, 0), glm::vec3(0, 1, 0),
                                               glm::vec3(0, -1, 0), glm::vec3(0, 0, 1),  glm::vec3(0, 0, -1)};
constexpr std::array<glm::vec3, 6> kFaceUp = {glm::vec3(0, 1, 0), glm::vec3(0, 1, 0),  glm::vec3(0, 0, -1),
                                              glm::vec3(0, 0, 1), glm::vec3(0, 1, 0), glm::vec3(0, 1, 0)};

}  // namespace

float local_shadow_range(float range, float intensity) {
    if (range > 0.0f) return range;
    // Where the inverse-square falloff of `intensity` candela drops to 0.05 cd/m^2-ish.
    return std::clamp(std::sqrt(std::max(intensity, 0.0f) / 0.05f), 4.0f, 60.0f);
}

glm::mat4 local_shadow_view_proj(const LocalShadowLight& light, std::uint32_t face, std::uint32_t resolution,
                                 std::uint32_t guard_texels, float& texel_per_depth, float& near_plane) {
    const float res = static_cast<float>(std::max(resolution, 16u));
    const float guard = std::min(static_cast<float>(guard_texels), res * 0.25f);
    near_plane = std::clamp(light.range * 0.01f, 0.05f, 0.25f);
    const float far_plane = std::max(light.range, near_plane * 2.0f);
    glm::vec3 dir, up;
    float tan_half = 1.0f;
    if (light.spot) {
        dir = glm::length(light.direction) > 1e-6f ? glm::normalize(light.direction) : glm::vec3(0, 0, -1);
        up = std::abs(dir.y) > 0.99f ? glm::vec3(0, 0, 1) : glm::vec3(0, 1, 0);
        // The cone plus a little margin; very wide spots are capped at 170 degrees.
        const float half = std::clamp(light.outer_cone + glm::radians(2.0f), glm::radians(5.0f), glm::radians(85.0f));
        tan_half = std::tan(half);
    } else {
        dir = kFaceDir[face % 6];
        up = kFaceUp[face % 6];
    }
    // Guard band: the 90-degree face (or the cone) maps to the layer minus `guard` texels on
    // each side, so the 5x5 filter and the normal offset stay inside the layer.
    tan_half *= res / (res - 2.0f * guard);
    texel_per_depth = 2.0f * tan_half / res;
    const glm::mat4 view = glm::lookAt(light.position, light.position + dir, up);
    const glm::mat4 proj = perspective_reverse_z(2.0f * std::atan(tan_half), 1.0f, near_plane, far_plane);
    return proj * view;
}

void LocalShadowPlanner::reset() {
    slots_ = {};
    layer_used_ = {};
    view_count_ = 0;
}

bool LocalShadowPlanner::allocate_layers(Slot& s, std::uint32_t count, std::uint32_t layer_limit) {
    std::uint32_t found = 0;
    std::array<std::uint8_t, 6> layers{};
    for (std::uint32_t l = 0; l < layer_limit && found < count; ++l) {
        if (!layer_used_[l]) layers[found++] = static_cast<std::uint8_t>(l);
    }
    if (found < count) return false;
    for (std::uint32_t i = 0; i < count; ++i) layer_used_[layers[i]] = true;
    s.layers = layers;
    s.layer_count = count;
    return true;
}

void LocalShadowPlanner::release(Slot& s) {
    for (std::uint32_t i = 0; i < s.layer_count; ++i) layer_used_[s.layers[i]] = false;
    s = Slot{};
}

void LocalShadowPlanner::plan(std::span<const LocalShadowLight> lights, const FrustumPlanes& camera_planes,
                              const glm::vec3& camera_position, std::span<const LocalShadowCaster> casters,
                              const LocalShadowSettings& settings, float dt) {
    view_count_ = 0;
    if (settings.resolution != resolution_) {
        reset();
        resolution_ = settings.resolution;
    }
    const std::uint32_t layer_limit = std::min(settings.layers, gpu::kMaxLocalShadowLayers);
    const std::size_t light_count = std::min<std::size_t>(lights.size(), gpu::kMaxLights);
    for (Slot& s : slots_) s.gpu_index = ~0u;

    // Importance of each visible light; existing slots are matched by id (and type).
    struct Candidate {
        std::uint32_t light = 0;
        float importance = 0.0f;
        std::int32_t slot = -1;
    };
    std::array<Candidate, gpu::kMaxLights> cand{};
    std::uint32_t cand_count = 0;
    for (std::uint32_t i = 0; i < light_count; ++i) {
        const LocalShadowLight& l = lights[i];
        std::int32_t slot = -1;
        for (std::uint32_t k = 0; k < kMaxSlots; ++k) {
            if (slots_[k].used && slots_[k].id == l.id) slot = static_cast<std::int32_t>(k);
        }
        if (slot >= 0 && slots_[static_cast<std::size_t>(slot)].spot != l.spot) {
            release(slots_[static_cast<std::size_t>(slot)]);  // changed type: new layers
            slot = -1;
        }
        if (slot >= 0) slots_[static_cast<std::size_t>(slot)].gpu_index = i;
        if (!sphere_visible(camera_planes, l.position, l.range)) continue;
        const float dist = glm::length(l.position - camera_position);
        float importance = l.range / std::max(dist, 0.1f);
        if (slot >= 0 && !slots_[static_cast<std::size_t>(slot)].evicting) importance *= settings.keep_bonus;
        cand[cand_count++] = {i, importance, slot};
    }
    std::sort(cand.begin(), cand.begin() + cand_count, [](const Candidate& a, const Candidate& b) {
        return a.importance != b.importance ? a.importance > b.importance : a.light < b.light;
    });

    // The best lights that fit in the light and layer budgets.
    std::array<bool, gpu::kMaxLights> selected{};
    std::uint32_t chosen = 0, layers_needed = 0;
    for (std::uint32_t c = 0; c < cand_count; ++c) {
        const std::uint32_t need = lights[cand[c].light].spot ? 1u : 6u;
        if (chosen >= settings.max_lights || layers_needed + need > layer_limit) continue;
        selected[cand[c].light] = true;
        ++chosen;
        layers_needed += need;
    }
    // Lights gone from the list lose their shadow at once; unselected ones fade out.
    for (Slot& s : slots_) {
        if (!s.used) continue;
        if (s.gpu_index == ~0u) {
            release(s);
        } else {
            s.evicting = !selected[s.gpu_index];
        }
    }
    for (std::uint32_t c = 0; c < cand_count; ++c) {
        const std::uint32_t i = cand[c].light;
        if (!selected[i]) continue;
        bool has = false;
        for (Slot& s : slots_) {
            if (s.used && s.gpu_index == i) {
                s.importance = cand[c].importance;
                has = true;
            }
        }
        if (has) continue;
        for (Slot& s : slots_) {
            if (s.used) continue;
            // No free layers (fading lights still hold theirs): unshadowed until they do.
            if (!allocate_layers(s, lights[i].spot ? 1u : 6u, layer_limit)) break;
            s.used = true;
            s.spot = lights[i].spot;
            s.id = lights[i].id;
            s.gpu_index = i;
            s.importance = cand[c].importance;
            s.fade = settings.fade_seconds > 0.0f ? 0.0f : 1.0f;
            break;
        }
    }

    // Content keys of every view; the dirty ones compete for this frame's render budget.
    struct Dirty {
        std::uint32_t slot = 0, face = 0;
        float priority = 0.0f;
        std::uint64_t key = 0;
        glm::mat4 view_proj{1.0f};
        float texel = 0.0f, near_plane = 0.0f;
    };
    std::array<Dirty, kMaxSlots * 6> dirty{};
    std::uint32_t dirty_count = 0;
    for (std::uint32_t k = 0; k < kMaxSlots; ++k) {
        Slot& s = slots_[k];
        if (!s.used || s.evicting || s.gpu_index == ~0u) continue;
        const LocalShadowLight& l = lights[s.gpu_index];
        std::uint64_t light_key = mix64(float_bits(l.position.x)) ^ mix64(float_bits(l.position.y) << 1) ^
                                  mix64(float_bits(l.position.z) << 2) ^ mix64(float_bits(l.range) << 3) ^
                                  mix64(std::uint64_t{resolution_} << 40);
        if (l.spot) {
            light_key ^= mix64(float_bits(l.direction.x) << 4) ^ mix64(float_bits(l.direction.y) << 5) ^
                         mix64(float_bits(l.direction.z) << 6) ^ mix64(float_bits(l.outer_cone) << 7);
        }
        for (std::uint32_t f = 0; f < s.layer_count; ++f) {
            Dirty d;
            d.slot = k;
            d.face = f;
            d.view_proj = local_shadow_view_proj(l, f, resolution_, settings.guard_texels, d.texel, d.near_plane);
            const FrustumPlanes planes = frustum_planes(d.view_proj);
            std::uint64_t sum = 0, x = 0;
            for (const LocalShadowCaster& c : casters) {
                if (!box_touches_sphere(c.bounds_min, c.bounds_max, l.position, l.range)) continue;
                if (!box_visible(planes, c.bounds_min, c.bounds_max)) continue;
                const std::uint64_t h = mix64(c.key);
                sum += h;  // order independent
                x ^= h * 0x2545F4914F6CDD1Dull;
            }
            d.key = mix64(light_key ^ (std::uint64_t{f} << 56)) ^ mix64(sum) ^ (x << 1);
            const bool stale = !s.rendered[f] || !settings.cache || d.key != s.key[f];
            if (!stale) continue;
            // Views never rendered first (their light cannot show a shadow yet), then importance.
            d.priority = s.importance + (s.rendered[f] ? 0.0f : 1e6f);
            dirty[dirty_count++] = d;
        }
    }
    std::sort(dirty.begin(), dirty.begin() + dirty_count, [](const Dirty& a, const Dirty& b) {
        if (a.priority != b.priority) return a.priority > b.priority;
        return a.slot != b.slot ? a.slot < b.slot : a.face < b.face;
    });
    const std::uint32_t budget = std::min(settings.views_per_frame, gpu::kMaxLocalShadowViewsPerFrame);
    for (std::uint32_t i = 0; i < dirty_count && view_count_ < budget; ++i) {
        const Dirty& d = dirty[i];
        Slot& s = slots_[d.slot];
        const LocalShadowLight& l = lights[s.gpu_index];
        s.rendered[d.face] = true;
        s.key[d.face] = d.key;
        s.view_proj[d.face] = d.view_proj;
        s.texel[d.face] = d.texel;
        s.near_plane[d.face] = d.near_plane;
        LocalShadowView& v = views_[view_count_++];
        v.layer = s.layers[d.face];
        v.view_proj = d.view_proj;
        v.planes = frustum_planes(d.view_proj);
        v.sphere = glm::vec4(l.position, l.range);
    }

    // Fades: in once every view of the light has been rendered, out before release.
    const float step = settings.fade_seconds > 0.0f ? std::max(dt, 0.0f) / settings.fade_seconds : 1.0f;
    for (Slot& s : slots_) {
        if (!s.used) continue;
        if (s.evicting) {
            s.fade -= step;
            if (s.fade <= 0.0f) release(s);
            continue;
        }
        bool complete = true;
        for (std::uint32_t f = 0; f < s.layer_count; ++f) complete = complete && s.rendered[f];
        if (complete) s.fade = std::min(1.0f, s.fade + step);
    }
}

void LocalShadowPlanner::fill(gpu::LocalShadowData& out, float normal_offset_texels, bool enabled) const {
    const float res = static_cast<float>(resolution_);
    out.params = glm::vec4(res, 1.0f / res, normal_offset_texels, enabled ? 1.0f : 0.0f);
    for (glm::uvec4& l : out.lights) l = glm::uvec4(0u);
    for (const Slot& s : slots_) {
        if (!s.used) continue;
        bool complete = true;
        for (std::uint32_t f = 0; f < s.layer_count; ++f) {
            if (!s.rendered[f]) {
                complete = false;
                continue;
            }
            out.view_proj[s.layers[f]] = s.view_proj[f];
            out.view_params[s.layers[f]] = glm::vec4(s.texel[f], s.near_plane[f], 0.0f, 0.0f);
        }
        if (!complete || s.gpu_index >= gpu::kMaxLights || s.fade <= 0.0f || !enabled) continue;
        glm::uvec4 packed(0u);
        for (std::uint32_t f = 0; f < s.layer_count; ++f) {
            if (f < 4) {
                packed.x |= std::uint32_t{s.layers[f]} << (8 * f);
            } else {
                packed.y |= std::uint32_t{s.layers[f]} << (8 * (f - 4));
            }
        }
        packed.y |= s.layer_count << 16;
        std::memcpy(&packed.z, &s.fade, sizeof(float));
        out.lights[s.gpu_index] = packed;
    }
}

std::uint32_t LocalShadowPlanner::shadowed_lights() const {
    std::uint32_t n = 0;
    for (const Slot& s : slots_) n += s.used ? 1u : 0u;
    return n;
}

std::uint32_t LocalShadowPlanner::used_layers() const {
    std::uint32_t n = 0;
    for (const bool u : layer_used_) n += u ? 1u : 0u;
    return n;
}

}  // namespace engine
