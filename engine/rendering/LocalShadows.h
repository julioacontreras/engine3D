#pragma once

// Shadows of point and spot lights (rendering README "Local light shadows"). Pure C++ and glm, no RHI:
// the per-frame plan (which lights get a shadow, which of their views are re-rendered this
// frame, the matrices) and the GPU data the lit shaders read. Unit tested
// (tests/rendering/LocalShadowsTests.cpp). The renderer side is RendererLocalShadows.cpp.
//
// Storage: one 2D-array depth texture of square layers ("local shadow layers"). A spot light
// takes one layer (a perspective view down its cone), a point light six (cube faces, each a
// 90-degree perspective view widened by a guard band so that the filter never reads past the
// face's edge). Layers are assigned per light and kept while the light keeps its shadow
// (stable: no re-render, no flicker).
//
// Budget: each frame the visible shadow-casting lights are ranked by importance (light
// radius over distance to the camera, a bonus for lights that already have a shadow so two
// similar lights do not swap), and the best ones that fit in the layers get a shadow, at most
// `max_lights`. A light that gains a shadow fades it in once all its views have been
// rendered; one that loses it fades out before its layers are released (a crossfade: during
// the fade both hold layers, so one more light than `max_lights` may be shadowed briefly).
//
// Caching: a view is re-rendered only when its content key changes: the light's placement
// and the casters inside the view (each caster contributes its key: identity, transform,
// and for skinned or moving casters a per-frame value). Static lights over static geometry
// render once. At most `views_per_frame` views render per frame (most important first; the
// rest wait a frame and keep their previous content).

#include <array>
#include <cstdint>
#include <span>

#include <glm/glm.hpp>

#include "rendering/DrawCulling.h"
#include "rendering/ShaderTypes.h"

namespace engine {

namespace gpu {

inline constexpr std::uint32_t kMaxLocalShadowLayers = 24;
inline constexpr std::uint32_t kMaxLocalShadowViewsPerFrame = 12;

// b6 of the lit shaders (shaders/include/local_shadows.slang).
struct LocalShadowData {
    glm::mat4 view_proj[kMaxLocalShadowLayers];  // as rendered (reverse Z perspective)
    // x shadow texel size in metres per metre of view depth, y near plane, zw unused
    glm::vec4 view_params[kMaxLocalShadowLayers];
    // Per FrameData light: x layers of faces 0..3 (8 bits each), y layers of faces 4..5 (bits
    // 0..15) | layer count << 16 (0 = no shadow, 1 spot, 6 point), z fade (float bits), w unused
    glm::uvec4 lights[kMaxLights];
    glm::vec4 params;  // x layer resolution, y 1 / resolution, z normal offset (texels), w on
};

// b2 of gpu_cull.slang (cullPhase1): the local shadow views rendered this frame.
struct LocalShadowCull {
    glm::vec4 planes[kMaxLocalShadowViewsPerFrame * 6];  // view v: planes[v * 6 + i]
    glm::vec4 spheres[kMaxLocalShadowViewsPerFrame];      // xyz light position, w range
    glm::uvec4 counts;                                     // x views, y first draw set
};

static_assert(sizeof(LocalShadowData) % 16 == 0);
static_assert(sizeof(LocalShadowCull) % 16 == 0);

}  // namespace gpu

// One shadow-casting point or spot light this frame.
struct LocalShadowLight {
    std::uint32_t id = 0;         // stable across frames (the light's entity)
    std::uint32_t gpu_index = 0;  // index in FrameData::lights
    bool spot = false;
    glm::vec3 position{0.0f};
    glm::vec3 direction{0.0f, 0.0f, -1.0f};  // spot: the direction the light travels
    float range = 10.0f;                     // > 0 (lights with infinite range get an effective one)
    float outer_cone = 0.785398f;            // spot: half angle (radians)
};

// One shadow caster this frame: world bounds and a key that changes whenever its shadow may
// change (identity, transform; a per-frame value while it animates).
struct LocalShadowCaster {
    glm::vec3 bounds_min{0.0f};
    glm::vec3 bounds_max{0.0f};
    std::uint64_t key = 0;
};

struct LocalShadowSettings {
    std::uint32_t max_lights = 8;        // lights with a shadow at once
    std::uint32_t layers = gpu::kMaxLocalShadowLayers;
    std::uint32_t views_per_frame = gpu::kMaxLocalShadowViewsPerFrame;
    std::uint32_t resolution = 1024;     // layer size (texels)
    std::uint32_t guard_texels = 3;      // cube faces: filter margin past 90 degrees
    bool cache = true;                   // false: every view re-renders every frame
    float fade_seconds = 0.25f;
    float keep_bonus = 1.3f;             // importance bonus of lights that have a shadow
};

// A view to render this frame.
struct LocalShadowView {
    std::uint32_t layer = 0;
    glm::mat4 view_proj{1.0f};
    FrustumPlanes planes{};
    glm::vec4 sphere{0.0f};  // light position, range
};

// Effective shadow range of a light with infinite range (0): where its intensity (candela)
// falls to a dim level, clamped to 4..60 m.
float local_shadow_range(float range, float intensity);

// The view-projection of a spot light (cone + guard) or of cube face `face` (+X -X +Y -Y +Z -Z)
// of a point light; `texel_per_depth` gets the texel size per metre of view depth.
glm::mat4 local_shadow_view_proj(const LocalShadowLight& light, std::uint32_t face, std::uint32_t resolution,
                                 std::uint32_t guard_texels, float& texel_per_depth, float& near_plane);

class LocalShadowPlanner {
public:
    static constexpr std::uint32_t kMaxSlots = gpu::kMaxLights;

    // Forgets every shadow (scene change, atlas recreated, settings that change all content).
    void reset();
    // Plans this frame. `lights`: shadow-casting point/spot lights (at most kMaxLights).
    // `camera_planes`/`camera_position`: the view. `dt`: seconds since the last frame.
    void plan(std::span<const LocalShadowLight> lights, const FrustumPlanes& camera_planes,
              const glm::vec3& camera_position, std::span<const LocalShadowCaster> casters,
              const LocalShadowSettings& settings, float dt);
    std::span<const LocalShadowView> views() const { return {views_.data(), view_count_}; }
    // The shader data for this frame (`light_count`: FrameData lights in use).
    void fill(gpu::LocalShadowData& out, float normal_offset_texels, bool enabled) const;

    // Statistics (overlay, tests).
    std::uint32_t shadowed_lights() const;  // lights with a shadow (fading included)
    std::uint32_t used_layers() const;

private:
    struct Slot {
        bool used = false;
        bool evicting = false;
        bool spot = false;
        std::uint32_t id = 0;
        std::uint32_t gpu_index = ~0u;  // this frame (~0u: the light is not in this frame's list)
        float importance = 0.0f;
        float fade = 0.0f;
        std::uint32_t layer_count = 0;
        std::array<std::uint8_t, 6> layers{};
        std::array<std::uint64_t, 6> key{};  // content key as rendered
        std::array<bool, 6> rendered{};
        std::array<glm::mat4, 6> view_proj{};
        std::array<float, 6> texel{};
        std::array<float, 6> near_plane{};
    };
    bool allocate_layers(Slot& s, std::uint32_t count, std::uint32_t layer_limit);
    void release(Slot& s);

    std::array<Slot, kMaxSlots> slots_{};
    std::array<bool, gpu::kMaxLocalShadowLayers> layer_used_{};
    std::array<LocalShadowView, gpu::kMaxLocalShadowViewsPerFrame> views_{};
    std::uint32_t view_count_ = 0;
    std::uint32_t resolution_ = 1024;
};

}  // namespace engine
