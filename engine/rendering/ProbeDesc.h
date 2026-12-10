#pragma once

// Light probes (Phase 10a): what a scene asks for. Plain data shared by the scene format
// (ecs/Components.h, scene/SceneJson.cpp), the session, Lua and the renderer; no GPU types.
// See docs/scene-format.md "light_probes" and "reflection_probe", and engine/rendering/README.md
// "Light probes".

#include <cstdint>
#include <string>

#include <glm/glm.hpp>

namespace engine::probes {

inline constexpr std::uint32_t kMaxProbes = 16384;           // probes in one volume
inline constexpr std::uint32_t kMinRaysPerProbe = 32;
inline constexpr std::uint32_t kMaxRaysPerProbe = 256;
inline constexpr std::uint32_t kMaxReflectionProbes = 8;     // per scene (the lit passes loop over them)
inline constexpr std::uint32_t kMaxProbeVolumes = 4;         // irradiance volumes per scene (gpu::kMaxProbeVolumes)

// An irradiance probe volume (DDGI): a grid of probes, each with octahedral irradiance and
// distance moments, updated on the GPU by ray tracing a budget of probes every frame.
struct LightProbeVolumeDesc {
    // Box covered by the grid, centred on the entity (metres). A zero size = automatic: the
    // bounds of the scene's static geometry (meshes without a moving body or animator).
    glm::vec3 size{0.0f};
    glm::vec3 spacing{1.5f};          // metres between probes (grown when max_probes would be passed)
    std::uint32_t max_probes = 8192;  // at most this many probes (1 .. kMaxProbes)
    std::uint32_t rays_per_probe = 128;   // per update, multiple of 32 (32 .. 256)
    std::uint32_t probes_per_frame = 0;   // update budget; 0 = automatic (README "Light probes")
    float hysteresis = 0.95f;   // weight of the previous value per update (0 .. 0.995)
    float intensity = 1.0f;     // multiplies the probes' indirect light
    float bias = 0.3f;          // self-shadow bias, a fraction of the spacing (light leaks vs. shadows)
    float bounce = 1.0f;        // light that bounces more than once (0 = one bounce only)
    bool relocate = true;       // move probes out of walls and away from close surfaces
    bool classify = true;       // turn off probes stuck inside geometry
    // Where volumes overlap the higher priority wins, then the smaller volume (README "Light probes",
    // "Several volumes").
    std::int32_t priority = 0;
    // A volume that moves (README "Light probes", "Volumes that follow"): "" stays where the entity
    // is at the commit; "camera" follows the camera; any other value is the name of the entity it
    // follows. The grid keeps its size and spacing and scrolls over the world in whole cells: probes
    // that stay inside keep what they learned, the layers that enter are traced first. A following
    // volume needs a size (zero = kFollowDefaultSize) and is never baked.
    std::string follow;
    friend bool operator==(const LightProbeVolumeDesc&, const LightProbeVolumeDesc&) = default;
};

inline constexpr float kFollowDefaultSize[3] = {48.0f, 16.0f, 48.0f};  // metres, a following volume without a size
inline bool follows_camera(const LightProbeVolumeDesc& d) { return d.follow == "camera"; }

// A local reflection probe: a cubemap captured at the entity's position, projected onto its
// box (parallax correction) for surfaces inside the box.
struct ReflectionProbeDesc {
    glm::vec3 size{10.0f};   // box (projection and influence), centred on the entity, world axes
    float fade = 1.0f;       // metres inside the box over which its influence fades in
    std::int32_t priority = 0;  // higher wins where boxes overlap (then the smaller box)
    float intensity = 1.0f;
    bool parallax = true;    // box projection (false: an infinitely distant cubemap)
    friend bool operator==(const ReflectionProbeDesc&, const ReflectionProbeDesc&) = default;
};

// Run-time control of the scene's probes (session state, changed by Lua light_probes.* and
// reflection_probe.*; the renderer reads it every frame).
struct ProbeControl {
    bool enabled = true;          // false: the volume is neither updated nor sampled (sky only)
    float intensity = 1.0f;       // multiplies the volume's own intensity
    float update_rate = 1.0f;     // multiplies the update budget (0 = frozen, up to 4)
    std::uint32_t relight_serial = 0;   // light_probes.update(): every probe relearns fast
    std::uint32_t capture_serial = 0;   // reflection_probe.update(): recapture every probe
    // reflection_probe.update(entity): recapture one probe (the serial of each probe, by the
    // order the probes were handed to the renderer).
    std::uint32_t probe_capture_serial[kMaxReflectionProbes] = {};
    // Static geometry changed during play (Phase 11: a static destructible broke and its pieces
    // are dynamic bodies now). Bump `changed_serial` with the changed region (world box): the
    // renderer recaptures the reflection probes whose box overlaps it and lets the irradiance
    // volume relearn (one sweep without hysteresis) when the region is inside it. A baked
    // (frozen) volume keeps its bake. Optional: without it probes keep the old lighting until
    // something else refreshes them.
    std::uint32_t changed_serial = 0;
    glm::vec3 changed_min{0.0f};
    glm::vec3 changed_max{0.0f};
    // Volumes that follow an entity (LightProbeVolumeDesc::follow): its world position this frame,
    // by the volume's place among the scene's volumes (file order); w 1 = set. The session writes it
    // every frame; a volume without one stays where it is.
    glm::vec4 follow_target[kMaxProbeVolumes] = {};
};

}  // namespace engine::probes
