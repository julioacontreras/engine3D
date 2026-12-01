#pragma once

#include <cstdint>

namespace engine {

// Handle to a model (glTF file) registered with the AssetManager. Plain index into the
// manager's slot table; valid while some component holds a reference (see AssetManager).
struct ModelHandle {
    static constexpr std::uint32_t kInvalid = ~0u;
    std::uint32_t index = kInvalid;

    bool valid() const { return index != kInvalid; }
    bool operator==(const ModelHandle&) const = default;
};

// Handle to an environment (equirectangular HDR + rotation) registered with the
// AssetManager. Indexes the same slot table as ModelHandle.
struct EnvironmentHandle {
    static constexpr std::uint32_t kInvalid = ~0u;
    std::uint32_t index = kInvalid;

    bool valid() const { return index != kInvalid; }
    bool operator==(const EnvironmentHandle&) const = default;
};

// Handle to a particle effect (a file in effects/ or "builtin:<name>") registered with the
// AssetManager. Indexes the same slot table as ModelHandle; the index is also the effect's
// id in SceneRenderAssets::effects.
struct EffectHandle {
    static constexpr std::uint32_t kInvalid = ~0u;
    std::uint32_t index = kInvalid;

    bool valid() const { return index != kInvalid; }
    bool operator==(const EffectHandle&) const = default;
};

// Handle to an animation state machine file (animations/*.json, Phase 8) registered with the
// AssetManager. Indexes the same slot table as ModelHandle.
struct AnimationGraphHandle {
    static constexpr std::uint32_t kInvalid = ~0u;
    std::uint32_t index = kInvalid;

    bool valid() const { return index != kInvalid; }
    bool operator==(const AnimationGraphHandle&) const = default;
};

}  // namespace engine
