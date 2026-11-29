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

}  // namespace engine
