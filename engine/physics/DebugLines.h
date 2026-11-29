#pragma once

// Debug visualization of the physics world as plain line segments in world space, for
// the renderer's debug overlay. No physics-library types: rendering can include this.
//
// Producer: ScenePhysics::collect_debug_lines (GameSession, when F3 has turned the
// physics view on). Consumer: the renderer draws each line from `from` to `to` in
// `color` (display sRGB RGBA, 8 bits per channel, packed as 0xAABBGGRR, the layout of
// ImGui's IM_COL32), without depth test, after tonemapping. The list is rebuilt every
// frame into the same storage (no allocation in steady state).

#include <cstdint>
#include <vector>

#include <glm/glm.hpp>

namespace engine {

struct DebugLine {
    glm::vec3 from{0.0f};
    glm::vec3 to{0.0f};
    std::uint32_t color = 0xFFFFFFFFu;  // 0xAABBGGRR
};

inline constexpr std::uint32_t debug_color(std::uint8_t r, std::uint8_t g, std::uint8_t b, std::uint8_t a = 255) {
    return static_cast<std::uint32_t>(r) | (static_cast<std::uint32_t>(g) << 8) |
           (static_cast<std::uint32_t>(b) << 16) | (static_cast<std::uint32_t>(a) << 24);
}

// Colors the physics view uses, by kind of body.
namespace debug_colors {
inline constexpr std::uint32_t kStatic = debug_color(110, 200, 110);
inline constexpr std::uint32_t kDynamic = debug_color(255, 170, 50);
inline constexpr std::uint32_t kSleeping = debug_color(120, 120, 200);
inline constexpr std::uint32_t kKinematic = debug_color(200, 90, 230);
inline constexpr std::uint32_t kTrigger = debug_color(250, 240, 60);
inline constexpr std::uint32_t kCharacter = debug_color(60, 230, 240);
inline constexpr std::uint32_t kContact = debug_color(255, 40, 40);
}  // namespace debug_colors

struct DebugLineList {
    std::vector<DebugLine> lines;
    std::uint32_t max_lines = 200'000;  // lines beyond this are dropped (truncated = true)
    bool truncated = false;

    void clear() {
        lines.clear();
        truncated = false;
    }
    void add(const glm::vec3& a, const glm::vec3& b, std::uint32_t color) {
        if (lines.size() >= max_lines) {
            truncated = true;
            return;
        }
        lines.push_back({a, b, color});
    }
    bool full() const { return lines.size() >= max_lines; }
};

}  // namespace engine
