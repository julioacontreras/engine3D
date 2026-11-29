#pragma once

// Debug visualization of the physics world as plain line segments in world space, for
// the renderer's debug overlay (the physics view, F3). No physics-library types: rendering
// can include this.
//
// Producer: ScenePhysics::collect_debug_lines (GameSession, when F3 has turned the
// physics view on). Consumer: the renderer draws each line from `from` to `to` in
// `color` (display sRGB RGBA, 8 bits per channel, packed as 0xAABBGGRR, the layout of
// ImGui's IM_COL32), after tonemapping. The list is rebuilt every frame into the same
// storage (no allocation in steady state).
//
// What is drawn, by priority (see DebugViewParams):
//   1. always and complete: triggers, characters, dynamic and kinematic bodies (spheres,
//      capsules and boxes as clean outlines, other shapes as triangle edges), collision
//      contacts of the last `contact_steps` steps, each character's ground normal and
//      contacts, and the scene queries (Lua physics.raycast / physics.sphere_cast) of the
//      last `query_frames` frames;
//   2. then, with what is left of the line budget: static bodies near the eye. Static
//      boxes, spheres, capsules and convex hulls are drawn whole within `static_radius`;
//      static triangle meshes (a level) only by their triangles within `static_radius`,
//      nearest first (approximately: see engine/physics/README.md), at most
//      `static_triangle_budget`, and (with `cull_static_to_view`) only those that face the
//      eye and lie in a cone around the view direction. Tiny triangles away from the eye
//      are left out. Their lines fade with distance.
// In the list, the static lines come first and the priority lines last, so they are
// drawn on top.
//
// Legend (also in DebugLineList::legend, for the renderer to show):
//   green          static: walkable mesh surface (normal within 50 degrees of up), and
//                  static boxes, spheres, capsules
//   grey           static: mesh wall or ceiling (steeper surfaces), static convex hulls
//   orange         dynamic body, awake           light red  dynamic/kinematic touching
//   blue           dynamic body, sleeping        magenta    kinematic body
//   yellow         trigger, empty                white      trigger with a non-trigger inside
//   cyan           character capsule             lime arrow character ground normal
//   red            contact point + normal (recent collisions, character contacts)
//   pink           scene query (raycast / sphere cast) up to its hit, with the hit normal;
//                  dim pink: a query that hit nothing

#include <cstdint>
#include <string_view>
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
inline constexpr std::uint32_t debug_color_with_alpha(std::uint32_t color, std::uint8_t a) {
    return (color & 0x00FFFFFFu) | (static_cast<std::uint32_t>(a) << 24);
}
inline constexpr std::uint8_t debug_color_alpha(std::uint32_t color) { return static_cast<std::uint8_t>(color >> 24); }

// Colors the physics view uses (the legend above). Static colors are given at full
// opacity; the lines of static triangle meshes fade with distance (alpha only).
namespace debug_colors {
inline constexpr std::uint32_t kStatic = debug_color(110, 205, 110);        // walkable
inline constexpr std::uint32_t kStaticSteep = debug_color(150, 155, 165);   // walls, ceilings, primitives
inline constexpr std::uint32_t kDynamic = debug_color(255, 150, 40);
inline constexpr std::uint32_t kSleeping = debug_color(100, 120, 230);
inline constexpr std::uint32_t kKinematic = debug_color(215, 80, 240);
inline constexpr std::uint32_t kTouching = debug_color(255, 95, 80);        // dynamic or kinematic in contact
inline constexpr std::uint32_t kTrigger = debug_color(255, 230, 40);
inline constexpr std::uint32_t kTriggerOccupied = debug_color(255, 255, 255);
inline constexpr std::uint32_t kCharacter = debug_color(50, 230, 245);
inline constexpr std::uint32_t kGroundNormal = debug_color(150, 255, 60);
inline constexpr std::uint32_t kContact = debug_color(255, 40, 40);
inline constexpr std::uint32_t kQueryHit = debug_color(255, 110, 200);
inline constexpr std::uint32_t kQueryMiss = debug_color(255, 110, 200, 110);
}  // namespace debug_colors

// One line per entry, for an on-screen legend (renderer: show under the physics label).
inline constexpr std::string_view kDebugLinesLegend =
    "green: static walkable/primitive   grey: static wall/ceiling\n"
    "orange: dynamic   blue: sleeping   magenta: kinematic   light red: touching\n"
    "yellow: trigger   white: occupied trigger   cyan: character   lime: ground normal\n"
    "red: contacts   pink: Lua raycasts (dim: miss)";

// Where the view looks and what to draw. Defaults suit a first-person camera.
struct DebugViewParams {
    glm::vec3 eye{0.0f};                     // camera position
    glm::vec3 forward{0.0f, 0.0f, -1.0f};    // camera view direction (normalized by the producer)
    float fov_y_radians = 1.2217305f;        // 70 degrees
    float aspect = 16.0f / 9.0f;             // the widest expected; the view cone covers the corners
    float static_radius = 10.0f;             // static shapes farther than this from the eye are left out
    std::uint32_t static_triangle_budget = 6000;  // static mesh triangles (3 lines each), nearest first
    bool cull_static_to_view = true;         // static mesh triangles: only front faces in the view cone
    std::uint32_t contact_steps = 60;        // collision contacts stay this many steps (1 s at 60 Hz)
    std::uint32_t query_frames = 30;         // scene queries stay this many frames
    std::uint32_t reserve_lines = 0;         // left free at the end of the list (the caller's own lines)
};

// What the last build drew (for the label and for tests).
struct DebugLineStats {
    std::uint32_t priority_lines = 0;      // triggers, characters, dynamic, kinematic, contacts, queries
    std::uint32_t priority_bodies = 0;     // triggers + dynamic + kinematic bodies + characters drawn
    std::uint32_t static_lines = 0;
    std::uint32_t static_triangles = 0;    // static mesh triangles drawn
    std::uint32_t static_triangles_over_budget = 0;  // selected (near, in view) but over the budget
    std::uint32_t contacts = 0;            // contact markers drawn
    std::uint32_t queries = 0;             // scene queries drawn
    float static_radius = 0.0f;            // the radius actually used (smaller if a level is very dense)
    float build_ms = 0.0f;                 // CPU time of the last build
};

struct DebugLineList {
    std::vector<DebugLine> lines;
    std::uint32_t max_lines = 200'000;  // lines beyond this are dropped (truncated = true)
    bool truncated = false;
    DebugLineStats stats;
    std::string_view legend = kDebugLinesLegend;  // static text: no allocation

    void clear() {
        lines.clear();
        truncated = false;
        stats = {};
    }
    void add(const glm::vec3& a, const glm::vec3& b, std::uint32_t color) {
        if (lines.size() >= max_lines) {
            truncated = true;
            return;
        }
        lines.push_back({a, b, color});
    }
    bool full() const { return lines.size() >= max_lines; }
    std::uint32_t size() const { return static_cast<std::uint32_t>(lines.size()); }
};

}  // namespace engine
