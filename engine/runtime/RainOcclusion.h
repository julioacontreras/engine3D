#pragma once

// Rain occlusion (Phase 9; README "Weather"): a top-down map around the camera of the highest
// surface the rain falls on, so wet surfaces stay dry under roofs, bridges and overhangs. Built
// with downward physics raycasts on a grid that follows the camera (a few hundred rays a frame;
// the grid scrolls when the camera crosses a cell, and only the new cells are cast again), so
// only geometry with colliders shelters. The terrain never shelters (a height field has no
// overhangs; its own surface is open sky). Sloped hits are lowered by the slope across a cell,
// so a surface does not shelter itself. Outside the map, and where nothing was hit, everything
// is open. The renderer gets the heights as half floats in FrameData (pbr_lighting.slang
// rainExposure).
//
// Moving shelters: every body with a collider (not characters, triggers or debris) is tracked
// by its pose; when it moves, appears or goes away, the cells under its old and new footprint
// (the xz bounds of its shape) are marked stale and cast again, before unknown cells and within
// the same ray budget. A stale cell keeps its old height until its ray is cast (no flicker).

#include <cstdint>
#include <unordered_map>
#include <vector>

#include <glm/vec2.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/vec3.hpp>

#include <entt/entity/entity.hpp>

#include "rendering/RenderWorld.h"

namespace engine {

class Scene;
class ScenePhysics;

class RainOcclusion {
public:
    static constexpr std::uint32_t kSize = kRainOcclusionCells;
    static constexpr float kCell = 1.5f;           // m
    static constexpr float kAbove = 60.0f;         // rays start this far above the camera
    static constexpr float kDepth = 160.0f;        // and reach this far down
    static constexpr std::uint32_t kRaysPerFrame = 384;
    static constexpr float kOpen = -1e30f;         // no shelter

    // Casts up to `ray_budget` rays toward a grid centred on `camera`. `active` false (no
    // rain, no wetness) forgets the map without casting.
    void update(const Scene& scene, const ScenePhysics* physics, const glm::vec3& camera, bool active,
                std::uint32_t ray_budget = kRaysPerFrame);
    // The renderer's copy (half floats relative to the camera's height).
    void fill(RenderRainOcclusion& out) const;

    // For tests.
    bool active() const { return active_; }
    glm::ivec2 origin() const { return origin_; }        // first cell (cell coordinates)
    float height(std::uint32_t x, std::uint32_t z) const { return heights_[z * kSize + x]; }
    bool known(std::uint32_t x, std::uint32_t z) const { return known_[z * kSize + x] != 0; }
    std::uint32_t pending() const;                      // cells not cast yet
    std::uint32_t stale() const;                        // cells to cast again (a shelter moved)
    std::uint64_t rays_cast() const { return rays_; }
    std::uint64_t recasts() const { return recasts_; }  // rays cast for stale cells
    std::size_t tracked_bodies() const { return bodies_.size(); }

private:
    void reset(const glm::ivec2& origin);
    void scroll(const glm::ivec2& origin);
    // Moving shelters: marks the cells under bodies that moved, appeared or went away.
    void track_bodies(const Scene& scene, const ScenePhysics& physics);
    void mark_stale(const glm::vec4& footprint);  // xz min, xz max (world)

    struct Tracked {
        glm::vec3 position{0.0f};
        glm::quat rotation{1.0f, 0.0f, 0.0f, 0.0f};
        glm::vec4 footprint{0.0f};  // xz min, xz max
        std::uint32_t seen = 0;
    };

    bool active_ = false;
    glm::ivec2 origin_{0};
    float base_ = 0.0f;           // the camera's height at the last update
    std::uint32_t cursor_ = 0;    // next cell to look at for an unknown one
    std::uint32_t stale_cursor_ = 0;
    std::uint32_t generation_ = 0;
    std::uint64_t rays_ = 0;
    std::uint64_t recasts_ = 0;
    std::unordered_map<entt::entity, Tracked> bodies_;
    std::vector<std::uint8_t> stale_ = std::vector<std::uint8_t>(kSize * kSize, 0);
    std::vector<float> heights_ = std::vector<float>(kSize * kSize, kOpen);
    std::vector<std::uint8_t> known_ = std::vector<std::uint8_t>(kSize * kSize, 0);
    std::vector<float> scratch_;
    std::vector<std::uint8_t> scratch_known_;
};

}  // namespace engine
