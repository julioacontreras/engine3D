#pragma once

// The running scene's particle fluid (Phase 9d): the bridge between the scene (the `fluid`
// component, physics bodies, the terrain) and the fluid's controller and renderer. GameSession
// owns one.
//
//   start()           the scene's `fluid` component (the first in file order) starts the
//                     controller at the entity's world position
//   fixed_step()      once per fixed step, before the physics step: with Buoyancy::Volume, lift
//                     and drag from the water each dynamic body displaces (FluidBuoyancy.h, the
//                     GPU's occupancy a few frames old, the body's pose now); the momentum the
//                     water gave dynamic bodies (the renderer's feedback) goes to them as
//                     impulses; then the controller's emitters
//   water()           the water's surface for floating bodies (ScenePhysics::set_water): height
//                     and mean velocity per column, from the GPU's columns a few frames old
//   fill()            once per frame: the controller's queued work, the collision shapes of the
//                     physics bodies (and characters) that reach into the domain
//   asset()           what the renderer needs at the scene commit (description, origin, the
//                     ground under the domain from the terrain's heights)
//
// No allocation per frame: the shape list keeps its capacity (kMaxShapes).

#include <cstdint>
#include <memory>
#include <vector>

#include <entt/entity/fwd.hpp>
#include <glm/glm.hpp>

#include <glm/gtc/quaternion.hpp>

#include "rendering/RenderWorld.h"
#include "simulation/FluidBuoyancy.h"
#include "simulation/FluidController.h"

namespace engine {

class Scene;
class ScenePhysics;
namespace terrain {
struct TerrainHeightfield;
}

class SceneFluid {
public:
    void start(const Scene& scene);
    void stop() { controller_.stop(); }
    bool active() const { return controller_.active(); }
    fluid::FluidController* controller() { return controller_.active() ? &controller_ : nullptr; }
    // Bodies float by the volume they displace (FluidDesc::buoyancy), not on the surface.
    bool volume_buoyancy() const { return controller_.active() && controller_.desc().buoyancy == fluid::Buoyancy::Volume; }
    // Share of the body's volume under water at the last fixed step (Buoyancy::Volume; 0 when
    // dry or not a floating body).
    float submerged(entt::entity e) const;
    const fluid::FluidController& controller_ref() const { return controller_; }

    void fixed_step(float dt, ScenePhysics* physics);
    // The water at world (x, z) (not wet outside the water, or without a readback yet).
    fluid::WaterSurface::Sample water(float x, float z) const { return surface_.sample(x, z); }
    const fluid::WaterSurface& surface() const { return surface_; }
    // `alpha`: where the frame is between the last two fixed steps (drawn positions).
    void fill(RenderFluid& out, const Scene& scene, const ScenePhysics* physics, float alpha) const;

    // The scene's fluid for the renderer's commit (disabled without one). `heights` /
    // `terrain_origin`: the scene's terrain (null without one).
    static RenderFluidAsset asset(const Scene& scene, const terrain::TerrainHeightfield* heights,
                                  const glm::vec3& terrain_origin);
    // Heights of the terrain under the domain, a grid of about 4 particle spacings (at most
    // 256 x 256 samples), in world height.
    static std::shared_ptr<fluid::GroundGrid> ground_grid(const terrain::TerrainHeightfield& heights,
                                                          const glm::vec3& terrain_origin, const glm::vec3& domain_min,
                                                          const glm::vec3& domain_max, float spacing);

private:
    bool in_water(entt::entity e) const;
    void apply_volume_buoyancy(float dt, ScenePhysics& physics);
    mutable fluid::FluidController controller_;
    mutable std::vector<fluid::CollisionShape> shapes_;
    // The body's pose when its shape was exported (fill): buoyancy moves the shape to the pose now.
    struct Pose {
        glm::vec3 position{0.0f};
        glm::quat rotation{1.0f, 0.0f, 0.0f, 0.0f};
        bool valid = false;
    };
    mutable std::vector<Pose> poses_;            // parallel to shapes_
    std::vector<float> submerged_;               // parallel to shapes_ (last fixed step)
    std::vector<fluid::PointForce> forces_;      // one body's (capacity kBuoyancySamples^3)
    std::uint64_t generation_ = 0;
    fluid::WaterSurface surface_;
    std::vector<fluid::BodyBounds> bounds_;  // the shapes' extents (capacity kMaxShapes)
    std::uint64_t applied_surface_ = 0;  // FluidFeedback::frame the surface was built from
    std::uint64_t applied_feedback_ = 0;  // FluidFeedback::frame last turned into impulses
};

}  // namespace engine
