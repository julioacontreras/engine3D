#pragma once

// TEMPORARY (Phase 6c bring-up): spawns built-in test effects from an environment variable
// so the particle renderer can be checked before the `particles` scene component and the
// Lua API exist. Remove this file (and its uses in Renderer.cpp / RendererParticles.cpp)
// once engine-tooling's effect files, scene component and Lua API drive RenderWorld::effects.
//
//   ENGINE_TEST_EFFECTS="fire@x,y,z;smoke@x,y,z;rain;snow;sparks@x,y,z;dust_motes@x,y,z;magic@x,y,z"
//     name@position: a built-in effect (rendering/ParticleLibrary.h) at a world position.
//     rain, snow: weather around the camera (no position needed).
//     magic@p: a magic_orb circling p (radius 1 m, 1 turn per 3 s) and a magic_impact at p
//     restarting every 1.5 s.
//   ENGINE_TEST_WIND="x,y,z"  wind (m/s) for the test effects' scenes.
//   ENGINE_TEST_RATE=k        rate scale of every test effect (rain/snow intensity).

#include <span>
#include <string>
#include <vector>

#include <glm/glm.hpp>

#include "rendering/RenderWorld.h"

namespace engine {

class ParticleTestHook {
public:
    // Reads the environment variables; false (and inactive) when ENGINE_TEST_EFFECTS is unset.
    bool init();
    bool active() const { return !spawns_.empty(); }
    // The built-in effects the spawns use, to register alongside the scene's.
    std::span<const RenderEffectAsset> assets() const { return assets_; }
    // This frame's test instances (`out` keeps its capacity).
    void instances(float time, std::vector<RenderEffectInstance>& out) const;
    glm::vec3 wind() const { return wind_; }

private:
    struct Spawn {
        std::string name;
        fx::EffectId effect = fx::kInvalidEffect;
        fx::EffectId secondary = fx::kInvalidEffect;  // magic: the impact
        glm::vec3 position{0.0f};
    };
    fx::EffectId register_builtin(const std::string& name);

    std::vector<Spawn> spawns_;
    std::vector<RenderEffectAsset> assets_;
    glm::vec3 wind_{0.0f};
    float rate_ = 1.0f;
};

}  // namespace engine
