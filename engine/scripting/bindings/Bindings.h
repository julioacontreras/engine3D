#pragma once

// Internal to engine/scripting/: one bind_* function per API area, each in its own file.
// Conventions are in engine/scripting/README.md ("Adding bindings").

#include <string>

#include <sol/sol.hpp>

#include "ecs/PropertyValue.h"
#include "scripting/ScriptHostImpl.h"

namespace engine::bindings {

// The Lua `entity` value: a scene and an EnTT entity. Stays safe after the entity is
// destroyed (every method checks; valid() tells).
struct LuaEntity {
    Scene* scene = nullptr;
    entt::entity e = entt::null;

    bool alive() const { return scene != nullptr && scene->alive(e); }
    // Throws a Lua error (as sol::error) naming the entity if it is gone.
    void require_alive(const char* method) const;
};

void bind_log(ScriptHost::Impl& host);     // log.info/warn/error, print
void bind_math(ScriptHost::Impl& host);    // vec3
void bind_time(ScriptHost::Impl& host);    // time.*
void bind_input(ScriptHost::Impl& host);   // input.*
void bind_entity(ScriptHost::Impl& host);  // entity methods (transform, hierarchy)
void bind_scene(ScriptHost::Impl& host);   // scene.* (find, spawn, destroy, load)
void bind_hud(ScriptHost::Impl& host);     // hud.text
void bind_ui(ScriptHost::Impl& host);      // ui.* (game UI), game.quit
void bind_components(ScriptHost::Impl& host);  // entity: has_*, mesh_renderer, light, camera, tags
void bind_messages(ScriptHost::Impl& host);    // entity:script(), scene.send, scene.broadcast
void bind_timer(ScriptHost::Impl& host);       // timer.after, timer.every
void bind_random(ScriptHost::Impl& host);      // random.*
void bind_physics(ScriptHost::Impl& host);     // physics.*, entity: velocity, forces, character
void bind_effects(ScriptHost::Impl& host);     // effects.*, entity: play/stop/emit..., scene.set_wind
void bind_animation(ScriptHost::Impl& host);   // entity: play_animation, cross_fade, state machine parameters...
void bind_terrain(ScriptHost::Impl& host);     // terrain.height, terrain.normal, ...
void bind_ocean(ScriptHost::Impl& host);       // ocean.height, ocean.normal, ocean.set_wind, ...
void bind_water(ScriptHost::Impl& host);       // water.* (terrain water), ocean.set_sea_level, ocean.set_look
void bind_wind(ScriptHost::Impl& host);        // wind.speed, wind.set_direction, wind.at, ...
void bind_weather(ScriptHost::Impl& host);     // weather.set_state, weather.set, weather.get, ...
void bind_fluid(ScriptHost::Impl& host);       // fluid.spawn_block, fluid.impulse, fluid.count, ...
void bind_probes(ScriptHost::Impl& host);
void bind_exposure(ScriptHost::Impl& host);
void bind_destruction(ScriptHost::Impl& host);   // destructible.*, entity: fracture
void bind_lightmaps(ScriptHost::Impl& host);
void bind_audio(ScriptHost::Impl& host);          // audio.*, entity: play_sound, stop_sound, audio_source...      // light_probes.set_intensity, light_probes.update, reflection_probe.update

// Frame hooks of the timer and message areas (called by ScriptHost).
void run_timers(ScriptHost::Impl& host);
void cancel_timers(ScriptHost::Impl& host, std::uint32_t owner_slot);
void deliver_messages(ScriptHost::Impl& host);

// How scripts see a value in text: integral floats print without ".0" (50, not 50.0),
// other floats with up to 14 significant digits, everything else through tostring.
std::string to_display_string(sol::state_view lua, const sol::object& value);

// PropertyValue (scene-file data) -> Lua value; arrays become sequences (1-based).
sol::object to_lua(sol::state_view lua, const PropertyValue& value);
// Lua value -> PropertyValue (tables with only 1..n keys become arrays). Functions,
// userdata and cycles become null.
PropertyValue from_lua(const sol::object& value, int depth = 0);

}  // namespace engine::bindings
