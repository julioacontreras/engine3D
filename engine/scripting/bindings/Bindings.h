#pragma once

// Internal to engine/scripting/: one bind_* function per API area, each in its own file.
// Conventions are in engine/scripting/README.md ("Adding bindings").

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

// PropertyValue (scene-file data) -> Lua value; arrays become sequences (1-based).
sol::object to_lua(sol::state_view lua, const PropertyValue& value);
// Lua value -> PropertyValue (tables with only 1..n keys become arrays). Functions,
// userdata and cycles become null.
PropertyValue from_lua(const sol::object& value, int depth = 0);

}  // namespace engine::bindings
