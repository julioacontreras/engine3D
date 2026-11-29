#pragma once

// Internal (include from .cpp files only): JSON <-> entity conversion shared by the scene
// loader and the scripting API (scene.spawn takes an entity description in the same form
// as a scene file entry).

#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/JsonUtil.h"
#include "scene/Scene.h"

namespace engine::scene_json {

struct PendingParent {
    entt::entity child = entt::null;
    std::string parent_id;
    std::string path;  // key path of the "parent" value, for messages
};

// Creates one entity from a scene-file entity object. Returns entt::null (with an error
// in `diag`) if the entity could not be created (not an object, bad or duplicate id).
// "parent" references are appended to `parents` for the caller to resolve.
// `require_id` = false generates an id when "id" is missing (scene.spawn).
entt::entity read_entity(Scene& scene, const json::Value& value, std::string_view path, json::Diagnostics& diag,
                         std::vector<PendingParent>& parents, bool require_id);

// Resolves "parent" references (errors for unknown ids and cycles: the entity stays a root).
void resolve_parents(Scene& scene, const std::vector<PendingParent>& parents, json::Diagnostics& diag);

json::Value write_entity(const Scene& scene, entt::entity e);

PropertyValue to_property(const json::Value& v);
json::Value to_json(const PropertyValue& p);

}  // namespace engine::scene_json
