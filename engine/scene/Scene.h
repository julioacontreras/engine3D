#pragma once

// A scene: the EnTT registry with the engine's entities and components, a lookup from
// stable ids to entities, and the transform hierarchy. Owns nothing outside the
// registry (assets are referenced through handles, scripts live in the ScriptHost).
//
// Entity lifetime: create_entity() adds EntityId, Transform and Hierarchy. destroy() is
// deferred: the entity (and its descendants) is tagged and removed by
// flush_destroyed() between frames, so systems and scripts can destroy entities while
// iterating.

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <entt/entity/registry.hpp>

#include "ecs/Components.h"

namespace engine {

class Scene {
public:
    Scene() = default;
    Scene(const Scene&) = delete;
    Scene& operator=(const Scene&) = delete;

    entt::registry& registry() { return registry_; }
    const entt::registry& registry() const { return registry_; }

    // Creates an entity with EntityId, Transform and Hierarchy. An empty id gets a
    // generated one ("entity_<n>"). Returns entt::null if the id is already in use.
    entt::entity create_entity(std::string_view id = {});

    // Marks the entity and its descendants for destruction at flush_destroyed().
    void destroy(entt::entity e);
    // Destroys every entity marked by destroy(). `on_destroy` (optional) runs for each
    // one first, children before parents, while its components are still readable.
    void flush_destroyed(const std::function<void(entt::entity)>& on_destroy = {});
    bool has_pending_destroy() const { return pending_destroy_ > 0; }

    bool valid(entt::entity e) const { return e != entt::null && registry_.valid(e); }
    // Valid and not marked for destruction.
    bool alive(entt::entity e) const { return valid(e) && !registry_.all_of<PendingDestroy>(e); }

    entt::entity find(std::string_view id) const;          // entt::null if none
    entt::entity find_by_name(std::string_view name) const;  // first by creation order
    const std::string& id_of(entt::entity e) const;         // empty string if invalid

    // Reparents `child` under `parent` (entt::null = make it a root), keeping its local
    // transform. Fails (returns false, sets `error`) if that would create a cycle.
    bool set_parent(entt::entity child, entt::entity parent, std::string* error = nullptr);
    entt::entity parent(entt::entity e) const;

    // Recomputes world matrices (see update_world_transforms).
    void update_transforms();

    std::size_t entity_count() const;

    std::string name;  // "name" in the scene file; may be empty
    // "preload_effects" in the scene file: effects that only scripts spawn (effects.spawn). The
    // effects of `particles` components are always loaded; every effect must be loaded with
    // the scene (the renderer uploads them then). References as in particles.effect.
    std::vector<std::string> preload_effects;
    // "preload_sounds": sound files that only scripts play (audio.play), loaded with the scene so
    // the first play is not late. Clips of `audio_source` components always load with the scene.
    std::vector<std::string> preload_sounds;

private:
    void unlink(entt::entity child);

    struct StringHash {
        using is_transparent = void;
        std::size_t operator()(std::string_view s) const { return std::hash<std::string_view>{}(s); }
    };

    entt::registry registry_;
    std::unordered_map<std::string, entt::entity, StringHash, std::equal_to<>> ids_;
    std::uint64_t next_order_ = 0;
    std::uint64_t next_generated_id_ = 1;
    std::size_t pending_destroy_ = 0;
};

}  // namespace engine
