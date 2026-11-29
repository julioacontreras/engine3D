#include "scene/Scene.h"

#include <format>
#include <limits>
#include <vector>

#include "ecs/TransformSystem.h"

namespace engine {

entt::entity Scene::create_entity(std::string_view id) {
    std::string key;
    if (id.empty()) {
        do {
            key = std::format("entity_{}", next_generated_id_++);
        } while (ids_.contains(key));
    } else {
        if (ids_.find(id) != ids_.end()) return entt::null;
        key = std::string(id);
    }
    const entt::entity e = registry_.create();
    registry_.emplace<EntityId>(e, key, next_order_++);
    registry_.emplace<Transform>(e);
    registry_.emplace<Hierarchy>(e);
    ids_.emplace(std::move(key), e);
    return e;
}

void Scene::destroy(entt::entity e) {
    if (!alive(e)) return;
    // Mark the subtree (pre-order walk, no recursion).
    entt::entity node = e;
    while (true) {
        if (!registry_.all_of<PendingDestroy>(node)) {
            registry_.emplace<PendingDestroy>(node);
            ++pending_destroy_;
        }
        const Hierarchy& h = registry_.get<Hierarchy>(node);
        if (h.first_child != entt::null) {
            node = h.first_child;
            continue;
        }
        while (node != e) {
            const Hierarchy& nh = registry_.get<Hierarchy>(node);
            if (nh.next_sibling != entt::null) {
                node = nh.next_sibling;
                break;
            }
            node = nh.parent;
        }
        if (node == e) break;
    }
}

void Scene::flush_destroyed(const std::function<void(entt::entity)>& on_destroy) {
    if (pending_destroy_ == 0) return;
    // Leaves first: repeatedly destroy marked entities without children.
    std::vector<entt::entity> marked;
    for (auto e : registry_.view<PendingDestroy>()) marked.push_back(e);
    std::size_t remaining = marked.size();
    while (remaining > 0) {
        const std::size_t before = remaining;
        for (entt::entity& e : marked) {
            if (e == entt::null) continue;
            if (registry_.get<Hierarchy>(e).first_child != entt::null) continue;
            if (on_destroy) on_destroy(e);
            unlink(e);
            ids_.erase(registry_.get<EntityId>(e).value);
            registry_.destroy(e);
            e = entt::null;
            --remaining;
        }
        if (remaining == before) {
            // A live entity was parented under a marked one after destroy(): detach it.
            for (entt::entity e : marked) {
                if (e == entt::null) continue;
                for (entt::entity c = registry_.get<Hierarchy>(e).first_child; c != entt::null;) {
                    const entt::entity next = registry_.get<Hierarchy>(c).next_sibling;
                    if (!registry_.all_of<PendingDestroy>(c)) unlink(c);
                    c = next;
                }
            }
        }
    }
    pending_destroy_ = 0;
}

entt::entity Scene::find(std::string_view id) const {
    const auto it = ids_.find(id);
    return it != ids_.end() ? it->second : entt::null;
}

entt::entity Scene::find_by_name(std::string_view name) const {
    entt::entity best = entt::null;
    std::uint64_t best_order = std::numeric_limits<std::uint64_t>::max();
    for (auto [e, n, id] : registry_.view<const Name, const EntityId>().each()) {
        if (n.value == name && id.order < best_order && !registry_.all_of<PendingDestroy>(e)) {
            best = e;
            best_order = id.order;
        }
    }
    return best;
}

const std::string& Scene::id_of(entt::entity e) const {
    static const std::string empty;
    if (!valid(e)) return empty;
    return registry_.get<EntityId>(e).value;
}

entt::entity Scene::parent(entt::entity e) const {
    return valid(e) ? registry_.get<Hierarchy>(e).parent : entt::null;
}

void Scene::unlink(entt::entity child) {
    Hierarchy& h = registry_.get<Hierarchy>(child);
    if (h.parent == entt::null) return;
    if (h.prev_sibling != entt::null) {
        registry_.get<Hierarchy>(h.prev_sibling).next_sibling = h.next_sibling;
    } else {
        registry_.get<Hierarchy>(h.parent).first_child = h.next_sibling;
    }
    if (h.next_sibling != entt::null) registry_.get<Hierarchy>(h.next_sibling).prev_sibling = h.prev_sibling;
    h.parent = h.next_sibling = h.prev_sibling = entt::null;
}

bool Scene::set_parent(entt::entity child, entt::entity parent, std::string* error) {
    if (!valid(child) || (parent != entt::null && !valid(parent))) {
        if (error) *error = "invalid entity";
        return false;
    }
    for (entt::entity p = parent; p != entt::null; p = registry_.get<Hierarchy>(p).parent) {
        if (p == child) {
            if (error) {
                *error = std::format("'{}' cannot be a child of '{}': that would make a cycle", id_of(child),
                                     id_of(parent));
            }
            return false;
        }
    }
    if (registry_.get<Hierarchy>(child).parent == parent) return true;
    unlink(child);
    if (parent != entt::null) {
        // Append at the end, so children keep their file order.
        Hierarchy& ph = registry_.get<Hierarchy>(parent);
        Hierarchy& ch = registry_.get<Hierarchy>(child);
        ch.parent = parent;
        if (ph.first_child == entt::null) {
            ph.first_child = child;
        } else {
            entt::entity last = ph.first_child;
            while (registry_.get<Hierarchy>(last).next_sibling != entt::null) {
                last = registry_.get<Hierarchy>(last).next_sibling;
            }
            registry_.get<Hierarchy>(last).next_sibling = child;
            ch.prev_sibling = last;
        }
    }
    registry_.get<Transform>(child).mark_dirty();
    return true;
}

void Scene::update_transforms() { update_world_transforms(registry_); }

std::size_t Scene::entity_count() const { return registry_.view<const EntityId>().size(); }

}  // namespace engine
