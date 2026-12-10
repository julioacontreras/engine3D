#include "physics/ScenePhysics.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>

#include "core/Log.h"
#include "core/Profiler.h"
#include "ecs/TransformSystem.h"
#include "physics/CollisionMeshCache.h"
#include "scene/Scene.h"

namespace engine {

void decompose_transform(const glm::mat4& m, glm::vec3& position, glm::quat& rotation, glm::vec3& scale) {
    position = glm::vec3(m[3]);
    glm::vec3 c0(m[0]), c1(m[1]), c2(m[2]);
    scale = glm::vec3(glm::length(c0), glm::length(c1), glm::length(c2));
    if (glm::dot(glm::cross(c0, c1), c2) < 0.0f) scale.x = -scale.x;  // mirrored
    c0 = scale.x != 0.0f ? c0 / scale.x : glm::vec3(1, 0, 0);
    c1 = scale.y != 0.0f ? c1 / scale.y : glm::vec3(0, 1, 0);
    c2 = scale.z != 0.0f ? c2 / scale.z : glm::vec3(0, 0, 1);
    rotation = glm::normalize(glm::quat_cast(glm::mat3(c0, c1, c2)));
}

namespace {

glm::quat euler_to_quat(const glm::vec3& degrees) { return quat_from_euler_degrees(degrees); }

}  // namespace

ScenePhysics::~ScenePhysics() { shutdown(); }

bool ScenePhysics::init(Scene& scene, const CollisionMeshCache* meshes, const AssetManager* assets, JobSystem* jobs,
                        const PhysicsWorldDesc& desc) {
    ENGINE_PROFILE_FUNCTION();
    shutdown();
    scene_ = &scene;
    meshes_ = meshes;
    assets_ = assets;
    world_.init(desc, jobs);
    events_.reserve(desc.max_events);
    // Scene-file order: the world is built the same way on every load.
    std::vector<std::pair<std::uint64_t, entt::entity>> order;
    auto& reg = scene.registry();
    for (auto [e, id] : reg.view<const EntityId>().each()) {
        if (reg.any_of<Collider, CharacterController>(e)) order.emplace_back(id.order, e);
    }
    std::sort(order.begin(), order.end());
    for (const auto& [o, e] : order) create(e);
    world_.optimize_broad_phase();
    return true;
}

void ScenePhysics::shutdown() {
    if (scene_ != nullptr) scene_->registry().clear<PhysicsBody>();
    world_.shutdown();
    events_.clear();
    scene_ = nullptr;
}

glm::mat4 ScenePhysics::world_matrix(entt::entity e) const {
    const auto& reg = scene_->registry();
    const Transform& t = reg.get<Transform>(e);
    const entt::entity parent = scene_->parent(e);
    if (parent == entt::null) return t.local_matrix();
    return world_matrix(parent) * t.local_matrix();
}

void ScenePhysics::create(entt::entity e) {
    auto& reg = scene_->registry();
    if (reg.all_of<PhysicsBody>(e)) return;
    const Collider* col = reg.try_get<Collider>(e);
    const CharacterController* cc = reg.try_get<CharacterController>(e);
    if (col == nullptr && cc == nullptr) return;

    const glm::mat4 world = world_matrix(e);
    glm::vec3 position, scale;
    glm::quat rotation;
    decompose_transform(world, position, rotation, scale);
    const std::uint64_t user = static_cast<std::uint64_t>(entt::to_integral(e));
    std::string error;
    PhysicsBody pb;

    if (cc != nullptr) {
        CharacterDesc d;
        d.position = position;
        d.radius = cc->radius;
        d.height = cc->height;
        d.step_height = cc->step_height;
        d.max_slope_radians = glm::radians(cc->max_slope);
        d.mass = cc->mass;
        d.layer = cc->layer;
        d.collides_with = cc->collides_with;
        d.user_data = user;
        pb.character = world_.create_character(d, error);
        pb.type = RigidBodyType::Dynamic;
        if (!pb.character.valid()) {
            ++errors_;
            ENGINE_LOG_ERROR("Physics: entity \"{}\": character: {}; it has no character", scene_->id_of(e), error);
            return;
        }
    } else {
        const RigidBody* rb = reg.try_get<RigidBody>(e);
        BodyDesc d;
        d.type = rb != nullptr ? rb->type : RigidBodyType::Static;
        d.position = position;
        d.rotation = rotation;
        d.user_data = user;
        d.is_trigger = col->is_trigger;
        d.material = {col->friction, col->restitution};
        d.collides_with = col->collides_with;
        d.layer = col->layer != kLayerUnset ? col->layer
                  : col->is_trigger         ? kLayerTrigger
                  : d.type == RigidBodyType::Static ? kLayerStatic
                                                    : kLayerDefault;
        if (rb != nullptr) {
            d.mass = rb->mass;
            d.linear_velocity = rb->velocity;
            d.angular_velocity = glm::radians(rb->angular_velocity);
            d.linear_damping = rb->linear_damping;
            d.angular_damping = rb->angular_damping;
            d.gravity_scale = rb->gravity_scale;
            d.lock_position = rb->lock_position;
            d.lock_rotation = rb->lock_rotation;
            d.continuous = rb->continuous;
        }
        ShapeDesc& s = d.shape;
        s.offset = col->offset;
        s.rotation = euler_to_quat(col->rotation);
        s.scale = scale;
        switch (col->shape) {
            case ColliderShape::Box:
                s.type = ShapeType::Box;
                s.half_extents = col->size * 0.5f;
                break;
            case ColliderShape::Sphere:
                s.type = ShapeType::Sphere;
                s.radius = col->radius;
                break;
            case ColliderShape::Capsule:
                s.type = ShapeType::Capsule;
                s.radius = col->radius;
                s.half_height = std::max(0.0f, 0.5f * col->height - col->radius);
                break;
            case ColliderShape::ConvexHull:
            case ColliderShape::Mesh:
                if (col->from_model) {
                    const MeshRenderer* m = reg.try_get<MeshRenderer>(e);
                    if (m == nullptr || meshes_ == nullptr || assets_ == nullptr) {
                        error = m == nullptr ? "collider.mesh needs a mesh_renderer on the entity"
                                             : "model colliders are not available here";
                    } else {
                        s.cooked = meshes_->find(*m, *assets_, col->shape == ColliderShape::ConvexHull, error);
                    }
                    if (!s.cooked) {
                        ++errors_;
                        ENGINE_LOG_ERROR("Physics: entity \"{}\": collider: {}; it has no physics body",
                                         scene_->id_of(e), error);
                        return;
                    }
                    s.type = ShapeType::Cooked;
                } else {
                    s.type = ShapeType::ConvexHull;
                    s.points = col->points;
                }
                break;
        }
        pb.body = world_.create_body(d, error);
        pb.type = d.type;
        if (!pb.body.valid()) {
            ++errors_;
            ENGINE_LOG_ERROR("Physics: entity \"{}\": collider: {}; it has no physics body", scene_->id_of(e), error);
            return;
        }
    }
    const Transform& t = reg.get<Transform>(e);
    pb.previous_position = pb.current_position = position;
    pb.previous_rotation = pb.current_rotation = rotation;
    pb.written_position = t.position();
    pb.written_rotation = t.rotation();
    pb.synced_world = world;
    reg.emplace<PhysicsBody>(e, pb);
}

bool ScenePhysics::add_terrain(entt::entity e, const CookedShapeRef& shape, const glm::vec3& origin, float friction) {
    if (scene_ == nullptr || !scene_->valid(e) || !shape) return false;
    auto& reg = scene_->registry();
    if (reg.all_of<PhysicsBody>(e)) {
        ENGINE_LOG_ERROR("Physics: entity \"{}\": a terrain entity cannot have another collider; the terrain has none",
                         scene_->id_of(e));
        return false;
    }
    BodyDesc d;
    d.type = RigidBodyType::Static;
    d.position = origin;
    d.user_data = static_cast<std::uint64_t>(entt::to_integral(e));
    d.material = {friction, 0.0f};
    d.layer = kLayerStatic;
    d.shape.type = ShapeType::Cooked;
    d.shape.cooked = shape;
    std::string error;
    PhysicsBody pb;
    pb.body = world_.create_body(d, error);
    if (!pb.body.valid()) {
        ++errors_;
        ENGINE_LOG_ERROR("Physics: entity \"{}\": terrain collider: {}", scene_->id_of(e), error);
        return false;
    }
    pb.type = RigidBodyType::Static;
    pb.fixed = true;
    pb.previous_position = pb.current_position = origin;
    reg.emplace<PhysicsBody>(e, pb);
    world_.optimize_broad_phase();
    return true;
}

bool ScenePhysics::add_static_shape(entt::entity e, const CookedShapeRef& shape, const glm::vec3& origin,
                                    float friction) {
    if (scene_ == nullptr || !scene_->valid(e) || !shape) return false;
    BodyDesc d;
    d.type = RigidBodyType::Static;
    d.position = origin;
    d.user_data = static_cast<std::uint64_t>(entt::to_integral(e));
    d.material = {friction, 0.0f};
    d.layer = kLayerStatic;
    d.shape.type = ShapeType::Cooked;
    d.shape.cooked = shape;
    std::string error;
    if (!world_.create_body(d, error).valid()) {
        ++errors_;
        ENGINE_LOG_ERROR("Physics: entity \"{}\": static shape: {}", scene_->id_of(e), error);
        return false;
    }
    return true;
}

bool ScenePhysics::add_pooled_body(entt::entity e, const CookedShapeRef& shape, const glm::vec3& scale, float mass,
                                   const PhysicsMaterial& material, std::uint8_t layer) {
    if (scene_ == nullptr || !scene_->valid(e) || !shape) return false;
    auto& reg = scene_->registry();
    if (reg.all_of<PhysicsBody>(e)) return false;
    const glm::mat4 world = world_matrix(e);
    glm::vec3 position, s;
    glm::quat rotation;
    decompose_transform(world, position, rotation, s);
    BodyDesc d;
    d.type = RigidBodyType::Dynamic;
    d.position = position;
    d.rotation = rotation;
    d.mass = mass;
    d.material = material;
    d.layer = layer;
    d.user_data = static_cast<std::uint64_t>(entt::to_integral(e));
    d.shape.type = ShapeType::Cooked;
    d.shape.cooked = shape;
    d.shape.scale = scale;
    d.add_to_world = false;
    std::string error;
    PhysicsBody pb;
    pb.body = world_.create_body(d, error);
    if (!pb.body.valid()) {
        ++errors_;
        ENGINE_LOG_ERROR("Physics: entity \"{}\": pooled body: {}", scene_->id_of(e), error);
        return false;
    }
    pb.type = RigidBodyType::Dynamic;
    pb.enabled = false;
    const Transform& t = reg.get<Transform>(e);
    pb.previous_position = pb.current_position = position;
    pb.previous_rotation = pb.current_rotation = rotation;
    pb.written_position = t.position();
    pb.written_rotation = t.rotation();
    pb.synced_world = world;
    reg.emplace<PhysicsBody>(e, pb);
    return true;
}

bool ScenePhysics::set_body_enabled(entt::entity e, bool enabled) {
    if (scene_ == nullptr || !scene_->valid(e)) return false;
    PhysicsBody* pb = scene_->registry().try_get<PhysicsBody>(e);
    if (pb == nullptr || !pb->body.valid()) return false;
    if (pb->enabled == enabled) return true;
    if (enabled) {
        const glm::mat4 world = world_matrix(e);
        glm::vec3 p, s;
        glm::quat q;
        decompose_transform(world, p, q, s);
        world_.set_transform(pb->body, p, q);  // out of the world: no activation yet
        if (pb->type != RigidBodyType::Static) {
            world_.set_linear_velocity(pb->body, glm::vec3(0.0f));
            world_.set_angular_velocity(pb->body, glm::vec3(0.0f));
        }
        world_.set_body_in_world(pb->body, true);
        const Transform& t = scene_->registry().get<Transform>(e);
        pb->previous_position = pb->current_position = p;
        pb->previous_rotation = pb->current_rotation = q;
        pb->written_position = t.position();
        pb->written_rotation = t.rotation();
        pb->synced_world = world;
        pb->kinematic_moving = false;
    } else {
        world_.set_body_in_world(pb->body, false);
    }
    pb->enabled = enabled;
    return true;
}

bool ScenePhysics::set_body_shape(entt::entity e, const CookedShapeRef& shape, float mass) {
    if (scene_ == nullptr || !scene_->valid(e)) return false;
    const PhysicsBody* pb = scene_->registry().try_get<PhysicsBody>(e);
    if (pb == nullptr || !pb->body.valid()) return false;
    return world_.set_body_shape(pb->body, shape, mass);
}

void ScenePhysics::add_entity(entt::entity e) {
    if (scene_ != nullptr && scene_->valid(e)) create(e);
}

void ScenePhysics::remove_entity(entt::entity e) {
    if (scene_ == nullptr || !scene_->valid(e)) return;
    auto& reg = scene_->registry();
    const PhysicsBody* pb = reg.try_get<PhysicsBody>(e);
    if (pb == nullptr) return;
    if (pb->body.valid()) world_.destroy_body(pb->body);
    if (pb->character.valid()) world_.destroy_character(pb->character);
    reg.remove<PhysicsBody>(e);
}

const PhysicsBody* ScenePhysics::find(entt::entity e) const {
    if (scene_ == nullptr || !scene_->valid(e)) return nullptr;
    return scene_->registry().try_get<PhysicsBody>(e);
}

void ScenePhysics::fixed_step(float dt) {
    if (scene_ == nullptr) return;
    ENGINE_PROFILE_SCOPE("Physics step");
    auto& reg = scene_->registry();
    events_.clear();

    // 1. Scripts' transform changes -> physics.
    for (auto [e, pb, t] : reg.view<PhysicsBody, Transform>().each()) {
        if (scene_->registry().all_of<PendingDestroy>(e) || !pb.enabled) continue;
        if (pb.character.valid()) {
            if (t.position() != pb.written_position) {
                const glm::vec3 p(world_matrix(e)[3]);
                world_.set_character_position(pb.character, p);
                pb.previous_position = pb.current_position = p;
                pb.written_position = t.position();
            }
            continue;
        }
        if (pb.fixed) continue;
        switch (pb.type) {
            case RigidBodyType::Static:
            case RigidBodyType::Kinematic: {
                const glm::mat4 world = world_matrix(e);
                const bool moved = world != pb.synced_world;
                if (!moved && !pb.kinematic_moving) break;
                glm::vec3 p, s;
                glm::quat q;
                decompose_transform(world, p, q, s);
                if (pb.type == RigidBodyType::Static) {
                    world_.set_transform(pb.body, p, q);
                } else {
                    world_.move_kinematic(pb.body, p, q, dt);  // not moved: stops it (velocity 0)
                    pb.kinematic_moving = moved;
                }
                pb.synced_world = world;
                break;
            }
            case RigidBodyType::Dynamic:
                if (t.position() != pb.written_position || t.rotation() != pb.written_rotation) {
                    glm::vec3 p, s;
                    glm::quat q;
                    decompose_transform(world_matrix(e), p, q, s);
                    world_.set_transform(pb.body, p, q);
                    pb.previous_position = pb.current_position = p;
                    pb.previous_rotation = pb.current_rotation = q;
                    pb.written_position = t.position();
                    pb.written_rotation = t.rotation();
                }
                break;
        }
    }

    // 1b. Water: buoyancy and swimming (forces and velocities for this step).
    apply_water(dt);

    // 2. Step.
    world_.step(dt);

    // 3. Poses for interpolation.
    for (auto [e, pb] : reg.view<PhysicsBody>().each()) {
        (void)e;
        if (!pb.enabled) continue;
        if (pb.character.valid()) {
            pb.previous_position = pb.current_position;
            pb.current_position = world_.character_position(pb.character);
        } else if (pb.type == RigidBodyType::Dynamic) {
            pb.previous_position = pb.current_position;
            pb.previous_rotation = pb.current_rotation;
            world_.transform(pb.body, pb.current_position, pb.current_rotation);
        }
    }

    // 4. Events with entities.
    for (const PhysicsEvent& ev : world_.events()) {
        const entt::entity a = entity_of(ev.user_a), b = entity_of(ev.user_b);
        if (a == entt::null || b == entt::null) continue;
        if (events_.size() >= events_.capacity()) break;
        events_.push_back({ev.type, a, b, ev.point, ev.normal, ev.speed, ev.impulse});
    }
}

bool ScenePhysics::floats(entt::entity e) const {
    if (scene_ == nullptr || !water_) return false;
    const auto& reg = scene_->registry();
    if (reg.all_of<Buoyancy>(e)) return true;
    if (!implicit_buoyancy_) return false;
    const PhysicsBody* pb = reg.try_get<PhysicsBody>(e);
    if (pb == nullptr || pb->type != RigidBodyType::Dynamic || !pb->body.valid() || !pb->enabled ||
        reg.all_of<PendingDestroy>(e)) {
        return false;
    }
    PhysicsWorld::ShapeInfo si;
    return world_.shape_info(pb->body, si) && si.volume > 0.0f && si.mass > 0.0f &&
           si.mass / si.volume < kImplicitBuoyancyDensity;
}

void ScenePhysics::apply_water(float dt) {
    if (!water_) return;
    ENGINE_PROFILE_SCOPE("Water forces");
    auto& reg = scene_->registry();
    const float gravity = glm::length(world_.gravity());
    // One floating body: its Buoyancy component, or the defaults for a light body (implicit).
    auto buoyancy = [&](entt::entity e, const Buoyancy& b, const PhysicsBody& pb) {
        if (pb.type != RigidBodyType::Dynamic || !pb.body.valid() || !pb.enabled || reg.all_of<PendingDestroy>(e)) return;
        PhysicsWorld::ShapeInfo si;
        if (!world_.shape_info(pb.body, si) || si.mass <= 0.0f) return;
        const float volume = b.volume > 0.0f ? b.volume : si.volume;
        if (volume <= 0.0f) return;
        const std::uint32_t n = std::clamp<std::uint32_t>(b.samples, 1u, 4u);
        const glm::vec3 extent = si.bounds_max - si.bounds_min;
        const glm::vec3 cell = extent / static_cast<float>(n);
        const glm::mat3 r = glm::mat3_cast(si.rotation);
        // Half height of a cell in world space (a rotated cell spans more of the vertical).
        const float half_y = 0.5f * (std::abs(r[0].y) * cell.x + std::abs(r[1].y) * cell.y + std::abs(r[2].y) * cell.z);
        if (half_y <= 0.0f) return;
        const float cell_volume = volume / static_cast<float>(n * n * n);
        const glm::vec3 v = world_.linear_velocity(pb.body);
        const glm::vec3 w = world_.angular_velocity(pb.body);
        float submerged = 0.0f;
        for (std::uint32_t k = 0; k < n; ++k) {
            for (std::uint32_t j = 0; j < n; ++j) {
                for (std::uint32_t i = 0; i < n; ++i) {
                    const glm::vec3 local =
                        si.bounds_min + (glm::vec3(static_cast<float>(i), static_cast<float>(j), static_cast<float>(k)) + 0.5f) * cell;
                    const glm::vec3 p = si.center_of_mass + r * local;
                    const WaterSample ws = water_(p.x, p.z);
                    const float f = std::clamp((ws.height - (p.y - half_y)) / (2.0f * half_y), 0.0f, 1.0f);
                    if (f <= 0.0f) continue;
                    submerged += f;
                    // Pushes at the middle of the submerged part of the cell.
                    const glm::vec3 at = p + glm::vec3(0.0f, (f - 1.0f) * half_y, 0.0f);
                    const float displaced = b.water_density * cell_volume * f;  // kg of water
                    const glm::vec3 point_velocity = v + glm::cross(w, at - si.center_of_mass);
                    glm::vec3 force(0.0f, displaced * gravity, 0.0f);
                    force -= displaced * b.drag * (point_velocity - ws.velocity);
                    world_.add_force(pb.body, force, at);
                }
            }
        }
        if (submerged > 0.0f && b.angular_drag > 0.0f) {
            // Spin damping: about the moment of inertia of a uniform box of the shape's size.
            const float share = submerged / static_cast<float>(n * n * n);
            const float inertia = si.mass * glm::dot(extent, extent) / 12.0f;
            world_.add_torque(pb.body, -b.angular_drag * share * inertia * w);
        }
    };
    for (auto [e, b, pb] : reg.view<const Buoyancy, const PhysicsBody>().each()) buoyancy(e, b, pb);
    if (implicit_buoyancy_) {
        Buoyancy fresh;  // the component's defaults, in fresh water (more drag: a small body settles in a second or two)
        fresh.water_density = 1000.0f;
        fresh.drag = 5.0f;
        fresh.samples = 3;
        for (auto [e, pb] : reg.view<const PhysicsBody>(entt::exclude<Buoyancy>).each()) {
            if (floats(e)) buoyancy(e, fresh, pb);
        }
    }
    // Characters swim: below 65% of their height under the surface they rise (at most
    // 1.5 m/s, easing in), and the step's gravity is cancelled, so they float with the head
    // out of the water. Shallower water does not touch them: they walk on the ground.
    const glm::vec3 up_gravity = -world_.gravity();
    const float smoothing = 1.0f - std::exp(-6.0f * dt);
    for (auto [e, cc, pb] : reg.view<const CharacterController, const PhysicsBody>().each()) {
        if (!pb.character.valid() || reg.all_of<PendingDestroy>(e)) continue;
        const glm::vec3 feet = world_.character_position(pb.character);
        const WaterSample ws = water_(feet.x, feet.z);
        const float depth = ws.height - 0.65f * cc.height - feet.y;
        if (depth <= 0.0f) continue;
        glm::vec3 vel = world_.character_velocity(pb.character);
        const float target = std::clamp(depth * 3.0f, 0.15f, 1.5f) + ws.velocity.y;
        vel.y += (target - vel.y) * smoothing + up_gravity.y * dt;
        world_.set_character_velocity(pb.character, vel);
    }
}

void ScenePhysics::write_pose(entt::entity e, PhysicsBody& pb, const glm::vec3& position, const glm::quat* rotation) {
    Transform& t = scene_->registry().get<Transform>(e);
    glm::vec3 local_p = position;
    glm::quat local_q = rotation != nullptr ? *rotation : t.rotation();
    if (const entt::entity parent = scene_->parent(e); parent != entt::null) {
        const glm::mat4 pw = world_matrix(parent);
        const glm::mat4 inv = glm::inverse(pw);
        local_p = glm::vec3(inv * glm::vec4(position, 1.0f));
        if (rotation != nullptr) {
            glm::vec3 pp, ps;
            glm::quat pq;
            decompose_transform(pw, pp, pq, ps);
            local_q = glm::inverse(pq) * *rotation;
        }
    }
    if (local_p != t.position()) t.set_position(local_p);
    if (rotation != nullptr && local_q != t.rotation()) t.set_rotation(local_q);
    pb.written_position = t.position();
    pb.written_rotation = t.rotation();
}

void ScenePhysics::interpolate(float alpha) {
    if (scene_ == nullptr) return;
    alpha = std::clamp(alpha, 0.0f, 1.0f);
    for (auto [e, pb, t] : scene_->registry().view<PhysicsBody, Transform>().each()) {
        // A script moved this entity since the last write and no fixed step has applied it
        // yet (at 120 Hz most frames run no step): keep the script's transform, or the
        // move is lost. The next fixed_step teleports the body there.
        if (!pb.enabled || t.position() != pb.written_position) continue;
        if (pb.character.valid()) {
            write_pose(e, pb, glm::mix(pb.previous_position, pb.current_position, alpha), nullptr);
        } else if (pb.type == RigidBodyType::Dynamic) {
            if (t.rotation() != pb.written_rotation) continue;
            const glm::quat q = glm::slerp(pb.previous_rotation, pb.current_rotation, alpha);
            write_pose(e, pb, glm::mix(pb.previous_position, pb.current_position, alpha), &q);
        }
    }
}

entt::entity ScenePhysics::entity_of(std::uint64_t user) const {
    const auto e = static_cast<entt::entity>(static_cast<std::uint32_t>(user));
    return scene_ != nullptr && scene_->valid(e) ? e : entt::entity{entt::null};
}

QueryFilter ScenePhysics::filter_for(std::uint8_t layers, entt::entity ignore) const {
    QueryFilter f;
    f.layers = layers;
    if (const PhysicsBody* pb = find(ignore)) {
        f.ignore = pb->body;
        f.ignore_character = pb->character;
    }
    return f;
}

bool ScenePhysics::raycast(const glm::vec3& origin, const glm::vec3& direction, float max_distance,
                           std::uint8_t layers, entt::entity ignore, SceneRayHit& hit) const {
    if (scene_ == nullptr) return false;
    RayHit h;
    if (!world_.raycast(origin, direction, max_distance, h, filter_for(layers, ignore))) {
        record_query(origin, direction, max_distance, 0.0f, nullptr);
        return false;
    }
    hit.entity = entity_of(h.user_data);
    hit.point = h.point;
    hit.normal = h.normal;
    hit.distance = h.distance;
    record_query(origin, direction, max_distance, 0.0f, &hit);
    return true;
}

bool ScenePhysics::sphere_cast(const glm::vec3& origin, float radius, const glm::vec3& direction, float max_distance,
                               std::uint8_t layers, entt::entity ignore, SceneRayHit& hit) const {
    if (scene_ == nullptr) return false;
    ShapeDesc s;
    s.type = ShapeType::Sphere;
    s.radius = radius;
    RayHit h;
    if (!world_.shape_cast(s, origin, glm::quat(1, 0, 0, 0), direction, max_distance, h, filter_for(layers, ignore))) {
        record_query(origin, direction, max_distance, radius, nullptr);
        return false;
    }
    hit.entity = entity_of(h.user_data);
    hit.point = h.point;
    hit.normal = h.normal;
    hit.distance = h.distance;
    record_query(origin, direction, max_distance, radius, &hit);
    return true;
}

void ScenePhysics::record_query(const glm::vec3& origin, const glm::vec3& direction, float max_distance, float radius,
                                const SceneRayHit* hit) const {
    const float len = glm::length(direction);
    if (!(len > 1e-12f) || !(max_distance > 0.0f)) return;
    const glm::vec3 dir = direction / len;
    QueryRecord& q = queries_[next_query_];
    next_query_ = (next_query_ + 1) % kQueryRecords;
    q.origin = origin;
    q.radius = radius;
    q.hit = hit != nullptr;
    q.end = origin + dir * (hit != nullptr ? hit->distance : max_distance);
    q.point = hit != nullptr ? hit->point : q.end;
    q.normal = hit != nullptr ? hit->normal : glm::vec3(0.0f);
    q.frame = debug_frame_;
}

void ScenePhysics::collect_debug_lines(DebugLineList& out, const DebugViewParams& params) {
    const auto t0 = std::chrono::steady_clock::now();
    // Lines per query at most: the ray, a cross and an arrow at the hit, a circle (sphere casts).
    constexpr std::uint32_t kQueryLines = 1 + 3 + 3 + 24;
    std::uint32_t live = 0;
    for (const QueryRecord& q : queries_) live += q.frame != 0 && debug_frame_ - q.frame < params.query_frames ? 1u : 0u;
    DebugViewParams p = params;
    p.reserve_lines += live * kQueryLines;
    world_.collect_debug_lines(out, p);

    const std::uint32_t before = out.size();
    for (const QueryRecord& q : queries_) {
        if (q.frame == 0 || debug_frame_ - q.frame >= params.query_frames) continue;
        const std::uint32_t color = q.hit ? debug_colors::kQueryHit : debug_colors::kQueryMiss;
        out.add(q.origin, q.end, color);
        if (q.hit) {
            const glm::vec3 s(0.05f);
            out.add(q.point - glm::vec3(s.x, 0, 0), q.point + glm::vec3(s.x, 0, 0), color);
            out.add(q.point - glm::vec3(0, s.y, 0), q.point + glm::vec3(0, s.y, 0), color);
            out.add(q.point - glm::vec3(0, 0, s.z), q.point + glm::vec3(0, 0, s.z), color);
            const glm::vec3 tip = q.point + q.normal * 0.3f;
            out.add(q.point, tip, color);
        }
        if (q.radius > 0.0f) {
            // The sphere where the cast stopped, as a circle facing the eye.
            glm::vec3 n = q.end - params.eye;
            n = glm::length(n) > 1e-6f ? glm::normalize(n) : glm::vec3(0, 0, 1);
            const glm::vec3 a = glm::normalize(std::abs(n.y) < 0.9f ? glm::cross(n, glm::vec3(0, 1, 0))
                                                                     : glm::cross(n, glm::vec3(1, 0, 0)));
            const glm::vec3 b = glm::cross(n, a);
            glm::vec3 prev = q.end + q.radius * a;
            for (int i = 1; i <= 24; ++i) {
                const float t = 6.2831853f * static_cast<float>(i) / 24.0f;
                const glm::vec3 next = q.end + q.radius * (std::cos(t) * a + std::sin(t) * b);
                out.add(prev, next, color);
                prev = next;
            }
        }
        ++out.stats.queries;
    }
    out.stats.priority_lines += out.size() - before;
    ++debug_frame_;
    out.stats.build_ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace engine
