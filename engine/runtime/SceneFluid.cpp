#include "runtime/SceneFluid.h"

#include <algorithm>
#include <cmath>

#include <glm/gtc/quaternion.hpp>

#include "core/Log.h"
#include "ecs/Components.h"
#include "physics/ScenePhysics.h"
#include "scene/Scene.h"
#include "simulation/TerrainHeightfield.h"

namespace engine {
namespace {

glm::mat4 world_of(const Scene& scene, entt::entity e) {
    glm::mat4 world(1.0f);
    for (entt::entity x = e; x != entt::null; x = scene.parent(x)) {
        world = scene.registry().get<Transform>(x).local_matrix() * world;
    }
    return world;
}

// The scene's fluid entity: the first in file order.
entt::entity fluid_entity(const Scene& scene) {
    std::uint64_t first = ~0ull;
    entt::entity found = entt::null;
    for (auto [e, f, id] : scene.registry().view<const Fluid, const EntityId>().each()) {
        (void)f;
        if (id.order < first) {
            first = id.order;
            found = e;
        }
    }
    return found;
}

// World extent of a collision shape.
fluid::BodyBounds bounds_of(const fluid::CollisionShape& s) {
    const glm::mat3 r = glm::mat3_cast(s.rotation);
    glm::vec3 half(0.0f);
    switch (s.type) {
        case fluid::ShapeType::Sphere:
            half = glm::vec3(s.size.x);
            break;
        case fluid::ShapeType::Capsule:
            half = glm::vec3(s.size.x) + glm::abs(r[1]) * s.size.y;
            break;
        default:
            half = glm::abs(r[0]) * s.size.x + glm::abs(r[1]) * s.size.y + glm::abs(r[2]) * s.size.z;
            break;
    }
    return {s.position - half, s.position + half};
}

bool overlaps(const glm::vec3& c, float r, const glm::vec3& lo, const glm::vec3& hi) {
    const glm::vec3 q = glm::clamp(c, lo, hi);
    return glm::dot(q - c, q - c) <= r * r;
}

}  // namespace

void SceneFluid::start(const Scene& scene) {
    controller_.stop();
    shapes_.clear();
    shapes_.reserve(fluid::kMaxShapes);
    bounds_.reserve(fluid::kMaxShapes);
    surface_ = {};
    applied_surface_ = 0;
    const entt::entity e = fluid_entity(scene);
    if (e == entt::null) return;
    const Fluid& f = scene.registry().get<const Fluid>(e);
    const glm::vec3 origin(world_of(scene, e)[3]);
    controller_.start(f.desc, origin, ++generation_);
    applied_feedback_ = 0;
    ENGINE_LOG_INFO("Fluid: domain {:.2f} x {:.2f} x {:.2f} m, particle radius {:.3f} m, {} emitters, {} blocks ({} "
                    "particles queued), pool {}",
                    f.desc.bounds_max.x - f.desc.bounds_min.x, f.desc.bounds_max.y - f.desc.bounds_min.y,
                    f.desc.bounds_max.z - f.desc.bounds_min.z, f.desc.particle_radius, f.desc.emitters.size(),
                    f.desc.blocks.size(), controller_.count(), f.desc.max_particles);
}

// The body (a collision shape of the last fill) reaches into the water's surface.
bool SceneFluid::in_water(entt::entity e) const {
    for (std::size_t i = 0; i < shapes_.size(); ++i) {
        if (shapes_[i].id != static_cast<std::uint32_t>(entt::to_integral(e))) continue;
        const fluid::BodyBounds b = bounds_of(shapes_[i]);
        const fluid::WaterSurface::Sample w = surface_.sample(0.5f * (b.min.x + b.max.x), 0.5f * (b.min.z + b.max.z));
        return w.wet && w.height > b.min.y;
    }
    return false;
}

void SceneFluid::fixed_step(float dt, ScenePhysics* physics) {
    if (!controller_.active()) return;
    // One-way coupling: the momentum the water gave each dynamic body in the frame the renderer
    // read back last (each readback is applied once).
    const fluid::FluidFeedback& fb = controller_.feedback();
    if (physics != nullptr && fb.valid && fb.generation == controller_.generation() && fb.frame != applied_feedback_) {
        applied_feedback_ = fb.frame;
        for (std::uint32_t i = 0; i < fb.body_count; ++i) {
            const auto e = static_cast<entt::entity>(fb.body_ids[i]);
            const PhysicsBody* pb = physics->find(e);
            if (pb == nullptr || pb->type != RigidBodyType::Dynamic || !physics->world().valid(pb->body)) continue;
            glm::vec3 j = fb.body_impulses[i];
            // A body that floats gets its lift from the surface (buoyancy); the pressure of the
            // water on its hull would count it twice, so only the sideways push (currents and
            // splashes) and downward blows remain.
            if (j.y > 0.0f && physics->floats(e) && in_water(e)) j.y = 0.0f;
            const float len = glm::length(j);
            if (!(len > 1e-5f)) continue;
            // The readback is a few frames old: at most half a metre per second of velocity change
            // per frame, so a light body is carried and floats without being kicked by stale pushes.
            PhysicsWorld::ShapeInfo info;
            const float mass = physics->world().shape_info(pb->body, info) && info.mass > 0.0f ? info.mass : 1.0f;
            const float cap = 0.5f * mass;
            if (len > cap) j *= cap / len;
            physics->world().add_impulse(pb->body, j);
        }
    }
    // The surface bodies float on, from the newest columns.
    if (fb.valid && fb.generation == controller_.generation() && fb.frame != applied_surface_ && !fb.columns.empty()) {
        applied_surface_ = fb.frame;
        bounds_.clear();
        for (const fluid::CollisionShape& s : shapes_) bounds_.push_back(bounds_of(s));
        surface_.update(fb, fluid::spacing(controller_.desc()), bounds_);
    }
    controller_.fixed_step(dt);
}

void SceneFluid::fill(RenderFluid& out, const Scene& scene, const ScenePhysics* physics, float alpha) const {
    if (!controller_.active()) return;
    out.enabled = true;
    out.generation = controller_.generation();
    out.desc = &controller_.desc();
    out.origin = controller_.origin();
    out.frame = controller_.take_frame();
    out.alpha = alpha;
    out.feedback = &controller_.feedback();

    shapes_.clear();
    const fluid::FluidDesc& d = controller_.desc();
    if (d.collide_bodies) {
        const float margin = fluid::kernel_radius(d);
        const glm::vec3 lo = controller_.domain_min() - margin, hi = controller_.domain_max() + margin;
        const auto& reg = scene.registry();
        for (auto [e, c, pb, t] : reg.view<const Collider, const PhysicsBody, const Transform>().each()) {
            if (shapes_.size() >= fluid::kMaxShapes) break;
            if (c.is_trigger || c.from_model || pb.character.valid()) continue;
            if (c.shape != ColliderShape::Box && c.shape != ColliderShape::Sphere && c.shape != ColliderShape::Capsule) {
                continue;
            }
            const glm::mat4 w = t.world();
            const glm::vec3 scale(glm::length(glm::vec3(w[0])), glm::length(glm::vec3(w[1])), glm::length(glm::vec3(w[2])));
            const glm::mat3 rot = glm::mat3(glm::vec3(w[0]) / std::max(scale.x, 1e-6f), glm::vec3(w[1]) / std::max(scale.y, 1e-6f),
                                glm::vec3(w[2]) / std::max(scale.z, 1e-6f));
            fluid::CollisionShape s;
            s.position = glm::vec3(w * glm::vec4(c.offset, 1.0f));
            s.rotation = glm::normalize(glm::quat_cast(rot) * glm::quat(glm::radians(c.rotation)));
            float bound = 0.0f;
            switch (c.shape) {
                case ColliderShape::Sphere:
                    s.type = fluid::ShapeType::Sphere;
                    s.size = glm::vec3(c.radius * std::max(scale.x, std::max(scale.y, scale.z)));
                    bound = s.size.x;
                    break;
                case ColliderShape::Capsule: {
                    s.type = fluid::ShapeType::Capsule;
                    const float r = c.radius * std::max(scale.x, scale.z);
                    s.size = glm::vec3(r, std::max(0.5f * c.height * scale.y - r, 0.0f), 0.0f);
                    bound = r + s.size.y;
                    break;
                }
                default:
                    s.type = fluid::ShapeType::Box;
                    s.size = 0.5f * c.size * scale;
                    bound = glm::length(s.size);
                    break;
            }
            if (!overlaps(s.position, bound, lo, hi)) continue;
            if (physics != nullptr && pb.type != RigidBodyType::Static && physics->world().valid(pb.body)) {
                s.velocity = physics->world().linear_velocity(pb.body);
                s.angular_velocity = physics->world().angular_velocity(pb.body);
            }
            s.dynamic = pb.type == RigidBodyType::Dynamic ? 1u : 0u;
            s.id = static_cast<std::uint32_t>(entt::to_integral(e));
            shapes_.push_back(s);
        }
        // Characters wade through the water (it parts around their capsule).
        for (auto [e, cc, pb, t] : reg.view<const CharacterController, const PhysicsBody, const Transform>().each()) {
            if (shapes_.size() >= fluid::kMaxShapes) break;
            fluid::CollisionShape s;
            s.type = fluid::ShapeType::Capsule;
            s.position = t.world_position() + glm::vec3(0.0f, 0.5f * cc.height, 0.0f);
            s.size = glm::vec3(cc.radius, std::max(0.5f * cc.height - cc.radius, 0.0f), 0.0f);
            if (!overlaps(s.position, 0.5f * cc.height, lo, hi)) continue;
            if (physics != nullptr && pb.character.valid()) s.velocity = physics->world().character_velocity(pb.character);
            s.id = static_cast<std::uint32_t>(entt::to_integral(e));
            shapes_.push_back(s);
        }
    }
    out.shapes = shapes_;
}

std::shared_ptr<fluid::GroundGrid> SceneFluid::ground_grid(const terrain::TerrainHeightfield& heights,
                                                           const glm::vec3& terrain_origin, const glm::vec3& domain_min,
                                                           const glm::vec3& domain_max, float spacing) {
    auto g = std::make_shared<fluid::GroundGrid>();
    const float extent = std::max(domain_max.x - domain_min.x, domain_max.z - domain_min.z);
    const float step = std::max(2.0f * spacing, extent / 255.0f);
    g->samples = std::clamp(static_cast<std::uint32_t>(std::ceil(extent / step)) + 1u, 2u, 256u);
    g->spacing = extent / static_cast<float>(g->samples - 1);
    g->origin = glm::vec2(domain_min.x, domain_min.z);
    g->heights.resize(std::size_t{g->samples} * g->samples);
    for (std::uint32_t j = 0; j < g->samples; ++j) {
        for (std::uint32_t i = 0; i < g->samples; ++i) {
            const float x = g->origin.x + static_cast<float>(i) * g->spacing - terrain_origin.x;
            const float z = g->origin.y + static_cast<float>(j) * g->spacing - terrain_origin.z;
            g->heights[std::size_t{j} * g->samples + i] = heights.height_at(x, z) + terrain_origin.y;
        }
    }
    return g;
}

RenderFluidAsset SceneFluid::asset(const Scene& scene, const terrain::TerrainHeightfield* heights,
                                   const glm::vec3& terrain_origin) {
    RenderFluidAsset a;
    const entt::entity e = fluid_entity(scene);
    if (e == entt::null) return a;
    const Fluid& f = scene.registry().get<const Fluid>(e);
    a.enabled = true;
    a.desc = f.desc;
    a.origin = glm::vec3(world_of(scene, e)[3]);
    if (heights != nullptr && f.desc.collide_terrain) {
        a.ground = ground_grid(*heights, terrain_origin, a.origin + f.desc.bounds_min, a.origin + f.desc.bounds_max,
                               fluid::spacing(f.desc));
    }
    return a;
}

}  // namespace engine
