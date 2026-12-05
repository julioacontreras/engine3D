#include "runtime/SceneDestruction.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <thread>

#include "assets/AssetManager.h"
#include "assets/GeneratedModel.h"
#include "core/JobSystem.h"
#include "core/Log.h"
#include "core/Profiler.h"
#include "core/Time.h"
#include "ecs/Components.h"
#include "physics/ScenePhysics.h"
#include "rendering/ProbeDesc.h"
#include "scene/Scene.h"
#include "simulation/Fracture.h"

namespace engine {
namespace {

glm::mat4 world_of(const Scene& scene, entt::entity e) {
    glm::mat4 world(1.0f);
    for (entt::entity x = e; x != entt::null; x = scene.parent(x)) {
        world = scene.registry().get<Transform>(x).local_matrix() * world;
    }
    return world;
}

// The glTF mesh a mesh renderer selects (-1 = the whole model), or -2 if it does not exist.
std::int32_t resolve_mesh(const ModelData& model, std::int32_t index, const std::string& name) {
    if (!name.empty()) {
        for (std::size_t i = 0; i < model.meshes.size(); ++i) {
            if (model.meshes[i].name == name) return static_cast<std::int32_t>(i);
        }
        return -2;
    }
    if (index >= 0 && static_cast<std::size_t>(index) >= model.meshes.size()) return -2;
    return index;
}

bool same_key(const SceneDestruction::Template& t, const AssetSlot& slot, const MeshRenderer& m,
              const fracture::DestructibleDesc& d) {
    return t.model == slot.path && t.model_version == slot.version && t.mesh_index == m.mesh_index &&
           t.mesh_name == m.mesh_name && t.chunks == d.chunks && t.seed == d.seed &&
           t.interior_material == d.interior_material;
}

}  // namespace

SceneDestruction::~SceneDestruction() { wait(); }

// ---- Load (worker) ---------------------------------------------------------------------------------

void SceneDestruction::build(Template& t) {
    ENGINE_PROFILE_SCOPE("Fracture precompute");
    const std::int64_t start = Clock::now_ns();
    auto finish = [&](std::string error) {
        t.error = std::move(error);
        t.ok = t.error.empty();
        t.source.reset();
        t.build_ms = ns_to_ms(Clock::now_ns() - start);
        t.done.store(true, std::memory_order_release);
    };
    std::shared_ptr<const ModelData> model = t.source;
    if (!model) {
        // The decoded data was released after an upload: read the geometry again (the pieces
        // share the source's GPU textures).
        auto loaded = std::make_shared<ModelData>();
        GltfLoadOptions options;
        options.load_textures = false;
        options.generate_lods = false;
        options.load_animations = false;
        std::string error;
        if (!load_gltf_model(t.file, options, *loaded, error)) return finish("reading the model failed: " + error);
        model = std::move(loaded);
    }
    const std::int32_t mesh = resolve_mesh(*model, t.mesh_index, t.mesh_name);
    if (mesh == -2) {
        return finish(t.mesh_name.empty() ? std::format("the model has no mesh {}", t.mesh_index)
                                          : std::format("the model has no mesh named \"{}\"", t.mesh_name));
    }
    // One mesh sits at the entity's origin (as the renderer draws it): undo its node transform.
    const glm::mat4 to_local =
        mesh >= 0 ? glm::inverse(model->meshes[static_cast<std::size_t>(mesh)].node_world) : glm::mat4(1.0f);
    const glm::mat3 normal_matrix = glm::transpose(glm::inverse(glm::mat3(to_local)));
    fracture::SourceMesh src;
    std::vector<std::uint32_t> remap(model->vertices.size(), ~0u);
    for (const ModelPrimitive& p : model->primitives) {
        if (mesh >= 0 && p.mesh != static_cast<std::uint32_t>(mesh)) continue;
        if (mesh >= 0 && p.node != model->meshes[static_cast<std::size_t>(mesh)].first_node) continue;
        remap.assign(remap.size(), ~0u);  // primitives keep their own vertices (their own material)
        for (std::uint32_t i = p.first_index; i + 2 < p.first_index + p.index_count && i + 2 < model->indices.size();
             i += 3) {
            for (std::uint32_t k = 0; k < 3; ++k) {
                const std::uint32_t v = model->indices[i + k];
                if (v >= model->vertices.size()) return finish("the model has an index out of range");
                if (remap[v] == ~0u) {
                    const MeshVertex& mv = model->vertices[v];
                    fracture::Vertex fv;
                    fv.position = glm::vec3(to_local * glm::vec4(mv.position, 1.0f));
                    fv.normal = glm::normalize(normal_matrix * mv.normal);
                    const glm::vec3 tangent = glm::mat3(to_local) * glm::vec3(mv.tangent);
                    // (0, 0, 0, 0) stays: "generate it" (assets/GeneratedModel.h).
                    fv.tangent = glm::length(tangent) > 1e-12f ? glm::vec4(glm::normalize(tangent), mv.tangent.w)
                                                               : glm::vec4(0.0f);
                    fv.uv = mv.uv;
                    remap[v] = static_cast<std::uint32_t>(src.vertices.size());
                    src.vertices.push_back(fv);
                }
                src.indices.push_back(remap[v]);
            }
            src.materials.push_back(p.material);
        }
    }
    t.source_triangles = static_cast<std::uint32_t>(src.materials.size());

    fracture::VoronoiParams params;
    params.chunks = t.chunks;
    params.seed = t.seed;
    params.interior_material = kInteriorMaterial;  // resolved by build_fracture_model
    fracture::Result result;
    std::string error;
    const std::int64_t fracture_start = Clock::now_ns();
    if (!fracture::voronoi(src, params, result, error)) return finish(error);
    t.fracture_ms = ns_to_ms(Clock::now_ns() - fracture_start);

    // One generated model, one mesh per piece centred on its pivot (the centroid: where the body
    // sits); the materials are the source's plus the interior (assets/GeneratedModel.h).
    std::vector<GeneratedMesh> meshes(result.chunks.size());
    t.bounds_min = glm::vec3(std::numeric_limits<float>::max());
    t.bounds_max = glm::vec3(-std::numeric_limits<float>::max());
    t.volume = 0.0f;
    for (std::size_t i = 0; i < result.chunks.size(); ++i) {
        fracture::Chunk& c = result.chunks[i];
        GeneratedMesh& gm = meshes[i];
        gm.name = std::format("chunk_{}", i);
        gm.pivot = c.centroid;
        gm.vertices.reserve(c.vertices.size());
        for (const fracture::Vertex& v : c.vertices) gm.vertices.push_back({v.position, v.normal, v.tangent, v.uv});
        for (const fracture::Submesh& sm : c.submeshes) {
            GeneratedMeshPart& part = gm.parts.emplace_back();
            part.material = sm.material;
            part.indices.assign(c.indices.begin() + sm.first_index, c.indices.begin() + sm.first_index + sm.index_count);
        }
        t.bounds_min = glm::min(t.bounds_min, c.bounds_min);
        t.bounds_max = glm::max(t.bounds_max, c.bounds_max);
        t.triangles += static_cast<std::uint32_t>(c.indices.size() / 3);

        Template::Piece piece;
        piece.centroid = c.centroid;
        piece.volume = c.volume;
        std::vector<glm::vec3> hull(c.hull_points.size());
        for (std::size_t k = 0; k < hull.size(); ++k) hull[k] = c.hull_points[k] - c.centroid;
        piece.shape = cook_convex_hull(hull, error);
        if (!piece.shape) {
            // A sliver the hull builder rejects: its bounding box instead.
            const glm::vec3 lo = c.bounds_min - c.centroid, hi = c.bounds_max - c.centroid;
            const glm::vec3 e = glm::max(hi - lo, glm::vec3(1e-3f)) * 0.5f, m0 = (lo + hi) * 0.5f;
            std::vector<glm::vec3> box;
            for (int k = 0; k < 8; ++k) {
                box.push_back(m0 + glm::vec3(k & 1 ? e.x : -e.x, k & 2 ? e.y : -e.y, k & 4 ? e.z : -e.z));
            }
            piece.shape = cook_convex_hull(box, error);
            if (!piece.shape) return finish(std::format("piece {}: convex hull: {}", i, error));
        }
        t.volume += c.volume;
        t.pieces.push_back(std::move(piece));
    }
    std::string warning;
    if (!build_fracture_model(*model, t.source_handle, t.interior_material, std::move(meshes), t.generated, error,
                              &warning)) {
        return finish(error);
    }
    t.warning = std::move(warning);
    finish({});
}

bool SceneDestruction::prepare(Scene& pending, AssetManager& assets, JobSystem* jobs) {
    if (prepared_.scene != &pending) {
        release(prepared_, assets, &active_);
        prepared_ = Pools{};
        prepared_.scene = &pending;
    }
    if (prepared_.materialized) return true;
    std::erase_if(building_, [](const std::shared_ptr<Template>& t) { return t->done.load(std::memory_order_acquire); });
    bool ready = true;
    auto& reg = pending.registry();
    for (auto [e, d, m] : reg.view<const Destructible, const MeshRenderer>().each()) {
        (void)e;
        const AssetSlot* slot = assets.model(m.handle);
        if (slot == nullptr || slot->generated) continue;  // reported when the pools are made
        if (!slot->settled()) {
            ready = false;
            continue;
        }
        if (slot->version == 0) continue;  // failed to load
        std::shared_ptr<Template> found;
        for (const Pools* pools : {&prepared_, &active_}) {
            for (const auto& t : pools->templates) {
                const bool released = t->done && t->ok && !t->handle.valid() && !t->name.empty();
                if (!released && same_key(*t, *slot, m, d.desc)) found = t;
            }
        }
        if (!found) {
            found = std::make_shared<Template>();
            found->model = slot->path;
            found->model_version = slot->version;
            found->mesh_index = m.mesh_index;
            found->mesh_name = m.mesh_name;
            found->chunks = d.desc.chunks;
            found->seed = d.desc.seed;
            found->interior_material = d.desc.interior_material;
            found->source = slot->model;
            found->source_handle = m.handle;
            found->file = slot->absolute;
            building_.push_back(found);
            if (jobs != nullptr && jobs->running()) {
                jobs->submit([t = found] { build(*t); }, JobPriority::Background);
            } else {
                build(*found);
            }
        }
        if (std::find(prepared_.templates.begin(), prepared_.templates.end(), found) == prepared_.templates.end()) {
            prepared_.templates.push_back(found);
        }
        if (!found->done.load(std::memory_order_acquire)) ready = false;
    }
    if (!ready) return false;
    materialize(prepared_, assets);
    prepared_.materialized = true;
    return true;
}

void SceneDestruction::wait() {
    for (const auto& t : building_) {
        while (!t->done.load(std::memory_order_acquire)) std::this_thread::yield();
    }
}

void SceneDestruction::materialize(Pools& pools, AssetManager& assets) {
    Scene& scene = *pools.scene;
    auto& reg = scene.registry();
    // Generated models (once per result).
    for (const auto& t : pools.templates) {
        if (!t->logged) {
            t->logged = true;
            if (t->ok) {
                ENGINE_LOG_INFO("Destruction: {} ({} triangles) broken into {} pieces ({} triangles) in {:.1f} ms on a "
                                "worker ({:.1f} ms Voronoi cuts)",
                                t->model, t->source_triangles, t->pieces.size(), t->triangles, t->build_ms,
                                t->fracture_ms);
            } else {
                ENGINE_LOG_ERROR("Destruction: {}: {}; entities with this model do not break", t->model, t->error);
            }
            if (!t->warning.empty()) ENGINE_LOG_WARN("Destruction: {}: {}", t->model, t->warning);
        }
        if (!t->ok || t->handle.valid()) continue;
        t->name = std::format("fracture:{}#{}", t->model, next_name_++);
        std::string error;
        t->handle = assets.add_generated_model(t->name, std::move(t->generated), error);
        t->generated = ModelData{};
        if (!t->handle.valid()) {
            t->ok = false;
            ENGINE_LOG_ERROR("Destruction: {}: {}", t->model, error);
        }
    }
    // Destructible entities in file order (pool entities are created the same way every time).
    std::vector<std::pair<std::uint64_t, entt::entity>> owners;
    for (auto [e, d, id] : reg.view<const Destructible, const EntityId>().each()) {
        (void)d;
        owners.emplace_back(id.order, e);
    }
    std::sort(owners.begin(), owners.end());
    std::uint32_t most = 0;
    for (const auto& [order, e] : owners) {
        (void)order;
        const fracture::DestructibleDesc desc = reg.get<const Destructible>(e).desc;
        const std::string owner_id = scene.id_of(e);
        const MeshRenderer* m = reg.try_get<MeshRenderer>(e);
        if (m == nullptr) {
            ENGINE_LOG_ERROR("Destruction: entity \"{}\": destructible needs a mesh_renderer; it does not break",
                             owner_id);
            continue;
        }
        const AssetSlot* slot = assets.model(m->handle);
        std::shared_ptr<Template> tmpl;
        if (slot != nullptr) {
            for (const auto& t : pools.templates) {
                if (same_key(*t, *slot, *m, desc)) tmpl = t;
            }
        }
        if (!tmpl) {
            ENGINE_LOG_ERROR("Destruction: entity \"{}\": its model \"{}\" did not load; it does not break", owner_id,
                             m->model);
            continue;
        }
        if (!tmpl->ok) continue;  // reported above

        Instance inst;
        inst.owner = e;
        inst.tmpl = tmpl;
        inst.first_piece = static_cast<std::uint32_t>(pools.pieces.size());
        inst.piece_count = static_cast<std::uint32_t>(tmpl->pieces.size());
        const RigidBody* rb = reg.try_get<RigidBody>(e);
        inst.mass = desc.debris_mass > 0.0f ? desc.debris_mass
                    : rb != nullptr          ? rb->mass
                                             : static_cast<float>(inst.piece_count);
        const glm::mat4 world = world_of(scene, e);
        for (std::uint32_t i = 0; i < inst.piece_count; ++i) {
            entt::entity p = scene.create_entity(std::format("{}#piece{}", owner_id, i));
            if (p == entt::null) p = scene.create_entity();
            MeshRenderer pm;
            pm.model = tmpl->name;
            pm.mesh_index = static_cast<std::int32_t>(i);
            pm.visible = false;
            pm.casts_shadows = m->casts_shadows;
            pm.handle = tmpl->handle;
            assets.add_reference(tmpl->handle);
            reg.emplace<MeshRenderer>(p, std::move(pm));
            RigidBody prb;
            prb.type = RigidBodyType::Dynamic;
            prb.mass = std::max(1e-3f, inst.mass * tmpl->pieces[i].volume / std::max(1e-12f, tmpl->volume));
            reg.emplace<RigidBody>(p, prb);
            Piece piece;
            piece.entity = p;
            piece.chunk = i;
            pools.pieces.push_back(piece);
        }
        // The effect, ready to replay at the point of each fracture.
        if (!desc.effect.empty()) {
            std::string error;
            const EffectHandle h = assets.acquire_effect(desc.effect, error);
            if (h.valid()) {
                entt::entity fx = scene.create_entity(owner_id + "#fracture_effect");
                if (fx == entt::null) fx = scene.create_entity();
                reg.get<Transform>(fx).set_position(glm::vec3(world[3]));
                Particles pc;
                pc.effect = desc.effect;
                pc.play_on_start = false;
                pc.playing = false;
                pc.handle = h;
                reg.emplace<Particles>(fx, std::move(pc));
                inst.effect = fx;
            } else if (std::find(warned_effects_.begin(), warned_effects_.end(), desc.effect) == warned_effects_.end()) {
                warned_effects_.push_back(desc.effect);
                ENGINE_LOG_WARN("Destruction: effect \"{}\": {}; fractures play no effect", desc.effect, error);
            }
        }
        most = std::max(most, inst.piece_count);
        pools.by_owner[e] = static_cast<std::uint32_t>(pools.instances.size());
        pools.instances.push_back(std::move(inst));
        place_pooled(pools, pools.instances.back(), world);
    }
    if (weights_.size() < most) weights_.resize(most);
}

void SceneDestruction::release(Pools& pools, AssetManager& assets, const Pools* keep) {
    for (const auto& t : pools.templates) {
        if (keep != nullptr && std::find(keep->templates.begin(), keep->templates.end(), t) != keep->templates.end()) {
            continue;
        }
        if (t->handle.valid()) {
            assets.release_model(t->handle);
            t->handle = {};
        }
    }
}

void SceneDestruction::activate(AssetManager& assets) {
    release(active_, assets, &prepared_);
    active_ = std::move(prepared_);
    prepared_ = Pools{};
    physics_ = nullptr;
}

void SceneDestruction::clear_prepared(AssetManager& assets) {
    release(prepared_, assets, &active_);
    prepared_ = Pools{};
}

void SceneDestruction::shutdown(AssetManager& assets) {
    wait();
    release(prepared_, assets, &active_);
    release(active_, assets, nullptr);
    prepared_ = Pools{};
    active_ = Pools{};
    physics_ = nullptr;
}

void SceneDestruction::start(Scene& scene, ScenePhysics& physics) {
    physics_ = &physics;
    if (active_.scene != &scene) return;
    stats_.instances = static_cast<std::uint32_t>(active_.instances.size());
    stats_.pieces = static_cast<std::uint32_t>(active_.pieces.size());
    auto& reg = scene.registry();
    for (Instance& inst : active_.instances) {
        PhysicsMaterial material;
        if (const Collider* c = reg.try_get<Collider>(inst.owner)) material = {c->friction, c->restitution};
        glm::vec3 p, scale;
        glm::quat q;
        decompose_transform(world_of(scene, inst.owner), p, q, scale);
        scale = glm::abs(scale);
        for (std::uint32_t i = 0; i < inst.piece_count; ++i) {
            const Piece& piece = active_.pieces[inst.first_piece + i];
            const float mass = reg.get<const RigidBody>(piece.entity).mass;
            physics.add_pooled_body(piece.entity, inst.tmpl->pieces[i].shape, scale, mass, material, kDebrisLayer);
        }
    }
}

// ---- Run time ----------------------------------------------------------------------------------------

SceneDestruction::Instance* SceneDestruction::find(entt::entity e) {
    const auto it = active_.by_owner.find(e);
    return it == active_.by_owner.end() ? nullptr : &active_.instances[it->second];
}

const SceneDestruction::Instance* SceneDestruction::find(entt::entity e) const {
    const auto it = active_.by_owner.find(e);
    return it == active_.by_owner.end() ? nullptr : &active_.instances[it->second];
}

void SceneDestruction::place_pooled(Pools& pools, Instance& inst, const glm::mat4& world) {
    auto& reg = pools.scene->registry();
    glm::vec3 p, scale;
    glm::quat q;
    decompose_transform(world, p, q, scale);
    for (std::uint32_t i = 0; i < inst.piece_count; ++i) {
        Piece& piece = pools.pieces[inst.first_piece + i];
        piece.scale = scale;
        if (piece.state != PieceState::Pooled || !pools.scene->valid(piece.entity)) continue;
        reg.get<Transform>(piece.entity).set_local(glm::vec3(world * glm::vec4(inst.tmpl->pieces[i].centroid, 1.0f)), q,
                                                    scale);
    }
    inst.rest_world = world;
    inst.has_rest = true;
}

bool SceneDestruction::fracture(entt::entity e, const glm::vec3& point, const glm::vec3& impulse) {
    ENGINE_PROFILE_SCOPE("Fracture");
    const std::int64_t start = Clock::now_ns();
    const bool ok = fracture_one(e, point, impulse);
    if (ok) {
        if (reg_has_children(e)) fracture_descendants(e, point, impulse);
        stats_.last_fracture_ms = ns_to_ms(Clock::now_ns() - start);
        stats_.max_fracture_ms = std::max(stats_.max_fracture_ms, stats_.last_fracture_ms);
    }
    return ok;
}

bool SceneDestruction::fracture_one(entt::entity e, const glm::vec3& point, const glm::vec3& impulse) {
    Instance* inst = find(e);
    Scene* scene = active_.scene;
    if (inst == nullptr || physics_ == nullptr || scene == nullptr || !scene->alive(e)) return false;
    auto& reg = scene->registry();
    Destructible* d = reg.try_get<Destructible>(e);
    if (d == nullptr || d->fractured) return false;
    PhysicsWorld& world = physics_->world();

    const glm::mat4 w = world_of(*scene, e);
    glm::vec3 origin, scale;
    glm::quat rotation;
    decompose_transform(w, origin, rotation, scale);
    // A moving entity's pieces keep its motion.
    glm::vec3 v0(0.0f), w0(0.0f);
    const PhysicsBody* owner_body = physics_->find(e);
    if (owner_body != nullptr && owner_body->enabled && owner_body->body.valid() &&
        owner_body->type == RigidBodyType::Dynamic) {
        v0 = world.linear_velocity(owner_body->body);
        w0 = world.angular_velocity(owner_body->body);
    }
    if (MeshRenderer* m = reg.try_get<MeshRenderer>(e)) {
        inst->owner_visible = m->visible;
        m->visible = false;
    }
    inst->owner_had_body = owner_body != nullptr && owner_body->enabled && owner_body->body.valid();
    if (inst->owner_had_body) physics_->set_body_enabled(e, false);

    // The impulse goes mostly to the pieces near the point.
    const Template& t = *inst->tmpl;
    const float radius = std::max(1e-3f, 0.35f * glm::length((t.bounds_max - t.bounds_min) * glm::abs(scale)));
    float sum = 0.0f;
    for (std::uint32_t i = 0; i < inst->piece_count; ++i) {
        const glm::vec3 c(w * glm::vec4(t.pieces[i].centroid, 1.0f));
        const float r = glm::length(c - point) / radius;
        weights_[i] = 1.0f / (1.0f + r * r);
        sum += weights_[i];
    }
    const float strength = glm::length(impulse);
    inst->alive = 0;
    for (std::uint32_t i = 0; i < inst->piece_count; ++i) {
        Piece& p = active_.pieces[inst->first_piece + i];
        if (!scene->alive(p.entity)) continue;
        const glm::vec3 c(w * glm::vec4(t.pieces[i].centroid, 1.0f));
        reg.get<Transform>(p.entity).set_local(c, rotation, p.scale);
        reg.get<MeshRenderer>(p.entity).visible = true;
        if (!physics_->set_body_enabled(p.entity, true)) continue;
        const BodyId body = physics_->find(p.entity)->body;
        world.set_linear_velocity(body, v0 + glm::cross(w0, c - origin));
        world.set_angular_velocity(body, w0);
        if (strength > 0.0f && sum > 0.0f) {
            const float share = weights_[i] / sum;
            const glm::vec3 away = c - point;
            const float len = glm::length(away);
            const glm::vec3 radial = len > 1e-4f ? away / len : glm::vec3(0.0f);
            // Along the push, plus half as much outwards from the point; applied off-centre so pieces spin.
            world.add_impulse(body, (impulse + radial * (0.5f * strength)) * share, c + 0.25f * (point - c));
        }
        p.state = PieceState::Live;
        p.slept = false;
        p.rest_time = p.live_time = p.shrink_time = 0.0f;
        ++inst->alive;
    }
    if (inst->effect != entt::null && scene->alive(inst->effect)) {
        reg.get<Transform>(inst->effect).set_position(point);
        Particles& pc = reg.get<Particles>(inst->effect);
        pc.playing = true;
        ++pc.play_generation;
        pc.age = 0.0f;
        pc.idle_time = 0.0f;
    }
    // A static model left the scene: reflection probes and the irradiance volume around it refresh.
    if (probes_ != nullptr && (owner_body == nullptr || owner_body->type == RigidBodyType::Static)) {
        glm::vec3 lo(std::numeric_limits<float>::max()), hi(-std::numeric_limits<float>::max());
        for (int k = 0; k < 8; ++k) {
            const glm::vec3 corner(k & 1 ? t.bounds_max.x : t.bounds_min.x, k & 2 ? t.bounds_max.y : t.bounds_min.y,
                                   k & 4 ? t.bounds_max.z : t.bounds_min.z);
            const glm::vec3 wc(w * glm::vec4(corner, 1.0f));
            lo = glm::min(lo, wc);
            hi = glm::max(hi, wc);
        }
        probes_->changed_min = lo;
        probes_->changed_max = hi;
        ++probes_->changed_serial;
    }
    d->fractured = true;
    ++generation_;
    ++stats_.fractures;
    // The renderer sees the swap through the MeshRenderer flags (the intact model is hidden, so
    // it also leaves the ray-traced scene); generation() changes for any other cache.
    return true;
}

bool SceneDestruction::reg_has_children(entt::entity e) const {
    const Scene* scene = active_.scene;
    if (scene == nullptr || !scene->valid(e)) return false;
    const Destructible* d = scene->registry().try_get<Destructible>(e);
    const Hierarchy* h = scene->registry().try_get<Hierarchy>(e);
    return d != nullptr && d->desc.fracture_children && h != nullptr && h->first_child != entt::null;
}

void SceneDestruction::fracture_descendants(entt::entity e, const glm::vec3& point, const glm::vec3& impulse) {
    auto& reg = active_.scene->registry();
    for (entt::entity c = reg.get<Hierarchy>(e).first_child; c != entt::null; c = reg.get<Hierarchy>(c).next_sibling) {
        fracture_one(c, point, impulse);  // false for children that are not destructible
        fracture_descendants(c, point, impulse);
    }
}

void SceneDestruction::return_to_pool(Instance& inst, Piece& p) {
    auto& reg = active_.scene->registry();
    if (p.state == PieceState::Pooled) return;
    if (p.state == PieceState::Live && physics_ != nullptr) physics_->set_body_enabled(p.entity, false);
    p.state = PieceState::Pooled;
    if (!active_.scene->valid(p.entity)) return;
    reg.get<MeshRenderer>(p.entity).visible = false;
    glm::vec3 pos, scale;
    glm::quat q;
    decompose_transform(inst.rest_world, pos, q, scale);
    reg.get<Transform>(p.entity).set_local(glm::vec3(inst.rest_world * glm::vec4(inst.tmpl->pieces[p.chunk].centroid, 1.0f)),
                                           q, p.scale);
}

bool SceneDestruction::restore(entt::entity e) {
    const bool ok = restore_one(e);
    if (ok && reg_has_children(e)) restore_descendants(e);
    return ok;
}

bool SceneDestruction::restore_one(entt::entity e) {
    Instance* inst = find(e);
    Scene* scene = active_.scene;
    if (inst == nullptr || scene == nullptr || !scene->alive(e)) return false;
    auto& reg = scene->registry();
    Destructible* d = reg.try_get<Destructible>(e);
    if (d == nullptr || !d->fractured) return false;
    for (std::uint32_t i = 0; i < inst->piece_count; ++i) return_to_pool(*inst, active_.pieces[inst->first_piece + i]);
    inst->alive = 0;
    if (MeshRenderer* m = reg.try_get<MeshRenderer>(e)) m->visible = inst->owner_visible;
    if (inst->owner_had_body && physics_ != nullptr) physics_->set_body_enabled(e, true);
    d->fractured = false;
    ++generation_;
    return true;
}

void SceneDestruction::restore_descendants(entt::entity e) {
    auto& reg = active_.scene->registry();
    for (entt::entity c = reg.get<Hierarchy>(e).first_child; c != entt::null; c = reg.get<Hierarchy>(c).next_sibling) {
        restore_one(c);
        restore_descendants(c);
    }
}

bool SceneDestruction::is_fractured(entt::entity e) const {
    const Scene* scene = active_.scene;
    if (scene == nullptr || !scene->valid(e)) return false;
    const Destructible* d = scene->registry().try_get<Destructible>(e);
    return d != nullptr && d->fractured;
}

std::uint32_t SceneDestruction::chunk_count(entt::entity e) const {
    const Instance* inst = find(e);
    return inst != nullptr ? inst->alive : 0u;
}

std::vector<entt::entity> SceneDestruction::pieces_of(entt::entity e) const {
    std::vector<entt::entity> out;
    if (const Instance* inst = find(e)) {
        for (std::uint32_t i = 0; i < inst->piece_count; ++i) out.push_back(active_.pieces[inst->first_piece + i].entity);
    }
    return out;
}

void SceneDestruction::fixed_step(float dt) {
    if (physics_ == nullptr || active_.scene == nullptr || active_.instances.empty()) return;
    ENGINE_PROFILE_SCOPE("Destruction step");
    auto& reg = active_.scene->registry();
    PhysicsWorld& world = physics_->world();
    // Hard enough contacts break destructible entities.
    for (const SceneContactEvent& ev : physics_->events()) {
        if (ev.type != PhysicsEventType::CollisionBegin || ev.impulse <= 0.0f) continue;
        for (const bool first : {true, false}) {
            const entt::entity target = first ? ev.a : ev.b, other = first ? ev.b : ev.a;
            const Destructible* d = reg.try_get<Destructible>(target);
            if (d == nullptr || d->fractured || d->desc.strength <= 0.0f || ev.impulse < d->desc.strength) continue;
            const glm::vec3 push = first ? -ev.normal : ev.normal;  // on the target, away from the other body
            if (!fracture(target, ev.point, push * ev.impulse)) continue;
            // The other body was stopped by something that is no longer there: it keeps most of
            // its approach speed and flies on through the pieces.
            const PhysicsBody* ob = physics_->find(other);
            if (ob != nullptr && ob->enabled && ob->body.valid() && ob->type == RigidBodyType::Dynamic) {
                const glm::vec3 v = world.linear_velocity(ob->body);
                const float along = glm::dot(v, push), target_speed = 0.6f * ev.speed;
                if (along < target_speed) world.set_linear_velocity(ob->body, v + push * (target_speed - along));
            }
        }
    }
    // Debris lifetime: from the first sleep (or a long time awake), then shrink.
    for (Instance& inst : active_.instances) {
        if (inst.alive == 0) continue;
        const float lifetime = reg.all_of<Destructible>(inst.owner) ? reg.get<Destructible>(inst.owner).desc.debris_lifetime
                                                                     : 0.0f;
        for (std::uint32_t i = 0; i < inst.piece_count; ++i) {
            Piece& p = active_.pieces[inst.first_piece + i];
            if (p.state != PieceState::Live) continue;
            const PhysicsBody* pb = physics_->find(p.entity);
            if (pb == nullptr) continue;
            p.live_time += dt;
            if (!world.is_active(pb->body)) p.slept = true;
            if (p.slept) p.rest_time += dt;
            if (lifetime > 0.0f && ((p.slept && p.rest_time >= lifetime) || p.live_time >= 2.0f * lifetime + 10.0f)) {
                physics_->set_body_enabled(p.entity, false);
                p.state = PieceState::Shrinking;
                p.shrink_time = 0.0f;
            }
        }
    }
}

void SceneDestruction::update(float dt) {
    if (active_.scene == nullptr || active_.instances.empty()) return;
    Scene& scene = *active_.scene;
    auto& reg = scene.registry();
    for (Instance& inst : active_.instances) {
        if (!scene.valid(inst.owner)) continue;
        // Hidden pieces follow their entity (no stale previous transform when they appear).
        const glm::mat4 w = world_of(scene, inst.owner);
        if (!inst.has_rest || w != inst.rest_world) place_pooled(active_, inst, w);
        if (inst.alive == 0) continue;
        for (std::uint32_t i = 0; i < inst.piece_count; ++i) {
            Piece& p = active_.pieces[inst.first_piece + i];
            if (p.state != PieceState::Shrinking) continue;
            p.shrink_time += dt;
            if (p.shrink_time >= kShrinkSeconds || !scene.valid(p.entity)) {
                return_to_pool(inst, p);
                if (--inst.alive == 0) ++generation_;
                continue;
            }
            const float f = 1.0f - p.shrink_time / kShrinkSeconds;
            const float s = std::max(1e-3f, f * f * (3.0f - 2.0f * f));
            reg.get<Transform>(p.entity).set_scale(p.scale * s);
        }
    }
}

}  // namespace engine
