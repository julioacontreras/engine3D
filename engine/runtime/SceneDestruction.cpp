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
           t.interior_material == d.interior_material && t.keep_source == d.impact_fracture;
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
    // A run-time Template is reused: its previous output goes (freed here, on the worker).
    t.pieces.clear();
    t.triangles = 0;
    t.warning.clear();
    t.generated = ModelData{};
    // A run-time fracture cuts the mesh the load-time build kept (Template::source_mesh).
    const bool runtime = t.has_impact && t.source_mesh && t.materials;
    std::shared_ptr<const fracture::SourceMesh> source_mesh = runtime ? t.source_mesh : nullptr;
    std::shared_ptr<const ModelData> model = t.source;
    if (!source_mesh && !model) {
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
    if (!source_mesh) {
        const std::int32_t mesh = resolve_mesh(*model, t.mesh_index, t.mesh_name);
        if (mesh == -2) {
            return finish(t.mesh_name.empty() ? std::format("the model has no mesh {}", t.mesh_index)
                                              : std::format("the model has no mesh named \"{}\"", t.mesh_name));
        }
        // One mesh sits at the entity's origin (as the renderer draws it): undo its node transform.
        const glm::mat4 to_local =
            mesh >= 0 ? glm::inverse(model->meshes[static_cast<std::size_t>(mesh)].node_world) : glm::mat4(1.0f);
        const glm::mat3 normal_matrix = glm::transpose(glm::inverse(glm::mat3(to_local)));
        auto extracted = std::make_shared<fracture::SourceMesh>();
        fracture::SourceMesh& src = *extracted;
        std::vector<std::uint32_t> remap(model->vertices.size(), ~0u);
        for (const ModelPrimitive& p : model->primitives) {
            if (mesh >= 0 && p.mesh != static_cast<std::uint32_t>(mesh)) continue;
            if (mesh >= 0 && p.node != model->meshes[static_cast<std::size_t>(mesh)].first_node) continue;
            remap.assign(remap.size(), ~0u);  // primitives keep their own vertices (their own material)
            for (std::uint32_t i = p.first_index;
                 i + 2 < p.first_index + p.index_count && i + 2 < model->indices.size(); i += 3) {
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
        source_mesh = std::move(extracted);
        if (t.keep_source) t.source_mesh = source_mesh;
    }
    const fracture::SourceMesh& src = *source_mesh;
    t.source_triangles = static_cast<std::uint32_t>(src.materials.size());

    fracture::VoronoiParams params;
    params.chunks = t.chunks;
    params.seed = t.seed;
    // Load time: resolved by build_fracture_model. Run time: the interior is the last material.
    params.interior_material =
        runtime ? static_cast<std::uint32_t>(t.materials->empty() ? 0 : t.materials->size() - 1) : kInteriorMaterial;
    params.has_impact = t.has_impact;
    params.impact_point = t.impact_point;
    params.impact_radius = t.impact_radius;
    params.impact_share = t.impact_share;
    if (runtime && t.jobs != nullptr && t.jobs->running()) {
        // Latency matters at run time (the hit waits for it): the cells on every worker. The
        // result does not depend on how the cells are spread (Fracture.h).
        JobSystem* js = t.jobs;
        params.parallel_for = [js](std::uint32_t count, const std::function<void(std::uint32_t)>& body) {
            js->parallel_for(count, [&body](std::uint32_t i) { body(i); }, JobPriority::High);
        };
    }
    fracture::Result result;
    std::string error;
    const std::int64_t fracture_start = Clock::now_ns();
    if (!fracture::voronoi(src, params, result, error)) return finish(error);
    t.fracture_ms = ns_to_ms(Clock::now_ns() - fracture_start);

    // One generated model, one mesh per piece centred on its pivot (the centroid: where the body
    // sits); the materials are the source's plus the interior (assets/GeneratedModel.h).
    const bool scaled = glm::any(glm::greaterThan(glm::abs(t.hull_scale - glm::vec3(1.0f)), glm::vec3(1e-6f)));
    std::vector<GeneratedMesh> meshes(result.chunks.size());
    t.bounds_min = glm::vec3(std::numeric_limits<float>::max());
    t.bounds_max = glm::vec3(-std::numeric_limits<float>::max());
    t.volume = 0.0f;
    t.pieces.reserve(result.chunks.size());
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
        // Run time: the hull at the owner's scale of the fracture, so the swap does not allocate.
        if (scaled) {
            piece.shape = scale_cooked_shape(piece.shape, t.hull_scale, error);
            if (!piece.shape) return finish(std::format("piece {}: scaled hull: {}", i, error));
        }
        t.volume += c.volume;
        t.pieces.push_back(std::move(piece));
    }
    if (runtime) {
        // The load-time model's materials (same interior colour as the precomputed pieces).
        if (!build_generated_model(std::move(meshes), *t.materials, t.source_handle, t.generated, error)) {
            return finish(error);
        }
        return finish({});
    }
    std::string warning;
    if (!build_fracture_model(*model, t.source_handle, t.interior_material, std::move(meshes), t.generated, error,
                              &warning)) {
        return finish(error);
    }
    if (t.keep_source) t.materials = std::make_shared<const std::vector<ModelMaterial>>(t.generated.materials);
    t.warning = std::move(warning);
    finish({});
}

bool SceneDestruction::prepare(Scene& pending, AssetManager& assets, JobSystem* jobs) {
    assets_ = &assets;
    jobs_ = jobs;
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
            found->keep_source = d.desc.impact_fracture;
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
    // Run-time impact fractures in flight (pending or cancelled).
    for (const Pools* pools : {&prepared_, &active_}) {
        for (const Instance& inst : pools->instances) {
            if (!inst.runtime) continue;
            while (!inst.runtime->done.load(std::memory_order_acquire)) std::this_thread::yield();
        }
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
            prb.mass = load_mass(inst, i);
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
        // Non-destructible descendants disappear with it (counted now: fracture() does not allocate).
        inst.first_hidden = static_cast<std::uint32_t>(pools.hidden.size());
        collect_hidden(pools, e);
        inst.hidden_count = static_cast<std::uint32_t>(pools.hidden.size()) - inst.first_hidden;
        // Impact fracture: this instance's run-time Template, the job's slot (same piece count).
        if (desc.impact_fracture) {
            if (tmpl->source_mesh && tmpl->materials) {
                auto rt = std::make_shared<Template>();
                rt->model = tmpl->model;
                rt->model_version = tmpl->model_version;
                rt->mesh_index = tmpl->mesh_index;
                rt->mesh_name = tmpl->mesh_name;
                rt->chunks = tmpl->chunks;
                rt->seed = tmpl->seed;
                rt->interior_material = tmpl->interior_material;
                rt->source_handle = tmpl->source_handle;
                rt->source_mesh = tmpl->source_mesh;
                rt->materials = tmpl->materials;
                rt->pieces.reserve(tmpl->chunks);
                rt->done.store(true, std::memory_order_release);  // no job yet
                inst.runtime = std::move(rt);
            } else {
                ENGINE_LOG_WARN("Destruction: entity \"{}\": impact_fracture without the source mesh; it breaks into "
                                "its load-time pieces",
                                owner_id);
            }
        }
        most = std::max(most, inst.piece_count);
        pools.by_owner[e] = static_cast<std::uint32_t>(pools.instances.size());
        pools.instances.push_back(std::move(inst));
        place_pooled(pools, pools.instances.back(), world);
    }
    if (weights_.size() < most) weights_.resize(most);
    // A run-time fracture's job joins building_ (wait()) without growing it in the frame loop.
    std::size_t runtime = 0;
    for (const Instance& inst : pools.instances) runtime += inst.runtime ? 1 : 0;
    building_.reserve(building_.size() + runtime);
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
    // Run-time impact models (the pieces' own references go with the scene's assets).
    for (Instance& inst : pools.instances) {
        if (inst.runtime_model.valid()) assets.release_model(inst.runtime_model);
        inst.runtime_model = {};
        inst.impact = Impact::None;
    }
}

void SceneDestruction::activate(AssetManager& assets) {
    release(active_, assets, &prepared_);
    active_ = std::move(prepared_);
    prepared_ = Pools{};
    physics_ = nullptr;
    assets_ = &assets;
    upload_request_ = false;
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
    assets_ = nullptr;
    jobs_ = nullptr;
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
        inst.body_scale = scale;
        for (std::uint32_t i = 0; i < inst.piece_count; ++i) {
            Piece& piece = active_.pieces[inst.first_piece + i];
            const float mass = reg.get<const RigidBody>(piece.entity).mass;
            // The scale is baked into the hull (Piece::shape), so a later scale change or a
            // run-time fracture swaps the shape without allocating in the frame loop.
            std::string error;
            piece.shape = scale_cooked_shape(inst.tmpl->pieces[i].shape, scale, error);
            if (!piece.shape) {
                ENGINE_LOG_ERROR("Destruction: entity \"{}\": piece {}: {}", scene.id_of(inst.owner), i, error);
                continue;
            }
            physics.add_pooled_body(piece.entity, piece.shape, glm::vec3(1.0f), mass, material, kDebrisLayer);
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

float SceneDestruction::load_mass(const Instance& inst, std::uint32_t i) const {
    const Template& t = *inst.tmpl;
    return std::max(1e-3f, inst.mass * t.pieces[i].volume / std::max(1e-12f, t.volume));
}

void SceneDestruction::place_pooled(Pools& pools, Instance& inst, const glm::mat4& world) {
    auto& reg = pools.scene->registry();
    glm::vec3 p, scale;
    glm::quat q;
    decompose_transform(world, p, q, scale);
    for (std::uint32_t i = 0; i < inst.piece_count; ++i) {
        Piece& piece = pools.pieces[inst.first_piece + i];
        // Live pieces keep the scale they broke with (Piece::scale, set by fracture_one).
        if (piece.state != PieceState::Pooled || !pools.scene->valid(piece.entity)) continue;
        piece.scale = scale;
        reg.get<Transform>(piece.entity).set_local(glm::vec3(world * glm::vec4(piece_data(inst, i).centroid, 1.0f)), q,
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
        // An impact fracture breaks the children when its pieces come (swap or fallback).
        if (!impact_pending(e) && reg_has_children(e)) fracture_descendants(e, point, impulse);
        stats_.last_fracture_ms = ns_to_ms(Clock::now_ns() - start);
        stats_.max_fracture_ms = std::max(stats_.max_fracture_ms, stats_.last_fracture_ms);
    }
    return ok;
}

bool SceneDestruction::fracture_one(entt::entity e, const glm::vec3& point, const glm::vec3& impulse, bool play) {
    Instance* inst = find(e);
    Scene* scene = active_.scene;
    if (inst == nullptr || physics_ == nullptr || scene == nullptr || !scene->alive(e)) return false;
    if (inst->impact != Impact::None) return false;  // an impact fracture is waiting for its pieces
    auto& reg = scene->registry();
    Destructible* d = reg.try_get<Destructible>(e);
    if (d == nullptr || d->fractured) return false;
    // Opt-in run-time fracture around the point: the pieces come a few frames later (update()).
    if (play && d->desc.impact_fracture && start_impact(*inst, point, impulse)) return true;
    PhysicsWorld& world = physics_->world();

    const glm::mat4 w = world_of(*scene, e);
    glm::vec3 origin, scale;
    glm::quat rotation;
    decompose_transform(w, origin, rotation, scale);
    // The load-time hulls at the owner's scale now (run-time hulls were cut at it).
    if (!inst->runtime_pieces) rescale_pooled(*inst, glm::abs(scale));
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
    hide_descendants(*inst);

    // The impulse goes mostly to the pieces near the point.
    const Template& t = pieces_template(*inst);
    const std::uint32_t count = live_count(*inst);
    const float radius = std::max(1e-3f, 0.35f * glm::length((t.bounds_max - t.bounds_min) * glm::abs(scale)));
    float sum = 0.0f;
    for (std::uint32_t i = 0; i < count; ++i) {
        const glm::vec3 c(w * glm::vec4(piece_data(*inst, i).centroid, 1.0f));
        const float r = glm::length(c - point) / radius;
        weights_[i] = 1.0f / (1.0f + r * r);
        sum += weights_[i];
    }
    const float strength = glm::length(impulse);
    inst->alive = 0;
    for (std::uint32_t i = 0; i < count; ++i) {
        Piece& p = active_.pieces[inst->first_piece + i];
        if (!scene->alive(p.entity)) continue;
        const glm::vec3 c(w * glm::vec4(piece_data(*inst, i).centroid, 1.0f));
        p.scale = scale;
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
    if (play) play_effect(*inst, point);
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

void SceneDestruction::play_effect(Instance& inst, const glm::vec3& point) {
    Scene* scene = active_.scene;
    if (inst.effect == entt::null || scene == nullptr || !scene->alive(inst.effect)) return;
    auto& reg = scene->registry();
    reg.get<Transform>(inst.effect).set_position(point);
    Particles& pc = reg.get<Particles>(inst.effect);
    pc.playing = true;
    ++pc.play_generation;
    pc.age = 0.0f;
    pc.idle_time = 0.0f;
}

void SceneDestruction::collect_hidden(Pools& pools, entt::entity e) {
    auto& reg = pools.scene->registry();
    const Hierarchy* h = reg.try_get<Hierarchy>(e);
    if (h == nullptr) return;
    for (entt::entity c = h->first_child; c != entt::null; c = reg.get<Hierarchy>(c).next_sibling) {
        if (reg.all_of<Destructible>(c)) continue;  // its own behaviour, subtree included
        Hidden hidden;
        hidden.entity = c;
        pools.hidden.push_back(hidden);
        collect_hidden(pools, c);
    }
}

void SceneDestruction::hide_descendants(Instance& inst) {
    Scene& scene = *active_.scene;
    auto& reg = scene.registry();
    for (std::uint32_t i = 0; i < inst.hidden_count; ++i) {
        Hidden& h = active_.hidden[inst.first_hidden + i];
        h.had_mesh = h.had_body = false;
        if (!scene.alive(h.entity)) continue;
        if (MeshRenderer* m = reg.try_get<MeshRenderer>(h.entity)) {
            h.had_mesh = true;
            h.mesh_visible = m->visible;
            m->visible = false;
        }
        const PhysicsBody* pb = physics_ != nullptr ? physics_->find(h.entity) : nullptr;
        if (pb != nullptr && pb->enabled && pb->body.valid()) {
            h.had_body = true;
            physics_->set_body_enabled(h.entity, false);
        }
    }
}

void SceneDestruction::show_descendants(Instance& inst) {
    Scene& scene = *active_.scene;
    auto& reg = scene.registry();
    for (std::uint32_t i = 0; i < inst.hidden_count; ++i) {
        Hidden& h = active_.hidden[inst.first_hidden + i];
        if (!scene.alive(h.entity)) continue;
        if (h.had_mesh) {
            if (MeshRenderer* m = reg.try_get<MeshRenderer>(h.entity)) m->visible = h.mesh_visible;
        }
        if (h.had_body && physics_ != nullptr) physics_->set_body_enabled(h.entity, true);
        h.had_mesh = h.had_body = false;
    }
}

void SceneDestruction::rescale_pooled(Instance& inst, const glm::vec3& scale) {
    if (physics_ == nullptr || glm::all(glm::lessThanEqual(glm::abs(scale - inst.body_scale), glm::vec3(1e-4f)))) return;
    inst.body_scale = scale;
    for (std::uint32_t i = 0; i < inst.piece_count; ++i) {
        Piece& p = active_.pieces[inst.first_piece + i];
        std::string error;
        CookedShapeRef shape = scale_cooked_shape(inst.tmpl->pieces[i].shape, scale, error);
        if (!shape) {
            ENGINE_LOG_ERROR("Destruction: entity \"{}\": piece {}: {}", active_.scene->id_of(inst.owner), i, error);
            continue;
        }
        if (physics_->set_body_shape(p.entity, shape, load_mass(inst, i))) p.shape = std::move(shape);
    }
}

// ---- Impact fracture ----------------------------------------------------------------------------------

bool SceneDestruction::start_impact(Instance& inst, const glm::vec3& point, const glm::vec3& impulse) {
    // Needs the instance's job slot free (a cancelled job may still run) and workers: the cut
    // never runs on the main thread.
    if (!inst.runtime || !inst.runtime->done.load(std::memory_order_acquire) || jobs_ == nullptr || !jobs_->running() ||
        assets_ == nullptr) {
        return false;
    }
    const Scene& scene = *active_.scene;
    const fracture::DestructibleDesc& desc = scene.registry().get<const Destructible>(inst.owner).desc;
    const glm::mat4 w = world_of(scene, inst.owner);
    glm::vec3 origin, scale;
    glm::quat rotation;
    decompose_transform(w, origin, rotation, scale);
    scale = glm::abs(scale);
    const float largest = std::max(1e-6f, std::max(scale.x, std::max(scale.y, scale.z)));
    Template& t = *inst.runtime;
    t.has_impact = true;
    t.impact_point = glm::vec3(glm::inverse(w) * glm::vec4(point, 1.0f));
    t.impact_radius = desc.impact_radius > 0.0f ? desc.impact_radius / largest : 0.0f;
    t.impact_share = desc.impact_share;
    t.hull_scale = scale;
    t.jobs = jobs_;
    t.ok = false;
    t.done.store(false, std::memory_order_release);
    std::erase_if(building_, [](const std::shared_ptr<Template>& b) { return b->done.load(std::memory_order_acquire); });
    building_.push_back(inst.runtime);  // capacity reserved at materialize
    jobs_->submit([rt = inst.runtime] { build(*rt); }, JobPriority::High);

    inst.impact = Impact::Building;
    inst.upload_requested = false;
    inst.impact_steps = 0;
    inst.impact_frames = 0;
    inst.impact_start_ns = Clock::now_ns();
    inst.impact_point = point;
    inst.impact_impulse = impulse;
    // The effect hides the wait for the pieces.
    play_effect(inst, point);
    return true;
}

bool SceneDestruction::impact_pending(entt::entity e) const {
    const Instance* inst = find(e);
    return inst != nullptr && inst->impact != Impact::None;
}

bool SceneDestruction::take_upload_request() {
    // A registered run-time model that finished on the job system: upload it now (one frame
    // earlier than waiting for update()).
    if (assets_ != nullptr) {
        for (Instance& inst : active_.instances) {
            if (inst.impact != Impact::Registered || inst.upload_requested) continue;
            const AssetSlot* s = assets_->model(inst.runtime_model);
            if (s != nullptr && s->settled() && s->version > 0) {
                inst.upload_requested = true;
                upload_request_ = true;
            }
        }
    }
    const bool r = upload_request_;
    upload_request_ = false;
    return r;
}

void SceneDestruction::load_time_models(bool prepared, std::vector<ModelHandle>& out) const {
    for (const auto& t : (prepared ? prepared_ : active_).templates) {
        if (t->handle.valid()) out.push_back(t->handle);
    }
}

void SceneDestruction::render_reserve(bool prepared, std::uint32_t& batches, std::uint32_t& objects) const {
    const Pools& pools = prepared ? prepared_ : active_;
    for (const Instance& inst : pools.instances) {
        if (!inst.runtime || !inst.tmpl->materials) continue;
        // One run-time model per instance at a time: every chunk x part (the source's materials and
        // the interior) x level of detail, and every chunk drawn at once.
        const auto parts = static_cast<std::uint32_t>(inst.tmpl->materials->size());
        batches += inst.piece_count * std::max(1u, parts) * 4u;
        objects += inst.piece_count;
    }
}

void SceneDestruction::point_pieces(Instance& inst, ModelHandle model, const std::string& name, std::uint32_t count) {
    auto& reg = active_.scene->registry();
    for (std::uint32_t i = 0; i < count && i < inst.piece_count; ++i) {
        const entt::entity e = active_.pieces[inst.first_piece + i].entity;
        if (!active_.scene->valid(e)) continue;
        MeshRenderer& m = reg.get<MeshRenderer>(e);
        if (m.handle == model) continue;
        // Each piece holds a reference to the model it shows (released with the scene's assets).
        assets_->add_reference(model);
        assets_->release_model(m.handle);
        m.handle = model;
        m.model = name;
    }
}

void SceneDestruction::register_impact(Instance& inst) {
    const std::int64_t start = Clock::now_ns();
    Template& t = *inst.runtime;
    if (t.pieces.empty() || t.pieces.size() > inst.piece_count) {
        fallback_impact(inst, "the run-time cut made a different number of pieces");
        return;
    }
    t.name = std::format("impact:{}#{}", inst.tmpl->model, next_name_++);
    std::string error;
    const ModelHandle h = assets_->add_generated_model(t.name, std::move(t.generated), error);
    t.generated = ModelData{};
    if (!h.valid()) {
        ENGINE_LOG_ERROR("Destruction: {}: {}", t.name, error);
        fallback_impact(inst, "registering the run-time model failed");
        return;
    }
    inst.runtime_model = h;
    inst.runtime_count = static_cast<std::uint32_t>(t.pieces.size());
    // Still hidden: the pieces show the run-time model once they break (swap_impact).
    point_pieces(inst, h, t.name, inst.runtime_count);
    inst.impact = Impact::Registered;
    stats_.last_impact_job_ms = t.build_ms;
    stats_.last_impact_register_ms = ns_to_ms(Clock::now_ns() - start);
}

void SceneDestruction::swap_impact(Instance& inst) {
    const std::int64_t start = Clock::now_ns();
    const Template& t = *inst.runtime;
    // The pooled bodies are out of the world: swapping their shapes allocates nothing.
    for (std::uint32_t i = 0; i < inst.runtime_count; ++i) {
        const Piece& p = active_.pieces[inst.first_piece + i];
        const float mass = std::max(1e-3f, inst.mass * t.pieces[i].volume / std::max(1e-12f, t.volume));
        physics_->set_body_shape(p.entity, t.pieces[i].shape, mass);
    }
    inst.runtime_pieces = true;
    inst.impact = Impact::None;
    if (!inst.upload_requested) upload_request_ = true;  // settled without the session asking (no renderer)
    if (!fracture_one(inst.owner, inst.impact_point, inst.impact_impulse, false)) {
        drop_runtime(inst);  // the owner went away meanwhile
        return;
    }
    if (reg_has_children(inst.owner)) fracture_descendants(inst.owner, inst.impact_point, inst.impact_impulse);
    ++stats_.impact_fractures;
    stats_.last_impact_swap_ms = ns_to_ms(Clock::now_ns() - start);
    stats_.last_impact_wait_ms = ns_to_ms(Clock::now_ns() - inst.impact_start_ns);
    stats_.last_impact_steps = inst.impact_steps;
    stats_.last_impact_frames = inst.impact_frames;
    ENGINE_LOG_INFO("Destruction: entity \"{}\" broke around the impact into {} pieces: {:.1f} ms after the hit "
                    "({} steps, {} frames; {:.1f} ms cut on a worker, {:.2f} ms register, {:.2f} ms swap)",
                    active_.scene->id_of(inst.owner), inst.runtime_count, stats_.last_impact_wait_ms, inst.impact_steps,
                    inst.impact_frames, t.build_ms, stats_.last_impact_register_ms, stats_.last_impact_swap_ms);
}

void SceneDestruction::fallback_impact(Instance& inst, const char* why) {
    if (inst.impact == Impact::Registered) drop_runtime(inst);
    inst.impact = Impact::None;
    ++stats_.impact_fallbacks;
    const Template& rt = *inst.runtime;
    const bool cut = rt.done.load(std::memory_order_acquire) && rt.ok;
    ENGINE_LOG_INFO("Destruction: entity \"{}\": {} ({} steps, {} frames after the hit; run-time cut {}); it breaks into "
                    "its load-time pieces",
                    active_.scene->id_of(inst.owner), why, inst.impact_steps, inst.impact_frames,
                    cut ? std::format("{:.1f} ms on a worker", rt.build_ms) : std::string("not finished"));
    if (fracture_one(inst.owner, inst.impact_point, inst.impact_impulse, false) && reg_has_children(inst.owner)) {
        fracture_descendants(inst.owner, inst.impact_point, inst.impact_impulse);
    }
}

void SceneDestruction::drop_runtime(Instance& inst) {
    if (inst.runtime_pieces && physics_ != nullptr) {
        // The pieces are back in the pool (out of the world): no allocation.
        for (std::uint32_t i = 0; i < inst.runtime_count; ++i) {
            const Piece& p = active_.pieces[inst.first_piece + i];
            if (p.shape) physics_->set_body_shape(p.entity, p.shape, load_mass(inst, i));
        }
    }
    inst.runtime_pieces = false;
    if (inst.runtime_model.valid()) {
        point_pieces(inst, inst.tmpl->handle, inst.tmpl->name, inst.runtime_count);
        assets_->release_cpu_data(inst.runtime_model.index);  // on a worker with a job system
        assets_->release_model(inst.runtime_model);
        inst.runtime_model = {};
        upload_request_ = true;  // the renderer releases its GPU copy (models-only request)
    }
    inst.runtime_count = 0;
    if (inst.has_rest) place_pooled(active_, inst, inst.rest_world);
}

void SceneDestruction::poll_impact(Instance& inst) {
    ++inst.impact_frames;
    if (inst.impact == Impact::Building) {
        if (!inst.runtime->done.load(std::memory_order_acquire)) return;
        if (!inst.runtime->ok) {
            if (!inst.failure_logged) {
                inst.failure_logged = true;
                ENGINE_LOG_ERROR("Destruction: entity \"{}\": run-time fracture: {}", active_.scene->id_of(inst.owner),
                                 inst.runtime->error);
            }
            fallback_impact(inst, "the run-time fracture failed");
            return;
        }
        register_impact(inst);
        if (inst.impact != Impact::Registered) return;
    }
    if (inst.impact != Impact::Registered) return;
    const AssetSlot* s = assets_->model(inst.runtime_model);
    if (s == nullptr || (s->settled() && s->version == 0)) {
        fallback_impact(inst, "the run-time model did not load");
        return;
    }
    const bool ready = wait_for_upload_ ? assets_->model_uploaded(inst.runtime_model) : s->settled();
    if (ready) swap_impact(inst);
}

// ---- Restore, queries ------------------------------------------------------------------------------------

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
    p.scale = scale;
    reg.get<Transform>(p.entity).set_local(
        glm::vec3(inst.rest_world * glm::vec4(piece_data(inst, p.chunk).centroid, 1.0f)), q, p.scale);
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
    if (inst->impact != Impact::None) {
        // Cancelled before the pieces came: nothing of the entity changed yet (a job still
        // running finishes and is ignored).
        if (inst->impact == Impact::Registered) drop_runtime(*inst);
        inst->impact = Impact::None;
        return true;
    }
    auto& reg = scene->registry();
    Destructible* d = reg.try_get<Destructible>(e);
    if (d == nullptr || !d->fractured) return false;
    for (std::uint32_t i = 0; i < inst->piece_count; ++i) return_to_pool(*inst, active_.pieces[inst->first_piece + i]);
    inst->alive = 0;
    if (inst->runtime_pieces || inst->runtime_model.valid()) drop_runtime(*inst);
    if (MeshRenderer* m = reg.try_get<MeshRenderer>(e)) m->visible = inst->owner_visible;
    if (inst->owner_had_body && physics_ != nullptr) physics_->set_body_enabled(e, true);
    show_descendants(*inst);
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
    // Impact fractures still waiting for their pieces: past the deadline the load-time pieces
    // break the entity (before this step's contacts, so a hit counts from the next step).
    for (Instance& inst : active_.instances) {
        if (inst.impact == Impact::None) continue;
        if (++inst.impact_steps > impact_deadline_) fallback_impact(inst, "its run-time pieces missed the deadline");
    }
    // Hard enough contacts break destructible entities.
    for (const SceneContactEvent& ev : physics_->events()) {
        if (ev.type != PhysicsEventType::CollisionBegin || ev.impulse <= 0.0f) continue;
        for (const bool first : {true, false}) {
            const entt::entity target = first ? ev.a : ev.b, other = first ? ev.b : ev.a;
            const Destructible* d = reg.try_get<Destructible>(target);
            if (d == nullptr || d->fractured || d->desc.strength <= 0.0f || ev.impulse < d->desc.strength) continue;
            const glm::vec3 push = first ? -ev.normal : ev.normal;  // on the target, away from the other body
            if (!fracture(target, ev.point, push * ev.impulse)) continue;
            if (impact_pending(target)) continue;  // still whole: the other body bounces off it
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
        if (inst.impact != Impact::None) poll_impact(inst);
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
