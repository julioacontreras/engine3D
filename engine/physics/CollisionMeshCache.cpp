#include "physics/CollisionMeshCache.h"

#include <algorithm>
#include <format>
#include <thread>

#include "assets/AssetManager.h"
#include "assets/GltfLoader.h"
#include "core/JobSystem.h"
#include "core/Log.h"
#include "core/Time.h"
#include "scene/Scene.h"

namespace engine {
namespace {

// The glTF mesh a mesh renderer selects (-1 = the whole model), or -2 if the name is unknown.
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

}  // namespace

CollisionMeshCache::~CollisionMeshCache() { wait(); }

void CollisionMeshCache::run(Task& task) {
    const std::int64_t start = Clock::now_ns();
    std::shared_ptr<const ModelData> model = task.model;
    if (!model) {
        auto loaded = std::make_shared<ModelData>();
        GltfLoadOptions options;
        options.load_textures = false;
        std::string error;
        if (!load_gltf_model(task.file, options, *loaded, error)) {
            task.error = std::format("reading the model's geometry failed: {}", error);
            task.done.store(true, std::memory_order_release);
            return;
        }
        model = std::move(loaded);
    }
    const std::int32_t mesh = resolve_mesh(*model, task.mesh_index, task.mesh_name);
    if (mesh == -2) {
        task.error = task.mesh_name.empty() ? std::format("the model has no mesh {}", task.mesh_index)
                                            : std::format("the model has no mesh named \"{}\"", task.mesh_name);
        task.done.store(true, std::memory_order_release);
        return;
    }
    // One mesh is placed at the entity's origin (as the renderer draws it): undo its node transform.
    const glm::mat4 to_local = mesh >= 0 ? glm::inverse(model->meshes[static_cast<std::size_t>(mesh)].node_world)
                                         : glm::mat4(1.0f);
    std::vector<glm::vec3> vertices;
    std::vector<std::uint32_t> indices;
    std::vector<std::uint32_t> remap(model->vertices.size(), ~0u);
    for (const ModelPrimitive& p : model->primitives) {
        if (mesh >= 0 && p.mesh != static_cast<std::uint32_t>(mesh)) continue;
        if (mesh >= 0 && p.node != model->meshes[static_cast<std::size_t>(mesh)].first_node) continue;
        for (std::uint32_t i = p.first_index; i < p.first_index + p.index_count && i < model->indices.size(); ++i) {
            const std::uint32_t v = model->indices[i];
            if (v >= model->vertices.size()) continue;
            if (remap[v] == ~0u) {
                remap[v] = static_cast<std::uint32_t>(vertices.size());
                vertices.push_back(glm::vec3(to_local * glm::vec4(model->vertices[v].position, 1.0f)));
            }
            indices.push_back(remap[v]);
        }
    }
    std::string error;
    task.shape = task.convex_hull ? cook_convex_hull(vertices, error) : cook_triangle_mesh(vertices, indices, error);
    if (!task.shape) task.error = error;
    task.ms = ns_to_ms(Clock::now_ns() - start);
    task.done.store(true, std::memory_order_release);
}

const CollisionMeshCache::Entry* CollisionMeshCache::find_entry(const std::string& model, std::uint64_t version,
                                                                std::int32_t mesh_index, const std::string& mesh_name,
                                                                bool hull) const {
    for (const Entry& e : entries_) {
        if (e.version == version && e.mesh_index == mesh_index && e.convex_hull == hull && e.model == model &&
            e.mesh_name == mesh_name) {
            return &e;
        }
    }
    return nullptr;
}

bool CollisionMeshCache::prepare(const Scene& scene, const AssetManager& assets, JobSystem* jobs) {
    bool all_done = true;
    const auto& reg = scene.registry();
    for (auto [e, collider, mesh] : reg.view<const Collider, const MeshRenderer>().each()) {
        if (!collider.from_model) continue;
        const AssetSlot* slot = assets.model(mesh.handle);
        if (slot == nullptr) continue;  // failed to load: ScenePhysics reports it
        const bool hull = collider.shape == ColliderShape::ConvexHull;
        if (const Entry* found = find_entry(slot->path, slot->version, mesh.mesh_index, mesh.mesh_name, hull)) {
            if (!found->task->done.load(std::memory_order_acquire)) all_done = false;
            continue;
        }
        Entry entry;
        entry.model = slot->path;
        entry.version = slot->version;
        entry.mesh_index = mesh.mesh_index;
        entry.mesh_name = mesh.mesh_name;
        entry.convex_hull = hull;
        entry.task = std::make_shared<Task>();
        entry.task->model = slot->model;  // may be null (released after an upload): read from the file
        entry.task->file = slot->absolute;
        entry.task->mesh_index = mesh.mesh_index;
        entry.task->mesh_name = mesh.mesh_name;
        entry.task->convex_hull = hull;
        std::shared_ptr<Task> task = entry.task;
        entries_.push_back(std::move(entry));
        if (jobs != nullptr && jobs->running()) {
            jobs->submit([task] { run(*task); }, JobPriority::Background);
            all_done = false;
        } else {
            run(*task);
        }
    }
    // Report finished cooks once.
    for (Entry& entry : entries_) {
        if (entry.logged || !entry.task->done.load(std::memory_order_acquire)) continue;
        entry.logged = true;
        if (entry.task->shape) {
            const std::uint32_t tris = cooked_triangle_count(*entry.task->shape);
            ENGINE_LOG_INFO("Physics: {} collider for {} cooked in {:.1f} ms on a worker{}",
                            entry.convex_hull ? "convex hull" : "triangle mesh", entry.model, entry.task->ms,
                            tris > 0 ? std::format(" ({} triangles)", tris) : std::string());
        }
        entry.task->model.reset();  // the CPU geometry is no longer needed here
    }
    return all_done;
}

void CollisionMeshCache::wait() {
    for (const Entry& e : entries_) {
        while (!e.task->done.load(std::memory_order_acquire)) std::this_thread::yield();
    }
}

CookedShapeRef CollisionMeshCache::find(const MeshRenderer& mesh, const AssetManager& assets, bool convex_hull,
                                        std::string& error) const {
    const AssetSlot* slot = assets.model(mesh.handle);
    if (slot == nullptr) {
        error = "the entity's mesh_renderer model did not load";
        return nullptr;
    }
    const Entry* e = find_entry(slot->path, slot->version, mesh.mesh_index, mesh.mesh_name, convex_hull);
    if (e == nullptr || !e->task->done.load(std::memory_order_acquire)) {
        error = std::format("no collision shape was prepared for {} (model colliders are cooked while a scene "
                            "loads; an entity spawned during play needs an entity of the scene file with the same "
                            "model collider)",
                            slot->path);
        return nullptr;
    }
    if (!e->task->shape) {
        error = e->task->error;
        return nullptr;
    }
    return e->task->shape;
}

void CollisionMeshCache::collect_unused() {
    std::erase_if(entries_, [](const Entry& e) {
        if (!e.task->done.load(std::memory_order_acquire)) return false;
        return !e.task->shape || !cooked_shape_in_use(*e.task->shape);
    });
}

}  // namespace engine
