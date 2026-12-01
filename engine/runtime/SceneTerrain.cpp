#include "runtime/SceneTerrain.h"

#include <chrono>
#include <format>
#include <filesystem>
#include <thread>

#include "assets/AssetManager.h"
#include "core/JobSystem.h"
#include "core/Log.h"
#include "core/Profiler.h"
#include "scene/Scene.h"

namespace engine {

SceneTerrain::~SceneTerrain() { wait(); }

void SceneTerrain::run(Build& b) {
    ENGINE_PROFILE_SCOPE("Terrain build");
    b.heights = terrain::build_heightfield(b.shape, b.jobs, b.error);
    if (b.heights && b.collider) {
        const auto start = std::chrono::steady_clock::now();
        b.shape_ref = cook_heightfield(b.heights->heights, b.heights->samples, b.heights->spacing, 0.01f, b.error);
        b.cook_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    }
    b.done.store(true, std::memory_order_release);
}

glm::vec3 SceneTerrain::origin_of(const Scene& scene, entt::entity e, float size) {
    glm::mat4 world(1.0f);
    for (entt::entity x = e; x != entt::null; x = scene.parent(x)) {
        world = scene.registry().get<Transform>(x).local_matrix() * world;
    }
    return glm::vec3(world[3]) - glm::vec3(0.5f * size, 0.0f, 0.5f * size);
}

bool SceneTerrain::prepare(const Scene& scene, const std::filesystem::path& game_folder, JobSystem* jobs) {
    const Terrain* found = nullptr;
    std::uint64_t first = ~0ull;
    std::string id;
    for (auto [e, t, eid] : scene.registry().view<const Terrain, const EntityId>().each()) {
        (void)e;
        if (eid.order < first) {
            first = eid.order;
            found = &t;
            id = eid.value;
        }
    }
    if (found == nullptr) {
        prepared_.reset();
        return true;
    }
    terrain::TerrainShape shape = found->desc.shape;
    if (!shape.procedural()) {
        std::filesystem::path file;
        std::string error;
        if (!resolve_game_path(game_folder, shape.heightmap, file, error)) {
            if (!prepared_ || prepared_->error != error) {
                ENGINE_LOG_ERROR("Terrain (entity \"{}\"): heightmap: {}; the scene has no terrain", id, error);
            }
            auto failed = std::make_shared<Build>();
            failed->error = error;
            failed->done = true;
            failed->logged = true;
            prepared_ = failed;
            return true;
        }
        shape.heightmap_file = file.string();
        std::error_code ec;
        const auto stamp = std::filesystem::last_write_time(file, ec);
        shape.heightmap_stamp = ec ? 0 : static_cast<std::uint64_t>(stamp.time_since_epoch().count());
    }
    auto matches = [&](const std::shared_ptr<Build>& b) {
        return b && b->shape == shape && b->collider == found->collider && b->version != 0;
    };
    auto settle = [&](const std::shared_ptr<Build>& b) {
        if (!b->done.load(std::memory_order_acquire)) return false;
        if (!b->logged) {
            b->logged = true;
            if (b->heights) {
                ENGINE_LOG_INFO("Terrain (entity \"{}\"): {:.0f} m, {}x{} samples, heights {:.1f} .. {:.1f} m, built in "
                                "{:.0f} ms{}",
                                id, b->heights->size, b->heights->samples, b->heights->samples, b->heights->min_height,
                                b->heights->max_height, b->heights->build_ms,
                                b->shape_ref ? std::format(", physics height field cooked in {:.0f} ms", b->cook_ms)
                                             : std::string(", no collider"));
                if (!b->heights->warning.empty()) ENGINE_LOG_WARN("Terrain: {}", b->heights->warning);
            }
            if (!b->error.empty()) ENGINE_LOG_ERROR("Terrain (entity \"{}\"): {}", id, b->error);
        }
        return true;
    };
    if (matches(active_)) {
        prepared_ = active_;
        return true;
    }
    if (matches(prepared_)) return settle(prepared_);
    if (matches(building_)) {
        prepared_ = building_;
        return settle(prepared_);
    }
    auto b = std::make_shared<Build>();
    b->shape = shape;
    b->version = next_version_++;
    b->jobs = jobs;
    b->collider = found->collider;
    building_ = prepared_ = b;
    if (jobs != nullptr && jobs->worker_count() > 0) {
        jobs->submit([b] { run(*b); }, JobPriority::Background);
    } else {
        run(*b);
    }
    return settle(b);
}

void SceneTerrain::wait() {
    if (!building_) return;
    while (!building_->done.load(std::memory_order_acquire)) std::this_thread::sleep_for(std::chrono::milliseconds(1));
}

void SceneTerrain::activate() { active_ = prepared_; }

void SceneTerrain::clear() { prepared_.reset(); }

}  // namespace engine
