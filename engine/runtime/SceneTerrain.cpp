#include "runtime/SceneTerrain.h"

#include <algorithm>
#include <chrono>
#include <format>
#include <filesystem>
#include <thread>
#include <vector>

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
        b.shape_ref = cook_heightfield(b.heights->heights, b.heights->samples, b.heights->spacing, 0.01f, b.error,
                                       b.heights->holes);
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
    struct Found {
        const Terrain* t;
        std::uint64_t order;
        std::string id;
    };
    std::vector<Found> found;
    for (auto [e, t, eid] : scene.registry().view<const Terrain, const EntityId>().each()) {
        (void)e;
        found.push_back({&t, eid.order, eid.value});
    }
    std::sort(found.begin(), found.end(), [](const Found& a, const Found& b) { return a.order < b.order; });
    bool ready = true;
    for (std::size_t k = 0; k < slots_.size(); ++k) {
        if (k >= found.size()) {
            slots_[k].prepared.reset();
            continue;
        }
        ready = prepare_slot(slots_[k], *found[k].t, found[k].id, game_folder, jobs) && ready;
    }
    return ready;
}

bool SceneTerrain::prepare_slot(Slot& slot, const Terrain& found, const std::string& id,
                                const std::filesystem::path& game_folder, JobSystem* jobs) {
    terrain::TerrainShape shape = found.desc.shape;
    auto fail = [&](const std::string& what, const std::string& error) {
        if (!slot.prepared || slot.prepared->error != error) {
            ENGINE_LOG_ERROR("Terrain (entity \"{}\"): {}: {}; the terrain is left out", id, what, error);
        }
        auto failed = std::make_shared<Build>();
        failed->error = error;
        failed->done = true;
        failed->logged = true;
        failed->entity = id;
        slot.prepared = failed;
        return true;
    };
    auto resolve = [&](const std::string& rel, std::string& file_out, std::uint64_t& stamp_out, std::string& error) {
        std::filesystem::path file;
        if (!resolve_game_path(game_folder, rel, file, error)) return false;
        file_out = file.string();
        std::error_code ec;
        const auto stamp = std::filesystem::last_write_time(file, ec);
        stamp_out = ec ? 0 : static_cast<std::uint64_t>(stamp.time_since_epoch().count());
        return true;
    };
    if (!shape.procedural()) {
        std::string error;
        if (!resolve(shape.heightmap, shape.heightmap_file, shape.heightmap_stamp, error)) return fail("heightmap", error);
    }
    if (!shape.hole_mask.empty()) {
        std::string error;
        if (!resolve(shape.hole_mask, shape.hole_mask_file, shape.hole_mask_stamp, error)) return fail("hole_mask", error);
    }
    auto matches = [&](const std::shared_ptr<Build>& b) {
        return b && b->shape == shape && b->collider == found.collider && b->version != 0;
    };
    auto settle = [&](const std::shared_ptr<Build>& b) {
        if (!b->done.load(std::memory_order_acquire)) return false;
        b->entity = id;
        if (!b->logged) {
            b->logged = true;
            if (b->heights) {
                const terrain::TerrainHeightfield& h = *b->heights;
                ENGINE_LOG_INFO("Terrain (entity \"{}\"): {:.0f} m, {}x{} samples, heights {:.1f} .. {:.1f} m, built in "
                                "{:.0f} ms{}",
                                id, h.size, h.samples, h.samples, h.min_height, h.max_height, h.build_ms,
                                b->shape_ref ? std::format(", physics height field cooked in {:.0f} ms", b->cook_ms)
                                             : std::string(", no collider"));
                if (h.erosion_ms > 0.0) {
                    ENGINE_LOG_INFO("Terrain (entity \"{}\"): erosion {:.0f} ms: {} droplets, thermal {} passes; "
                                    "lowered up to {:.2f} m, raised up to {:.2f} m, mean change {:.3f} m",
                                    id, h.erosion_ms, h.erosion_droplets, b->shape.erosion_sim.thermal_iterations,
                                    h.erosion_max_lowered, h.erosion_max_raised, h.erosion_mean_change);
                }
                if (h.hole_samples > 0) {
                    ENGINE_LOG_INFO("Terrain (entity \"{}\"): {} hole samples ({} shapes{})", id, h.hole_samples,
                                    b->shape.holes.size(), b->shape.hole_mask.empty() ? "" : " and a mask");
                }
                if (!h.warning.empty()) ENGINE_LOG_WARN("Terrain: {}", h.warning);
            }
            if (!b->error.empty()) ENGINE_LOG_ERROR("Terrain (entity \"{}\"): {}", id, b->error);
        }
        return true;
    };
    if (matches(slot.active)) {
        slot.prepared = slot.active;
        slot.prepared->entity = id;
        return true;
    }
    if (matches(slot.prepared)) return settle(slot.prepared);
    if (matches(slot.building)) {
        slot.prepared = slot.building;
        return settle(slot.prepared);
    }
    auto b = std::make_shared<Build>();
    b->shape = shape;
    b->version = next_version_++;
    b->jobs = jobs;
    b->collider = found.collider;
    b->entity = id;
    slot.building = slot.prepared = b;
    if (jobs != nullptr && jobs->worker_count() > 0) {
        jobs->submit([b] { run(*b); }, JobPriority::Background);
    } else {
        run(*b);
    }
    return settle(b);
}

void SceneTerrain::wait() {
    for (Slot& slot : slots_) {
        if (!slot.building) continue;
        while (!slot.building->done.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
}

void SceneTerrain::activate() {
    for (Slot& slot : slots_) slot.active = slot.prepared;
}

void SceneTerrain::clear() {
    for (Slot& slot : slots_) slot.prepared.reset();
}

SceneTerrain::BuildList SceneTerrain::active_all() const {
    BuildList out{};
    for (std::size_t k = 0; k < slots_.size(); ++k) out[k] = usable(slots_[k].active);
    return out;
}

SceneTerrain::BuildList SceneTerrain::prepared_all() const {
    BuildList out{};
    for (std::size_t k = 0; k < slots_.size(); ++k) out[k] = usable(slots_[k].prepared);
    return out;
}

bool SceneTerrain::replace_heights(std::size_t k, std::shared_ptr<const terrain::TerrainHeightfield> heights) {
    if (k >= slots_.size() || !heights) return false;
    const std::shared_ptr<Build>& b = slots_[k].active;
    if (!b || !b->heights || b->heights->samples != heights->samples) return false;
    b->heights = std::move(heights);
    b->version = next_version_++;
    return true;
}

const SceneTerrain::Build* SceneTerrain::active_of(std::string_view entity_id) const {
    for (const Slot& slot : slots_) {
        if (const Build* b = usable(slot.active); b != nullptr && b->entity == entity_id) return b;
    }
    return nullptr;
}

}  // namespace engine
