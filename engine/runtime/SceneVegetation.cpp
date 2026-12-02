#include "runtime/SceneVegetation.h"

#include <chrono>
#include <thread>

#include "core/JobSystem.h"
#include "core/Log.h"
#include "core/Profiler.h"
#include "scene/Scene.h"

namespace engine {

SceneVegetation::~SceneVegetation() { wait(); }

void SceneVegetation::run(Build& b) {
    ENGINE_PROFILE_SCOPE("Vegetation scatter");
    const auto start = std::chrono::steady_clock::now();
    vegetation::ScatterInput in;
    in.heights = b.heights.get();
    in.material = b.material;
    in.origin = b.origin;
    in.water = b.water;
    in.seed = b.seed;
    b.instances.resize(b.layers.size());
    for (std::size_t i = 0; i < b.layers.size(); ++i) {
        vegetation::LayerResult r = vegetation::scatter_layer(in, b.layers[i], static_cast<std::uint32_t>(i));
        if (r.truncated) {
            ENGINE_LOG_WARN("Vegetation layer \"{}\": more than {} instances pass the rules; the rest are dropped (lower "
                            "the density or narrow the rules)",
                            b.layers[i].name, vegetation::kMaxInstancesPerLayer);
        }
        b.total += r.instances.size();
        b.instances[i] = std::make_shared<const std::vector<vegetation::Instance>>(std::move(r.instances));
    }
    b.build_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    b.done.store(true, std::memory_order_release);
}

bool SceneVegetation::prepare(const Scene& scene, std::shared_ptr<const terrain::TerrainHeightfield> heights,
                              std::uint64_t terrain_version, const terrain::TerrainMaterial& material,
                              const glm::vec3& origin, const vegetation::WaterLine& water, JobSystem* jobs) {
    const Vegetation* found = nullptr;
    std::uint64_t first = ~0ull;
    for (auto [e, v, id] : scene.registry().view<const Vegetation, const EntityId>().each()) {
        (void)e;
        if (id.order < first) {
            first = id.order;
            found = &v;
        }
    }
    if (found == nullptr || !heights || found->desc.layers.empty()) {
        prepared_.reset();
        return true;
    }
    auto matches = [&](const std::shared_ptr<Build>& b) {
        return b && b->layers == found->desc.layers && b->seed == found->desc.seed && b->terrain_version == terrain_version &&
               b->heights == heights && b->material == material && b->origin == origin &&
               b->water.has_sea == water.has_sea && b->water.sea_level == water.sea_level &&
               b->water.beach_height == water.beach_height;
    };
    auto settle = [&](const std::shared_ptr<Build>& b) {
        if (!b->done.load(std::memory_order_acquire)) return false;
        if (!b->logged) {
            b->logged = true;
            ENGINE_LOG_INFO("Vegetation: {} layers, {} instances scattered in {:.0f} ms", b->layers.size(), b->total,
                            b->build_ms);
            for (std::size_t i = 0; i < b->layers.size(); ++i) {
                ENGINE_LOG_INFO("  layer \"{}\" ({}): {} instances", b->layers[i].name, b->layers[i].model,
                                b->instances[i] ? b->instances[i]->size() : 0u);
            }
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
    b->layers = found->desc.layers;
    b->seed = found->desc.seed;
    b->terrain_version = terrain_version;
    b->material = material;
    b->origin = origin;
    b->water = water;
    b->heights = std::move(heights);
    b->version = next_version_++;
    building_ = prepared_ = b;
    if (jobs != nullptr && jobs->worker_count() > 0) {
        jobs->submit([b] { run(*b); }, JobPriority::Background);
    } else {
        run(*b);
    }
    return settle(b);
}

void SceneVegetation::wait() {
    if (!building_) return;
    while (!building_->done.load(std::memory_order_acquire)) std::this_thread::sleep_for(std::chrono::milliseconds(1));
}

void SceneVegetation::activate() { active_ = prepared_; }

void SceneVegetation::clear() { prepared_.reset(); }

}  // namespace engine
