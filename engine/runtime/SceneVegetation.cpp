#include "runtime/SceneVegetation.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <unordered_map>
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
        // The other terrains: same rules, another seed per terrain, appended to the list.
        for (std::size_t k = 0; k < b.more.size(); ++k) {
            const Ground& g = b.more[k];
            vegetation::ScatterInput gi = in;
            gi.heights = g.heights.get();
            gi.material = g.material;
            gi.origin = g.origin;
            gi.water.beach_height = g.beach_height;
            gi.seed = in.seed * 0x9E3779B9u + static_cast<std::uint32_t>(k + 1) * 0x85EBCA6Bu;
            vegetation::LayerResult more = vegetation::scatter_layer(gi, b.layers[i], static_cast<std::uint32_t>(i));
            const std::size_t room = vegetation::kMaxInstancesPerLayer - std::min<std::size_t>(r.instances.size(),
                                                                                                vegetation::kMaxInstancesPerLayer);
            r.truncated = r.truncated || more.truncated || more.instances.size() > room;
            r.instances.insert(r.instances.end(), more.instances.begin(),
                               more.instances.begin() + static_cast<std::ptrdiff_t>(std::min(room, more.instances.size())));
        }
        if (r.truncated) {
            ENGINE_LOG_WARN("Vegetation layer \"{}\": more than {} instances pass the rules; the rest are dropped (lower "
                            "the density or narrow the rules)",
                            b.layers[i].name, vegetation::kMaxInstancesPerLayer);
        }
        b.total += r.instances.size();
        b.instances[i] = std::make_shared<const std::vector<vegetation::Instance>>(std::move(r.instances));
    }
    for (const StaticLayer& sl : b.statics) {  // mesh_renderer entities with an impostor
        b.total += sl.instances.size();
        b.instances.push_back(std::make_shared<const std::vector<vegetation::Instance>>(sl.instances));
    }
    build_colliders(b);
    b.build_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    b.done.store(true, std::memory_order_release);
}

void SceneVegetation::build_colliders(Build& b) {
    if (b.trunks.enabled) {
        // Pooled near the player: the trunks bucketed by cell for the nearest-trunk queries.
        Build::TrunkCells& tc = b.trunk_cells;
        std::vector<std::pair<glm::ivec2, CapsulePlacement>> all;
        glm::ivec2 lo(std::numeric_limits<int>::max()), hi(std::numeric_limits<int>::min());
        for (std::size_t i = 0; i < b.layers.size(); ++i) {
            const vegetation::TrunkCollider& c = b.layers[i].collider;
            if (!(c.radius > 0.0f) || !b.instances[i]) continue;
            const float height = c.height > 0.0f ? c.height : 8.0f * c.radius;
            for (const vegetation::Instance& in : *b.instances[i]) {
                const glm::ivec2 cell(static_cast<int>(std::floor(in.position.x / kPoolCell)),
                                      static_cast<int>(std::floor(in.position.z / kPoolCell)));
                lo = glm::min(lo, cell);
                hi = glm::max(hi, cell);
                all.push_back({cell, {in.position, c.radius * in.scale, height * in.scale}});
            }
        }
        if (all.empty()) return;
        tc.first = lo;
        tc.count = hi - lo + 1;
        const std::size_t cells = static_cast<std::size_t>(tc.count.x) * static_cast<std::size_t>(tc.count.y);
        tc.starts.assign(cells + 1, 0u);
        auto index = [&](const glm::ivec2& c) {
            return static_cast<std::size_t>(c.y - lo.y) * static_cast<std::size_t>(tc.count.x) +
                   static_cast<std::size_t>(c.x - lo.x);
        };
        for (const auto& [cell, cap] : all) ++tc.starts[index(cell) + 1];
        for (std::size_t i = 0; i < cells; ++i) tc.starts[i + 1] += tc.starts[i];
        tc.trunks.resize(all.size());
        std::vector<std::uint32_t> fill(tc.starts.begin(), tc.starts.end() - 1);
        for (const auto& [cell, cap] : all) tc.trunks[fill[index(cell)]++] = cap;
        b.collider_capsules = all.size();
        return;
    }
    // Bucket every trunk by tile, then cook one compound per tile (Jolt keeps a bounding
    // volume tree per compound, so a tile far from everything costs the broad phase one box).
    std::unordered_map<std::uint64_t, std::vector<CapsulePlacement>> tiles;
    for (std::size_t i = 0; i < b.layers.size(); ++i) {
        const vegetation::TrunkCollider& c = b.layers[i].collider;
        if (!(c.radius > 0.0f) || !b.instances[i]) continue;
        const float height = c.height > 0.0f ? c.height : 8.0f * c.radius;
        for (const vegetation::Instance& in : *b.instances[i]) {
            const auto tx = static_cast<std::int32_t>(std::floor(in.position.x / kColliderTile));
            const auto tz = static_cast<std::int32_t>(std::floor(in.position.z / kColliderTile));
            const std::uint64_t key = (static_cast<std::uint64_t>(static_cast<std::uint32_t>(tx)) << 32) |
                                      static_cast<std::uint32_t>(tz);
            tiles[key].push_back({in.position, c.radius * in.scale, height * in.scale});
        }
    }
    b.colliders.reserve(tiles.size());
    for (auto& [key, capsules] : tiles) {
        (void)key;
        // Local coordinates around the tile's lowest trunk base keep the floats small.
        glm::vec3 origin = capsules.front().base;
        for (const CapsulePlacement& c : capsules) origin = glm::min(origin, c.base);
        for (CapsulePlacement& c : capsules) c.base -= origin;
        std::string error;
        CookedShapeRef shape = cook_capsule_compound(capsules, error);
        if (!shape) {
            ENGINE_LOG_ERROR("Vegetation colliders: {}", error);
            continue;
        }
        b.collider_capsules += capsules.size();
        b.colliders.push_back({origin, std::move(shape)});
    }
    // Same order every run (the map's order is not): physics results depend on body order.
    std::sort(b.colliders.begin(), b.colliders.end(), [](const Build::ColliderTile& x, const Build::ColliderTile& y) {
        return x.origin.x != y.origin.x ? x.origin.x < y.origin.x : x.origin.z < y.origin.z;
    });
}

bool SceneVegetation::prepare(const Scene& scene, std::shared_ptr<const terrain::TerrainHeightfield> heights,
                              std::uint64_t terrain_version, const terrain::TerrainMaterial& material,
                              const glm::vec3& origin, const vegetation::WaterLine& water, JobSystem* jobs,
                              std::vector<Ground> more, std::vector<StaticLayer> statics) {
    const Vegetation* found = nullptr;
    std::uint64_t first = ~0ull;
    for (auto [e, v, id] : scene.registry().view<const Vegetation, const EntityId>().each()) {
        (void)e;
        if (id.order < first) {
            first = id.order;
            found = &v;
        }
    }
    // Scattered layers need a terrain; static layers (mesh_renderer impostors) do not.
    static const std::vector<vegetation::ModelLayer> kNoLayers;
    const std::vector<vegetation::ModelLayer>& layers = found != nullptr && heights ? found->desc.layers : kNoLayers;
    if (layers.empty() && statics.empty()) {
        prepared_.reset();
        return true;
    }
    const std::uint32_t seed = found != nullptr ? found->desc.seed : 1u;
    const vegetation::TrunkPool trunks = found != nullptr ? found->desc.trunks : vegetation::TrunkPool{};
    auto matches = [&](const std::shared_ptr<Build>& b) {
        return b && b->layers == layers && b->seed == seed && b->terrain_version == terrain_version && b->statics == statics &&
               b->heights == heights && b->material == material && b->origin == origin &&
               b->water.has_sea == water.has_sea && b->water.sea_level == water.sea_level &&
               b->water.beach_height == water.beach_height && b->more == more && b->trunks == trunks;
    };
    auto settle = [&](const std::shared_ptr<Build>& b) {
        if (!b->done.load(std::memory_order_acquire)) return false;
        if (!b->logged) {
            b->logged = true;
            ENGINE_LOG_INFO("Vegetation: {} layers, {} instances scattered in {:.0f} ms; {} trunk colliders in {} tiles",
                            b->layers.size(), b->total, b->build_ms, b->collider_capsules, b->colliders.size());
            for (const StaticLayer& sl : b->statics) {
                ENGINE_LOG_INFO("  static layer \"{}\" ({}): {} mesh_renderer entities with an impostor", sl.layer.name,
                                sl.layer.model, sl.instances.size());
            }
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
    b->layers = layers;
    b->seed = seed;
    b->statics = std::move(statics);
    b->terrain_version = terrain_version;
    b->material = material;
    b->origin = origin;
    b->water = water;
    b->heights = std::move(heights);
    b->more = std::move(more);
    b->trunks = trunks;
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
