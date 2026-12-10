#pragma once

// Run-time erosion (README "Run-time erosion"; Lua terrain.erode): requests erode a disc of a
// running terrain on the job system, a batch at a time, and each finished batch is published:
// the terrain gets new CPU heights (a copy with the disc changed: Lua queries and the renderer's
// LOD bounds), its physics height field is rewritten in that square (bodies above it wake up) and
// the renderer patches its GPU heights and normals there (RenderWorld::terrain_edits).
//
// Batches: a request's droplets run in batches of up to kBatchDroplets, then its thermal passes in
// batches of up to kBatchThermal, one batch in flight at a time (the next starts from the
// heights the previous one published). Every batch's seed comes from the request's seed and the
// batch's index, and erode_disc gives the same result on any number of workers, so a sequence of
// requests gives bit-identical heights however frames and workers are timed.
//
// Threading: main thread only; the job touches only its own Job.

#include <array>
#include <atomic>
#include <cstdint>
#include <deque>
#include <memory>
#include <string>

#include <glm/glm.hpp>

#include "simulation/TerrainErosion.h"
#include "simulation/TerrainHeightfield.h"

namespace engine {

class JobSystem;

class TerrainErosionRunner {
public:
    static constexpr std::uint32_t kBatchDroplets = 8192;
    static constexpr std::uint32_t kBatchThermal = 8;
    static constexpr std::size_t kMaxQueued = 64;
    static constexpr float kMaxRadius = 512.0f;  // samples

    struct Request {
        std::size_t slot = 0;          // the terrain (index in SceneTerrain::active_all())
        float x = 0.0f, z = 0.0f;      // centre, local samples
        float radius = 32.0f;          // samples
        std::uint32_t droplets = 0;    // in all
        terrain::TerrainErosion params;  // droplets_per_km2 is ignored; thermal_iterations = passes
        std::uint32_t seed = 0;
    };
    // One published batch.
    struct Published {
        std::size_t slot = 0;
        std::shared_ptr<const terrain::TerrainHeightfield> heights;
        terrain::ErosionRect rect;     // samples changed
        std::uint64_t request = 0;
        bool last = false;             // the request is done
        double job_ms = 0.0;           // the batch's time on the job system (copy, erosion, bounds)
    };

    TerrainErosionRunner() = default;
    ~TerrainErosionRunner();
    TerrainErosionRunner(const TerrainErosionRunner&) = delete;
    TerrainErosionRunner& operator=(const TerrainErosionRunner&) = delete;

    // Queues a request; returns its id (> 0), or 0 and `error`.
    std::uint64_t request(const Request& r, std::string& error);
    // Once per frame. `current(slot)` gives a terrain's current heights (null: gone). When the
    // batch in flight finished, returns true with it in `out` (and starts the next one).
    template <typename Current>
    bool update(JobSystem* jobs, Current&& current, Published& out) {
        bool published = false;
        if (job_ && job_->done.load(std::memory_order_acquire)) {
            published = finish(out);
        }
        if (!job_ && !queue_.empty()) {
            // The next batch starts from what was just published (the caller publishes it).
            const std::size_t slot = queue_.front().r.slot;
            start(jobs, published && out.slot == slot ? out.heights : current(slot));
        }
        return published;
    }
    // Forgets every request (a scene switch); waits for the batch in flight.
    void clear();
    void wait();
    std::size_t pending() const { return queue_.size(); }  // requests not finished
    std::uint64_t batches() const { return batches_; }

private:
    struct Queued {
        Request r;
        std::uint64_t id = 0;
        std::uint32_t next_batch = 0;
        std::uint32_t hydraulic_batches = 0, thermal_batches = 0;
    };
    struct Job {
        std::shared_ptr<const terrain::TerrainHeightfield> input;
        std::shared_ptr<terrain::TerrainHeightfield> output;
        Request r;
        std::uint32_t droplets = 0, thermal = 0;
        std::uint32_t seed = 0;
        JobSystem* jobs = nullptr;
        terrain::ErosionRect rect;
        terrain::ErosionStats stats;
        double ms = 0.0;
        std::atomic<bool> done{false};
    };
    static void run(Job& job);
    void start(JobSystem* jobs, std::shared_ptr<const terrain::TerrainHeightfield> heights);
    bool finish(Published& out);

    std::deque<Queued> queue_;
    std::shared_ptr<Job> job_;
    std::uint64_t next_id_ = 1;
    std::uint64_t batches_ = 0;
};

}  // namespace engine
