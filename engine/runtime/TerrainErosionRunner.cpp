#include "runtime/TerrainErosionRunner.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>
#include <thread>

#include "core/JobSystem.h"
#include "core/Log.h"
#include "core/Profiler.h"

namespace engine {

namespace {

std::uint32_t mix(std::uint32_t x) {  // lowbias32
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

}  // namespace

TerrainErosionRunner::~TerrainErosionRunner() { wait(); }

std::uint64_t TerrainErosionRunner::request(const Request& r, std::string& error) {
    if (queue_.size() >= kMaxQueued) {
        error = std::format("{} erosion requests are already waiting; wait for some to finish (terrain.erosion_pending())",
                            kMaxQueued);
        return 0;
    }
    if (!std::isfinite(r.x) || !std::isfinite(r.z) || !std::isfinite(r.radius) || !(r.radius >= 2.0f) ||
        r.radius > kMaxRadius) {
        error = std::format("the radius must be between 2 and {:.0f} height samples", kMaxRadius);
        return 0;
    }
    Queued q;
    q.r = r;
    q.id = next_id_++;
    const bool hydraulic = r.droplets > 0 && r.params.strength > 0.0f;
    q.hydraulic_batches = hydraulic ? (r.droplets + kBatchDroplets - 1) / kBatchDroplets : 0;
    q.thermal_batches = r.params.thermal() ? (std::min(r.params.thermal_iterations, 200u) + kBatchThermal - 1) / kBatchThermal : 0;
    if (q.hydraulic_batches + q.thermal_batches == 0) {
        error = "nothing to do: give droplets (with a strength above 0) or thermal passes";
        return 0;
    }
    queue_.push_back(q);
    return q.id;
}

void TerrainErosionRunner::run(Job& job) {
    ENGINE_PROFILE_SCOPE("Terrain erosion batch");
    const auto t0 = std::chrono::steady_clock::now();
    const terrain::TerrainHeightfield& in = *job.input;
    job.output = std::make_shared<terrain::TerrainHeightfield>(in);  // copy: the published heights stay as they are
    terrain::TerrainHeightfield& out = *job.output;
    terrain::TerrainErosion e = job.r.params;
    e.seed = 0;
    e.thermal_iterations = job.thermal;
    const float size = std::clamp(2.0f * std::ceil(job.r.radius) + 1.0f, 8.0f, static_cast<float>(out.samples));
    const double km2 = static_cast<double>(size - 1.0f) * (size - 1.0f) * out.spacing * out.spacing * 1.0e-6;
    e.droplets_per_km2 = job.droplets > 0 ? static_cast<float>(job.droplets / km2) : 0.0f;
    job.stats = terrain::erode_disc(out.heights, out.samples, out.spacing, e, job.seed, job.r.x, job.r.z, job.r.radius,
                                    job.jobs, job.rect);
    if (job.rect.size > 0) {
        terrain::refresh_bounds(out, job.rect.x0, job.rect.y0, job.rect.x0 + job.rect.size - 1,
                                job.rect.y0 + job.rect.size - 1);
    }
    job.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    job.done.store(true, std::memory_order_release);
}

void TerrainErosionRunner::start(JobSystem* jobs, std::shared_ptr<const terrain::TerrainHeightfield> heights) {
    Queued& q = queue_.front();
    if (!heights) {  // the terrain went away: drop the request
        queue_.pop_front();
        return;
    }
    auto job = std::make_shared<Job>();
    job->input = std::move(heights);
    job->r = q.r;
    job->jobs = jobs;
    const std::uint32_t b = q.next_batch;
    if (b < q.hydraulic_batches) {
        job->droplets = std::min(kBatchDroplets, q.r.droplets - b * kBatchDroplets);
    } else {
        const std::uint32_t done = (b - q.hydraulic_batches) * kBatchThermal;
        job->thermal = std::min(kBatchThermal, std::min(q.r.params.thermal_iterations, 200u) - done);
    }
    job->seed = mix(q.r.seed * 0x9E3779B9u + mix(b + 1u));
    job_ = job;
    if (jobs != nullptr && jobs->worker_count() > 0) {
        jobs->submit([job] { run(*job); }, JobPriority::Background);
    } else {
        run(*job);
    }
}

bool TerrainErosionRunner::finish(Published& out) {
    std::shared_ptr<Job> job = std::move(job_);
    job_.reset();
    if (queue_.empty()) return false;  // cleared meanwhile
    Queued& q = queue_.front();
    ++batches_;
    out.slot = q.r.slot;
    out.heights = job->output;
    out.rect = job->rect;
    out.request = q.id;
    out.job_ms = job->ms;
    ++q.next_batch;
    out.last = q.next_batch >= q.hydraulic_batches + q.thermal_batches;
    if (out.last) queue_.pop_front();
    return out.rect.size > 0;
}

void TerrainErosionRunner::wait() {
    if (!job_) return;
    while (!job_->done.load(std::memory_order_acquire)) std::this_thread::sleep_for(std::chrono::microseconds(200));
}

void TerrainErosionRunner::clear() {
    wait();
    job_.reset();
    queue_.clear();
}

}  // namespace engine
