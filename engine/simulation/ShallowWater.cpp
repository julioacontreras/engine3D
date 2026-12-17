#include "simulation/ShallowWater.h"

#include <chrono>
#include <cmath>
#include <deque>

#include "core/JobSystem.h"

namespace engine::water {

namespace {

constexpr float kPi = 3.14159265358979f;
// Rows per parallel job at least: below this the job overhead costs more than the work.
constexpr std::uint32_t kMinCellsForJobs = 128 * 128;

bool finite(float v) { return std::isfinite(v); }

}  // namespace

template <typename Body>
void ShallowWater::for_rows(Body&& body) {
    if (jobs_ != nullptr && std::size_t{nx_} * nz_ >= kMinCellsForJobs && jobs_->worker_count() > 0) {
        jobs_->parallel_for(nz_, body, JobPriority::High);
    } else {
        for (std::uint32_t j = 0; j < nz_; ++j) body(j);
    }
}

bool ShallowWater::init(const ShallowWaterDesc& desc, const BedFunction& bed, JobSystem* jobs) {
    *this = ShallowWater{};
    if (desc.cells_x < 2 || desc.cells_z < 2 || desc.cells_x > kMaxCellsPerSide || desc.cells_z > kMaxCellsPerSide) {
        error_ = "water: cells_x and cells_z must be 2.." + std::to_string(kMaxCellsPerSide);
        return false;
    }
    if (!(desc.cell_size > 0.0f) || !finite(desc.cell_size)) {
        error_ = "water: cell_size must be positive";
        return false;
    }
    if (desc.sources.size() > kMaxSources || desc.drains.size() > kMaxDrains) {
        error_ = "water: at most " + std::to_string(kMaxSources) + " sources and " + std::to_string(kMaxDrains) + " drains";
        return false;
    }
    if (!bed) {
        error_ = "water: no bed";
        return false;
    }
    desc_ = desc;
    desc_.max_substeps = std::max(1u, desc_.max_substeps);
    desc_.cfl = std::clamp(desc_.cfl, 0.05f, 0.9f);
    desc_.min_depth = std::max(1e-5f, desc_.min_depth);
    bed_fn_ = bed;
    jobs_ = jobs;
    nx_ = desc.cells_x;
    nz_ = desc.cells_z;
    dx_ = desc.cell_size;
    origin_ = desc.origin;
    rain_ = std::max(0.0f, desc.rain);
    evaporation_ = std::max(0.0f, desc.evaporation);

    const std::size_t n = std::size_t{nx_} * nz_;
    bed_.assign(n, 0.0f);
    depth_.assign(n, 0.0f);
    depth_prev_.assign(n, 0.0f);
    wetness_.assign(n, 0.0f);
    flux_.assign(n, Flux{});
    velocity_.assign(n, glm::vec2(0.0f));
    row_outflow_.assign(nz_, 0.0);
    row_max_depth_.assign(nz_, 0.0f);
    row_max_speed_.assign(nz_, 0.0f);
    row_wet_.assign(nz_, 0u);

    for (std::uint32_t j = 0; j < nz_; ++j) {
        for (std::uint32_t i = 0; i < nx_; ++i) {
            const float b = bed_fn_(cell_x(i), cell_z(j));
            bed_[index(i, j)] = finite(b) ? b : 0.0f;
        }
    }
    for (const WaterSource& s : desc.sources) sources_.push_back({s, disc_cells(s.center, s.radius)});
    for (const WaterDrain& d : desc.drains) {
        Drain drain;
        drain.desc = d;
        build_drain(drain);
        drains_.push_back(std::move(drain));
    }
    if (desc.initial_fill) fill_initial();
    for (std::size_t k = 0; k < n; ++k) {
        if (depth_[k] > desc_.min_depth) wetness_[k] = 1.0f;
        max_depth_ = std::max(max_depth_, depth_[k]);
    }
    ++revision_;
    return true;
}

std::vector<std::uint32_t> ShallowWater::disc_cells(glm::vec2 center, float radius) const {
    std::vector<std::uint32_t> out;
    // At least the cell under the centre, so a disc smaller than a cell still works.
    const float r = std::max(radius, 0.0f);
    const int i0 = static_cast<int>(std::floor((center.x - r - origin_.x) / dx_));
    const int i1 = static_cast<int>(std::floor((center.x + r - origin_.x) / dx_));
    const int j0 = static_cast<int>(std::floor((center.y - r - origin_.y) / dx_));
    const int j1 = static_cast<int>(std::floor((center.y + r - origin_.y) / dx_));
    for (int j = std::max(j0, 0); j <= std::min(j1, static_cast<int>(nz_) - 1); ++j) {
        for (int i = std::max(i0, 0); i <= std::min(i1, static_cast<int>(nx_) - 1); ++i) {
            const glm::vec2 c(cell_x(static_cast<std::uint32_t>(i)), cell_z(static_cast<std::uint32_t>(j)));
            if (glm::length(c - center) <= r) out.push_back(static_cast<std::uint32_t>(index(static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j))));
        }
    }
    if (out.empty()) {
        const int i = static_cast<int>(std::floor((center.x - origin_.x) / dx_));
        const int j = static_cast<int>(std::floor((center.y - origin_.y) / dx_));
        if (i >= 0 && j >= 0 && i < static_cast<int>(nx_) && j < static_cast<int>(nz_)) {
            out.push_back(static_cast<std::uint32_t>(index(static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j))));
        }
    }
    return out;
}

void ShallowWater::build_drain(Drain& d) const {
    const float radius = std::max(d.desc.radius, 0.0f);
    d.cells = disc_cells(d.desc.center, std::max(radius, d.desc.reach));
    d.weights.assign(d.cells.size(), 1.0f);
    if (d.cells.empty()) return;
    double sum = 0.0;
    for (std::size_t c = 0; c < d.cells.size(); ++c) {
        const std::uint32_t k = d.cells[c];
        const float r = glm::length(glm::vec2(cell_x(k % nx_), cell_z(k / nx_)) - d.desc.center);
        // Even inside the reach (the level falls evenly), fading out over its last quarter.
        const float reach = std::max(d.desc.reach, radius);
        const float fade0 = std::max(radius, 0.75f * reach);
        float w = 1.0f;
        if (r > fade0 && reach > fade0) {
            const float t = std::clamp((r - fade0) / (reach - fade0), 0.0f, 1.0f);
            w = 1.0f - t * t * (3.0f - 2.0f * t);
        }
        d.weights[c] = std::max(w, 1e-3f);
        sum += d.weights[c];
    }
    for (float& w : d.weights) w = static_cast<float>(w / sum);
}

void ShallowWater::fill_initial() {
    const float level = desc_.initial_level;
    if (!desc_.has_fill_seed) {
        for (std::size_t k = 0; k < bed_.size(); ++k) depth_[k] = std::max(0.0f, level - bed_[k]);
        return;
    }
    const int si = static_cast<int>(std::floor((desc_.fill_seed.x - origin_.x) / dx_));
    const int sj = static_cast<int>(std::floor((desc_.fill_seed.y - origin_.y) / dx_));
    if (si < 0 || sj < 0 || si >= static_cast<int>(nx_) || sj >= static_cast<int>(nz_)) return;
    std::vector<std::uint8_t> seen(bed_.size(), 0);
    std::deque<std::uint32_t> queue;
    const auto push = [&](std::uint32_t i, std::uint32_t j) {
        const std::size_t k = index(i, j);
        if (seen[k] || bed_[k] >= level) return;
        seen[k] = 1;
        queue.push_back(static_cast<std::uint32_t>(k));
    };
    push(static_cast<std::uint32_t>(si), static_cast<std::uint32_t>(sj));
    while (!queue.empty()) {
        const std::uint32_t k = queue.front();
        queue.pop_front();
        depth_[k] = level - bed_[k];
        const std::uint32_t i = k % nx_, j = k / nx_;
        if (i > 0) push(i - 1, j);
        if (i + 1 < nx_) push(i + 1, j);
        if (j > 0) push(i, j - 1);
        if (j + 1 < nz_) push(i, j + 1);
    }
}

void ShallowWater::step(float dt) {
    if (!valid() || !(dt > 0.0f) || !finite(dt)) return;
    const auto t0 = std::chrono::steady_clock::now();
    // Substeps from the fastest gravity wave and flow of the last step.
    const float wave = std::sqrt(desc_.gravity * std::max(max_depth_, 0.01f)) + max_speed_;
    const float limit = desc_.cfl * dx_ / std::max(wave, 1e-3f);
    const std::uint32_t steps =
        std::clamp(static_cast<std::uint32_t>(std::ceil(dt / limit)), 1u, desc_.max_substeps);
    const float h = dt / static_cast<float>(steps);
    for (std::uint32_t s = 0; s < steps; ++s) substep(h);

    // Wetness and statistics (velocities were written by the last substep).
    float max_depth = 0.0f, max_speed = 0.0f;
    std::uint32_t wet = 0;
    const float decay = desc_.wet_decay > 0.0f ? dt / desc_.wet_decay : 1.0f;
    for_rows([&](std::uint32_t j) {
        float md = 0.0f, ms = 0.0f;
        std::uint32_t w = 0;
        for (std::uint32_t i = 0; i < nx_; ++i) {
            const std::size_t k = index(i, j);
            const float d = depth_[k];
            if (d > desc_.min_depth) {
                wetness_[k] = 1.0f;
                ++w;
            } else {
                wetness_[k] = std::max(0.0f, wetness_[k] - decay);
            }
            md = std::max(md, d);
            ms = std::max(ms, glm::length(velocity_[k]));
        }
        row_max_depth_[j] = md;
        row_max_speed_[j] = ms;
        row_wet_[j] = w;
    });
    for (std::uint32_t j = 0; j < nz_; ++j) {
        max_depth = std::max(max_depth, row_max_depth_[j]);
        max_speed = std::max(max_speed, row_max_speed_[j]);
        wet += row_wet_[j];
    }
    max_depth_ = max_depth;
    max_speed_ = max_speed;
    stats_.substeps = steps;
    stats_.max_depth = max_depth;
    stats_.max_speed = max_speed;
    stats_.wet_cells = wet;
    stats_.step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++revision_;
}

void ShallowWater::substep(float dt) {
    // 1. Sources, rain, evaporation.
    const float area = dx_ * dx_;
    for (const Source& s : sources_) {
        if (!s.desc.enabled || s.desc.rate <= 0.0f || s.cells.empty()) continue;
        const float per_cell = s.desc.rate * dt / (area * static_cast<float>(s.cells.size()));
        for (std::uint32_t k : s.cells) depth_[k] += per_cell;
        added_total_ += static_cast<double>(s.desc.rate) * dt;
    }
    if (rain_ > 0.0f || evaporation_ > 0.0f) {
        const float rain = rain_ * dt, evap = evaporation_ * dt;
        // Rain is counted per row (deterministic) and added to the total after.
        for_rows([&](std::uint32_t j) {
            double added = 0.0;
            for (std::uint32_t i = 0; i < nx_; ++i) {
                float& d = depth_[index(i, j)];
                const float before = d;
                d += rain;
                if (evap > 0.0f && d > 0.0f) d = std::max(0.0f, d - evap);
                added += static_cast<double>(d - before);
            }
            row_outflow_[j] = added;
        });
        for (std::uint32_t j = 0; j < nz_; ++j) added_total_ += row_outflow_[j] * area;
    }
    apply_fill(dt);
    // 2. Fluxes. 3. Depths and velocities. 4. Drains.
    update_fluxes(dt);
    update_depths(dt);
    apply_drains(dt);
}

void ShallowWater::update_fluxes(float dt) {
    const float g = desc_.gravity;
    const float area = dx_ * dx_;
    const float gain = dt * g * dx_;  // dt * A * g / l with A = dx^2, l = dx
    const bool open_l = desc_.border[0] == Border::Open, open_r = desc_.border[1] == Border::Open;
    const bool open_b = desc_.border[2] == Border::Open, open_t = desc_.border[3] == Border::Open;
    for_rows([&](std::uint32_t j) {
        for (std::uint32_t i = 0; i < nx_; ++i) {
            const std::size_t k = index(i, j);
            const float d = depth_[k];
            Flux& f = flux_[k];
            if (d <= 0.0f) {
                f = Flux{};
                continue;
            }
            const float surface = bed_[k] + d;
            // An open border's outside is the cell's own bed with no water on it.
            const auto flow = [&](float current, bool inside, std::size_t n, bool open) {
                float diff;
                if (inside) {
                    diff = surface - (bed_[n] + depth_[n]);
                } else if (open) {
                    diff = d;
                } else {
                    return 0.0f;
                }
                return std::max(0.0f, current + gain * diff);
            };
            f.l = flow(f.l, i > 0, i > 0 ? k - 1 : k, open_l);
            f.r = flow(f.r, i + 1 < nx_, i + 1 < nx_ ? k + 1 : k, open_r);
            f.b = flow(f.b, j > 0, j > 0 ? k - nx_ : k, open_b);
            f.t = flow(f.t, j + 1 < nz_, j + 1 < nz_ ? k + nx_ : k, open_t);
            // Friction: everywhere, and more in shallow water.
            const float loss = 1.0f / (1.0f + dt * (desc_.damping + desc_.bed_drag / std::max(d, 0.05f)));
            f.l *= loss;
            f.r *= loss;
            f.b *= loss;
            f.t *= loss;
            // Never take more than the cell holds.
            const float out = (f.l + f.r + f.b + f.t) * dt;
            if (out > d * area) {
                const float s = d * area / out;
                f.l *= s;
                f.r *= s;
                f.b *= s;
                f.t *= s;
            }
        }
    });
}

void ShallowWater::update_depths(float dt) {
    const float area = dx_ * dx_;
    std::swap(depth_, depth_prev_);
    for_rows([&](std::uint32_t j) {
        double border_out = 0.0;
        for (std::uint32_t i = 0; i < nx_; ++i) {
            const std::size_t k = index(i, j);
            const Flux& f = flux_[k];
            const float in_l = i > 0 ? flux_[k - 1].r : 0.0f;
            const float in_r = i + 1 < nx_ ? flux_[k + 1].l : 0.0f;
            const float in_b = j > 0 ? flux_[k - nx_].t : 0.0f;
            const float in_t = j + 1 < nz_ ? flux_[k + nx_].b : 0.0f;
            const float out = f.l + f.r + f.b + f.t;
            const float before = depth_prev_[k];
            const float d = std::max(0.0f, before + dt * (in_l + in_r + in_b + in_t - out) / area);
            depth_[k] = d;
            // Fluxes across the grid's border (only non-zero on open borders).
            if (i == 0) border_out += f.l;
            if (i + 1 == nx_) border_out += f.r;
            if (j == 0) border_out += f.b;
            if (j + 1 == nz_) border_out += f.t;
            // Velocity: the mean flux through the cell over its cross-section.
            const float mean = 0.5f * (before + d);
            if (mean > desc_.min_depth) {
                const float wx = 0.5f * (in_l - f.l + f.r - in_r);
                const float wz = 0.5f * (in_b - f.b + f.t - in_t);
                glm::vec2 v(wx, wz);
                v /= dx_ * mean;
                const float speed = glm::length(v);
                if (speed > desc_.max_speed) v *= desc_.max_speed / speed;
                velocity_[k] = v;
            } else {
                velocity_[k] = glm::vec2(0.0f);
            }
        }
        row_outflow_[j] = border_out * dt;
    });
    for (std::uint32_t j = 0; j < nz_; ++j) outflow_total_ += row_outflow_[j];
}

void ShallowWater::apply_drains(float dt) {
    const float area = dx_ * dx_;
    for (Drain& drain : drains_) {
        drain.outflow = 0.0f;
        if (!drain.desc.enabled || drain.desc.rate <= 0.0f || drain.cells.empty()) continue;
        // Each cell gives its weighted share; what dry cells cannot give is asked once more of
        // the cells that still have water (by weight), so the drain keeps its rate while it can.
        double want_total = static_cast<double>(drain.desc.rate) * dt;
        double taken = 0.0;
        for (int pass = 0; pass < 2 && want_total - taken > 1e-9; ++pass) {
            double weight_left = 0.0;
            for (std::size_t c = 0; c < drain.cells.size(); ++c) {
                if (depth_[drain.cells[c]] > 0.0f) weight_left += drain.weights[c];
            }
            if (weight_left <= 0.0) break;
            const double want = want_total - taken;
            for (std::size_t c = 0; c < drain.cells.size(); ++c) {
                float& d = depth_[drain.cells[c]];
                if (d <= 0.0f) continue;
                const double share = want * drain.weights[c] / weight_left;
                const double take = std::min(share, static_cast<double>(d) * area);
                d = static_cast<float>(std::max(0.0, d - take / area));
                taken += take;
            }
        }
        drained_total_ += taken;
        drain.outflow = static_cast<float>(taken / dt);
    }
}

void ShallowWater::fill_to(float level, float rate, float x, float z) {
    fill_cells_.clear();
    fill_rate_ = 0.0f;
    if (!valid() || !(rate > 0.0f) || !finite(level)) return;
    const int si = static_cast<int>(std::floor((x - origin_.x) / dx_));
    const int sj = static_cast<int>(std::floor((z - origin_.y) / dx_));
    if (si < 0 || sj < 0 || si >= static_cast<int>(nx_) || sj >= static_cast<int>(nz_)) return;
    std::vector<std::uint8_t> seen(bed_.size(), 0);
    std::deque<std::uint32_t> queue;
    const auto push = [&](std::size_t k) {
        if (seen[k] || bed_[k] >= level) return;
        seen[k] = 1;
        queue.push_back(static_cast<std::uint32_t>(k));
    };
    push(index(static_cast<std::uint32_t>(si), static_cast<std::uint32_t>(sj)));
    while (!queue.empty()) {
        const std::uint32_t k = queue.front();
        queue.pop_front();
        fill_cells_.push_back(k);
        const std::uint32_t i = k % nx_, j = k / nx_;
        if (i > 0) push(k - 1);
        if (i + 1 < nx_) push(k + 1);
        if (j > 0) push(k - nx_);
        if (j + 1 < nz_) push(k + nx_);
    }
    if (fill_cells_.empty()) return;
    double need = 0.0;
    for (std::uint32_t k : fill_cells_) need += std::max(0.0f, level - (bed_[k] + depth_[k]));
    fill_need_ = need * static_cast<double>(dx_) * dx_;
    if (fill_need_ <= 0.0) {
        fill_cells_.clear();
        return;
    }
    fill_level_ = level;
    fill_rate_ = rate;
}

void ShallowWater::apply_fill(float dt) {
    if (fill_rate_ <= 0.0f) return;
    // The volume the basin lacked when fill_to was called, poured where the surface is lowest
    // (by each cell's deficit), so the water ends at the level once it has settled.
    const double area = static_cast<double>(dx_) * dx_;
    double deficit = 0.0;
    for (std::uint32_t k : fill_cells_) deficit += std::max(0.0f, fill_level_ - (bed_[k] + depth_[k]));
    const double pour = std::min({static_cast<double>(fill_rate_) * dt, fill_need_, deficit * area});
    if (pour <= 0.0 || deficit <= 0.0) {
        fill_rate_ = 0.0f;
        fill_cells_.clear();
        return;
    }
    const double per_metre = pour / (deficit * area);
    for (std::uint32_t k : fill_cells_) {
        const float lack = fill_level_ - (bed_[k] + depth_[k]);
        if (lack > 0.0f) depth_[k] += static_cast<float>(lack * per_metre);
    }
    fill_need_ -= pour;
    added_total_ += pour;
    if (fill_need_ <= 1e-6) {
        fill_rate_ = 0.0f;
        fill_cells_.clear();
    }
}

double ShallowWater::volume() const {
    double total = 0.0;
    for (std::uint32_t j = 0; j < nz_; ++j) {
        double row = 0.0;
        for (std::uint32_t i = 0; i < nx_; ++i) row += depth_[index(i, j)];
        total += row;
    }
    return total * static_cast<double>(dx_) * dx_;
}

bool ShallowWater::contains(float x, float z) const {
    return valid() && x >= origin_.x && z >= origin_.y && x <= origin_.x + static_cast<float>(nx_) * dx_ &&
           z <= origin_.y + static_cast<float>(nz_) * dx_;
}

WaterSample ShallowWater::sample(float x, float z) const {
    WaterSample out;
    if (!contains(x, z)) return out;
    // Bilinear between cell centres, clamped at the border.
    const float fx = std::clamp((x - origin_.x) / dx_ - 0.5f, 0.0f, static_cast<float>(nx_ - 1));
    const float fz = std::clamp((z - origin_.y) / dx_ - 0.5f, 0.0f, static_cast<float>(nz_ - 1));
    const std::uint32_t i0 = std::min(static_cast<std::uint32_t>(fx), nx_ - 2);
    const std::uint32_t j0 = std::min(static_cast<std::uint32_t>(fz), nz_ - 2);
    const float tx = fx - static_cast<float>(i0), tz = fz - static_cast<float>(j0);
    const float w[4] = {(1 - tx) * (1 - tz), tx * (1 - tz), (1 - tx) * tz, tx * tz};
    const std::size_t k[4] = {index(i0, j0), index(i0 + 1, j0), index(i0, j0 + 1), index(i0 + 1, j0 + 1)};
    float bed = 0.0f, depth = 0.0f, wetness = 0.0f, wet_w = 0.0f, surface = 0.0f;
    glm::vec2 vel(0.0f);
    for (int c = 0; c < 4; ++c) {
        bed += w[c] * bed_[k[c]];
        depth += w[c] * depth_[k[c]];
        wetness += w[c] * wetness_[k[c]];
        if (depth_[k[c]] > desc_.min_depth) {
            // The surface from the wet corners only: at a shore, a dry bank above the water
            // must not lift it, nor a dry pit below it drop it.
            surface += w[c] * (bed_[k[c]] + depth_[k[c]]);
            vel += w[c] * velocity_[k[c]];
            wet_w += w[c];
        }
    }
    out.bed = bed;
    out.wetness = wetness;
    if (wet_w <= 1e-4f || depth <= desc_.min_depth) {
        out.height = bed;
        return out;
    }
    surface /= wet_w;
    vel /= wet_w;
    // The water is there where its surface is above the bed at this point.
    float d = surface - bed;
    if (d <= desc_.min_depth) {
        out.height = bed;
        return out;
    }
    const float funnel = std::max(vortex_height(x, z), -0.95f * d);
    out.wet = true;
    out.depth = d + funnel;
    out.height = surface + funnel;
    out.velocity = vel + vortex_velocity(x, z);
    return out;
}

// Rankine vortex of circulation G and core radius rc: speed G r / (2 pi rc^2) inside the core,
// G / (2 pi r) outside; the surface drops by G^2 / (8 pi^2 g r^2) outside and by
// G^2 / (8 pi^2 g rc^2) (2 - r^2 / rc^2) inside (cyclostrophic balance).
float ShallowWater::vortex_height(float x, float z) const {
    float total = 0.0f;
    for (const Drain& d : drains_) {
        if (d.outflow <= 0.0f || d.desc.swirl == 0.0f || d.desc.rate <= 0.0f) continue;
        const float gamma = d.desc.swirl * std::min(d.outflow / d.desc.rate, 1.0f);
        const float rc = std::max(d.desc.core_radius, 0.1f);
        const float r2 = glm::dot(glm::vec2(x, z) - d.desc.center, glm::vec2(x, z) - d.desc.center);
        const float k = gamma * gamma / (8.0f * kPi * kPi * desc_.gravity);
        const float drop = r2 < rc * rc ? k / (rc * rc) * (2.0f - r2 / (rc * rc)) : k / r2;
        total -= std::min(drop, d.desc.max_funnel);
    }
    return total;
}

glm::vec2 ShallowWater::vortex_velocity(float x, float z) const {
    glm::vec2 total(0.0f);
    for (const Drain& d : drains_) {
        if (d.outflow <= 0.0f || d.desc.swirl == 0.0f || d.desc.rate <= 0.0f) continue;
        const float gamma = d.desc.swirl * std::min(d.outflow / d.desc.rate, 1.0f);
        const float rc = std::max(d.desc.core_radius, 0.1f);
        const glm::vec2 rel = glm::vec2(x, z) - d.desc.center;
        const float r = glm::length(rel);
        if (r < 1e-4f) continue;
        const float speed = r < rc ? gamma * r / (2.0f * kPi * rc * rc) : gamma / (2.0f * kPi * r);
        // Counter-clockwise seen from above (+y): the tangent of (x, z) is (z, -x) in a right-handed
        // y-up frame (x right, z towards the viewer).
        const glm::vec2 tangent(rel.y / r, -rel.x / r);
        total += tangent * std::min(speed, desc_.max_speed);
    }
    return total;
}

int ShallowWater::find_source(const std::string& id) const {
    for (std::size_t i = 0; i < sources_.size(); ++i) {
        if (sources_[i].desc.id == id) return static_cast<int>(i);
    }
    return -1;
}

int ShallowWater::find_drain(const std::string& id) const {
    for (std::size_t i = 0; i < drains_.size(); ++i) {
        if (drains_[i].desc.id == id) return static_cast<int>(i);
    }
    return -1;
}

void ShallowWater::set_source_rate(std::size_t i, float rate) {
    if (i < sources_.size()) sources_[i].desc.rate = std::max(0.0f, finite(rate) ? rate : 0.0f);
}

void ShallowWater::set_source_enabled(std::size_t i, bool enabled) {
    if (i < sources_.size()) sources_[i].desc.enabled = enabled;
}

void ShallowWater::set_drain_rate(std::size_t i, float rate) {
    if (i < drains_.size()) drains_[i].desc.rate = std::max(0.0f, finite(rate) ? rate : 0.0f);
}

void ShallowWater::set_drain_enabled(std::size_t i, bool enabled) {
    if (i < drains_.size()) {
        drains_[i].desc.enabled = enabled;
        if (!enabled) drains_[i].outflow = 0.0f;
    }
}

double ShallowWater::add_water(float x, float z, float radius, double volume) {
    if (!valid() || !std::isfinite(volume) || volume == 0.0) return 0.0;
    const std::vector<std::uint32_t> cells = disc_cells(glm::vec2(x, z), radius);
    if (cells.empty()) return 0.0;
    const double area = static_cast<double>(dx_) * dx_;
    double moved = 0.0;
    if (volume > 0.0) {
        const double per = volume / static_cast<double>(cells.size()) / area;
        for (std::uint32_t k : cells) depth_[k] += static_cast<float>(per);
        moved = volume;
    } else {
        double want = -volume / static_cast<double>(cells.size());
        for (std::uint32_t k : cells) {
            const double take = std::min(want, static_cast<double>(depth_[k]) * area);
            depth_[k] = static_cast<float>(std::max(0.0, depth_[k] - take / area));
            moved -= take;
        }
    }
    added_total_ += moved;
    ++revision_;
    return moved;
}

void ShallowWater::disturb(float x, float z, float radius, float amplitude) {
    if (!valid() || !(radius > 0.0f) || !finite(amplitude)) return;
    // A Mexican hat (1 - r^2 / s^2) exp(-r^2 / s^2): zero total volume on a plane.
    const float s = radius * 0.5f;
    const std::vector<std::uint32_t> cells = disc_cells(glm::vec2(x, z), radius);
    std::vector<float> delta(cells.size());
    double raised = 0.0, lowered = 0.0;
    for (std::size_t c = 0; c < cells.size(); ++c) {
        const std::uint32_t k = cells[c];
        if (depth_[k] <= desc_.min_depth) continue;
        const glm::vec2 p(cell_x(k % nx_), cell_z(k / nx_));
        const float q = glm::dot(p - glm::vec2(x, z), p - glm::vec2(x, z)) / (s * s);
        float dh = amplitude * (1.0f - q) * std::exp(-q);
        dh = std::max(dh, -depth_[k]);
        delta[c] = dh;
        (dh > 0.0f ? raised : lowered) += dh;
    }
    // Keep the volume: scale the larger side down to the smaller.
    if (raised <= 0.0 || lowered >= 0.0) return;
    const double scale_up = std::min(1.0, -lowered / raised);
    const double scale_down = std::min(1.0, raised / -lowered);
    for (std::size_t c = 0; c < cells.size(); ++c) {
        const float dh = delta[c];
        if (dh == 0.0f) continue;
        depth_[cells[c]] += static_cast<float>(dh * (dh > 0.0f ? scale_up : scale_down));
        depth_[cells[c]] = std::max(0.0f, depth_[cells[c]]);
    }
    ++revision_;
}

void ShallowWater::refresh_bed(float x0, float z0, float x1, float z1) {
    if (!valid()) return;
    const int i0 = std::max(0, static_cast<int>(std::floor((std::min(x0, x1) - origin_.x) / dx_)));
    const int i1 = std::min(static_cast<int>(nx_) - 1, static_cast<int>(std::floor((std::max(x0, x1) - origin_.x) / dx_)));
    const int j0 = std::max(0, static_cast<int>(std::floor((std::min(z0, z1) - origin_.y) / dx_)));
    const int j1 = std::min(static_cast<int>(nz_) - 1, static_cast<int>(std::floor((std::max(z0, z1) - origin_.y) / dx_)));
    for (int j = j0; j <= j1; ++j) {
        for (int i = i0; i <= i1; ++i) {
            const auto ui = static_cast<std::uint32_t>(i), uj = static_cast<std::uint32_t>(j);
            const float b = bed_fn_(cell_x(ui), cell_z(uj));
            // Keep the water's surface where it was: the new bed displaces or makes room.
            float& d = depth_[index(ui, uj)];
            const float surface = bed_[index(ui, uj)] + d;
            bed_[index(ui, uj)] = finite(b) ? b : 0.0f;
            d = d > 0.0f ? std::max(0.0f, surface - bed_[index(ui, uj)]) : 0.0f;
        }
    }
    ++revision_;
}

}  // namespace engine::water
