#include "simulation/FluidController.h"

#include <algorithm>
#include <cmath>
#include <format>

namespace engine::fluid {

void FluidController::start(const FluidDesc& desc, const glm::vec3& origin, std::uint64_t generation) {
    desc_ = desc;
    origin_ = origin;
    generation_ = generation;
    active_ = true;
    pending_reset_ = false;
    spawns_.clear();
    spawns_.reserve(kMaxSpawnBatches);
    impulses_.clear();
    impulses_.reserve(kMaxImpulses);
    phase_.assign(desc.emitters.size(), 0.0f);
    spawn_particles_ = 0;
    steps_ = 0;
    queued_total_ = 0;
    clear_ = false;
    feedback_ = {};
    std::uint32_t queued = 0;
    std::string error;
    for (const Block& b : desc.blocks) spawn_block(origin + b.min, origin + b.max, b.velocity, queued, error);
}

void FluidController::stop() {
    active_ = false;
    spawns_.clear();
    impulses_.clear();
    feedback_ = {};
}

bool FluidController::push_batch(const SpawnBatch& b) {
    if (spawns_.size() >= kMaxSpawnBatches || b.d.x == 0) return false;
    SpawnBatch out = b;
    out.c.w = spawn_particles_;
    spawns_.push_back(out);
    spawn_particles_ += b.d.x;
    queued_total_ += b.d.x;
    return true;
}

void FluidController::emit_layer(const Emitter& e, float t_in_step) {
    const float s = spacing(desc_);
    SpawnBatch b;
    // Emitted t seconds into the step: placed behind the nozzle so that it leaves the nozzle at
    // that moment while the whole step is simulated.
    const glm::vec3 velocity = e.direction * e.speed;
    b.a = glm::vec4(origin_ + e.position - velocity * t_in_step, e.radius);
    b.b = glm::vec4(velocity, static_cast<float>(SpawnBatch::DiscLayer));
    const std::uint32_t n = disc_points(e.radius, s);
    b.c = glm::uvec4(n, 0u, 0u, 0u);
    b.d = glm::uvec4(n, std::min(steps_, kMaxStepsPerFrame - 1), 0u, 0u);
    push_batch(b);
}

void FluidController::reset_if_taken() {
    if (!pending_reset_) return;
    pending_reset_ = false;
    spawns_.clear();
    impulses_.clear();
    spawn_particles_ = 0;
}

void FluidController::fixed_step(float dt) {
    if (!active_) return;
    reset_if_taken();
    step_seconds_ = dt;
    const float s = spacing(desc_);
    for (std::size_t i = 0; i < desc_.emitters.size(); ++i) {
        const Emitter& e = desc_.emitters[i];
        const float rate = emitter_rate(i);
        if (!e.enabled || rate <= 0.0f) {
            phase_[i] = 0.0f;
            continue;
        }
        const float interval = static_cast<float>(disc_points(e.radius, s)) / rate;
        float t = phase_[i];
        while (t < dt) {
            emit_layer(e, t);
            t += interval;
        }
        phase_[i] = t - dt;
    }
    ++steps_;
}

FluidFrame FluidController::take_frame() {
    reset_if_taken();
    FluidFrame f;
    f.steps = std::min(steps_, kMaxStepsPerFrame);
    f.step_seconds = step_seconds_;
    f.clear = clear_;
    f.spawns = spawns_;
    f.spawn_particles = spawn_particles_;
    f.impulses = impulses_;
    // Spawns queued without a step (scripts between steps) appear at the frame's first step; a
    // frame without a step keeps them for the next one.
    if (f.steps == 0) {
        f.spawns = {};
        f.spawn_particles = 0;
        f.impulses = {};
        return f;
    }
    steps_ = 0;
    clear_ = false;
    // The spans stay valid until the next take_frame(): clear the queues then.
    pending_reset_ = true;
    return f;
}

bool FluidController::spawn_block(const glm::vec3& min, const glm::vec3& max, const glm::vec3& velocity,
                                  std::uint32_t& queued, std::string& error) {
    queued = 0;
    if (!active_) {
        error = "the scene has no fluid";
        return false;
    }
    reset_if_taken();
    Block b;
    // Clipped to the domain (a box container would push the rest in at once: an explosion).
    b.min = glm::max(min, domain_min()) - origin_;
    b.max = glm::min(max, domain_max()) - origin_;
    b.velocity = velocity;
    const float s = spacing(desc_);
    const glm::uvec3 n = block_lattice(b, s);
    const std::uint64_t total = std::uint64_t{n.x} * n.y * n.z;
    if (total == 0) {
        error = "the block holds no particles (smaller than a particle spacing, or outside the fluid's bounds)";
        return false;
    }
    if (spawns_.size() >= kMaxSpawnBatches) {
        error = std::format("too many spawns this frame (at most {})", kMaxSpawnBatches);
        return false;
    }
    // Centre the lattice in the block.
    const glm::vec3 used = glm::vec3(n) * s;
    const glm::vec3 first = origin_ + b.min + (b.max - b.min - used) * 0.5f + glm::vec3(0.5f * s);
    SpawnBatch batch;
    batch.a = glm::vec4(first, s);
    batch.b = glm::vec4(velocity, static_cast<float>(SpawnBatch::BlockLattice));
    batch.c = glm::uvec4(n, 0u);
    batch.d = glm::uvec4(static_cast<std::uint32_t>(std::min<std::uint64_t>(total, kMaxParticles)), 0u, 0u, 0u);
    push_batch(batch);
    queued = batch.d.x;
    return true;
}

bool FluidController::impulse(const glm::vec3& center, float radius, const glm::vec3& velocity, std::string& error) {
    if (!active_) {
        error = "the scene has no fluid";
        return false;
    }
    reset_if_taken();
    if (impulses_.size() >= kMaxImpulses) {
        error = std::format("too many impulses this frame (at most {})", kMaxImpulses);
        return false;
    }
    impulses_.push_back({glm::vec4(center, radius), glm::vec4(velocity, 0.0f)});
    return true;
}

void FluidController::clear() {
    reset_if_taken();
    clear_ = true;
    spawns_.clear();
    spawn_particles_ = 0;
    queued_total_ = 0;
}

int FluidController::find_emitter(std::string_view name) const {
    for (std::size_t i = 0; i < desc_.emitters.size(); ++i) {
        if (desc_.emitters[i].name == name) return static_cast<int>(i);
    }
    return -1;
}

void FluidController::set_emitter_rate(std::size_t index, float rate) {
    if (index < desc_.emitters.size()) desc_.emitters[index].rate = rate;
}

void FluidController::set_emitter_enabled(std::size_t index, bool on) {
    if (index < desc_.emitters.size()) desc_.emitters[index].enabled = on;
}

float FluidController::emitter_rate(std::size_t index) const {
    if (index >= desc_.emitters.size()) return 0.0f;
    const Emitter& e = desc_.emitters[index];
    if (!e.enabled) return 0.0f;
    return e.rate < 0.0f ? full_rate(e, spacing(desc_)) : e.rate;
}

void FluidController::set_drain_enabled(std::size_t index, bool on) {
    if (index < desc_.drains.size()) desc_.drains[index].enabled = on;
}

std::uint32_t FluidController::count() const {
    if (feedback_.valid && feedback_.generation == generation_) return feedback_.count;
    return static_cast<std::uint32_t>(std::min<std::uint64_t>(queued_total_, desc_.max_particles));
}

float FluidController::volume() const {
    const float s = spacing(desc_);
    return static_cast<float>(count()) * s * s * s;
}

float FluidController::fill_level() const {
    const glm::vec3 e = desc_.bounds_max - desc_.bounds_min;
    const float area = std::max(e.x * e.z, 1e-6f);
    return domain_min().y + std::min(volume() / area, e.y);
}

}  // namespace engine::fluid

namespace engine::fluid {

void WaterSurface::update(const FluidFeedback& fb, float spacing, std::span<const BodyBounds> bodies) {
    const std::size_t n = std::size_t{fb.columns_x} * fb.columns_z;
    if (n == 0 || fb.columns.size() != n) return;
    if (fb.columns_x != nx_ || fb.columns_z != nz_) {
        nx_ = fb.columns_x;
        nz_ = fb.columns_z;
        raw_.assign(n, Cell{});
        filled_.assign(n, Cell{});
        smooth_.assign(n, Cell{});
        masked_.assign(n, 0);
    }
    cell_ = fb.column_cell;
    origin_ = fb.column_origin;
    for (std::size_t i = 0; i < n; ++i) {
        const WaterColumn& c = fb.columns[i];
        Cell& r = raw_[i];
        r.wet = c.count > 0;
        r.height = r.wet ? c.top + 0.5f * spacing : 0.0f;
        r.velocity = c.velocity;
        masked_[i] = 0;
    }
    // Columns under a body that reaches the water.
    bool any_mask = false;
    for (const BodyBounds& b : bodies) {
        const int x0 = std::max(0, static_cast<int>(std::floor((b.min.x - origin_.x) / cell_ - 0.5f)));
        const int x1 = std::min(static_cast<int>(nx_) - 1, static_cast<int>(std::ceil((b.max.x - origin_.x) / cell_ - 0.5f)));
        const int z0 = std::max(0, static_cast<int>(std::floor((b.min.z - origin_.y) / cell_ - 0.5f)));
        const int z1 = std::min(static_cast<int>(nz_) - 1, static_cast<int>(std::ceil((b.max.z - origin_.y) / cell_ - 0.5f)));
        for (int z = z0; z <= z1; ++z) {
            for (int x = x0; x <= x1; ++x) {
                const std::size_t i = std::size_t{static_cast<std::uint32_t>(z)} * nx_ + static_cast<std::uint32_t>(x);
                const Cell& r = raw_[i];
                // The highest particle is on or inside the body's extent: that is its hull (or
                // there is no water under it at all).
                if (!r.wet || (r.height > b.min.y - spacing && r.height < b.max.y + spacing)) {
                    masked_[i] = 1;
                    any_mask = true;
                }
            }
        }
    }
    filled_ = raw_;
    if (any_mask) {
        for (std::size_t i = 0; i < n; ++i) {
            if (masked_[i]) filled_[i].wet = false;
            smooth_[i].wet = false;  // (scratch for the fill below)
        }
        // Fill the masked columns from the open water around them, a ring per iteration.
        std::vector<Cell>& f = filled_;
        for (int it = 0; it < 8; ++it) {
            bool changed = false;
            for (std::uint32_t z = 0; z < nz_; ++z) {
                for (std::uint32_t x = 0; x < nx_; ++x) {
                    const std::size_t i = std::size_t{z} * nx_ + x;
                    if (!masked_[i] || f[i].wet) continue;
                    float h = 0.0f, w = 0.0f;
                    glm::vec3 v(0.0f);
                    for (int dz = -1; dz <= 1; ++dz) {
                        for (int dx = -1; dx <= 1; ++dx) {
                            if (dx == 0 && dz == 0) continue;
                            const int xx = static_cast<int>(x) + dx, zz = static_cast<int>(z) + dz;
                            if (xx < 0 || zz < 0 || xx >= static_cast<int>(nx_) || zz >= static_cast<int>(nz_)) continue;
                            const Cell& c = f[std::size_t{static_cast<std::uint32_t>(zz)} * nx_ + static_cast<std::uint32_t>(xx)];
                            if (!c.wet || c.height < -1e8f) continue;
                            const float cw = (dx == 0 || dz == 0) ? 2.0f : 1.0f;
                            h += cw * c.height;
                            v += cw * c.velocity;
                            w += cw;
                        }
                    }
                    if (w > 0.0f) {
                        // Kept apart until this ring is done, so a ring fills from the previous one only.
                        smooth_[i].height = h / w;
                        smooth_[i].velocity = v / w;
                        smooth_[i].wet = true;
                        changed = true;
                    }
                }
            }
            if (!changed) break;
            for (std::size_t i = 0; i < n; ++i) {
                if (masked_[i] && !f[i].wet && smooth_[i].wet) {
                    f[i] = smooth_[i];
                    smooth_[i].wet = false;
                }
            }
        }
        // Whatever could not be filled keeps what the GPU saw.
        for (std::size_t i = 0; i < n; ++i) {
            if (masked_[i] && !filled_[i].wet) filled_[i] = raw_[i];
        }
    }
    // [1 2 1] x [1 2 1] over the wet columns (dry ones stay dry and do not count).
    for (std::uint32_t z = 0; z < nz_; ++z) {
        for (std::uint32_t x = 0; x < nx_; ++x) {
            const std::size_t i = std::size_t{z} * nx_ + x;
            Cell& out = smooth_[i];
            out = Cell{};
            if (!filled_[i].wet) continue;
            float h = 0.0f, w = 0.0f;
            glm::vec3 v(0.0f);
            for (int dz = -1; dz <= 1; ++dz) {
                for (int dx = -1; dx <= 1; ++dx) {
                    const int xx = static_cast<int>(x) + dx, zz = static_cast<int>(z) + dz;
                    if (xx < 0 || zz < 0 || xx >= static_cast<int>(nx_) || zz >= static_cast<int>(nz_)) continue;
                    const Cell& c = filled_[std::size_t{static_cast<std::uint32_t>(zz)} * nx_ + static_cast<std::uint32_t>(xx)];
                    if (!c.wet) continue;
                    const float cw = (dx == 0 ? 2.0f : 1.0f) * (dz == 0 ? 2.0f : 1.0f);
                    h += cw * c.height;
                    v += cw * c.velocity;
                    w += cw;
                }
            }
            out.wet = true;
            out.height = h / w;
            out.velocity = v / w;
        }
    }
}

WaterSurface::Sample WaterSurface::sample(float x, float z) const {
    Sample s;
    if (nx_ == 0) return s;
    const float fx = (x - origin_.x) / cell_ - 0.5f, fz = (z - origin_.y) / cell_ - 0.5f;
    const float x0f = std::floor(fx), z0f = std::floor(fz);
    const float tx = fx - x0f, tz = fz - z0f;
    float h = 0.0f, w = 0.0f;
    glm::vec3 v(0.0f);
    for (int dz = 0; dz <= 1; ++dz) {
        for (int dx = 0; dx <= 1; ++dx) {
            const int xx = static_cast<int>(x0f) + dx, zz = static_cast<int>(z0f) + dz;
            if (xx < 0 || zz < 0 || xx >= static_cast<int>(nx_) || zz >= static_cast<int>(nz_)) continue;
            const Cell& c = smooth_[std::size_t{static_cast<std::uint32_t>(zz)} * nx_ + static_cast<std::uint32_t>(xx)];
            if (!c.wet) continue;
            const float cw = (dx ? tx : 1.0f - tx) * (dz ? tz : 1.0f - tz);
            h += cw * c.height;
            v += cw * c.velocity;
            w += cw;
        }
    }
    if (w < 0.25f) return s;  // mostly dry: the edge of the water
    s.wet = true;
    s.height = h / w;
    s.velocity = v / w;
    return s;
}

float WaterSurface::mean_height() const {
    double sum = 0.0;
    std::size_t n = 0;
    for (const Cell& c : smooth_) {
        if (!c.wet) continue;
        sum += c.height;
        ++n;
    }
    return n > 0 ? static_cast<float>(sum / static_cast<double>(n)) : 0.0f;
}

}  // namespace engine::fluid
