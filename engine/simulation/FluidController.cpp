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
