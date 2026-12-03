#include "simulation/FluidDesc.h"

#include <algorithm>
#include <cmath>
#include <format>

namespace engine::fluid {

GridLayout grid_layout(const FluidDesc& d) {
    GridLayout g;
    g.origin = d.bounds_min;
    const glm::vec3 extent = glm::max(d.bounds_max - d.bounds_min, glm::vec3(1e-3f));
    float cell = kernel_radius(d);
    // Grow the cells until the domain fits in kMaxCells.
    for (;;) {
        const glm::uvec3 dims = glm::uvec3(glm::max(glm::ceil(extent / cell), glm::vec3(1.0f)));
        const std::uint64_t n = std::uint64_t{dims.x} * dims.y * dims.z;
        if (n <= kMaxCells) {
            g.cell = cell;
            g.dims = dims;
            g.cells = static_cast<std::uint32_t>(n);
            return g;
        }
        cell *= 1.1f;
    }
}

bool validate(const FluidDesc& d, std::string& error) {
    const glm::vec3 extent = d.bounds_max - d.bounds_min;
    if (!(extent.x > 0.0f && extent.y > 0.0f && extent.z > 0.0f)) {
        error = "bounds: max must be greater than min on every axis";
        return false;
    }
    if (glm::max(extent.x, glm::max(extent.y, extent.z)) > 200.0f) {
        error = "bounds: the domain is limited to 200 m on a side";
        return false;
    }
    if (!(d.particle_radius >= 0.005f && d.particle_radius <= 0.25f)) {
        error = "particle_radius must be in [0.005, 0.25] m";
        return false;
    }
    if (glm::min(extent.x, glm::min(extent.y, extent.z)) < 2.0f * spacing(d)) {
        error = "bounds: the domain must be at least two particle spacings (4 x particle_radius) on every axis";
        return false;
    }
    if (d.max_particles < kMinParticles || d.max_particles > kMaxParticles) {
        error = std::format("max_particles must be in [{}, {}]", kMinParticles, kMaxParticles);
        return false;
    }
    if (d.emitters.size() > kMaxEmitters || d.blocks.size() > kMaxBlocks || d.drains.size() > kMaxDrains) {
        error = std::format("at most {} emitters, {} blocks and {} drains", kMaxEmitters, kMaxBlocks, kMaxDrains);
        return false;
    }
    for (const Emitter& e : d.emitters) {
        if (!(e.radius > 0.0f) || !(e.speed > 0.0f) || std::abs(glm::length(e.direction) - 1.0f) > 1e-3f) {
            error = "an emitter needs a positive radius and speed and a unit direction";
            return false;
        }
    }
    for (const Block& b : d.blocks) {
        if (!(b.max.x > b.min.x && b.max.y > b.min.y && b.max.z > b.min.z)) {
            error = "a block's max must be greater than its min on every axis";
            return false;
        }
    }
    for (const Drain& b : d.drains) {
        if (!(b.max.x > b.min.x && b.max.y > b.min.y && b.max.z > b.min.z)) {
            error = "a drain's max must be greater than its min on every axis";
            return false;
        }
    }
    return true;
}

std::uint32_t disc_points(float radius, float spacing) {
    const float area = 3.14159265f * radius * radius;
    return std::max(1u, static_cast<std::uint32_t>(std::lround(area / (spacing * spacing))));
}

float full_rate(const Emitter& e, float spacing) {
    return static_cast<float>(disc_points(e.radius, spacing)) * e.speed / spacing;
}

glm::vec2 disc_point(std::uint32_t i, std::uint32_t n) {
    constexpr float kGolden = 2.39996323f;  // radians
    const float r = std::sqrt((static_cast<float>(i) + 0.5f) / static_cast<float>(std::max(n, 1u)));
    const float a = static_cast<float>(i) * kGolden;
    return glm::vec2(std::cos(a), std::sin(a)) * r;
}

glm::uvec3 block_lattice(const Block& b, float spacing) {
    const glm::vec3 e = glm::max(b.max - b.min, glm::vec3(0.0f));
    return glm::uvec3(glm::max(glm::floor(e / spacing), glm::vec3(0.0f)));
}

}  // namespace engine::fluid
