#include "simulation/FluidSolver.h"

#include <algorithm>
#include <cmath>

namespace engine::fluid {
namespace {

constexpr float kPi = 3.14159265358979f;

bool inside(const glm::vec3& p, const glm::vec3& lo, const glm::vec3& hi) {
    return p.x >= lo.x && p.y >= lo.y && p.z >= lo.z && p.x <= hi.x && p.y <= hi.y && p.z <= hi.z;
}

}  // namespace

glm::vec3 spawn_jitter(std::uint32_t slot, std::uint32_t j, std::uint32_t first, float radius) {
    std::uint32_t x = slot * 9781u + j * 6271u + first;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    const glm::vec3 u(static_cast<float>(x & 1023u), static_cast<float>((x >> 10) & 1023u),
                      static_cast<float>((x >> 20) & 1023u));
    return (u / 1023.0f - 0.5f) * (radius * 0.02f);
}

float poly6(float r2, float h) {
    const float h2 = h * h;
    if (r2 >= h2) return 0.0f;
    const float d = h2 - r2;
    return 315.0f / (64.0f * kPi * std::pow(h, 9.0f)) * d * d * d;
}

glm::vec3 spiky_gradient(const glm::vec3& r, float len, float h) {
    if (len >= h || len <= 1e-9f) return glm::vec3(0.0f);
    const float d = h - len;
    return r * (-45.0f / (kPi * std::pow(h, 6.0f)) * d * d / len);
}

namespace {

std::uint32_t mix_bits(std::uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

// The constraint gradient between particles i and j (r = x_i - x_j); particles at one point get an
// arbitrary fixed direction, opposite for the two (fluid_common.slang pairGradient: without it,
// particles clamped to the same corner of a box never separate again).
constexpr float kCoincident = 1e-3f;
glm::vec3 pair_gradient(const glm::vec3& r, float r2, std::uint32_t i, std::uint32_t j, float h) {
    const float e = kCoincident * h;
    if (r2 >= e * e) return spiky_gradient(r, std::sqrt(r2), h);
    const std::uint32_t k = mix_bits(std::min(i, j) * 9781u + std::max(i, j) * 6271u);
    glm::vec3 d = glm::vec3(static_cast<float>(k & 1023u), static_cast<float>((k >> 10) & 1023u),
                            static_cast<float>((k >> 20) & 1023u)) / 1023.0f - 0.5f;
    d *= e / std::max(glm::length(d), 1e-3f);
    return spiky_gradient(i < j ? d : -d, e, h);
}

}  // namespace

RestLattice rest_lattice(float spacing, float h) {
    RestLattice out;
    float density = 0.0f;
    glm::vec3 grad_sum(0.0f);
    float grad2 = 0.0f;
    const int n = static_cast<int>(std::ceil(h / spacing));
    for (int z = -n; z <= n; ++z) {
        for (int y = -n; y <= n; ++y) {
            for (int x = -n; x <= n; ++x) {
                const glm::vec3 r = glm::vec3(static_cast<float>(x), static_cast<float>(y), static_cast<float>(z)) * spacing;
                const float r2 = glm::dot(r, r);
                density += poly6(r2, h);
                const glm::vec3 g = spiky_gradient(r, std::sqrt(r2), h);
                grad_sum += g;
                grad2 += glm::dot(g, g);
            }
        }
    }
    out.density_sum = density;
    // sum_k |grad_k C|^2 with C = rho / W_0 - 1: the particle's own term plus each neighbour's.
    out.gradient_sum = (glm::dot(grad_sum, grad_sum) + grad2) / (density * density);
    return out;
}

float shape_distance(const CollisionShape& s, const glm::vec3& p, glm::vec3& normal) {
    switch (s.type) {
        case ShapeType::Sphere: {
            const glm::vec3 d = p - s.position;
            const float len = glm::length(d);
            normal = len > 1e-6f ? d / len : glm::vec3(0.0f, 1.0f, 0.0f);
            return len - s.size.x;
        }
        case ShapeType::Capsule: {
            const glm::vec3 q = glm::conjugate(s.rotation) * (p - s.position);
            const glm::vec3 c(0.0f, std::clamp(q.y, -s.size.y, s.size.y), 0.0f);
            const glm::vec3 d = q - c;
            const float len = glm::length(d);
            normal = s.rotation * (len > 1e-6f ? d / len : glm::vec3(1.0f, 0.0f, 0.0f));
            return len - s.size.x;
        }
        case ShapeType::Box:
        default: {
            const glm::vec3 local = glm::conjugate(s.rotation) * (p - s.position);
            const glm::vec3 q = glm::abs(local) - s.size;
            const glm::vec3 outside = glm::max(q, glm::vec3(0.0f));
            const float out_len = glm::length(outside);
            glm::vec3 sign(local.x < 0.0f ? -1.0f : 1.0f, local.y < 0.0f ? -1.0f : 1.0f, local.z < 0.0f ? -1.0f : 1.0f);
            glm::vec3 n_local;
            float d;
            if (out_len > 0.0f) {
                n_local = sign * outside / out_len;
                d = out_len;
            } else {
                const int axis = q.x > q.y ? (q.x > q.z ? 0 : 2) : (q.y > q.z ? 1 : 2);
                n_local = glm::vec3(0.0f);
                n_local[axis] = sign[axis];
                d = q[axis];
            }
            normal = s.rotation * n_local;
            return d;
        }
    }
}

float GroundGrid::height_at(float x, float z) const {
    if (!valid()) return -1e30f;
    const float last = static_cast<float>(samples - 1);
    const float fx = std::clamp((x - origin.x) / spacing, 0.0f, last);
    const float fz = std::clamp((z - origin.y) / spacing, 0.0f, last);
    const auto i = std::min(static_cast<std::uint32_t>(fx), samples - 2);
    const auto j = std::min(static_cast<std::uint32_t>(fz), samples - 2);
    const float tx = fx - static_cast<float>(i), tz = fz - static_cast<float>(j);
    auto h = [&](std::uint32_t a, std::uint32_t b) { return heights[std::size_t{b} * samples + a]; };
    return (h(i, j) * (1.0f - tx) + h(i + 1, j) * tx) * (1.0f - tz) + (h(i, j + 1) * (1.0f - tx) + h(i + 1, j + 1) * tx) * tz;
}

// ---- Solver ----------------------------------------------------------------------------------

void Solver::init(const FluidDesc& desc, const glm::vec3& origin) {
    desc_ = desc;
    origin_ = origin;
    grid_ = grid_layout(desc);
    h_ = kernel_radius(desc);
    rest_ = rest_lattice(spacing(desc), h_);
    particles_.clear();
    for (const Block& b : desc.blocks) add_block(b);
}

std::uint32_t Solver::add_block(const Block& block) {
    const float s = spacing(desc_);
    const glm::uvec3 n = block_lattice(block, s);
    std::uint32_t added = 0;
    for (std::uint32_t z = 0; z < n.z; ++z) {
        for (std::uint32_t y = 0; y < n.y; ++y) {
            for (std::uint32_t x = 0; x < n.x; ++x) {
                if (particles_.size() >= desc_.max_particles) return added;
                // The controller's lattice (centred in the block) and the GPU's jitter.
                const glm::vec3 used = glm::vec3(n) * s;
                const glm::vec3 first = origin_ + block.min + (block.max - block.min - used) * 0.5f + glm::vec3(0.5f * s);
                const auto slot = static_cast<std::uint32_t>(particles_.size());
                const glm::vec3 p = first + glm::vec3(x, y, z) * s + spawn_jitter(slot, added, 0u, desc_.particle_radius);
                add_particle(p, block.velocity);
                ++added;
            }
        }
    }
    return added;
}

void Solver::add_particle(const glm::vec3& x, const glm::vec3& v) {
    if (particles_.size() >= desc_.max_particles) return;
    Particle p;
    p.x = x;
    p.v = v;
    particles_.push_back(p);
}

void Solver::step(float dt, std::span<const CollisionShape> shapes, const GroundGrid* ground) {
    const std::uint32_t n = std::max(desc_.substeps, 1u);
    for (std::uint32_t i = 0; i < n; ++i) substep(dt / static_cast<float>(n), shapes, ground);
}

bool Solver::collide(glm::vec3& x, const glm::vec3& previous, float dt, std::span<const CollisionShape> shapes,
                     const GroundGrid* ground) const {
    const float r = desc_.particle_radius;
    const float mu = std::clamp(desc_.friction, 0.0f, 1.0f);
    const glm::vec3 lo = domain_min(), hi = domain_max();
    if (desc_.container == Container::Open) {
        if (!inside(x, lo, hi)) return false;
    } else {
        for (int a = 0; a < 3; ++a) {
            const float c = std::clamp(x[a], lo[a] + r, hi[a] - r);
            if (c != x[a]) {
                x[a] = c;
                for (int b = 0; b < 3; ++b) {
                    if (b != a) x[b] = previous[b] + (x[b] - previous[b]) * (1.0f - mu);
                }
            }
        }
    }
    if (ground != nullptr && ground->valid() && desc_.collide_terrain) {
        const float g = ground->height_at(x.x, x.z) + r;
        if (x.y < g) {
            x.y = g;
            x.x = previous.x + (x.x - previous.x) * (1.0f - mu);
            x.z = previous.z + (x.z - previous.z) * (1.0f - mu);
        }
    }
    if (desc_.collide_bodies) {
        for (const CollisionShape& s : shapes) {
            glm::vec3 nrm;
            const float d = shape_distance(s, x, nrm) - r;
            if (d >= 0.0f) continue;
            x -= nrm * d;
            const glm::vec3 surface_v = s.velocity + glm::cross(s.angular_velocity, x - s.position);
            const glm::vec3 rel = (x - previous) - surface_v * dt;
            const glm::vec3 t = rel - nrm * glm::dot(nrm, rel);
            x -= t * mu;
        }
    }
    for (const Drain& d : desc_.drains) {
        if (d.enabled && inside(x, origin_ + d.min, origin_ + d.max)) return false;
    }
    return true;
}

void Solver::build_grid() {
    const std::size_t n = particles_.size();
    cell_of_.resize(n);
    sorted_.resize(n);
    cell_start_.assign(std::size_t{grid_.cells} + 1, 0u);
    const glm::vec3 base = origin_ + grid_.origin;
    for (std::size_t i = 0; i < n; ++i) {
        const glm::ivec3 c = glm::clamp(glm::ivec3(glm::floor((predicted_[i] - base) / grid_.cell)), glm::ivec3(0),
                                        glm::ivec3(grid_.dims) - 1);
        const std::uint32_t cell = (static_cast<std::uint32_t>(c.z) * grid_.dims.y + static_cast<std::uint32_t>(c.y)) *
                                       grid_.dims.x +
                                   static_cast<std::uint32_t>(c.x);
        cell_of_[i] = cell;
        ++cell_start_[cell + 1];
    }
    for (std::size_t c = 0; c < grid_.cells; ++c) cell_start_[c + 1] += cell_start_[c];
    std::vector<std::uint32_t> fill(cell_start_.begin(), cell_start_.end() - 1);
    for (std::size_t i = 0; i < n; ++i) sorted_[fill[cell_of_[i]]++] = static_cast<std::uint32_t>(i);
}

template <typename Fn>
void Solver::for_neighbours(const glm::vec3& x, Fn&& fn) const {
    const glm::vec3 base = origin_ + grid_.origin;
    const glm::ivec3 c = glm::ivec3(glm::floor((x - base) / grid_.cell));
    const glm::ivec3 dims(grid_.dims);
    for (int dz = -1; dz <= 1; ++dz) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                const glm::ivec3 q = c + glm::ivec3(dx, dy, dz);
                if (q.x < 0 || q.y < 0 || q.z < 0 || q.x >= dims.x || q.y >= dims.y || q.z >= dims.z) continue;
                const auto cell = static_cast<std::uint32_t>((q.z * dims.y + q.y) * dims.x + q.x);
                for (std::uint32_t k = cell_start_[cell]; k < cell_start_[cell + 1]; ++k) fn(sorted_[k]);
            }
        }
    }
}

void Solver::substep(float dt, std::span<const CollisionShape> shapes, const GroundGrid* ground) {
    const float h = h_;
    const float h2 = h * h;
    const float inv_w0 = 1.0f / rest_.density_sum;
    const float eps = kRelaxation * rest_.gradient_sum;
    const float w_dq = poly6(kScorrDq * kScorrDq * h2, h);
    const float scorr_k = kScorrK / rest_.gradient_sum;
    const float c_min = -0.1f * std::clamp(desc_.cohesion, 0.0f, 1.0f);

    // 1. Predict, collide, drain.
    std::vector<Particle> kept;
    std::vector<glm::vec3> pred;
    kept.reserve(particles_.size());
    pred.reserve(particles_.size());
    for (Particle p : particles_) {
        p.v += desc_.gravity * dt;
        const float speed = glm::length(p.v);
        if (speed > kMaxSpeed) p.v *= kMaxSpeed / speed;
        glm::vec3 x = p.x + p.v * dt;
        if (!collide(x, p.x, dt, shapes, ground)) continue;
        kept.push_back(p);
        pred.push_back(x);
    }
    particles_ = std::move(kept);
    predicted_ = std::move(pred);
    const std::size_t n = particles_.size();
    if (n == 0) return;

    // 2. Grid, then each particle's neighbours within h (kept for the substep, as on the GPU).
    build_grid();
    neighbours_.assign(n * kMaxNeighbours, 0u);
    neighbour_count_.assign(n, 0u);
    for (std::size_t i = 0; i < n; ++i) {
        const glm::vec3 xi = predicted_[i];
        std::uint32_t c = 0;
        for_neighbours(xi, [&](std::uint32_t j) {
            if (j == i || c == kMaxNeighbours) return;
            const glm::vec3 r = xi - predicted_[j];
            if (glm::dot(r, r) < h2) neighbours_[i * kMaxNeighbours + c++] = j;
        });
        neighbour_count_[i] = c;
    }
    auto each = [&](std::size_t i, auto&& fn) {
        const std::uint32_t* list = &neighbours_[i * kMaxNeighbours];
        for (std::uint32_t k = 0; k < neighbour_count_[i]; ++k) fn(list[k]);
    };

    // 3. Density constraint.
    lambda_.assign(n, 0.0f);
    delta_.assign(n, glm::vec3(0.0f));
    for (std::uint32_t it = 0; it < std::max(desc_.iterations, 1u); ++it) {
        for (std::size_t i = 0; i < n; ++i) {
            const glm::vec3 xi = predicted_[i];
            float rho = poly6(0.0f, h);
            glm::vec3 gi(0.0f);
            float g2 = 0.0f;
            each(i, [&](std::uint32_t j) {
                const glm::vec3 r = xi - predicted_[j];
                const float r2 = glm::dot(r, r);
                if (r2 >= h2) return;
                rho += poly6(r2, h);
                const glm::vec3 g = pair_gradient(r, r2, static_cast<std::uint32_t>(i), j, h) * inv_w0;
                gi += g;
                g2 += glm::dot(g, g);
            });
            rho *= inv_w0;
            particles_[i].density = rho;
            const float c = std::max(rho - 1.0f, c_min);
            lambda_[i] = -c / (glm::dot(gi, gi) + g2 + eps);
        }
        for (std::size_t i = 0; i < n; ++i) {
            const glm::vec3 xi = predicted_[i];
            glm::vec3 d(0.0f);
            each(i, [&](std::uint32_t j) {
                const glm::vec3 r = xi - predicted_[j];
                const float r2 = glm::dot(r, r);
                if (r2 >= h2) return;
                const float w = poly6(r2, h) / w_dq;
                const float scorr = -scorr_k * (w * w) * (w * w);
                d += (lambda_[i] + lambda_[j] + scorr) * pair_gradient(r, r2, static_cast<std::uint32_t>(i), j, h);
            });
            delta_[i] = d * inv_w0;
        }
        for (std::size_t i = 0; i < n; ++i) {
            glm::vec3 x = predicted_[i] + delta_[i];
            collide(x, particles_[i].x, dt, shapes, ground);  // removal happens at the next predict
            predicted_[i] = x;
        }
    }

    // 4. Velocities, vorticity confinement, XSPH, foam.
    std::vector<glm::vec3> vel(n);
    for (std::size_t i = 0; i < n; ++i) vel[i] = (predicted_[i] - particles_[i].x) / dt;
    omega_.assign(n, glm::vec3(0.0f));
    for (std::size_t i = 0; i < n; ++i) {
        const glm::vec3 xi = predicted_[i];
        glm::vec3 w(0.0f);
        each(i, [&](std::uint32_t j) {
            const glm::vec3 r = xi - predicted_[j];
            const float len = glm::length(r);
            if (len >= h) return;
            w += glm::cross(vel[j] - vel[i], -spiky_gradient(r, len, h));
        });
        omega_[i] = w * inv_w0;
    }
    const float xsph = std::clamp(desc_.viscosity, 0.0f, 0.5f);
    const float vort = std::clamp(desc_.vorticity, 0.0f, 2.0f);
    for (std::size_t i = 0; i < n; ++i) {
        const glm::vec3 xi = predicted_[i];
        glm::vec3 eta(0.0f), visc(0.0f);
        float trapped = 0.0f;
        each(i, [&](std::uint32_t j) {
            const glm::vec3 r = xi - predicted_[j];
            const float r2 = glm::dot(r, r);
            if (r2 >= h2) return;
            const float len = std::sqrt(r2);
            eta += glm::length(omega_[j]) * spiky_gradient(r, len, h);
            const glm::vec3 vij = vel[j] - vel[i];
            visc += vij * poly6(r2, h);
            const float vlen = glm::length(vij);
            if (vlen > 1e-4f && len > 1e-6f) trapped += vlen * (1.0f - glm::dot(vij / vlen, -r / len)) * (1.0f - len / h);
        });
        glm::vec3 v = vel[i] + visc * (xsph * inv_w0);
        const float eta_len = glm::length(eta);
        if (vort > 0.0f && eta_len > 1e-6f) {
            // a = eps (N x omega) with eps = vorticity x 5 h (m/s), faded out where the water
            // is sparse (the surface, spray) and never more than a quarter of the speed per step.
            const glm::vec3 nrm = eta / eta_len;
            const float fade = std::clamp(particles_[i].density, 0.0f, 1.0f);
            glm::vec3 dv = glm::cross(nrm, omega_[i]) * (vort * kVorticityScale * h * fade * fade * dt);
            const float cap = 0.25f * glm::length(v) + 1e-3f;
            const float dl = glm::length(dv);
            if (dl > cap) dv *= cap / dl;
            v += dv;
        }
        Particle& p = particles_[i];
        const float speed = glm::length(v);
        if (speed > kMaxSpeed) v *= kMaxSpeed / speed;
        const float gen = std::clamp((trapped - 2.0f) / 6.0f, 0.0f, 1.0f) * std::clamp((speed - 0.8f) / 2.0f, 0.0f, 1.0f);
        p.foam = std::min(1.0f, p.foam * std::exp(-kFoamDecay * dt) + gen * dt * 6.0f);
        p.v = v;
        p.x = predicted_[i];
    }
}

}  // namespace engine::fluid
