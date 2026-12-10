#pragma once

// Anisotropic surface splats for the particle fluid (README "Fluid", "Anisotropic splats"): the
// shape each particle is drawn with, from the covariance of its neighbourhood (Yu and Turk 2013,
// "Reconstructing Surfaces of Particle-Based Fluids Using Anisotropic Kernels"). A particle at a
// flat surface becomes a disc along the surface, one in a thin stream a needle along it, one deep
// in the water a sphere; positions are pulled toward their neighbours' weighted mean (Laplacian
// smoothing), so the surface drawn from the splats is flat where the water is.
//
// This is the CPU reference of the GPU's `writeAnisotropy` (shaders/fluid_simulate.slang), which
// runs the same steps once per frame in the last substep's fluidFinish (from sums gathered in one
// pass over the neighbours: the covariance as E[d d^T] - m m^T); tests check the math here.
//
// Per particle i with neighbours j within the kernel radius h (and itself):
//   w_ij   = 1 - (|x_i - x_j| / h)^3
//   mean   = sum w_ij x_j / sum w_ij;  offset = kSmoothing (mean - x_i)
//   C      = sum w_ij (x_j - mean)(x_j - mean)^T / sum w_ij
//   C      = R diag(s1 >= s2 >= s3) R^T (Jacobi), s_k = max(s_k, s1 / kMaxRatio)
//   scale  = s_k / cbrt(s1 s2 s3)   (the ellipsoid keeps the sphere's volume), clamped
// Fewer than kMinNeighbours neighbours: a sphere (isotropic). A particle with at least
// kInteriorNeighbours neighbours whose mean lies within kInteriorOffset spacings of it is inside
// the water: the depth splats and the shadow skip it (the particles around it hide it).

#include <array>
#include <cstdint>
#include <span>

#include <glm/glm.hpp>

namespace engine::fluid {

inline constexpr float kAnisoSmoothing = 0.9f;        // share of the way to the neighbours' mean
inline constexpr float kAnisoMaxRatio = 4.0f;         // largest / smallest axis of the covariance
inline constexpr std::uint32_t kAnisoMinNeighbours = 6;
inline constexpr float kAnisoMinScale = 0.35f;        // axis scales (of the particle's draw radius)
inline constexpr float kAnisoMaxScale = 2.5f;
inline constexpr std::uint32_t kInteriorNeighbours = 24;  // the rest lattice has 26 within h
inline constexpr float kInteriorOffset = 0.12f;       // in particle spacings
inline constexpr std::uint32_t kJacobiSweeps = 5;

// Eigen decomposition of a symmetric 3x3 matrix (cyclic Jacobi, kJacobiSweeps sweeps; the GPU
// runs the same rotations). `m` row-major. Values in descending order; vectors[k] is the unit
// eigenvector of values[k].
struct SymmetricEigen {
    glm::vec3 values{0.0f};
    std::array<glm::vec3, 3> vectors{glm::vec3(1, 0, 0), glm::vec3(0, 1, 0), glm::vec3(0, 0, 1)};
};
SymmetricEigen symmetric_eigen(const float m[3][3]);

struct Anisotropy {
    glm::vec3 offset{0.0f};  // the drawn centre minus the particle's position (m)
    std::array<glm::vec3, 3> axes{glm::vec3(1, 0, 0), glm::vec3(0, 1, 0), glm::vec3(0, 0, 1)};
    glm::vec3 scale{1.0f};   // per axis, in units of the particle's draw radius
    bool isotropic = true;   // too few neighbours: a sphere (axes and scale are the identity)
    bool interior = false;   // hidden inside the water (not drawn into the depth or the shadow)
    std::uint32_t neighbours = 0;
    glm::vec3 mean{0.0f};    // weighted mean of the neighbourhood (with the particle)
    float covariance[3][3] = {};
};

// `neighbours`: the positions of the particles within `h` of `x` (not `x` itself). `spacing`:
// the particles' rest spacing.
Anisotropy anisotropy(const glm::vec3& x, std::span<const glm::vec3> neighbours, float h, float spacing);

}  // namespace engine::fluid
