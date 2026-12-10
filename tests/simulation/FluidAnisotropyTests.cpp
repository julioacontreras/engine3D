// Anisotropic fluid splats (README "Fluid", "Anisotropic splats"): the covariance and eigen math
// of simulation/FluidAnisotropy.h, which the GPU's writeAnisotropy (fluid_simulate.slang) mirrors.

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <vector>

#include <glm/gtc/matrix_transform.hpp>

#include "simulation/FluidAnisotropy.h"

using namespace engine::fluid;

namespace {

// Lattice points of `spacing` within h of the origin (not the origin), with y <= max_y.
std::vector<glm::vec3> lattice(float spacing, float h, float max_y = 1e9f) {
    std::vector<glm::vec3> out;
    const int n = static_cast<int>(std::ceil(h / spacing));
    for (int z = -n; z <= n; ++z) {
        for (int y = -n; y <= n; ++y) {
            for (int x = -n; x <= n; ++x) {
                const glm::vec3 p = glm::vec3(static_cast<float>(x), static_cast<float>(y), static_cast<float>(z)) * spacing;
                if ((x == 0 && y == 0 && z == 0) || glm::length(p) >= h || p.y > max_y + 1e-6f) continue;
                out.push_back(p);
            }
        }
    }
    return out;
}

}  // namespace

TEST_CASE("fluid anisotropy: Jacobi eigen decomposition of a symmetric matrix", "[fluid][anisotropy]") {
    // R diag(5, 2, 0.5) R^T for a rotation about a skew axis.
    const glm::mat3 r = glm::mat3(glm::rotate(glm::mat4(1.0f), 0.7f, glm::normalize(glm::vec3(1.0f, 2.0f, -0.5f))));
    const glm::mat3 d(glm::vec3(5.0f, 0.0f, 0.0f), glm::vec3(0.0f, 2.0f, 0.0f), glm::vec3(0.0f, 0.0f, 0.5f));
    const glm::mat3 a = r * d * glm::transpose(r);
    float m[3][3];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) m[i][j] = a[j][i];  // glm is column-major
    }
    const SymmetricEigen e = symmetric_eigen(m);
    CHECK(e.values[0] == Catch::Approx(5.0f).margin(1e-4f));
    CHECK(e.values[1] == Catch::Approx(2.0f).margin(1e-4f));
    CHECK(e.values[2] == Catch::Approx(0.5f).margin(1e-4f));
    for (int k = 0; k < 3; ++k) {
        const glm::vec3 v = e.vectors[static_cast<std::size_t>(k)];
        CHECK(glm::length(v) == Catch::Approx(1.0f).margin(1e-4f));
        // A v = lambda v, and v is the rotated axis k (up to sign).
        CHECK(glm::length(a * v - e.values[k] * v) < 1e-3f);
        CHECK(std::abs(glm::dot(v, r[k])) == Catch::Approx(1.0f).margin(1e-4f));
    }
    // Orthonormal.
    CHECK(std::abs(glm::dot(e.vectors[0], e.vectors[1])) < 1e-4f);
    CHECK(std::abs(glm::dot(e.vectors[0], e.vectors[2])) < 1e-4f);
    // A diagonal matrix in another order is sorted.
    const float diag[3][3] = {{1, 0, 0}, {0, 3, 0}, {0, 0, 2}};
    const SymmetricEigen s = symmetric_eigen(diag);
    CHECK(s.values == glm::vec3(3.0f, 2.0f, 1.0f));
    CHECK(std::abs(s.vectors[0].y) == 1.0f);
}

TEST_CASE("fluid anisotropy: a particle deep in the water is a sphere and hidden", "[fluid][anisotropy]") {
    const float s = 0.05f, h = 2.0f * s;
    const std::vector<glm::vec3> n = lattice(s, h);
    const Anisotropy a = anisotropy(glm::vec3(0.0f), n, h, s);
    REQUIRE(n.size() >= kInteriorNeighbours);
    CHECK_FALSE(a.isotropic);
    CHECK(a.interior);
    CHECK(glm::length(a.offset) < 1e-5f);
    // The cubic lattice's covariance is isotropic: every axis keeps the sphere's radius.
    CHECK(a.scale.x == Catch::Approx(1.0f).margin(1e-3f));
    CHECK(a.scale.y == Catch::Approx(1.0f).margin(1e-3f));
    CHECK(a.scale.z == Catch::Approx(1.0f).margin(1e-3f));
    CHECK(a.covariance[0][1] == Catch::Approx(0.0f).margin(1e-9f));
}

TEST_CASE("fluid anisotropy: a particle at a flat surface is a disc along it", "[fluid][anisotropy]") {
    const float s = 0.05f, h = 2.0f * s;
    // Water below y = 0 only: the particle is at the free surface.
    const std::vector<glm::vec3> n = lattice(s, h, 0.0f);
    const Anisotropy a = anisotropy(glm::vec3(0.0f), n, h, s);
    CHECK_FALSE(a.isotropic);
    CHECK_FALSE(a.interior);
    // Smallest axis: the surface normal; the disc is wider than the sphere and thinner across.
    CHECK(std::abs(a.axes[2].y) == Catch::Approx(1.0f).margin(1e-4f));
    CHECK(a.scale.z < 0.8f);
    CHECK(a.scale.x > 1.1f);
    CHECK(a.scale.x == Catch::Approx(a.scale.y).margin(1e-3f));
    // Volume kept (product of the scales), and the centre pulled into the water.
    CHECK(a.scale.x * a.scale.y * a.scale.z == Catch::Approx(1.0f).margin(1e-3f));
    CHECK(a.offset.y < -0.1f * s);
    CHECK(std::abs(a.offset.x) < 1e-5f);
    CHECK(std::abs(a.offset.z) < 1e-5f);
}

TEST_CASE("fluid anisotropy: a thin stream is a needle, clamped; few neighbours are a sphere", "[fluid][anisotropy]") {
    const float s = 0.05f, h = 2.0f * s;
    // A line of particles along x (a jet one particle thick), slightly perturbed.
    std::vector<glm::vec3> line;
    for (int i = -1; i <= 1; ++i) {
        if (i != 0) line.push_back(glm::vec3(static_cast<float>(i) * s, 0.002f * static_cast<float>(i), 0.0f));
    }
    for (int i = -1; i <= 1; i += 2) {
        line.push_back(glm::vec3(static_cast<float>(i) * 1.9f * s, 0.0f, 0.001f));
        line.push_back(glm::vec3(static_cast<float>(i) * 1.5f * s, -0.001f, 0.0f));
    }
    REQUIRE(line.size() >= kAnisoMinNeighbours);
    const Anisotropy a = anisotropy(glm::vec3(0.0f), line, h, s);
    CHECK_FALSE(a.isotropic);
    CHECK(std::abs(a.axes[0].x) == Catch::Approx(1.0f).margin(1e-2f));
    // The covariance across the line is nearly zero; the ratio clamp (kAnisoMaxRatio) keeps the
    // needle from collapsing: the two thin axes are equal and the scales stay in their range.
    CHECK(a.scale.y == Catch::Approx(a.scale.z).margin(1e-3f));
    CHECK(a.scale.x / a.scale.y <= kAnisoMaxRatio + 1e-3f);
    CHECK(a.scale.x / a.scale.y > 0.98f * kAnisoMaxRatio);  // the largest scale is clamped at kAnisoMaxScale
    CHECK(a.scale.x <= kAnisoMaxScale);
    CHECK(a.scale.z >= kAnisoMinScale);

    const std::vector<glm::vec3> few = {glm::vec3(s, 0.0f, 0.0f), glm::vec3(0.0f, s, 0.0f)};
    const Anisotropy b = anisotropy(glm::vec3(0.0f), few, h, s);
    CHECK(b.isotropic);
    CHECK_FALSE(b.interior);
    CHECK(b.scale == glm::vec3(1.0f));
}
