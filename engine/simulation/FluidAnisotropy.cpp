#include "simulation/FluidAnisotropy.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace engine::fluid {

SymmetricEigen symmetric_eigen(const float m[3][3]) {
    float a[3][3];
    float v[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};  // columns are the eigenvectors
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) a[r][c] = m[r][c];
    }
    constexpr int kPairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    for (std::uint32_t sweep = 0; sweep < kJacobiSweeps; ++sweep) {
        for (const auto& pq : kPairs) {
            const int p = pq[0], q = pq[1];
            const float apq = a[p][q];
            if (std::abs(apq) <= 1e-30f) continue;
            // Rotation that zeroes a[p][q] (Numerical Recipes' jacobi, without the thresholds).
            const float theta = (a[q][q] - a[p][p]) / (2.0f * apq);
            const float t = (theta >= 0.0f ? 1.0f : -1.0f) / (std::abs(theta) + std::sqrt(theta * theta + 1.0f));
            const float c = 1.0f / std::sqrt(t * t + 1.0f);
            const float s = t * c;
            // a = J^T a J with J the rotation in the (p, q) plane.
            for (int k = 0; k < 3; ++k) {
                const float akp = a[k][p], akq = a[k][q];
                a[k][p] = c * akp - s * akq;
                a[k][q] = s * akp + c * akq;
            }
            for (int k = 0; k < 3; ++k) {
                const float apk = a[p][k], aqk = a[q][k];
                a[p][k] = c * apk - s * aqk;
                a[q][k] = s * apk + c * aqk;
            }
            for (int k = 0; k < 3; ++k) {
                const float vkp = v[k][p], vkq = v[k][q];
                v[k][p] = c * vkp - s * vkq;
                v[k][q] = s * vkp + c * vkq;
            }
        }
    }
    SymmetricEigen e;
    int order[3] = {0, 1, 2};
    // Descending (a three-element sort network, as the GPU does it).
    auto swap_if = [&](int i, int j) {
        if (a[order[i]][order[i]] < a[order[j]][order[j]]) std::swap(order[i], order[j]);
    };
    swap_if(0, 1);
    swap_if(1, 2);
    swap_if(0, 1);
    for (int k = 0; k < 3; ++k) {
        const int o = order[k];
        e.values[k] = a[o][o];
        e.vectors[static_cast<std::size_t>(k)] = glm::vec3(v[0][o], v[1][o], v[2][o]);
    }
    return e;
}

Anisotropy anisotropy(const glm::vec3& x, std::span<const glm::vec3> neighbours, float h, float spacing) {
    Anisotropy out;
    out.neighbours = static_cast<std::uint32_t>(neighbours.size());
    auto weight = [h](float r) {
        const float q = std::min(r / h, 1.0f);
        return 1.0f - q * q * q;
    };
    float wsum = 1.0f;
    glm::vec3 mean = x;
    for (const glm::vec3& p : neighbours) {
        const float w = weight(glm::length(p - x));
        wsum += w;
        mean += w * p;
    }
    mean /= wsum;
    out.mean = mean;
    out.offset = kAnisoSmoothing * (mean - x);
    float c[3][3] = {};
    auto add = [&](const glm::vec3& p, float w) {
        const glm::vec3 d = p - mean;
        for (int r = 0; r < 3; ++r) {
            for (int k = 0; k < 3; ++k) c[r][k] += w * d[r] * d[k];
        }
    };
    add(x, 1.0f);
    for (const glm::vec3& p : neighbours) add(p, weight(glm::length(p - x)));
    for (int r = 0; r < 3; ++r) {
        for (int k = 0; k < 3; ++k) {
            c[r][k] /= wsum;
            out.covariance[r][k] = c[r][k];
        }
    }
    out.interior = out.neighbours >= kInteriorNeighbours && glm::length(mean - x) < kInteriorOffset * spacing;
    if (out.neighbours < kAnisoMinNeighbours) return out;
    const SymmetricEigen e = symmetric_eigen(c);
    const float s1 = std::max(e.values[0], 1e-12f);
    const glm::vec3 s(s1, std::max(e.values[1], s1 / kAnisoMaxRatio), std::max(e.values[2], s1 / kAnisoMaxRatio));
    const float norm = std::cbrt(s.x * s.y * s.z);
    out.scale = glm::clamp(s / norm, glm::vec3(kAnisoMinScale), glm::vec3(kAnisoMaxScale));
    out.axes = e.vectors;
    out.isotropic = false;
    return out;
}

}  // namespace engine::fluid
