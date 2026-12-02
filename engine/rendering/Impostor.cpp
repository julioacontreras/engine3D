#include "rendering/Impostor.h"

#include <algorithm>
#include <cmath>

namespace engine::impostor {
namespace {

float sign_not_zero(float v) { return v >= 0.0f ? 1.0f : -1.0f; }

}  // namespace

glm::vec2 encode(const glm::vec3& direction, bool hemisphere) {
    glm::vec3 d = direction;
    if (hemisphere) d.y = std::max(d.y, 0.0f);
    const float l1 = std::abs(d.x) + std::abs(d.y) + std::abs(d.z);
    if (l1 < 1e-20f) return glm::vec2(0.5f);
    d /= l1;
    glm::vec2 p(d.x, d.z);
    if (hemisphere) {
        // Rotate the diamond |x| + |z| <= 1 by 45 degrees onto the square.
        return glm::vec2(p.x + p.y, p.x - p.y) * 0.5f + 0.5f;
    }
    if (d.y < 0.0f) p = glm::vec2((1.0f - std::abs(p.y)) * sign_not_zero(p.x), (1.0f - std::abs(p.x)) * sign_not_zero(p.y));
    return p * 0.5f + 0.5f;
}

glm::vec3 decode(const glm::vec2& uv, bool hemisphere) {
    const glm::vec2 q = uv * 2.0f - 1.0f;
    if (hemisphere) {
        const glm::vec2 p((q.x + q.y) * 0.5f, (q.x - q.y) * 0.5f);
        const float y = 1.0f - std::abs(p.x) - std::abs(p.y);
        return glm::normalize(glm::vec3(p.x, y, p.y));
    }
    glm::vec2 p = q;
    const float y = 1.0f - std::abs(p.x) - std::abs(p.y);
    if (y < 0.0f) p = glm::vec2((1.0f - std::abs(q.y)) * sign_not_zero(q.x), (1.0f - std::abs(q.x)) * sign_not_zero(q.y));
    return glm::normalize(glm::vec3(p.x, y, p.y));
}

glm::vec3 frame_direction(std::uint32_t i, std::uint32_t j, std::uint32_t frames, bool hemisphere) {
    const float n = static_cast<float>(std::max(frames, 2u) - 1u);
    return decode(glm::vec2(static_cast<float>(i), static_cast<float>(j)) / n, hemisphere);
}

void frame_basis(const glm::vec3& direction, glm::vec3& right, glm::vec3& up) {
    // Up stays as close to +Y as the direction allows; straight above, up is -Z.
    const glm::vec3 ref = std::abs(direction.y) > 0.999f ? glm::vec3(0.0f, 0.0f, -1.0f) : glm::vec3(0.0f, 1.0f, 0.0f);
    right = glm::normalize(glm::cross(ref, direction));
    up = glm::cross(direction, right);
}

FrameBlend blend_frames(const glm::vec3& direction, std::uint32_t frames, bool hemisphere) {
    const float n = static_cast<float>(std::max(frames, 2u) - 1u);
    const glm::vec2 g = encode(direction, hemisphere) * n;
    const glm::vec2 cell = glm::clamp(glm::floor(g), glm::vec2(0.0f), glm::vec2(n - 1.0f));
    const glm::vec2 f = glm::clamp(g - cell, glm::vec2(0.0f), glm::vec2(1.0f));
    const glm::uvec2 c(static_cast<std::uint32_t>(cell.x), static_cast<std::uint32_t>(cell.y));
    FrameBlend b;
    if (f.x > f.y) {
        b.frames = {c, c + glm::uvec2(1, 0), c + glm::uvec2(1, 1)};
        b.weights = glm::vec3(1.0f - f.x, f.x - f.y, f.y);
    } else {
        b.frames = {c, c + glm::uvec2(0, 1), c + glm::uvec2(1, 1)};
        b.weights = glm::vec3(1.0f - f.y, f.y - f.x, f.x);
    }
    return b;
}

glm::vec2 project_to_frame(const glm::vec3& point, const glm::vec3& center, float radius, const glm::vec3& direction) {
    glm::vec3 right, up;
    frame_basis(direction, right, up);
    const glm::vec3 d = point - center;
    return glm::vec2(glm::dot(d, right), glm::dot(d, up)) / radius;
}

glm::vec2 atlas_uv(const glm::uvec2& frame, const glm::vec2& local, std::uint32_t frames) {
    const glm::vec2 in_frame(local.x * 0.5f + 0.5f, 0.5f - local.y * 0.5f);
    return (glm::vec2(frame) + in_frame) / static_cast<float>(frames);
}

}  // namespace engine::impostor
