#include "rendering/TemporalJitter.h"

#include <algorithm>
#include <cmath>

namespace engine {

float halton(std::uint32_t index, std::uint32_t base) {
    float f = 1.0f;
    float r = 0.0f;
    const float inv_base = 1.0f / static_cast<float>(base);
    while (index > 0) {
        f *= inv_base;
        r += f * static_cast<float>(index % base);
        index /= base;
    }
    return r;
}

glm::vec2 halton_jitter(std::uint64_t frame, std::uint32_t phase_count) {
    const std::uint32_t n = std::max(phase_count, 1u);
    const auto index = static_cast<std::uint32_t>(frame % n) + 1;
    return {halton(index, 2) - 0.5f, halton(index, 3) - 0.5f};
}

std::uint32_t jitter_phase_count(float upscale_ratio) {
    const float r = std::max(upscale_ratio, 1.0f);
    const auto n = static_cast<std::uint32_t>(std::ceil(8.0f * r * r));
    return std::clamp(n, 8u, 64u);
}

glm::mat4 jitter_projection(const glm::mat4& projection, glm::vec2 jitter_pixels, std::uint32_t width,
                            std::uint32_t height) {
    // clip' = T * clip with T adding (dx * w, dy * w): NDC moves by (dx, dy).
    glm::mat4 t(1.0f);
    t[3][0] = 2.0f * jitter_pixels.x / static_cast<float>(std::max(width, 1u));
    t[3][1] = -2.0f * jitter_pixels.y / static_cast<float>(std::max(height, 1u));
    // A translation in column 3 multiplies clip.w, which is what a projective offset needs:
    // ndc' = (clip.xy + d * clip.w) / clip.w = ndc + d.
    return t * projection;
}

}  // namespace engine
