#include "editor/ImageAnnotation.h"

#include <algorithm>
#include <cmath>

namespace engine::editor {

std::vector<AnnotationSegment> annotation_segments(const AnnotationShape& shape) {
    std::vector<AnnotationSegment> out;
    const auto& p = shape.points;
    if (p.empty()) return out;
    switch (shape.kind) {
        case AnnotationShape::Kind::Pen:
            if (p.size() == 1) {
                out.push_back({p[0], p[0]});
            } else {
                for (std::size_t i = 1; i < p.size(); ++i) out.push_back({p[i - 1], p[i]});
            }
            break;
        case AnnotationShape::Kind::Arrow: {
            const AnnotationPoint tail = p.front(), head = p.back();
            out.push_back({tail, head});
            const float dx = head.x - tail.x, dy = head.y - tail.y;
            const float len = std::sqrt(dx * dx + dy * dy);
            if (len < 1e-3f) break;
            // Two barbs at +-28 degrees, scaled with the line width, never longer than half the arrow.
            const float barb = std::min(std::max(shape.width * 4.5f, 10.0f), len * 0.5f);
            const float ux = dx / len, uy = dy / len;
            constexpr float kCos = 0.8829476f, kSin = 0.4694716f;  // 28 degrees
            for (const float s : {kSin, -kSin}) {
                const float bx = -(ux * kCos - uy * s), by = -(uy * kCos + ux * s);
                out.push_back({head, {head.x + bx * barb, head.y + by * barb}});
            }
            break;
        }
        case AnnotationShape::Kind::Box: {
            const AnnotationPoint a = p.front(), b = p.back();
            const AnnotationPoint c1{b.x, a.y}, c2{a.x, b.y};
            out.push_back({a, c1});
            out.push_back({c1, b});
            out.push_back({b, c2});
            out.push_back({c2, a});
            break;
        }
    }
    return out;
}

void burn_annotations(ImageRgba8& image, const std::vector<AnnotationShape>& shapes) {
    if (image.mips.empty() || image.width == 0 || image.height == 0) return;
    std::vector<std::uint8_t>& px = image.mips[0];
    const int W = static_cast<int>(image.width), H = static_cast<int>(image.height);
    std::vector<float> coverage;  // one shape at a time, over its bounding box: joints are not painted twice
    for (const AnnotationShape& shape : shapes) {
        const std::vector<AnnotationSegment> segs = annotation_segments(shape);
        if (segs.empty()) continue;
        const float r = std::max(shape.width, 1.0f) * 0.5f;
        float minx = 1e30f, miny = 1e30f, maxx = -1e30f, maxy = -1e30f;
        for (const auto& s : segs) {
            minx = std::min({minx, s.a.x, s.b.x});
            miny = std::min({miny, s.a.y, s.b.y});
            maxx = std::max({maxx, s.a.x, s.b.x});
            maxy = std::max({maxy, s.a.y, s.b.y});
        }
        const int x0 = std::max(static_cast<int>(std::floor(minx - r - 1.0f)), 0);
        const int y0 = std::max(static_cast<int>(std::floor(miny - r - 1.0f)), 0);
        const int x1 = std::min(static_cast<int>(std::ceil(maxx + r + 1.0f)), W - 1);
        const int y1 = std::min(static_cast<int>(std::ceil(maxy + r + 1.0f)), H - 1);
        if (x0 > x1 || y0 > y1) continue;
        const int bw = x1 - x0 + 1, bh = y1 - y0 + 1;
        coverage.assign(static_cast<std::size_t>(bw) * bh, 0.0f);
        for (const auto& s : segs) {
            const float dx = s.b.x - s.a.x, dy = s.b.y - s.a.y;
            const float len2 = dx * dx + dy * dy;
            const int sx0 = std::max(static_cast<int>(std::floor(std::min(s.a.x, s.b.x) - r - 1.0f)), x0);
            const int sy0 = std::max(static_cast<int>(std::floor(std::min(s.a.y, s.b.y) - r - 1.0f)), y0);
            const int sx1 = std::min(static_cast<int>(std::ceil(std::max(s.a.x, s.b.x) + r + 1.0f)), x1);
            const int sy1 = std::min(static_cast<int>(std::ceil(std::max(s.a.y, s.b.y) + r + 1.0f)), y1);
            for (int y = sy0; y <= sy1; ++y) {
                for (int x = sx0; x <= sx1; ++x) {
                    const float cx = static_cast<float>(x) + 0.5f, cy = static_cast<float>(y) + 0.5f;
                    float t = len2 > 0.0f ? ((cx - s.a.x) * dx + (cy - s.a.y) * dy) / len2 : 0.0f;
                    t = std::clamp(t, 0.0f, 1.0f);
                    const float ex = cx - (s.a.x + t * dx), ey = cy - (s.a.y + t * dy);
                    const float d = std::sqrt(ex * ex + ey * ey);
                    const float c = std::clamp(r + 0.5f - d, 0.0f, 1.0f);  // one pixel of antialiasing
                    float& cov = coverage[static_cast<std::size_t>(y - y0) * bw + (x - x0)];
                    cov = std::max(cov, c);
                }
            }
        }
        const float cr = static_cast<float>(shape.color & 0xFFu);
        const float cg = static_cast<float>((shape.color >> 8) & 0xFFu);
        const float cb = static_cast<float>((shape.color >> 16) & 0xFFu);
        const float ca = static_cast<float>((shape.color >> 24) & 0xFFu) / 255.0f;
        for (int y = y0; y <= y1; ++y) {
            for (int x = x0; x <= x1; ++x) {
                const float a = coverage[static_cast<std::size_t>(y - y0) * bw + (x - x0)] * ca;
                if (a <= 0.0f) continue;
                std::uint8_t* p = &px[(static_cast<std::size_t>(y) * W + x) * 4];
                p[0] = static_cast<std::uint8_t>(std::lround(p[0] + (cr - p[0]) * a));
                p[1] = static_cast<std::uint8_t>(std::lround(p[1] + (cg - p[1]) * a));
                p[2] = static_cast<std::uint8_t>(std::lround(p[2] + (cb - p[2]) * a));
                p[3] = static_cast<std::uint8_t>(std::lround(p[3] + (255.0f - p[3]) * a));
            }
        }
    }
}

}  // namespace engine::editor
