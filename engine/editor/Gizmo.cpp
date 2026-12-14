#include "editor/Gizmo.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace engine::editor::gizmo {

namespace {
constexpr float kPi = 3.14159265358979f;
constexpr int kRingSegments = 64;

int axis_index(Handle h) { return h == Handle::X ? 0 : h == Handle::Y ? 1 : h == Handle::Z ? 2 : -1; }
}  // namespace

Ray screen_ray(const View& v, glm::vec2 mouse) {
    const glm::mat4 inv = glm::inverse(v.proj * v.view);
    const float nx = (mouse.x - v.pos.x) / v.size.x * 2.0f - 1.0f;
    const float ny = 1.0f - (mouse.y - v.pos.y) / v.size.y * 2.0f;
    const glm::vec4 a = inv * glm::vec4(nx, ny, 1.0f, 1.0f);  // reverse Z: 1 = the near plane
    const glm::vec4 b = inv * glm::vec4(nx, ny, 0.5f, 1.0f);
    Ray r;
    r.origin = glm::vec3(a) / a.w;
    r.dir = glm::normalize(glm::vec3(b) / b.w - r.origin);
    return r;
}

bool to_screen(const View& v, const glm::vec3& p, glm::vec2& out) {
    const glm::vec4 c = v.proj * v.view * glm::vec4(p, 1.0f);
    if (c.w <= 1e-5f) return false;
    const glm::vec2 n = glm::vec2(c) / c.w;
    out = glm::vec2(v.pos.x + (n.x * 0.5f + 0.5f) * v.size.x, v.pos.y + (0.5f - n.y * 0.5f) * v.size.y);
    return true;
}

float world_per_point(const View& v, const glm::vec3& p) {
    const float depth = std::max(1e-4f, -(v.view * glm::vec4(p, 1.0f)).z);
    // proj[1][1] = 1 / tan(fov_y / 2): the viewport height covers 2 * depth / proj[1][1] world units.
    return 2.0f * depth / (v.proj[1][1] * v.size.y);
}

float closest_on_axis(const Ray& r, const glm::vec3& origin, const glm::vec3& axis) {
    const glm::vec3 w = origin - r.origin;
    const float b = glm::dot(axis, r.dir);
    const float d = glm::dot(axis, w);
    const float e = glm::dot(r.dir, w);
    const float den = 1.0f - b * b;  // both directions normalized
    if (std::abs(den) < 1e-6f) return 0.0f;
    return (b * e - d) / den;
}

std::optional<glm::vec3> ray_plane(const Ray& r, const glm::vec3& point, const glm::vec3& normal) {
    const float den = glm::dot(normal, r.dir);
    if (std::abs(den) < 1e-6f) return std::nullopt;
    const float t = glm::dot(point - r.origin, normal) / den;
    if (t < 0.0f) return std::nullopt;
    return r.origin + r.dir * t;
}

float signed_angle(const glm::vec3& from, const glm::vec3& to, const glm::vec3& axis) {
    return std::atan2(glm::dot(glm::cross(from, to), axis), glm::dot(from, to));
}

float distance_to_segment(glm::vec2 p, glm::vec2 a, glm::vec2 b) {
    const glm::vec2 ab = b - a;
    const float len2 = glm::dot(ab, ab);
    const float t = len2 > 0.0f ? std::clamp(glm::dot(p - a, ab) / len2, 0.0f, 1.0f) : 0.0f;
    return glm::length(p - (a + ab * t));
}

float snap(float value, float step) { return step > 0.0f ? std::round(value / step) * step : value; }

Frame make_frame(const View& v, const glm::vec3& origin, const glm::quat& orientation, float points) {
    Frame f;
    f.origin = origin;
    for (int i = 0; i < 3; ++i) {
        glm::vec3 a(0.0f);
        a[i] = 1.0f;
        f.axes[i] = glm::normalize(orientation * a);
    }
    f.length = world_per_point(v, origin) * points;
    return f;
}

glm::vec3 ring_point(const Frame& f, int axis, float angle) {
    const glm::vec3& u = f.axes[(axis + 1) % 3];
    const glm::vec3& w = f.axes[(axis + 2) % 3];
    return f.origin + (u * std::cos(angle) + w * std::sin(angle)) * f.length;
}

Handle hit(const View& v, const Frame& f, Mode mode, glm::vec2 mouse, float tolerance) {
    glm::vec2 o;
    if (!to_screen(v, f.origin, o)) return Handle::None;
    if (mode != Mode::Rotate && glm::length(mouse - o) <= tolerance * 1.2f) return Handle::Center;
    Handle best = Handle::None;
    float best_d = tolerance;
    for (int i = 0; i < 3; ++i) {
        float d = std::numeric_limits<float>::max();
        if (mode == Mode::Rotate) {
            glm::vec2 prev;
            bool have_prev = false;
            for (int s = 0; s <= kRingSegments; ++s) {
                glm::vec2 p;
                const bool ok = to_screen(v, ring_point(f, i, 2.0f * kPi * static_cast<float>(s) / kRingSegments), p);
                if (ok && have_prev) d = std::min(d, distance_to_segment(mouse, prev, p));
                prev = p;
                have_prev = ok;
            }
        } else {
            glm::vec2 e;
            if (!to_screen(v, f.origin + f.axes[i] * f.length, e)) continue;
            if (glm::length(e - o) < 6.0f) continue;  // pointing at the camera: not draggable
            d = distance_to_segment(mouse, o, e);
        }
        if (d <= best_d) {
            best_d = d;
            best = static_cast<Handle>(static_cast<int>(Handle::X) + i);
        }
    }
    return best;
}

bool begin_drag(const View& v, const Frame& f, Mode mode, Handle handle, glm::vec2 mouse, Drag& out) {
    if (handle == Handle::None) return false;
    out = Drag();
    out.mode = mode;
    out.handle = handle;
    out.frame = f;
    out.start_mouse = mouse;
    const Ray r = screen_ray(v, mouse);
    const int i = axis_index(handle);
    if (handle == Handle::Center) {
        if (mode == Mode::Translate) {
            out.plane_normal = glm::normalize(glm::vec3(glm::inverse(v.view)[3]) - f.origin);
            const auto p = ray_plane(r, f.origin, out.plane_normal);
            if (!p) return false;
            out.start_hit = *p;
        }
        return mode != Mode::Rotate;
    }
    if (mode == Mode::Rotate) {
        const auto p = ray_plane(r, f.origin, f.axes[i]);
        if (!p || glm::length(*p - f.origin) < 1e-6f) return false;
        out.start_hit = *p;
        return true;
    }
    out.start_t = closest_on_axis(r, f.origin, f.axes[i]);
    return !(mode == Mode::Scale && std::abs(out.start_t) < 1e-6f);
}

Delta drag_delta(const View& v, const Drag& d, glm::vec2 mouse, bool snapping) {
    Delta out;
    const Ray r = screen_ray(v, mouse);
    const Frame& f = d.frame;
    const int i = axis_index(d.handle);
    switch (d.mode) {
        case Mode::Translate: {
            if (d.handle == Handle::Center) {
                const auto p = ray_plane(r, f.origin, d.plane_normal);
                if (!p) break;
                out.translation = *p - d.start_hit;
                if (snapping)
                    for (int k = 0; k < 3; ++k) out.translation[k] = snap(out.translation[k], kSnapMove);
            } else {
                float move = closest_on_axis(r, f.origin, f.axes[i]) - d.start_t;
                if (snapping) move = snap(move, kSnapMove);
                out.translation = f.axes[i] * move;
            }
            break;
        }
        case Mode::Rotate: {
            const auto p = ray_plane(r, f.origin, f.axes[i]);
            if (!p || glm::length(*p - f.origin) < 1e-6f) break;
            float angle = signed_angle(d.start_hit - f.origin, *p - f.origin, f.axes[i]);
            if (snapping) angle = glm::radians(snap(glm::degrees(angle), kSnapDegrees));
            out.rotation = glm::angleAxis(angle, f.axes[i]);
            break;
        }
        case Mode::Scale: {
            float factor = 1.0f;
            if (d.handle == Handle::Center) {
                factor = std::max(0.01f, 1.0f + (mouse.x - d.start_mouse.x - (mouse.y - d.start_mouse.y)) / 150.0f);
            } else {
                factor = closest_on_axis(r, f.origin, f.axes[i]) / d.start_t;
            }
            if (snapping) factor = snap(factor, kSnapScale);
            factor = std::max(factor, 0.01f);
            if (d.handle == Handle::Center) {
                out.scale = glm::vec3(factor);
            } else {
                out.scale[i] = factor;
            }
            break;
        }
    }
    return out;
}

}  // namespace engine::editor::gizmo
