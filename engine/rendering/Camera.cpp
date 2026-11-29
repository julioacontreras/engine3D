#include "rendering/Camera.h"

#include <algorithm>
#include <cmath>

#include <glm/gtc/matrix_transform.hpp>

#include "platform/Input.h"

namespace engine {

glm::mat4 perspective_reverse_z(float vertical_fov_radians, float aspect, float near_plane, float far_plane) {
    const float f = 1.0f / std::tan(vertical_fov_radians * 0.5f);
    glm::mat4 m(0.0f);  // glm is column-major: m[column][row]
    m[0][0] = f / aspect;
    m[1][1] = f;
    m[2][3] = -1.0f;  // w_clip = -z_view
    if (far_plane > near_plane) {
        // depth = near * (far - d) / (d * (far - near)) for view distance d: 1 at near, 0 at far.
        const float k = near_plane / (far_plane - near_plane);
        m[2][2] = k;
        m[3][2] = far_plane * k;
    } else {
        m[3][2] = near_plane;  // z_clip = near, so depth = near / -z_view
    }
    return m;
}

void OrbitCamera::frame_bounds(const glm::vec3& min, const glm::vec3& max) {
    focus_min_ = min;
    focus_max_ = max;
    target = (min + max) * 0.5f;
    const float radius = std::max(glm::length(max - min) * 0.5f, 1e-3f);
    // Distance at which the bounding sphere fits the vertical field of view, plus margin.
    distance = radius / std::sin(fov_y_ * 0.5f) * 1.1f;
    near_ = std::max(distance * 0.01f, 1e-4f);
    yaw = 0.0f;
    pitch = glm::radians(10.0f);
}

void OrbitCamera::look_at(const glm::vec3& eye, const glm::vec3& center) {
    const glm::vec3 offset = eye - center;
    const float d = glm::length(offset);
    if (d <= 0.0f) return;
    target = center;
    distance = d;
    pitch = std::asin(std::clamp(offset.y / d, -1.0f, 1.0f));
    yaw = std::atan2(offset.x, offset.z);
    near_ = std::clamp(d * 0.01f, 1e-3f, 0.05f);
}

void OrbitCamera::update(const Input& input, float dt, bool mouse_captured) {
    const Vec2f delta = input.mouse_delta();
    if (!mouse_captured) {
        if (input.mouse_down(MouseButton::Left)) {
            yaw -= delta.x * controls.orbit_speed;
            pitch += delta.y * controls.orbit_speed;
        }
        const glm::mat4 v = view();
        const glm::vec3 right(v[0][0], v[1][0], v[2][0]);
        const glm::vec3 up(v[0][1], v[1][1], v[2][1]);
        if (input.mouse_down(MouseButton::Right) || input.mouse_down(MouseButton::Middle)) {
            const float k = controls.pan_speed * distance;
            target += (-delta.x * right + delta.y * up) * k;
        }
        const float wheel = input.mouse_wheel().y;
        if (wheel != 0.0f) distance *= std::pow(1.0f - controls.zoom_speed, wheel);
    }

    const glm::mat4 v = view();
    const glm::vec3 right(v[0][0], v[1][0], v[2][0]);
    const glm::vec3 forward(-v[0][2], -v[1][2], -v[2][2]);
    glm::vec3 move(0.0f);
    if (input.key_down(Key::W)) move += forward;
    if (input.key_down(Key::S)) move -= forward;
    if (input.key_down(Key::D)) move += right;
    if (input.key_down(Key::A)) move -= right;
    if (input.key_down(Key::E)) move.y += 1.0f;
    if (input.key_down(Key::Q)) move.y -= 1.0f;
    target += move * (controls.move_speed * distance * dt);
    if (input.key_pressed(Key::F)) frame_bounds(focus_min_, focus_max_);

    const float limit = glm::radians(89.0f);
    pitch = std::clamp(pitch, -limit, limit);
    distance = std::clamp(distance, near_ * 2.0f, 1e5f);
}

glm::vec3 OrbitCamera::position() const {
    const float cp = std::cos(pitch);
    const glm::vec3 offset(std::sin(yaw) * cp, std::sin(pitch), std::cos(yaw) * cp);
    return target + offset * distance;
}

glm::mat4 OrbitCamera::view() const { return glm::lookAt(position(), target, glm::vec3(0.0f, 1.0f, 0.0f)); }

}  // namespace engine
