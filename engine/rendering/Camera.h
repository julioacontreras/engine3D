#pragma once

// Perspective camera with orbit controls. Pure math on glm: no RHI, no platform code.
//
// Conventions used across the renderer:
// - Right-handed world and view space, +Y up, the camera looks down -Z in view space.
// - Clip space: x, y in [-1, 1] with +Y up, depth in [0, 1] (GLM_FORCE_DEPTH_ZERO_TO_ONE).
//   The Vulkan backend flips its viewport so the same matrices work on both APIs.
// - Reverse Z: the near plane maps to depth 1, the far plane (infinity by default) to 0.
//   Depth buffers clear to 0 and test with GreaterEqual. With a 32-bit float depth buffer
//   this keeps precision nearly uniform with distance.

#include <glm/glm.hpp>

namespace engine {

class Input;

// Reverse-Z, right-handed perspective projection. `far_plane` <= near_plane (0 by default)
// means an infinite far plane.
glm::mat4 perspective_reverse_z(float vertical_fov_radians, float aspect, float near_plane, float far_plane = 0.0f);

struct CameraControls {
    float orbit_speed = 0.005f;   // radians per point of mouse motion
    float zoom_speed = 0.1f;      // fraction of the distance per wheel step
    float pan_speed = 0.0015f;    // fraction of the distance per point of mouse motion
    float move_speed = 0.5f;      // fraction of the distance per second (W/A/S/D/Q/E)
};

// Orbits around `target` at `distance`. Left mouse drag orbits, right or middle drag
// pans, the wheel zooms, W/A/S/D/Q/E move the target, F frames the focus bounds again.
class OrbitCamera {
public:
    // Places the camera so that a sphere around the box is fully visible.
    void frame_bounds(const glm::vec3& min, const glm::vec3& max);
    // Places the camera at `eye`, orbiting around `center`. F still frames the bounds.
    void look_at(const glm::vec3& eye, const glm::vec3& center);

    // Applies this frame's input. `mouse_captured` = the debug UI uses the mouse.
    void update(const Input& input, float dt_seconds, bool mouse_captured);

    glm::vec3 position() const;
    glm::mat4 view() const;
    glm::mat4 projection(float aspect) const { return perspective_reverse_z(fov_y_, aspect, near_); }
    glm::vec3 forward() const { return glm::normalize(target - position()); }
    float fov_y() const { return fov_y_; }
    void set_projection(float fov_y_radians, float near_plane) {
        fov_y_ = fov_y_radians;
        near_ = near_plane;
    }
    float near_plane() const { return near_; }

    float yaw = 0.0f;    // radians, around +Y; 0 looks from +Z toward -Z
    float pitch = 0.0f;  // radians, positive looks down at the target
    float distance = 3.0f;
    glm::vec3 target{0.0f};
    CameraControls controls;

private:
    float fov_y_ = glm::radians(45.0f);
    float near_ = 0.01f;
    glm::vec3 focus_min_{-1.0f};
    glm::vec3 focus_max_{1.0f};
};

}  // namespace engine
