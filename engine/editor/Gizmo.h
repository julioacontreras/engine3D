#pragma once

#include <optional>

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

// The Scene tab's move / rotate / scale gizmo, as plain math on glm (no ImGui), tested headless.
// SceneEditorWindow draws it and feeds it the mouse.
//
// Conventions: screen points are window points inside the viewport (y down); the projection is
// the renderer's reverse-Z one (Camera.h), so a world point is unprojected at depth 1 (the near
// plane) and 0.5 to build the mouse ray.
namespace engine::editor::gizmo {

enum class Mode { Translate, Rotate, Scale };
// X/Y/Z: an axis (arrow, ring or scale handle). Center: move on the view plane / uniform scale.
enum class Handle { None, X, Y, Z, Center };

struct View {
    glm::mat4 view{1.0f};
    glm::mat4 proj{1.0f};
    glm::vec2 pos{0.0f};   // viewport top-left, window points
    glm::vec2 size{1.0f};  // viewport size, window points
};

struct Ray {
    glm::vec3 origin{0.0f};
    glm::vec3 dir{0.0f, 0.0f, -1.0f};  // normalized
};

Ray screen_ray(const View& v, glm::vec2 mouse);
// False behind the camera.
bool to_screen(const View& v, const glm::vec3& p, glm::vec2& out);
// World units per screen point at the depth of `p` (keeps the gizmo a constant size on screen).
float world_per_point(const View& v, const glm::vec3& p);
// The parameter t of the point origin + t * axis closest to the ray (axis normalized).
float closest_on_axis(const Ray& r, const glm::vec3& origin, const glm::vec3& axis);
std::optional<glm::vec3> ray_plane(const Ray& r, const glm::vec3& point, const glm::vec3& normal);
// Angle from `from` to `to` around `axis`, in radians (-pi, pi]; both in the plane of the axis.
float signed_angle(const glm::vec3& from, const glm::vec3& to, const glm::vec3& axis);
float distance_to_segment(glm::vec2 p, glm::vec2 a, glm::vec2 b);
float snap(float value, float step);

// The handles in world space: three unit axes from `origin`, `length` long.
struct Frame {
    glm::vec3 origin{0.0f};
    glm::vec3 axes[3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    float length = 1.0f;
};
// A frame `points` long on screen, oriented by `orientation` (identity = world axes).
Frame make_frame(const View& v, const glm::vec3& origin, const glm::quat& orientation, float points = 90.0f);
// Points on the ring of axis `axis` (0..2), for drawing and hit tests.
glm::vec3 ring_point(const Frame& f, int axis, float angle);

// The handle under the mouse (within `tolerance` points), or None.
Handle hit(const View& v, const Frame& f, Mode mode, glm::vec2 mouse, float tolerance = 8.0f);

struct Drag {
    Mode mode = Mode::Translate;
    Handle handle = Handle::None;
    Frame frame;
    glm::vec2 start_mouse{0.0f};
    float start_t = 0.0f;           // translate / scale: parameter along the axis
    glm::vec3 start_hit{0.0f};      // rotate: point on the ring's plane; center move: on the view plane
    glm::vec3 plane_normal{0.0f};   // center move
};
// False when the handle cannot be dragged from this view (an axis pointing at the camera).
bool begin_drag(const View& v, const Frame& f, Mode mode, Handle handle, glm::vec2 mouse, Drag& out);

// What the drag did so far: a world translation, a world rotation (applied before the start
// rotation: new = rotation * start) and per-axis scale factors along the frame's axes.
struct Delta {
    glm::vec3 translation{0.0f};
    glm::quat rotation{1.0f, 0.0f, 0.0f, 0.0f};
    glm::vec3 scale{1.0f};
};
// `snapping`: whole steps (translate 0.5 m along the axis, rotate 15 degrees, scale 0.1).
Delta drag_delta(const View& v, const Drag& d, glm::vec2 mouse, bool snapping);

inline constexpr float kSnapMove = 0.5f;
inline constexpr float kSnapDegrees = 15.0f;
inline constexpr float kSnapScale = 0.1f;

}  // namespace engine::editor::gizmo
