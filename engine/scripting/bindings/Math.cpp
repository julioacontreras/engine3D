// vec3: a 3D vector value (glm::vec3).
//   vec3(x, y, z), vec3(s) (all components s), vec3() (zero)
//   v.x, v.y, v.z (read/write)
//   v + w, v - w, -v, v * s, s * v, v * w (component-wise), v / s, v == w, tostring(v)
//   v:length(), v:normalized(), v:dot(w), v:cross(w), vec3.lerp(a, b, t), vec3.distance(a, b)

#include <format>

#include <glm/glm.hpp>

#include "scripting/bindings/Bindings.h"

namespace engine::bindings {

void bind_math(ScriptHost::Impl& host) {
    using glm::vec3;
    host.lua.new_usertype<vec3>(
        "vec3",
        sol::call_constructor,
        sol::factories([] { return vec3(0.0f); }, [](float s) { return vec3(s); },
                       [](float x, float y, float z) { return vec3(x, y, z); }),
        "x", &vec3::x, "y", &vec3::y, "z", &vec3::z,
        sol::meta_function::addition, [](const vec3& a, const vec3& b) { return a + b; },
        sol::meta_function::subtraction, [](const vec3& a, const vec3& b) { return a - b; },
        sol::meta_function::unary_minus, [](const vec3& a) { return -a; },
        sol::meta_function::multiplication,
        sol::overload([](const vec3& a, float s) { return a * s; }, [](float s, const vec3& a) { return a * s; },
                      [](const vec3& a, const vec3& b) { return a * b; }),
        sol::meta_function::division, [](const vec3& a, float s) { return a / s; },
        sol::meta_function::equal_to, [](const vec3& a, const vec3& b) { return a == b; },
        sol::meta_function::to_string, [](const vec3& a) { return std::format("vec3({}, {}, {})", a.x, a.y, a.z); },
        "length", [](const vec3& a) { return glm::length(a); },
        "normalized", [](const vec3& a) { return glm::length(a) > 0.0f ? glm::normalize(a) : vec3(0.0f); },
        "dot", [](const vec3& a, const vec3& b) { return glm::dot(a, b); },
        "cross", [](const vec3& a, const vec3& b) { return glm::cross(a, b); },
        "lerp", [](const vec3& a, const vec3& b, float t) { return glm::mix(a, b, t); },
        "distance", [](const vec3& a, const vec3& b) { return glm::distance(a, b); });
}

}  // namespace engine::bindings
