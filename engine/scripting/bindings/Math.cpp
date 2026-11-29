// Math helpers.
//
// vec3: a 3D vector value (glm::vec3).
//   vec3(x, y, z), vec3(s) (all components s), vec3() (zero), vec3{x, y, z} or vec3{x = 1, y = 2, z = 3}
//     (from a table; the table form is also what scene properties give you)
//   vec3.zero, vec3.one, vec3.up (0,1,0), vec3.forward (0,0,-1), vec3.right (1,0,0): constants
//     (each read gives a new value, so changing it does not change the constant)
//   v.x, v.y, v.z (read/write)
//   v + w, v - w, -v, v * s, s * v, v * w (component-wise), v / s, v == w, tostring(v)
//   v:length(), v:normalized(), v:dot(w), v:cross(w), v:lerp(w, t), v:distance(w)
//   vec3.direction(yaw, pitch) -> vec3   unit vector an entity with that rotation faces (degrees)
//   vec3.yaw_pitch(dir) -> yaw, pitch    the reverse (degrees)
// math (additions to Lua's math library):
//   math.clamp(x, lo, hi)   math.lerp(a, b, t)   math.sign(x) -> -1, 0 or 1   math.round(x) -> integer
//
// The yaw/pitch convention is the scene file's: yaw about +Y (positive turns left, from -Z toward
// -X), pitch about X (positive looks up); direction(0, 0) is -Z.

#include <algorithm>
#include <cmath>
#include <format>

#include <glm/glm.hpp>

#include "scripting/bindings/Bindings.h"

namespace engine::bindings {
namespace {

float number_field(const sol::table& t, const char* key, int index) {
    sol::object v = t[key];
    if (v.get_type() != sol::type::number) v = t[index];
    if (v.get_type() != sol::type::number) {
        throw sol::error(std::format("vec3 from a table needs numbers as {{x, y, z}} or {{x = .., y = .., z = ..}}; "
                                     "'{}' (index {}) is missing or not a number",
                                     key, index));
    }
    return v.as<float>();
}

}  // namespace

void bind_math(ScriptHost::Impl& host) {
    using glm::vec3;
    host.lua.new_usertype<vec3>(
        "vec3",
        sol::call_constructor,
        sol::factories([] { return vec3(0.0f); }, [](float s) { return vec3(s); },
                       [](float x, float y, float z) { return vec3(x, y, z); },
                       [](const sol::table& t) {
                           return vec3(number_field(t, "x", 1), number_field(t, "y", 2), number_field(t, "z", 3));
                       }),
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
        "distance", [](const vec3& a, const vec3& b) { return glm::distance(a, b); },
        "direction",
        [](float yaw_degrees, float pitch_degrees) {
            const float yaw = glm::radians(yaw_degrees), pitch = glm::radians(pitch_degrees);
            return vec3(-std::sin(yaw) * std::cos(pitch), std::sin(pitch), -std::cos(yaw) * std::cos(pitch));
        },
        "yaw_pitch",
        [](const vec3& d) {
            const vec3 n = glm::length(d) > 0.0f ? glm::normalize(d) : vec3(0.0f, 0.0f, -1.0f);
            const float pitch = glm::degrees(std::asin(std::clamp(n.y, -1.0f, 1.0f)));
            const float yaw = (n.x == 0.0f && n.z == 0.0f) ? 0.0f : glm::degrees(std::atan2(-n.x, -n.z));
            return std::make_tuple(yaw, pitch);
        });

    // vec3.up and friends: a fresh value on every read, so `local v = vec3.up; v.y = 5` cannot
    // change the constant. The proxy forwards everything else to the usertype.
    sol::protected_function_result proxy = host.lua.safe_script(R"(
        local class = vec3
        local constants = {
          zero = { 0, 0, 0 }, one = { 1, 1, 1 }, up = { 0, 1, 0 }, forward = { 0, 0, -1 }, right = { 1, 0, 0 },
        }
        vec3 = setmetatable({}, {
          __index = function(_, key)
            local c = constants[key]
            if c then return class(c[1], c[2], c[3]) end
            return class[key]
          end,
          __call = function(_, ...) return class(...) end,
          __newindex = function(_, key) error("vec3." .. tostring(key) .. " cannot be changed", 2) end,
        })
    )", sol::script_pass_on_error);
    if (!proxy.valid()) {
        sol::error err = proxy;
        throw std::runtime_error(std::string("vec3 constants: ") + err.what());
    }

    sol::table math = host.lua["math"];
    math["clamp"] = [](double x, double lo, double hi) {
        if (lo > hi) throw sol::error("math.clamp(x, lo, hi): lo must not be greater than hi");
        return std::min(std::max(x, lo), hi);
    };
    math["lerp"] = [](double a, double b, double t) { return a + (b - a) * t; };
    math["sign"] = [](double x) { return x > 0.0 ? 1 : (x < 0.0 ? -1 : 0); };
    math["round"] = [](double x) { return static_cast<lua_Integer>(std::floor(x + 0.5)); };
}

}  // namespace engine::bindings
