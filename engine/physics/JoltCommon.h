#pragma once

// Internal to engine/physics/ (include from .cpp files of this folder only): Jolt
// headers, one-time Jolt setup, conversions between glm and Jolt math, and the
// definition of CookedShape.
//
// Jolt is built without RTTI and exceptions (its Conan package); the physics .cpp files
// are compiled with -fno-rtti too (engine/CMakeLists.txt), because classes derived from
// Jolt's would otherwise need Jolt typeinfo that the library does not contain.

#include <Jolt/Jolt.h>

#include <Jolt/Core/Factory.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Physics/Collision/Shape/Shape.h>

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include "physics/PhysicsTypes.h"

namespace engine {

struct CookedShape {
    JPH::RefConst<JPH::Shape> shape;
    std::uint32_t triangles = 0;
};

namespace jolt {

// Registers Jolt's allocator, factory and types once per process (thread-safe). Jolt's
// trace and assert output goes to the engine log.
void ensure_initialized();

inline JPH::Vec3 to_jolt(const glm::vec3& v) { return JPH::Vec3(v.x, v.y, v.z); }
inline JPH::RVec3 to_jolt_r(const glm::vec3& v) { return JPH::RVec3(v.x, v.y, v.z); }
inline JPH::Quat to_jolt(const glm::quat& q) { return JPH::Quat(q.x, q.y, q.z, q.w); }
inline glm::vec3 to_glm(JPH::Vec3Arg v) { return glm::vec3(v.GetX(), v.GetY(), v.GetZ()); }
#ifdef JPH_DOUBLE_PRECISION
inline glm::vec3 to_glm(JPH::DVec3Arg v) {
    return glm::vec3(static_cast<float>(v.GetX()), static_cast<float>(v.GetY()), static_cast<float>(v.GetZ()));
}
#endif
inline glm::quat to_glm(JPH::QuatArg q) { return glm::quat(q.GetW(), q.GetX(), q.GetY(), q.GetZ()); }

// Builds the Jolt shape of `desc` (offset, rotation and scale applied). Null + `error`
// if the description is invalid.
JPH::RefConst<JPH::Shape> build_shape(const ShapeDesc& desc, std::string& error);

}  // namespace jolt
}  // namespace engine
