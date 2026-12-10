#include "physics/JoltCommon.h"

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <format>
#include <mutex>

#include <Jolt/Core/IssueReporting.h>
#include <Jolt/Core/Memory.h>
#include <Jolt/Geometry/IndexedTriangle.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/ConvexHullShape.h>
#include <Jolt/Physics/Collision/Shape/HeightFieldShape.h>
#include <Jolt/Physics/Collision/Shape/MeshShape.h>
#include <Jolt/Physics/Collision/Shape/RotatedTranslatedShape.h>
#include <Jolt/Physics/Collision/Shape/ScaledShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <Jolt/Physics/Collision/Shape/StaticCompoundShape.h>
#include <Jolt/RegisterTypes.h>

#include "core/Log.h"

namespace engine {
namespace jolt {
namespace {

void trace(const char* fmt, ...) {
    char buffer[1024];
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(buffer, sizeof(buffer), fmt, args);
    va_end(args);
    ENGINE_LOG_WARN("Jolt: {}", buffer);
}

#ifdef JPH_ENABLE_ASSERTS
bool assert_failed(const char* expression, const char* message, const char* file, JPH::uint line) {
    ENGINE_LOG_ERROR("Jolt assert: {} ({}) at {}:{}", expression, message != nullptr ? message : "", file, line);
    return false;  // do not break into the debugger
}
#endif

bool positive(float v) { return v > 0.0f && v < 1e6f; }

}  // namespace

void ensure_initialized() {
    static std::once_flag once;
    std::call_once(once, [] {
        JPH::RegisterDefaultAllocator();
        JPH::Trace = trace;
#ifdef JPH_ENABLE_ASSERTS
        JPH::AssertFailed = assert_failed;
#endif
        // Never deleted: shapes cooked on workers may outlive any one world, and the
        // process ends soon after the last world anyway.
        JPH::Factory::sInstance = new JPH::Factory();
        JPH::RegisterTypes();
    });
}

JPH::RefConst<JPH::Shape> build_shape(const ShapeDesc& desc, std::string& error) {
    ensure_initialized();
    JPH::RefConst<JPH::Shape> shape;
    switch (desc.type) {
        case ShapeType::Box: {
            const glm::vec3 h = desc.half_extents;
            if (!positive(h.x) || !positive(h.y) || !positive(h.z)) {
                error = std::format("box half extents must be positive, got [{}, {}, {}]", h.x, h.y, h.z);
                return nullptr;
            }
            const float convex_radius = std::min(JPH::cDefaultConvexRadius, 0.5f * std::min({h.x, h.y, h.z}));
            JPH::BoxShapeSettings s(to_jolt(h), convex_radius);
            auto r = s.Create();
            if (r.HasError()) {
                error = r.GetError().c_str();
                return nullptr;
            }
            shape = r.Get();
            break;
        }
        case ShapeType::Sphere:
            if (!positive(desc.radius)) {
                error = std::format("sphere radius must be positive, got {}", desc.radius);
                return nullptr;
            }
            shape = new JPH::SphereShape(desc.radius);
            break;
        case ShapeType::Capsule:
            if (!positive(desc.radius) || desc.half_height < 0.0f) {
                error = std::format("capsule needs a positive radius and a height of at least twice the radius, got "
                                    "radius {} and cylinder half height {}",
                                    desc.radius, desc.half_height);
                return nullptr;
            }
            if (desc.half_height < 1e-4f) {
                shape = new JPH::SphereShape(desc.radius);
            } else {
                shape = new JPH::CapsuleShape(desc.half_height, desc.radius);
            }
            break;
        case ShapeType::ConvexHull: {
            if (desc.points.size() < 4) {
                error = std::format("a convex hull needs at least 4 points, got {}", desc.points.size());
                return nullptr;
            }
            JPH::Array<JPH::Vec3> points;
            points.reserve(desc.points.size());
            for (const glm::vec3& p : desc.points) points.push_back(to_jolt(p));
            JPH::ConvexHullShapeSettings s(points);
            auto r = s.Create();
            if (r.HasError()) {
                error = std::format("convex hull: {}", r.GetError().c_str());
                return nullptr;
            }
            shape = r.Get();
            break;
        }
        case ShapeType::Cooked:
            if (!desc.cooked || desc.cooked->shape == nullptr) {
                error = "the cooked shape is missing";
                return nullptr;
            }
            shape = desc.cooked->shape;
            break;
    }

    const bool moved = desc.offset != glm::vec3(0.0f) || desc.rotation != glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
    if (moved) shape = new JPH::RotatedTranslatedShape(to_jolt(desc.offset), to_jolt(desc.rotation), shape);
    if (desc.scale != glm::vec3(1.0f)) {
        const glm::vec3 s = desc.scale;
        if (std::abs(s.x) < 1e-6f || std::abs(s.y) < 1e-6f || std::abs(s.z) < 1e-6f) {
            error = std::format("the entity's scale [{}, {}, {}] has a zero component", s.x, s.y, s.z);
            return nullptr;
        }
        // Spheres and capsules cannot be scaled non-uniformly: Jolt picks the closest valid scale.
        const JPH::Vec3 valid = shape->MakeScaleValid(to_jolt(s));
        shape = new JPH::ScaledShape(shape, valid);
    }
    return shape;
}

}  // namespace jolt

CookedShapeRef cook_triangle_mesh(std::span<const glm::vec3> vertices, std::span<const std::uint32_t> indices,
                                  std::string& error) {
    jolt::ensure_initialized();
    if (indices.size() < 3 || indices.size() % 3 != 0) {
        error = std::format("a triangle mesh needs a multiple of 3 indices (at least 3), got {}", indices.size());
        return nullptr;
    }
    JPH::VertexList verts;
    verts.reserve(vertices.size());
    for (const glm::vec3& v : vertices) verts.push_back(JPH::Float3(v.x, v.y, v.z));
    JPH::IndexedTriangleList tris;
    tris.reserve(indices.size() / 3);
    for (std::size_t i = 0; i < indices.size(); i += 3) {
        const std::uint32_t a = indices[i], b = indices[i + 1], c = indices[i + 2];
        if (a >= vertices.size() || b >= vertices.size() || c >= vertices.size()) {
            error = std::format("triangle {} uses vertex {} of {}", i / 3, std::max({a, b, c}), vertices.size());
            return nullptr;
        }
        if (a == b || b == c || a == c) continue;  // degenerate
        tris.push_back(JPH::IndexedTriangle(a, b, c, 0));
    }
    if (tris.empty()) {
        error = "the mesh has no triangles";
        return nullptr;
    }
    JPH::MeshShapeSettings settings(std::move(verts), std::move(tris));
    settings.mPerTriangleUserData = false;
    auto r = settings.Create();
    if (r.HasError()) {
        error = std::format("triangle mesh: {}", r.GetError().c_str());
        return nullptr;
    }
    auto out = std::make_shared<CookedShape>();
    out->shape = r.Get();
    out->triangles = static_cast<std::uint32_t>(settings.mIndexedTriangles.size());
    return out;
}

CookedShapeRef cook_convex_hull(std::span<const glm::vec3> points, std::string& error) {
    ShapeDesc d;
    d.type = ShapeType::ConvexHull;
    d.points.assign(points.begin(), points.end());
    JPH::RefConst<JPH::Shape> s = jolt::build_shape(d, error);
    if (s == nullptr) return nullptr;
    auto out = std::make_shared<CookedShape>();
    out->shape = s;
    return out;
}

CookedShapeRef scale_cooked_shape(const CookedShapeRef& shape, const glm::vec3& scale, std::string& error) {
    if (!shape || shape->shape == nullptr) {
        error = "the cooked shape is missing";
        return nullptr;
    }
    if (glm::all(glm::lessThan(glm::abs(scale - glm::vec3(1.0f)), glm::vec3(1e-6f)))) return shape;
    ShapeDesc d;
    d.type = ShapeType::Cooked;
    d.cooked = shape;
    d.scale = scale;
    JPH::RefConst<JPH::Shape> s = jolt::build_shape(d, error);
    if (s == nullptr) return nullptr;
    auto out = std::make_shared<CookedShape>();
    out->shape = s;
    out->triangles = shape->triangles;
    return out;
}

CookedShapeRef cook_heightfield(std::span<const float> heights, std::uint32_t samples, float spacing, float max_error,
                                std::string& error, std::span<const std::uint8_t> holes) {
    jolt::ensure_initialized();
    if (samples < 4 || std::size_t{samples} * samples != heights.size() || !(spacing > 0.0f)) {
        error = std::format("a height field needs samples^2 heights (samples >= 4) and a positive spacing; got {} "
                            "heights for {} samples, spacing {}",
                            heights.size(), samples, spacing);
        return nullptr;
    }
    std::vector<float> with_holes;
    const float* source = heights.data();
    if (holes.size() == heights.size()) {
        with_holes.assign(heights.begin(), heights.end());
        for (std::size_t i = 0; i < holes.size(); ++i) {
            if (holes[i] != 0) with_holes[i] = JPH::HeightFieldShapeConstants::cNoCollisionValue;
        }
        source = with_holes.data();
    }
    JPH::HeightFieldShapeSettings settings(source, JPH::Vec3::sZero(), JPH::Vec3(spacing, 1.0f, spacing), samples);
    // 4 x 4 sample blocks: half the memory of the default 2 x 2 for a slightly coarser
    // acceleration structure; bits per sample chosen for the requested error.
    settings.mBlockSize = 4;
    // Jolt's CalculateBitsPerSampleForError reads whole blocks past the last sample when the
    // sample count is not a multiple of the block size (4097, 1025, ...): estimate on a copy
    // padded to a multiple of the block size by repeating the last row and column.
    {
        const std::uint32_t padded = (samples + settings.mBlockSize - 1) / settings.mBlockSize * settings.mBlockSize;
        if (padded == samples) {
            settings.mBitsPerSample = settings.CalculateBitsPerSampleForError(max_error);
        } else {
            std::vector<float> copy(std::size_t{padded} * padded);
            for (std::uint32_t j = 0; j < padded; ++j) {
                const float* row = source + std::size_t{std::min(j, samples - 1)} * samples;
                float* out = copy.data() + std::size_t{j} * padded;
                std::copy(row, row + samples, out);
                std::fill(out + samples, out + padded, row[samples - 1]);
            }
            JPH::HeightFieldShapeSettings estimate(copy.data(), JPH::Vec3::sZero(), JPH::Vec3(spacing, 1.0f, spacing),
                                                   padded);
            estimate.mBlockSize = settings.mBlockSize;
            settings.mBitsPerSample = estimate.CalculateBitsPerSampleForError(max_error);
        }
    }
    auto r = settings.Create();
    if (r.HasError()) {
        error = std::format("height field: {}", r.GetError().c_str());
        return nullptr;
    }
    auto out = std::make_shared<CookedShape>();
    out->shape = r.Get();
    out->triangles = 2u * (samples - 1) * (samples - 1);
    return out;
}

CookedShapeRef cook_capsule_compound(std::span<const CapsulePlacement> capsules, std::string& error) {
    jolt::ensure_initialized();
    if (capsules.empty()) {
        error = "a capsule compound needs at least one capsule";
        return nullptr;
    }
    JPH::StaticCompoundShapeSettings settings;
    for (const CapsulePlacement& c : capsules) {
        const float radius = std::max(c.radius, 0.01f);
        const float half_height = std::max(c.height * 0.5f - radius, 0.001f);  // cylinder part
        // Shape settings are reference counted: the compound's settings own them.
        settings.AddShape(jolt::to_jolt(c.base + glm::vec3(0.0f, half_height + radius, 0.0f)), JPH::Quat::sIdentity(),
                          new JPH::CapsuleShapeSettings(half_height, radius));
    }
    auto r = settings.Create();
    if (r.HasError()) {
        error = std::format("capsule compound: {}", r.GetError().c_str());
        return nullptr;
    }
    auto out = std::make_shared<CookedShape>();
    out->shape = r.Get();
    return out;
}

std::uint32_t cooked_triangle_count(const CookedShape& shape) { return shape.triangles; }

bool cooked_shape_in_use(const CookedShape& shape) {
    // The CookedShape itself holds one reference.
    return shape.shape != nullptr && shape.shape->GetRefCount() > 1;
}

}  // namespace engine
