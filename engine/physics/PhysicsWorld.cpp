#include "physics/PhysicsWorld.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <limits>
#include <format>
#include <mutex>
#include <thread>

#include "physics/JoltCommon.h"

#include <Jolt/Core/FixedSizeFreeList.h>
#include <Jolt/Core/JobSystemSingleThreaded.h>
#include <Jolt/Core/JobSystemWithBarrier.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Body/BodyLock.h>
#include <Jolt/Physics/Body/BodyLockMulti.h>
#include <Jolt/Physics/Character/CharacterVirtual.h>
#include <Jolt/Physics/Collision/BroadPhase/BroadPhaseLayer.h>
#include <Jolt/Physics/Collision/CastResult.h>
#include <Jolt/Physics/Collision/CollisionCollectorImpl.h>
#include <Jolt/Physics/Collision/ContactListener.h>
#include <Jolt/Physics/Collision/ObjectLayer.h>
#include <Jolt/Physics/Collision/RayCast.h>
#include <Jolt/Physics/Collision/ShapeCast.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/HeightFieldShape.h>
#include <Jolt/Physics/Collision/Shape/RotatedTranslatedShape.h>
#include <Jolt/Physics/Collision/Shape/ScaledShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <Jolt/Physics/PhysicsSystem.h>

#include "core/JobSystem.h"
#include "core/Log.h"

namespace engine {
namespace {

using jolt::to_glm;
using jolt::to_jolt;
using jolt::to_jolt_r;

// User data of a character's inner body: the character's user data with this bit set.
constexpr std::uint64_t kInnerBodyFlag = 1ull << 63;
constexpr std::uint64_t kUserMask = ~kInnerBodyFlag;

// ---- Collision filtering ---------------------------------------------------------------
// Object layer bits: [0..7] mask of layers it collides with, [8..10] its layer, [11] static,
// [12] trigger (sensor).
constexpr JPH::ObjectLayer kStaticBit = 1u << 11;
constexpr JPH::ObjectLayer kTriggerBit = 1u << 12;

JPH::ObjectLayer make_object_layer(std::uint8_t layer, std::uint8_t mask, bool is_static, bool is_trigger = false) {
    return static_cast<JPH::ObjectLayer>((is_static ? kStaticBit : 0u) | (is_trigger ? kTriggerBit : 0u) |
                                         ((layer & 7u) << 8) | mask);
}
std::uint8_t layer_of(JPH::ObjectLayer l) { return static_cast<std::uint8_t>((l >> 8) & 7u); }
std::uint8_t mask_of(JPH::ObjectLayer l) { return static_cast<std::uint8_t>(l & 0xFFu); }
bool static_of(JPH::ObjectLayer l) { return (l & kStaticBit) != 0; }
bool trigger_of(JPH::ObjectLayer l) { return (l & kTriggerBit) != 0; }

namespace bp {
constexpr JPH::BroadPhaseLayer kStatic(0);
constexpr JPH::BroadPhaseLayer kMoving(1);
}  // namespace bp

class BroadPhaseLayers final : public JPH::BroadPhaseLayerInterface {
public:
    JPH::uint GetNumBroadPhaseLayers() const override { return 2; }
    JPH::BroadPhaseLayer GetBroadPhaseLayer(JPH::ObjectLayer layer) const override {
        return static_of(layer) ? bp::kStatic : bp::kMoving;
    }
#if defined(JPH_EXTERNAL_PROFILE) || defined(JPH_PROFILE_ENABLED)
    const char* GetBroadPhaseLayerName(JPH::BroadPhaseLayer layer) const override {
        return layer == bp::kStatic ? "static" : "moving";
    }
#endif
};

class ObjectVsBroadPhase final : public JPH::ObjectVsBroadPhaseLayerFilter {
public:
    // Triggers never pair with static bodies: see ObjectPairs.
    bool ShouldCollide(JPH::ObjectLayer layer, JPH::BroadPhaseLayer bp_layer) const override {
        return bp_layer == bp::kMoving || (!static_of(layer) && !trigger_of(layer));
    }
};

class ObjectPairs final : public JPH::ObjectLayerPairFilter {
public:
    bool ShouldCollide(JPH::ObjectLayer a, JPH::ObjectLayer b) const override {
        if (static_of(a) && static_of(b)) return false;
        // Triggers detect dynamic and kinematic bodies and characters, not static geometry.
        // A kinematic trigger touching a static triangle mesh would otherwise collide with
        // every triangle it overlaps at every step (measured: 3-4 ms per step for twelve
        // spheres resting against Sponza's floor and columns), for events nobody uses.
        if ((trigger_of(a) && static_of(b)) || (trigger_of(b) && static_of(a))) return false;
        // Triggers do not detect other triggers either: overlapping pickup zones (e.g. the
        // collector's bottles) would otherwise generate pairs and enter/exit events for
        // nothing. A game that needs zone-vs-zone overlap can use a non-trigger kinematic body.
        if (trigger_of(a) && trigger_of(b)) return false;
        return (mask_of(a) & (1u << layer_of(b))) != 0 && (mask_of(b) & (1u << layer_of(a))) != 0;
    }
};

// Queries: hits bodies whose layer is in the mask.
class QueryLayers final : public JPH::ObjectLayerFilter {
public:
    explicit QueryLayers(std::uint8_t mask) : mask_(mask) {}
    bool ShouldCollide(JPH::ObjectLayer layer) const override { return (mask_ & (1u << layer_of(layer))) != 0; }

private:
    std::uint8_t mask_;
};

// Queries: skips triggers and up to two bodies.
class QueryBodies final : public JPH::BodyFilter {
public:
    QueryBodies(JPH::BodyID a, JPH::BodyID b) : a_(a), b_(b) {}
    bool ShouldCollide(const JPH::BodyID& id) const override { return id != a_ && id != b_; }
    bool ShouldCollideLocked(const JPH::Body& body) const override { return !body.IsSensor(); }

private:
    JPH::BodyID a_, b_;
};

// ---- Jolt jobs on the engine's JobSystem ------------------------------------------------
// Each Jolt job becomes one High-priority engine job. The thread that waits on a Jolt
// barrier (the main thread in step()) runs the barrier's jobs itself meanwhile, so a step
// never waits for a worker that is busy with a background load.
class EngineJobs final : public JPH::JobSystemWithBarrier {
public:
    static constexpr JPH::uint kMaxJobs = 2048;
    static constexpr JPH::uint kMaxBarriers = 8;
    // A few workers are enough: a step is a few hundred microseconds of work split in
    // many small jobs; more threads only add wake-ups and contention with asset loading.
    static constexpr std::uint32_t kMaxWorkers = 4;

    explicit EngineJobs(engine::JobSystem& jobs) : JobSystemWithBarrier(kMaxBarriers), jobs_(jobs) {
        free_.Init(kMaxJobs, kMaxJobs);
    }
    // A worker releases its job after the job has run, which may be after the step that
    // waited for it has returned: wait for those last releases (they touch free_).
    ~EngineJobs() override {
        while (in_flight_.load(std::memory_order_acquire) != 0) std::this_thread::yield();
    }

    int GetMaxConcurrency() const override {
        return static_cast<int>(std::min(jobs_.worker_count(), kMaxWorkers)) + 1;
    }
    JPH::JobHandle CreateJob(const char* name, JPH::ColorArg color, const JobFunction& fn,
                             JPH::uint32 dependencies) override {
        JPH::uint32 index;
        for (;;) {
            index = free_.ConstructObject(name, color, this, fn, dependencies);
            if (index != Jobs::cInvalidObjectIndex) break;
            std::this_thread::yield();  // kMaxJobs in flight: wait for one to finish
        }
        Job* job = &free_.Get(index);
        JPH::JobHandle handle(job);  // keeps a reference: the job may finish right away
        if (dependencies == 0) QueueJob(job);
        return handle;
    }
    void QueueJob(Job* job) override {
        job->AddRef();
        in_flight_.fetch_add(1, std::memory_order_relaxed);
        jobs_.submit(
            [this, job] {
                job->Execute();
                job->Release();
                in_flight_.fetch_sub(1, std::memory_order_release);
            },
            JobPriority::High);
    }
    void QueueJobs(Job** jobs, JPH::uint count) override {
        for (JPH::uint i = 0; i < count; ++i) QueueJob(jobs[i]);
    }
    void FreeJob(Job* job) override { free_.DestructObject(job); }

private:
    using Jobs = JPH::FixedSizeFreeList<Job>;
    engine::JobSystem& jobs_;
    Jobs free_;
    std::atomic<std::uint32_t> in_flight_{0};
};

// ---- Contacts ---------------------------------------------------------------------------
// What the contact callbacks (Jolt workers) record; turned into PhysicsEvents after the
// step on the main thread.
struct RawContact {
    std::uint64_t key = 0;  // body pair (smaller id in the high half)
    std::uint32_t sub1 = 0, sub2 = 0;
    std::uint32_t body1 = 0, body2 = 0;
    std::uint64_t user1 = 0, user2 = 0;
    glm::vec3 point{0.0f};
    glm::vec3 normal{0.0f};  // from body1 to body2
    float speed = 0.0f;
    float impulse = 0.0f;
    bool sensor = false;
    bool trigger_is_1 = false;
};

std::uint64_t pair_key(std::uint32_t a, std::uint32_t b) {
    const std::uint32_t lo = std::min(a, b), hi = std::max(a, b);
    return (static_cast<std::uint64_t>(lo) << 32) | hi;
}

// Active body pairs: how many sub-shape contacts each has. Sorted by key; preallocated.
struct PairEntry {
    std::uint64_t key = 0;
    std::uint32_t count = 0;
    bool sensor = false;
    std::uint64_t user_a = 0, user_b = 0;  // for sensors, a is the trigger
};

// Character contacts (main thread, during step): forwarded to the world's raw contacts.
struct CharacterListener final : public JPH::CharacterContactListener {
    PhysicsWorld::Impl* world = nullptr;
    void OnContactAdded(const JPH::CharacterVirtual* ch, const JPH::CharacterContact& contact,
                        JPH::CharacterContactSettings& settings) override;
    void OnContactRemoved(const JPH::CharacterVirtual* ch, const JPH::BodyID& body,
                          const JPH::SubShapeID& sub) override;
};

// ---- Physics view (debug lines) -----------------------------------------------------------
// Only used while the physics view is on. See DebugLines.h for what is drawn and why.

#ifdef JPH_DOUBLE_PRECISION
JPH::Mat44 single(const JPH::RMat44& m) { return m.ToMat44(); }
#else
JPH::Mat44 single(const JPH::Mat44& m) { return m; }
#endif

glm::vec3 point_of(const JPH::Mat44& m, float x, float y, float z) { return to_glm(m * JPH::Vec3(x, y, z)); }

// Two unit vectors perpendicular to `n` (and to each other).
void basis_of(const glm::vec3& n, glm::vec3& a, glm::vec3& b) {
    a = std::abs(n.y) < 0.9f ? glm::normalize(glm::cross(n, glm::vec3(0, 1, 0))) : glm::normalize(glm::cross(n, glm::vec3(1, 0, 0)));
    b = glm::cross(n, a);
}

constexpr int kCircleSegments = 24;

// An arc in the shape-space plane spanned by axes `u` and `v` (0 = X, 1 = Y, 2 = Z), around
// `c`, from angle a0 to a1 (radians), in `segments` pieces.
void shape_arc(DebugLineList& out, const JPH::Mat44& m, const JPH::Vec3& c, int u, int v, float r, float a0,
               float a1, int segments, std::uint32_t color) {
    auto at = [&](float a) {
        JPH::Vec3 p = c;
        p.SetComponent(static_cast<JPH::uint>(u), p[u] + r * std::cos(a));
        p.SetComponent(static_cast<JPH::uint>(v), p[v] + r * std::sin(a));
        return to_glm(m * p);
    };
    glm::vec3 prev = at(a0);
    for (int i = 1; i <= segments; ++i) {
        const glm::vec3 next = at(a0 + (a1 - a0) * static_cast<float>(i) / static_cast<float>(segments));
        out.add(prev, next, color);
        prev = next;
    }
}

// A world-space circle around `c` in the plane perpendicular to `n`.
void world_circle(DebugLineList& out, const glm::vec3& c, const glm::vec3& n, float r, std::uint32_t color) {
    glm::vec3 a, b;
    basis_of(n, a, b);
    glm::vec3 prev = c + r * a;
    for (int i = 1; i <= kCircleSegments; ++i) {
        const float t = 6.2831853f * static_cast<float>(i) / kCircleSegments;
        const glm::vec3 next = c + r * (std::cos(t) * a + std::sin(t) * b);
        out.add(prev, next, color);
        prev = next;
    }
}

void arrow(DebugLineList& out, const glm::vec3& from, const glm::vec3& dir, float length, std::uint32_t color) {
    const float len = glm::length(dir);
    if (!(len > 1e-6f)) return;
    const glm::vec3 d = dir / len;
    const glm::vec3 tip = from + d * length;
    glm::vec3 a, b;
    basis_of(d, a, b);
    const float head = 0.25f * length;
    out.add(from, tip, color);
    out.add(tip, tip - d * head + a * (0.5f * head), color);
    out.add(tip, tip - d * head - a * (0.5f * head), color);
}

void cross_marker(DebugLineList& out, const glm::vec3& p, float size, std::uint32_t color) {
    out.add(p - glm::vec3(size, 0, 0), p + glm::vec3(size, 0, 0), color);
    out.add(p - glm::vec3(0, size, 0), p + glm::vec3(0, size, 0), color);
    out.add(p - glm::vec3(0, 0, size), p + glm::vec3(0, 0, size), color);
}

const JPH::Shape* leaf_of(const JPH::Shape* s) {
    while (s->GetType() == JPH::EShapeType::Decorated) s = static_cast<const JPH::DecoratedShape*>(s)->GetInnerShape();
    return s;
}

// Whether the shape is a box, sphere or capsule (possibly rotated, translated, scaled).
bool is_primitive(const JPH::Shape* s) {
    switch (leaf_of(s)->GetSubType()) {
        case JPH::EShapeSubType::Sphere:
        case JPH::EShapeSubType::Box:
        case JPH::EShapeSubType::Capsule: return true;
        default: return false;
    }
}

bool is_triangle_mesh(const JPH::Shape* s) { return leaf_of(s)->GetSubType() == JPH::EShapeSubType::Mesh; }

// Outlines of a primitive shape whose shape space `m` maps to world space: spheres as their
// equator plus their silhouette seen from `eye`, capsules as two rings, four lines
// and their caps, boxes as twelve edges.
void draw_primitive(DebugLineList& out, const JPH::Shape* s, const JPH::Mat44& m, const glm::vec3& eye,
                    std::uint32_t color) {
    switch (s->GetSubType()) {
        case JPH::EShapeSubType::Sphere: {
            const float r = static_cast<const JPH::SphereShape*>(s)->GetRadius();
            const JPH::Vec3 o = JPH::Vec3::sZero();
            shape_arc(out, m, o, 0, 2, r, 0.0f, 6.2831853f, kCircleSegments, color);  // equator
            const glm::vec3 c = point_of(m, 0, 0, 0);
            const float world_r = r * m.GetAxisX().Length();
            const glm::vec3 view = c - eye;
            const float d = glm::length(view);
            if (d > world_r * 1.01f) {  // silhouette: the circle where the view rays touch the sphere
                const float k = world_r / d;
                world_circle(out, c - view * (k * k), view / d, world_r * std::sqrt(1.0f - k * k), color);
            }
            return;
        }
        case JPH::EShapeSubType::Capsule: {
            const auto* cs = static_cast<const JPH::CapsuleShape*>(s);
            const float r = cs->GetRadius(), h = cs->GetHalfHeightOfCylinder();
            const JPH::Vec3 top(0, h, 0), bottom(0, -h, 0);
            constexpr float pi = 3.14159265f;
            shape_arc(out, m, top, 0, 2, r, 0.0f, 2.0f * pi, kCircleSegments, color);
            shape_arc(out, m, bottom, 0, 2, r, 0.0f, 2.0f * pi, kCircleSegments, color);
            shape_arc(out, m, top, 0, 1, r, 0.0f, pi, kCircleSegments / 2, color);
            shape_arc(out, m, bottom, 0, 1, r, pi, 2.0f * pi, kCircleSegments / 2, color);
            shape_arc(out, m, top, 2, 1, r, 0.0f, pi, kCircleSegments / 2, color);
            shape_arc(out, m, bottom, 2, 1, r, pi, 2.0f * pi, kCircleSegments / 2, color);
            out.add(point_of(m, r, h, 0), point_of(m, r, -h, 0), color);
            out.add(point_of(m, -r, h, 0), point_of(m, -r, -h, 0), color);
            out.add(point_of(m, 0, h, r), point_of(m, 0, -h, r), color);
            out.add(point_of(m, 0, h, -r), point_of(m, 0, -h, -r), color);
            return;
        }
        case JPH::EShapeSubType::Box: {
            const JPH::Vec3 e = static_cast<const JPH::BoxShape*>(s)->GetHalfExtent();
            glm::vec3 p[8];
            for (int i = 0; i < 8; ++i) {
                p[i] = point_of(m, (i & 1) ? e.GetX() : -e.GetX(), (i & 2) ? e.GetY() : -e.GetY(),
                                (i & 4) ? e.GetZ() : -e.GetZ());
            }
            for (int i = 0; i < 8; ++i) {
                for (int bit = 1; bit < 8; bit <<= 1) {
                    if ((i & bit) == 0) out.add(p[i], p[i | bit], color);
                }
            }
            return;
        }
        case JPH::EShapeSubType::RotatedTranslated: {
            const auto* rt = static_cast<const JPH::RotatedTranslatedShape*>(s);
            draw_primitive(out, rt->GetInnerShape(), m * JPH::Mat44::sRotationTranslation(rt->GetRotation(), rt->GetPosition()),
                           eye, color);
            return;
        }
        case JPH::EShapeSubType::Scaled: {
            const auto* sc = static_cast<const JPH::ScaledShape*>(s);
            draw_primitive(out, sc->GetInnerShape(), m * JPH::Mat44::sScale(sc->GetScale()), eye, color);
            return;
        }
        default:
            if (s->GetType() == JPH::EShapeType::Decorated) {  // offset centre of mass: same shape space
                draw_primitive(out, static_cast<const JPH::DecoratedShape*>(s)->GetInnerShape(), m, eye, color);
            }
            return;
    }
}

// Every triangle edge of a transformed shape within `box`.
void draw_triangles(DebugLineList& out, const JPH::TransformedShape& ts, const JPH::AABox& box, std::uint32_t color) {
    constexpr int kBatch = 64;
    JPH::Float3 v[kBatch * 3];
    JPH::Shape::GetTrianglesContext ctx;
    ts.GetTrianglesStart(ctx, box, JPH::RVec3::sZero());
    for (;;) {
        const int n = ts.GetTrianglesNext(ctx, kBatch, v);
        if (n <= 0 || out.full()) break;
        for (int t = 0; t < n; ++t) {
            const glm::vec3 a(v[t * 3].x, v[t * 3].y, v[t * 3].z);
            const glm::vec3 b(v[t * 3 + 1].x, v[t * 3 + 1].y, v[t * 3 + 1].z);
            const glm::vec3 c(v[t * 3 + 2].x, v[t * 3 + 2].y, v[t * 3 + 2].z);
            out.add(a, b, color);
            out.add(b, c, color);
            out.add(c, a, color);
        }
    }
}

// The triangles of static triangle meshes around a point, in world space, kept between
// frames: a level's triangles near the eye are gathered once and re-gathered (a slice per
// frame, into a second buffer) when the eye has moved away. They are ordered by distance
// from the point where they were gathered, in shells (a counting sort, linear time), so
// the per-frame selection reads them nearest first and stops at the budget instead of
// visiting all of them. Plain floats: the selection must be cheap in unoptimized builds.
struct CachedTriangle {
    float a[3], b[3], c[3];
    float radius;  // bounding sphere around the centroid
    std::uint32_t shell;
};

constexpr std::size_t kMaxCachedTriangles = std::size_t{1} << 17;  // 5.8 MB per buffer
constexpr int kRefreshTrianglesPerFrame = 3072;
constexpr std::uint32_t kShells = 256;
constexpr float kMinAngularSize = 0.005f;  // bounding radius / distance

struct StaticMeshCache {
    // The buffer drawn from.
    std::vector<CachedTriangle> ready;
    glm::vec3 ready_centre{0.0f};
    float ready_select_radius = 0.0f;  // the static radius it was built for
    std::uint64_t ready_generation = 0;
    bool ready_valid = false;
    float ready_param_radius = 0.0f;   // DebugViewParams::static_radius it was built for
    float ready_radius = 0.0f;         // gathered within this distance of ready_centre
    std::size_t ready_size = 0;              // triangles in ready (sized to capacity once)
    std::vector<std::uint32_t> ready_order;  // indices into ready, by shell
    std::array<std::uint32_t, kShells + 1> ready_shell_start{};

    // The buffer being gathered (a slice per frame).
    std::vector<CachedTriangle> building;
    glm::vec3 building_centre{0.0f};
    float building_radius = 0.0f;
    float building_select_radius = 0.0f;
    std::uint64_t building_generation = 0;
    bool building_active = false;
    std::vector<JPH::BodyID> building_bodies;
    std::size_t building_body = 0;
    JPH::TransformedShape context_shape;  // holds a reference to the shape
    JPH::Shape::GetTrianglesContext context;
    bool context_open = false;
    std::array<std::uint32_t, kShells> building_shell_count{};
    std::size_t building_size = 0;

    std::uint64_t version = 0;  // changes whenever `ready` does
    float radius_scale = 1.0f;  // < 1 after a region was denser than the buffer holds
};

struct DebugDrawState {
    StaticMeshCache mesh;
    struct Candidate {
        float key;  // distance from the eye to the triangle's bounding sphere
        std::uint32_t index;
    };
    std::vector<Candidate> candidates;
    std::vector<std::uint32_t> touching;  // body ids in a solid contact pair (sorted)
    std::vector<std::uint32_t> occupied;  // body ids in a trigger pair (sorted)
    std::vector<JPH::BodyID> static_bodies;
    DebugLineList priority;
    bool reserved = false;

    // The static mesh lines of the last selection, and what decided it.
    std::vector<DebugLine> static_lines;
    std::uint32_t static_line_count = 0;
    std::uint32_t static_triangle_count = 0;
    std::uint32_t last_over_budget = 0;
    struct SelectionKey {
        glm::vec3 eye{0.0f};
        glm::vec3 forward{0.0f};
        std::uint64_t cache_version = 0;
        std::uint32_t budget = 0;
        float fov = 0.0f;
        float aspect = 0.0f;
        float radius = 0.0f;
        bool cull = false;
    };
    SelectionKey last_selection;
    struct Selection {  // a selection in progress
        SelectionKey key;
        std::uint32_t shell = 0;
        std::uint32_t next = 0;  // position in ready_order
        bool active = false;
        bool complete = false;   // visited: the lines are written on the next frame
    } selection;
    bool selection_valid = false;

    void reserve() {
        if (reserved) return;
        reserved = true;
        mesh.ready.resize(kMaxCachedTriangles);
        mesh.building.resize(kMaxCachedTriangles);
        mesh.ready_order.resize(kMaxCachedTriangles);
        mesh.building_bodies.reserve(256);
        candidates.reserve(kMaxCachedTriangles);
        touching.reserve(1024);
        occupied.reserve(1024);
        static_bodies.reserve(1024);
        priority.lines.reserve(16384);
        static_lines.reserve(3 * 16384);
    }
};

struct RecentContact {
    glm::vec3 point{0.0f};
    glm::vec3 normal{0.0f};
    std::uint64_t step = 0;
};
constexpr std::size_t kRecentContacts = 128;

}  // namespace

struct PhysicsWorld::Impl final : public JPH::ContactListener {
    PhysicsWorldDesc desc;
    BroadPhaseLayers broad_phase_layers;
    ObjectVsBroadPhase object_vs_broad_phase;
    ObjectPairs object_pairs;
    JPH::PhysicsSystem system;
    std::unique_ptr<JPH::TempAllocatorImpl> temp;
    std::unique_ptr<JPH::JobSystem> jolt_jobs;

    struct Character {
        JPH::Ref<JPH::CharacterVirtual> ch;
        glm::vec3 walk{0.0f};
        float jump = 0.0f;  // > 0: jump at the next step
        float step_height = 0.35f;
        std::uint64_t user = 0;
        JPH::ObjectLayer layer = 0;
        bool live = false;
    };
    std::vector<Character> characters;
    std::vector<std::uint32_t> free_characters;

    std::mutex raw_mutex;
    std::vector<RawContact> raw_added;  // reserved max_events
    std::vector<RawContact> raw_removed;
    std::vector<PairEntry> pairs;       // sorted by key
    std::vector<PhysicsEvent> events;   // last step
    std::uint64_t events_dropped = 0;
    std::uint64_t steps = 0;
    mutable JPH::BodyIDVector scratch_bodies;

    // Physics view: recent collision contacts (a ring), a counter that changes whenever a
    // static body is added, removed or moved (the static mesh cache is then rebuilt), and
    // the view's buffers (allocated the first time the view is drawn).
    std::array<RecentContact, kRecentContacts> recent_contacts{};
    std::size_t recent_contacts_next = 0;
    std::uint64_t static_generation = 1;
    mutable DebugDrawState debug;

    // ---- Contact callbacks (Jolt worker threads) ----------------------------------------
    JPH::ValidateResult OnContactValidate(const JPH::Body& b1, const JPH::Body& b2, JPH::RVec3Arg,
                                          const JPH::CollideShapeResult&) override {
        // A character's inner body only detects triggers; the character itself collides.
        const bool inner1 = (b1.GetUserData() & kInnerBodyFlag) != 0;
        const bool inner2 = (b2.GetUserData() & kInnerBodyFlag) != 0;
        if ((inner1 && !b2.IsSensor()) || (inner2 && !b1.IsSensor())) {
            return JPH::ValidateResult::RejectAllContactsForThisBodyPair;
        }
        return JPH::ValidateResult::AcceptAllContactsForThisBodyPair;
    }

    void OnContactAdded(const JPH::Body& b1, const JPH::Body& b2, const JPH::ContactManifold& m,
                        JPH::ContactSettings&) override {
        RawContact c;
        c.body1 = b1.GetID().GetIndexAndSequenceNumber();
        c.body2 = b2.GetID().GetIndexAndSequenceNumber();
        c.key = pair_key(c.body1, c.body2);
        c.sub1 = m.mSubShapeID1.GetValue();
        c.sub2 = m.mSubShapeID2.GetValue();
        c.user1 = b1.GetUserData() & kUserMask;
        c.user2 = b2.GetUserData() & kUserMask;
        c.sensor = b1.IsSensor() || b2.IsSensor();
        c.trigger_is_1 = b1.IsSensor();
        const JPH::RVec3 p = m.GetWorldSpaceContactPointOn1(0);
        c.point = glm::vec3(static_cast<float>(p.GetX()), static_cast<float>(p.GetY()), static_cast<float>(p.GetZ()));
        c.normal = to_glm(m.mWorldSpaceNormal);
        const JPH::Vec3 relative = b1.GetPointVelocity(p) - b2.GetPointVelocity(p);
        c.speed = std::max(0.0f, relative.Dot(m.mWorldSpaceNormal));
        // Impulse that stops the approach: speed * reduced mass (static and kinematic: infinite mass).
        const float inv1 = b1.IsDynamic() ? b1.GetMotionPropertiesUnchecked()->GetInverseMass() : 0.0f;
        const float inv2 = b2.IsDynamic() ? b2.GetMotionPropertiesUnchecked()->GetInverseMass() : 0.0f;
        c.impulse = inv1 + inv2 > 0.0f ? c.speed / (inv1 + inv2) : 0.0f;
        push(raw_added, c);
    }

    void OnContactRemoved(const JPH::SubShapeIDPair& pair) override {
        RawContact c;
        c.body1 = pair.GetBody1ID().GetIndexAndSequenceNumber();
        c.body2 = pair.GetBody2ID().GetIndexAndSequenceNumber();
        c.key = pair_key(c.body1, c.body2);
        c.sub1 = pair.GetSubShapeID1().GetValue();
        c.sub2 = pair.GetSubShapeID2().GetValue();
        push(raw_removed, c);
    }

    void push(std::vector<RawContact>& list, const RawContact& c) {
        std::lock_guard lock(raw_mutex);
        if (list.size() >= list.capacity()) {
            ++events_dropped;
            return;
        }
        list.push_back(c);
    }

    CharacterListener character_listener;

    const Character* find_character(const JPH::CharacterVirtual* ch) const {
        for (const Character& c : characters) {
            if (c.live && c.ch.GetPtr() == ch) return &c;
        }
        return nullptr;
    }

    // ---- Pair bookkeeping (main thread) --------------------------------------------------
    PairEntry* find_pair(std::uint64_t key) {
        auto it = std::lower_bound(pairs.begin(), pairs.end(), key,
                                   [](const PairEntry& e, std::uint64_t k) { return e.key < k; });
        return it != pairs.end() && it->key == key ? &*it : nullptr;
    }
    void erase_pair(std::uint64_t key) {
        auto it = std::lower_bound(pairs.begin(), pairs.end(), key,
                                   [](const PairEntry& e, std::uint64_t k) { return e.key < k; });
        if (it != pairs.end() && it->key == key) pairs.erase(it);
    }
    void add_event(const PhysicsEvent& e) {
        if (events.size() >= events.capacity()) {
            ++events_dropped;
            return;
        }
        events.push_back(e);
    }

    // Turns the raw contacts of a step into events. Sorted first: Jolt's callbacks arrive
    // in a thread-dependent order, the events must not.
    void process_contacts() {
        auto order = [](const RawContact& a, const RawContact& b) {
            if (a.key != b.key) return a.key < b.key;
            if (a.sub1 != b.sub1) return a.sub1 < b.sub1;
            return a.sub2 < b.sub2;
        };
        std::sort(raw_added.begin(), raw_added.end(), order);
        std::sort(raw_removed.begin(), raw_removed.end(), order);
        for (const RawContact& c : raw_added) {
            if (PairEntry* p = find_pair(c.key)) {
                ++p->count;
                continue;
            }
            if (pairs.size() >= pairs.capacity()) {
                ++events_dropped;
                continue;
            }
            PairEntry entry;
            entry.key = c.key;
            entry.count = 1;
            entry.sensor = c.sensor;
            const bool swap = c.sensor && !c.trigger_is_1;
            entry.user_a = swap ? c.user2 : c.user1;
            entry.user_b = swap ? c.user1 : c.user2;
            pairs.insert(std::upper_bound(pairs.begin(), pairs.end(), entry.key,
                                          [](std::uint64_t k, const PairEntry& e) { return k < e.key; }),
                         entry);
            PhysicsEvent e;
            e.type = c.sensor ? PhysicsEventType::TriggerEnter : PhysicsEventType::CollisionBegin;
            e.user_a = entry.user_a;
            e.user_b = entry.user_b;
            e.point = c.point;
            e.normal = swap ? -c.normal : c.normal;
            e.speed = c.speed;
            e.impulse = c.impulse;
            add_event(e);
            if (!c.sensor) {
                recent_contacts[recent_contacts_next] = {e.point, e.normal, steps + 1};
                recent_contacts_next = (recent_contacts_next + 1) % kRecentContacts;
            }
        }
        for (const RawContact& c : raw_removed) {
            PairEntry* p = find_pair(c.key);
            if (p == nullptr) continue;  // a pair of a removed body, or never reported
            if (p->count > 1) {
                --p->count;
                continue;
            }
            PhysicsEvent e;
            e.type = p->sensor ? PhysicsEventType::TriggerExit : PhysicsEventType::CollisionEnd;
            e.user_a = p->user_a;
            e.user_b = p->user_b;
            erase_pair(c.key);
            add_event(e);
        }
        raw_added.clear();
        raw_removed.clear();
    }

    // Forgets every pair of a body that is being removed (no end/exit events).
    void forget_pairs_of(std::uint32_t body) {
        // Valid Jolt body ids never have bit 31 set; character pairs set bit 63 of the key.
        std::erase_if(pairs, [body](const PairEntry& e) {
            const auto lo = static_cast<std::uint32_t>(e.key >> 32) & 0x7FFFFFFFu;
            const auto hi = static_cast<std::uint32_t>(e.key);
            return lo == body || hi == body;
        });
    }

    JPH::BodyInterface& bodies() { return system.GetBodyInterface(); }
    const JPH::BodyInterface& bodies() const { return system.GetBodyInterface(); }

    Character* character(CharacterId id) {
        if (id.value >= characters.size() || !characters[id.value].live) return nullptr;
        return &characters[id.value];
    }
    const Character* character(CharacterId id) const {
        if (id.value >= characters.size() || !characters[id.value].live) return nullptr;
        return &characters[id.value];
    }

    void step_characters(float dt) {
        const JPH::Vec3 gravity = system.GetGravity();
        for (Character& c : characters) {
            if (!c.live) continue;
            JPH::CharacterVirtual& ch = *c.ch;
            ch.UpdateGroundVelocity();
            const JPH::Vec3 up = ch.GetUp();
            const JPH::Vec3 vertical = ch.GetLinearVelocity().Dot(up) * up;
            const JPH::Vec3 ground_velocity = ch.GetGroundVelocity();
            JPH::Vec3 v;
            const bool on_ground = ch.GetGroundState() == JPH::CharacterBase::EGroundState::OnGround;
            if (on_ground && (vertical - ground_velocity).Dot(up) < 0.1f) {
                v = ground_velocity;  // standing (or moving with a platform)
                if (c.jump > 0.0f) v += c.jump * up;
            } else {
                v = vertical;
            }
            c.jump = 0.0f;
            v += gravity * dt;
            JPH::Vec3 walk = to_jolt(c.walk);
            walk -= walk.Dot(up) * up;
            v += walk;
            ch.SetLinearVelocity(v);

            JPH::CharacterVirtual::ExtendedUpdateSettings settings;
            settings.mWalkStairsStepUp = c.step_height * up;
            settings.mStickToFloorStepDown = -std::max(0.5f, c.step_height + 0.1f) * up;
            const JPH::DefaultBroadPhaseLayerFilter bp_filter(object_vs_broad_phase, c.layer);
            const JPH::DefaultObjectLayerFilter layer_filter(object_pairs, c.layer);
            const JPH::IgnoreSingleBodyFilter body_filter(ch.GetInnerBodyID());
            const JPH::ShapeFilter shape_filter;
            ch.ExtendedUpdate(dt, gravity, settings, bp_filter, layer_filter, body_filter, shape_filter, *temp);
        }
    }
};

namespace {
void CharacterListener::OnContactAdded(const JPH::CharacterVirtual* ch, const JPH::CharacterContact& contact,
                                       JPH::CharacterContactSettings&) {
    PhysicsWorld::Impl& w = *world;
    if (contact.mIsSensorB) return;  // triggers come from the inner body
    const PhysicsWorld::Impl::Character* owner = w.find_character(ch);
    if (owner == nullptr) return;
    RawContact c;
    c.body1 = ch->GetInnerBodyID().GetIndexAndSequenceNumber();
    c.body2 = contact.mBodyB.GetIndexAndSequenceNumber();
    c.key = pair_key(c.body1, c.body2) ^ 0x8000000000000000ull;  // separate from inner-body pairs
    c.sub2 = contact.mSubShapeIDB.GetValue();
    c.user1 = owner->user;
    c.user2 = contact.mUserData & kUserMask;
    const JPH::RVec3 p = contact.mPosition;
    c.point = glm::vec3(static_cast<float>(p.GetX()), static_cast<float>(p.GetY()), static_cast<float>(p.GetZ()));
    c.normal = -to_glm(contact.mContactNormal);  // Jolt: towards the character; events: from a to b
    c.speed = std::max(0.0f, (ch->GetLinearVelocity() - contact.mLinearVelocity).Dot(-contact.mContactNormal));
    w.push(w.raw_added, c);
}
void CharacterListener::OnContactRemoved(const JPH::CharacterVirtual* ch, const JPH::BodyID& body,
                                         const JPH::SubShapeID& sub) {
    PhysicsWorld::Impl& w = *world;
    RawContact c;
    c.body1 = ch->GetInnerBodyID().GetIndexAndSequenceNumber();
    c.body2 = body.GetIndexAndSequenceNumber();
    c.key = pair_key(c.body1, c.body2) ^ 0x8000000000000000ull;
    c.sub2 = sub.GetValue();
    w.push(w.raw_removed, c);
}

}  // namespace

PhysicsWorld::PhysicsWorld() = default;
PhysicsWorld::~PhysicsWorld() { shutdown(); }

bool PhysicsWorld::init(const PhysicsWorldDesc& desc, JobSystem* jobs) {
    shutdown();
    jolt::ensure_initialized();
    impl_ = std::make_unique<Impl>();
    Impl& w = *impl_;
    w.desc = desc;
    w.system.Init(desc.max_bodies, 0, desc.max_body_pairs, desc.max_contact_constraints, w.broad_phase_layers,
                  w.object_vs_broad_phase, w.object_pairs);
    w.system.SetGravity(to_jolt(desc.gravity));
    w.system.SetContactListener(&w);
    w.character_listener.world = &w;
    w.temp = std::make_unique<JPH::TempAllocatorImpl>(16u * 1024u * 1024u);
    if (jobs != nullptr && jobs->running() && jobs->worker_count() > 0) {
        w.jolt_jobs = std::make_unique<EngineJobs>(*jobs);
    } else {
        w.jolt_jobs = std::make_unique<JPH::JobSystemSingleThreaded>(JPH::cMaxPhysicsJobs);
    }
    w.raw_added.reserve(desc.max_events);
    w.raw_removed.reserve(desc.max_events);
    w.pairs.reserve(desc.max_events);
    w.events.reserve(desc.max_events);
    w.characters.reserve(16);
    w.scratch_bodies.reserve(1024);
    return true;
}

void PhysicsWorld::shutdown() {
    if (!impl_) return;
    for (Impl::Character& c : impl_->characters) c.ch = nullptr;  // removes the inner bodies
    // Bodies are removed and destroyed with the PhysicsSystem.
    JPH::BodyIDVector ids;
    impl_->system.GetBodies(ids);
    if (!ids.empty()) {
        JPH::BodyIDVector added;  // bodies out of the world (set_body_in_world) are only destroyed
        added.reserve(ids.size());
        for (const JPH::BodyID& id : ids) {
            if (impl_->bodies().IsAdded(id)) added.push_back(id);
        }
        if (!added.empty()) impl_->bodies().RemoveBodies(added.data(), static_cast<int>(added.size()));
        impl_->bodies().DestroyBodies(ids.data(), static_cast<int>(ids.size()));
    }
    impl_.reset();
}

// ---- Bodies ---------------------------------------------------------------------------------

BodyId PhysicsWorld::create_body(const BodyDesc& d, std::string& error) {
    if (!impl_) {
        error = "the physics world is not initialized";
        return {};
    }
    if (d.layer >= kPhysicsLayerCount) {
        error = std::format("layer {} is out of range (0 to {})", d.layer, kPhysicsLayerCount - 1);
        return {};
    }
    const bool mesh = d.shape.type == ShapeType::Cooked && d.shape.cooked && d.shape.cooked->triangles > 0;
    if (mesh && d.type == RigidBodyType::Dynamic) {
        error = "a triangle mesh cannot be dynamic (use a convex hull)";
        return {};
    }
    JPH::RefConst<JPH::Shape> shape = jolt::build_shape(d.shape, error);
    if (shape == nullptr) return {};

    const JPH::EMotionType motion = d.type == RigidBodyType::Static      ? JPH::EMotionType::Static
                                    : d.type == RigidBodyType::Kinematic ? JPH::EMotionType::Kinematic
                                                                         : JPH::EMotionType::Dynamic;
    JPH::BodyCreationSettings s(shape, to_jolt_r(d.position), to_jolt(glm::normalize(d.rotation)), motion,
                                make_object_layer(d.layer, d.collides_with, d.type == RigidBodyType::Static, d.is_trigger));
    s.mFriction = d.material.friction;
    s.mRestitution = d.material.restitution;
    s.mLinearDamping = d.linear_damping;
    s.mAngularDamping = d.angular_damping;
    s.mGravityFactor = d.gravity_scale;
    s.mIsSensor = d.is_trigger;
    s.mCollideKinematicVsNonDynamic = d.is_trigger;  // triggers detect characters and kinematic bodies
    s.mUserData = d.user_data & kUserMask;
    s.mLinearVelocity = to_jolt(d.linear_velocity);
    s.mAngularVelocity = to_jolt(d.angular_velocity);
    if (d.continuous) s.mMotionQuality = JPH::EMotionQuality::LinearCast;
    if (d.type == RigidBodyType::Dynamic) {
        if (!(d.mass > 0.0f)) {
            error = std::format("mass must be positive, got {}", d.mass);
            return {};
        }
        s.mOverrideMassProperties = JPH::EOverrideMassProperties::CalculateInertia;
        s.mMassPropertiesOverride.mMass = d.mass;
        JPH::EAllowedDOFs dofs = JPH::EAllowedDOFs::None;
        if (!d.lock_position.x) dofs = dofs | JPH::EAllowedDOFs::TranslationX;
        if (!d.lock_position.y) dofs = dofs | JPH::EAllowedDOFs::TranslationY;
        if (!d.lock_position.z) dofs = dofs | JPH::EAllowedDOFs::TranslationZ;
        if (!d.lock_rotation.x) dofs = dofs | JPH::EAllowedDOFs::RotationX;
        if (!d.lock_rotation.y) dofs = dofs | JPH::EAllowedDOFs::RotationY;
        if (!d.lock_rotation.z) dofs = dofs | JPH::EAllowedDOFs::RotationZ;
        if (dofs == JPH::EAllowedDOFs::None) {
            error = "every axis is locked; use a static or kinematic body instead";
            return {};
        }
        s.mAllowedDOFs = dofs;
    }
    JPH::Body* body = impl_->bodies().CreateBody(s);
    if (body == nullptr) {
        error = std::format("the physics world is full ({} bodies)", impl_->desc.max_bodies);
        return {};
    }
    if (d.add_to_world) {
        const JPH::EActivation activation =
            d.type == RigidBodyType::Static ? JPH::EActivation::DontActivate : JPH::EActivation::Activate;
        impl_->bodies().AddBody(body->GetID(), activation);
        if (d.type == RigidBodyType::Static) ++impl_->static_generation;
    }
    return BodyId{body->GetID().GetIndexAndSequenceNumber()};
}

void PhysicsWorld::set_body_in_world(BodyId id, bool in_world) {
    if (!valid(id)) return;
    const JPH::BodyID bid(id.value);
    const bool added = impl_->bodies().IsAdded(bid);
    if (added == in_world) return;
    const bool is_static = impl_->bodies().GetMotionType(bid) == JPH::EMotionType::Static;
    if (in_world) {
        impl_->bodies().AddBody(bid, is_static ? JPH::EActivation::DontActivate : JPH::EActivation::Activate);
    } else {
        impl_->forget_pairs_of(id.value);
        impl_->bodies().RemoveBody(bid);
    }
    if (is_static) ++impl_->static_generation;
}

bool PhysicsWorld::set_body_shape(BodyId id, const CookedShapeRef& shape, float mass) {
    if (!valid(id) || !shape || shape->shape == nullptr) return false;
    const JPH::BodyID bid(id.value);
    const bool dynamic = impl_->bodies().GetMotionType(bid) == JPH::EMotionType::Dynamic;
    if (dynamic && (shape->triangles > 0 || !(mass > 0.0f))) return false;
    impl_->bodies().SetShape(bid, shape->shape, false, JPH::EActivation::DontActivate);
    if (dynamic) {
        JPH::BodyLockWrite lock(impl_->system.GetBodyLockInterface(), bid);
        if (!lock.Succeeded()) return false;
        JPH::MotionProperties* mp = lock.GetBody().GetMotionProperties();
        // As BodyCreationSettings with EOverrideMassProperties::CalculateInertia (create_body).
        JPH::MassProperties props = shape->shape->GetMassProperties();
        props.ScaleToMass(mass);
        props.mInertia(3, 3) = 1.0f;
        mp->SetMassProperties(mp->GetAllowedDOFs(), props);
    }
    return true;
}

bool PhysicsWorld::body_in_world(BodyId id) const {
    return valid(id) && impl_->bodies().IsAdded(JPH::BodyID(id.value));
}

void PhysicsWorld::destroy_body(BodyId id) {
    if (!valid(id)) return;
    const JPH::BodyID bid(id.value);
    if (impl_->bodies().GetMotionType(bid) == JPH::EMotionType::Static) ++impl_->static_generation;
    impl_->forget_pairs_of(id.value);
    impl_->bodies().RemoveBody(bid);
    impl_->bodies().DestroyBody(bid);
}

bool PhysicsWorld::valid(BodyId id) const {
    if (!impl_ || !id.valid()) return false;
    JPH::BodyLockRead lock(impl_->system.GetBodyLockInterface(), JPH::BodyID(id.value));
    return lock.Succeeded();
}

RigidBodyType PhysicsWorld::body_type(BodyId id) const {
    if (!valid(id)) return RigidBodyType::Static;
    switch (impl_->bodies().GetMotionType(JPH::BodyID(id.value))) {
        case JPH::EMotionType::Dynamic: return RigidBodyType::Dynamic;
        case JPH::EMotionType::Kinematic: return RigidBodyType::Kinematic;
        default: return RigidBodyType::Static;
    }
}

bool PhysicsWorld::is_trigger(BodyId id) const {
    if (!impl_ || !id.valid()) return false;
    JPH::BodyLockRead lock(impl_->system.GetBodyLockInterface(), JPH::BodyID(id.value));
    return lock.Succeeded() && lock.GetBody().IsSensor();
}

std::uint64_t PhysicsWorld::user_data(BodyId id) const {
    if (!valid(id)) return 0;
    return impl_->bodies().GetUserData(JPH::BodyID(id.value)) & kUserMask;
}

bool PhysicsWorld::is_active(BodyId id) const {
    return valid(id) && impl_->bodies().IsActive(JPH::BodyID(id.value));
}

void PhysicsWorld::transform(BodyId id, glm::vec3& position, glm::quat& rotation) const {
    if (!valid(id)) return;
    JPH::RVec3 p;
    JPH::Quat q;
    impl_->bodies().GetPositionAndRotation(JPH::BodyID(id.value), p, q);
    position = glm::vec3(static_cast<float>(p.GetX()), static_cast<float>(p.GetY()), static_cast<float>(p.GetZ()));
    rotation = to_glm(q);
}

bool PhysicsWorld::shape_info(BodyId id, ShapeInfo& out) const {
    if (!impl_ || !id.valid()) return false;
    JPH::BodyLockRead lock(impl_->system.GetBodyLockInterface(), JPH::BodyID(id.value));
    if (!lock.Succeeded()) return false;
    const JPH::Body& body = lock.GetBody();
    const JPH::Shape* shape = body.GetShape();
    const JPH::AABox box = shape->GetLocalBounds();
    out.bounds_min = to_glm(box.mMin);
    out.bounds_max = to_glm(box.mMax);
    out.volume = shape->GetVolume();
    const JPH::RVec3 com = body.GetCenterOfMassPosition();
    out.center_of_mass = glm::vec3(static_cast<float>(com.GetX()), static_cast<float>(com.GetY()),
                                   static_cast<float>(com.GetZ()));
    out.rotation = to_glm(body.GetRotation());
    const JPH::MotionProperties* mp = body.GetMotionPropertiesUnchecked();
    out.mass = body.IsDynamic() && mp != nullptr && mp->GetInverseMass() > 0.0f ? 1.0f / mp->GetInverseMass() : 0.0f;
    return true;
}

bool PhysicsWorld::set_heightfield_heights(const CookedShapeRef& shape, const glm::vec3& origin, float spacing,
                                           std::uint32_t samples, std::uint32_t x0, std::uint32_t y0, std::uint32_t w,
                                           std::uint32_t h, std::span<const float> heights,
                                           std::span<const std::uint8_t> holes) {
    if (!impl_ || !shape || shape->shape == nullptr || shape->shape->GetSubType() != JPH::EShapeSubType::HeightField ||
        heights.size() != std::size_t{samples} * samples || w == 0 || h == 0) {
        return false;
    }
    // The shape is shared (const) by the body; Jolt edits height fields in place (class docs:
    // no queries may run meanwhile, the caller's rule).
    auto* field = const_cast<JPH::HeightFieldShape*>(static_cast<const JPH::HeightFieldShape*>(shape->shape.GetPtr()));
    const std::uint32_t block = field->GetBlockSize();
    const std::uint32_t count = field->GetSampleCount();  // rounded up to whole blocks
    const std::uint32_t bx0 = std::min(x0, samples - 1) / block * block;
    const std::uint32_t by0 = std::min(y0, samples - 1) / block * block;
    const std::uint32_t bx1 = std::min((std::min(x0 + w, samples) + block - 1) / block * block, count);
    const std::uint32_t by1 = std::min((std::min(y0 + h, samples) + block - 1) / block * block, count);
    const std::uint32_t bw = bx1 - bx0, bh = by1 - by0;
    std::vector<float> region(std::size_t{bw} * bh);
    const float lo = field->GetMinHeightValue(), hi = field->GetMaxHeightValue();
    const bool with_holes = holes.size() == heights.size();
    for (std::uint32_t j = 0; j < bh; ++j) {
        const std::uint32_t sj = std::min(by0 + j, samples - 1);  // padding: repeat the last row / column
        for (std::uint32_t i = 0; i < bw; ++i) {
            const std::uint32_t si = std::min(bx0 + i, samples - 1);
            const std::size_t k = std::size_t{sj} * samples + si;
            region[std::size_t{j} * bw + i] = with_holes && holes[k] != 0 ? JPH::HeightFieldShapeConstants::cNoCollisionValue
                                                                         : std::clamp(heights[k], lo, hi);
        }
    }
    field->SetHeights(bx0, by0, bw, bh, region.data(), static_cast<intptr_t>(bw), *impl_->temp);
    // Bodies resting on the old ground sleep; wake those above the changed region.
    const JPH::AABox box(JPH::Vec3(origin.x + static_cast<float>(bx0) * spacing, lo + origin.y - 1.0f,
                                   origin.z + static_cast<float>(by0) * spacing),
                         JPH::Vec3(origin.x + static_cast<float>(bx1) * spacing, hi + origin.y + 1.0f,
                                   origin.z + static_cast<float>(by1) * spacing));
    impl_->bodies().ActivateBodiesInAABox(box, {}, {});
    return true;
}

void PhysicsWorld::set_transform(BodyId id, const glm::vec3& position, const glm::quat& rotation) {
    if (!valid(id)) return;
    const JPH::BodyID bid(id.value);
    const bool is_static = impl_->bodies().GetMotionType(bid) == JPH::EMotionType::Static;
    if (is_static) ++impl_->static_generation;
    impl_->bodies().SetPositionAndRotation(bid, to_jolt_r(position), to_jolt(glm::normalize(rotation)),
                                           is_static ? JPH::EActivation::DontActivate : JPH::EActivation::Activate);
}

void PhysicsWorld::move_kinematic(BodyId id, const glm::vec3& position, const glm::quat& rotation, float dt) {
    if (!valid(id) || dt <= 0.0f) return;
    impl_->bodies().MoveKinematic(JPH::BodyID(id.value), to_jolt_r(position), to_jolt(glm::normalize(rotation)), dt);
}

glm::vec3 PhysicsWorld::linear_velocity(BodyId id) const {
    return valid(id) ? to_glm(impl_->bodies().GetLinearVelocity(JPH::BodyID(id.value))) : glm::vec3(0.0f);
}
void PhysicsWorld::set_linear_velocity(BodyId id, const glm::vec3& v) {
    if (valid(id)) impl_->bodies().SetLinearVelocity(JPH::BodyID(id.value), to_jolt(v));
}
glm::vec3 PhysicsWorld::angular_velocity(BodyId id) const {
    return valid(id) ? to_glm(impl_->bodies().GetAngularVelocity(JPH::BodyID(id.value))) : glm::vec3(0.0f);
}
void PhysicsWorld::set_angular_velocity(BodyId id, const glm::vec3& w) {
    if (valid(id)) impl_->bodies().SetAngularVelocity(JPH::BodyID(id.value), to_jolt(w));
}
void PhysicsWorld::add_force(BodyId id, const glm::vec3& f) {
    if (valid(id)) impl_->bodies().AddForce(JPH::BodyID(id.value), to_jolt(f));
}
void PhysicsWorld::add_force(BodyId id, const glm::vec3& f, const glm::vec3& p) {
    if (valid(id)) impl_->bodies().AddForce(JPH::BodyID(id.value), to_jolt(f), to_jolt_r(p));
}
void PhysicsWorld::add_impulse(BodyId id, const glm::vec3& i) {
    if (valid(id)) impl_->bodies().AddImpulse(JPH::BodyID(id.value), to_jolt(i));
}
void PhysicsWorld::add_impulse(BodyId id, const glm::vec3& i, const glm::vec3& p) {
    if (valid(id)) impl_->bodies().AddImpulse(JPH::BodyID(id.value), to_jolt(i), to_jolt_r(p));
}
void PhysicsWorld::add_torque(BodyId id, const glm::vec3& t) {
    if (valid(id)) impl_->bodies().AddTorque(JPH::BodyID(id.value), to_jolt(t));
}

// ---- Characters -----------------------------------------------------------------------------

CharacterId PhysicsWorld::create_character(const CharacterDesc& d, std::string& error) {
    if (!impl_) {
        error = "the physics world is not initialized";
        return {};
    }
    if (!(d.radius > 0.0f) || !(d.height >= 2.0f * d.radius)) {
        error = std::format("a character needs a positive radius and a height of at least twice the radius, got "
                            "radius {} and height {}",
                            d.radius, d.height);
        return {};
    }
    if (d.layer >= kPhysicsLayerCount) {
        error = std::format("layer {} is out of range (0 to {})", d.layer, kPhysicsLayerCount - 1);
        return {};
    }
    jolt::ensure_initialized();
    const float half_cylinder = std::max(0.5f * d.height - d.radius, 1e-3f);
    // The capsule stands on the character's position (the feet).
    JPH::RefConst<JPH::Shape> shape = new JPH::RotatedTranslatedShape(
        JPH::Vec3(0.0f, 0.5f * d.height, 0.0f), JPH::Quat::sIdentity(), new JPH::CapsuleShape(half_cylinder, d.radius));

    JPH::Ref<JPH::CharacterVirtualSettings> s = new JPH::CharacterVirtualSettings();
    s->mShape = shape;
    s->mInnerBodyShape = shape;
    s->mMaxSlopeAngle = d.max_slope_radians;
    s->mMass = d.mass;
    s->mSupportingVolume = JPH::Plane(JPH::Vec3::sAxisY(), -d.radius);  // the lower cap supports
    s->mEnhancedInternalEdgeRemoval = true;
    const JPH::ObjectLayer layer = make_object_layer(d.layer, d.collides_with, false);
    s->mInnerBodyLayer = layer;

    Impl::Character c;
    c.user = d.user_data & kUserMask;
    c.ch = new JPH::CharacterVirtual(s, to_jolt_r(d.position), JPH::Quat::sIdentity(), c.user | kInnerBodyFlag,
                                     &impl_->system);
    c.ch->SetListener(&impl_->character_listener);
    c.step_height = d.step_height;
    c.layer = layer;
    c.live = true;

    std::uint32_t slot;
    if (!impl_->free_characters.empty()) {
        slot = impl_->free_characters.back();
        impl_->free_characters.pop_back();
        impl_->characters[slot] = std::move(c);
    } else {
        slot = static_cast<std::uint32_t>(impl_->characters.size());
        impl_->characters.push_back(std::move(c));
    }
    return CharacterId{slot};
}

void PhysicsWorld::destroy_character(CharacterId id) {
    if (!impl_) return;
    Impl::Character* c = impl_->character(id);
    if (c == nullptr) return;
    const JPH::BodyID inner = c->ch->GetInnerBodyID();
    impl_->forget_pairs_of(inner.GetIndexAndSequenceNumber());
    c->ch = nullptr;  // removes and destroys the inner body
    *c = Impl::Character{};
    impl_->free_characters.push_back(id.value);
}

bool PhysicsWorld::valid(CharacterId id) const { return impl_ && impl_->character(id) != nullptr; }

glm::vec3 PhysicsWorld::character_position(CharacterId id) const {
    const Impl::Character* c = impl_ ? impl_->character(id) : nullptr;
    if (c == nullptr) return glm::vec3(0.0f);
    const JPH::RVec3 p = c->ch->GetPosition();
    return glm::vec3(static_cast<float>(p.GetX()), static_cast<float>(p.GetY()), static_cast<float>(p.GetZ()));
}
void PhysicsWorld::set_character_position(CharacterId id, const glm::vec3& feet) {
    if (Impl::Character* c = impl_ ? impl_->character(id) : nullptr) c->ch->SetPosition(to_jolt_r(feet));
}
glm::vec3 PhysicsWorld::character_velocity(CharacterId id) const {
    const Impl::Character* c = impl_ ? impl_->character(id) : nullptr;
    return c != nullptr ? to_glm(c->ch->GetLinearVelocity()) : glm::vec3(0.0f);
}
void PhysicsWorld::set_character_velocity(CharacterId id, const glm::vec3& v) {
    if (Impl::Character* c = impl_ ? impl_->character(id) : nullptr) c->ch->SetLinearVelocity(to_jolt(v));
}
void PhysicsWorld::set_character_walk_velocity(CharacterId id, const glm::vec3& v) {
    if (Impl::Character* c = impl_ ? impl_->character(id) : nullptr) c->walk = glm::vec3(v.x, 0.0f, v.z);
}
glm::vec3 PhysicsWorld::character_walk_velocity(CharacterId id) const {
    const Impl::Character* c = impl_ ? impl_->character(id) : nullptr;
    return c != nullptr ? c->walk : glm::vec3(0.0f);
}
bool PhysicsWorld::character_jump(CharacterId id, float speed) {
    Impl::Character* c = impl_ ? impl_->character(id) : nullptr;
    if (c == nullptr || !character_grounded(id)) return false;
    c->jump = std::max(speed, 0.0f);
    return true;
}
bool PhysicsWorld::character_grounded(CharacterId id) const {
    const Impl::Character* c = impl_ ? impl_->character(id) : nullptr;
    return c != nullptr && c->ch->GetGroundState() == JPH::CharacterBase::EGroundState::OnGround;
}
glm::vec3 PhysicsWorld::character_ground_normal(CharacterId id) const {
    const Impl::Character* c = impl_ ? impl_->character(id) : nullptr;
    return c != nullptr && c->ch->IsSupported() ? to_glm(c->ch->GetGroundNormal()) : glm::vec3(0.0f);
}
std::uint64_t PhysicsWorld::character_user_data(CharacterId id) const {
    const Impl::Character* c = impl_ ? impl_->character(id) : nullptr;
    return c != nullptr ? c->user : 0;
}
BodyId PhysicsWorld::character_inner_body(CharacterId id) const {
    const Impl::Character* c = impl_ ? impl_->character(id) : nullptr;
    return c != nullptr ? BodyId{c->ch->GetInnerBodyID().GetIndexAndSequenceNumber()} : BodyId{};
}

// ---- World ----------------------------------------------------------------------------------

void PhysicsWorld::optimize_broad_phase() {
    if (impl_) impl_->system.OptimizeBroadPhase();
}

void PhysicsWorld::set_gravity(const glm::vec3& g) {
    if (impl_) impl_->system.SetGravity(to_jolt(g));
}
glm::vec3 PhysicsWorld::gravity() const { return impl_ ? to_glm(impl_->system.GetGravity()) : glm::vec3(0.0f); }

void PhysicsWorld::step(float dt) {
    if (!impl_ || dt <= 0.0f) return;
    Impl& w = *impl_;
    w.events.clear();
    w.step_characters(dt);
    const JPH::EPhysicsUpdateError err = w.system.Update(dt, 1, w.temp.get(), w.jolt_jobs.get());
    if (err != JPH::EPhysicsUpdateError::None) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            ENGINE_LOG_WARN("Physics step: Jolt reported overflow (error flags {:#x}); raise PhysicsWorldDesc limits",
                            static_cast<unsigned>(err));
        }
    }
    w.process_contacts();
    ++w.steps;
}

std::span<const PhysicsEvent> PhysicsWorld::events() const {
    if (!impl_) return {};
    return impl_->events;
}

bool PhysicsWorld::raycast(const glm::vec3& origin, const glm::vec3& direction, float max_distance, RayHit& hit,
                           const QueryFilter& filter) const {
    if (!impl_ || !(max_distance > 0.0f)) return false;
    const float len = glm::length(direction);
    if (!(len > 1e-12f)) return false;
    const glm::vec3 dir = direction / len;
    const JPH::RRayCast ray(to_jolt_r(origin), to_jolt(dir * max_distance));
    JPH::RayCastResult result;
    const QueryLayers layers(filter.layers);
    const JPH::BodyID ignore_char =
        filter.ignore_character.valid() ? JPH::BodyID(character_inner_body(filter.ignore_character).value) : JPH::BodyID();
    const QueryBodies body_filter(filter.ignore.valid() ? JPH::BodyID(filter.ignore.value) : JPH::BodyID(), ignore_char);
    if (!impl_->system.GetNarrowPhaseQuery().CastRay(ray, result, {}, layers, body_filter)) return false;
    const JPH::RVec3 p = ray.GetPointOnRay(result.mFraction);
    hit.body = BodyId{result.mBodyID.GetIndexAndSequenceNumber()};
    hit.point = glm::vec3(static_cast<float>(p.GetX()), static_cast<float>(p.GetY()), static_cast<float>(p.GetZ()));
    hit.fraction = result.mFraction;
    hit.distance = result.mFraction * max_distance;
    JPH::BodyLockRead lock(impl_->system.GetBodyLockInterface(), result.mBodyID);
    if (lock.Succeeded()) {
        const JPH::Body& body = lock.GetBody();
        hit.user_data = body.GetUserData() & kUserMask;
        JPH::Vec3 n = body.GetWorldSpaceSurfaceNormal(result.mSubShapeID2, p);
        if (n.Dot(to_jolt(dir)) > 0.0f) n = -n;  // back face of a mesh (or from inside): face the origin
        hit.normal = to_glm(n);
    }
    return true;
}

bool PhysicsWorld::shape_cast(const ShapeDesc& shape, const glm::vec3& position, const glm::quat& rotation,
                              const glm::vec3& direction, float max_distance, RayHit& hit,
                              const QueryFilter& filter) const {
    if (!impl_ || !(max_distance > 0.0f)) return false;
    const float len = glm::length(direction);
    if (!(len > 1e-12f)) return false;
    std::string error;
    JPH::RefConst<JPH::Shape> s = jolt::build_shape(shape, error);
    if (s == nullptr) return false;
    const glm::vec3 dir = direction / len;
    const JPH::RMat44 start = JPH::RMat44::sRotationTranslation(to_jolt(glm::normalize(rotation)), to_jolt_r(position));
    const JPH::RShapeCast cast = JPH::RShapeCast::sFromWorldTransform(s, JPH::Vec3::sReplicate(1.0f), start,
                                                                      to_jolt(dir * max_distance));
    JPH::ShapeCastSettings settings;
    settings.mBackFaceModeTriangles = JPH::EBackFaceMode::CollideWithBackFaces;
    JPH::ClosestHitCollisionCollector<JPH::CastShapeCollector> collector;
    const QueryLayers layers(filter.layers);
    const JPH::BodyID ignore_char =
        filter.ignore_character.valid() ? JPH::BodyID(character_inner_body(filter.ignore_character).value) : JPH::BodyID();
    const QueryBodies body_filter(filter.ignore.valid() ? JPH::BodyID(filter.ignore.value) : JPH::BodyID(), ignore_char);
    impl_->system.GetNarrowPhaseQuery().CastShape(cast, settings, JPH::RVec3::sZero(), collector, {}, layers,
                                                  body_filter);
    if (!collector.HadHit()) return false;
    const JPH::ShapeCastResult& r = collector.mHit;
    hit.body = BodyId{r.mBodyID2.GetIndexAndSequenceNumber()};
    hit.point = to_glm(r.mContactPointOn2);
    hit.fraction = r.mFraction;
    hit.distance = r.mFraction * max_distance;
    const float axis_len = r.mPenetrationAxis.Length();
    hit.normal = axis_len > 1e-12f ? -to_glm(r.mPenetrationAxis / axis_len) : -dir;
    hit.user_data = impl_->bodies().GetUserData(r.mBodyID2) & kUserMask;
    return true;
}

// ---- Physics view ---------------------------------------------------------------------------

namespace {

// Starts gathering the static mesh triangles within `radius` of `centre` into the building
// buffer.
void begin_mesh_refresh(const PhysicsWorld::Impl& w, StaticMeshCache& m, const glm::vec3& centre, float radius,
                        float select_radius) {
    m.building_size = 0;
    m.building_shell_count.fill(0);
    m.building_bodies.clear();
    m.building_body = 0;
    m.context_open = false;
    m.context_shape = JPH::TransformedShape();
    m.building_centre = centre;
    m.building_radius = radius;
    m.building_select_radius = select_radius;
    m.building_generation = w.static_generation;
    m.building_active = true;
    const JPH::AABox box(to_jolt(centre - glm::vec3(radius)), to_jolt(centre + glm::vec3(radius)));
    for (const JPH::BodyID& id : w.scratch_bodies) {
        JPH::BodyLockRead lock(w.system.GetBodyLockInterfaceNoLock(), id);
        if (!lock.Succeeded()) continue;
        const JPH::Body& body = lock.GetBody();
        if (!body.IsStatic() || body.IsSensor() || !is_triangle_mesh(body.GetShape())) continue;
        if (!body.GetWorldSpaceBounds().Overlaps(box)) continue;
        if (m.building_bodies.size() < m.building_bodies.capacity()) m.building_bodies.push_back(id);
    }
}

enum class RefreshResult { Done, More, Overflow };

// Gathers up to `max_triangles` more (Jolt returns some outside the box: those are
// skipped here).
RefreshResult advance_mesh_refresh(const PhysicsWorld::Impl& w, StaticMeshCache& m, int max_triangles) {
    constexpr int kBatch = 64;
    JPH::Float3 v[kBatch * 3];
    const float cx = m.building_centre.x, cy = m.building_centre.y, cz = m.building_centre.z;
    const float range = m.building_radius;
    const JPH::AABox box(to_jolt(m.building_centre - glm::vec3(range)), to_jolt(m.building_centre + glm::vec3(range)));
    while (m.building_body < m.building_bodies.size()) {
        if (!m.context_open) {
            JPH::BodyLockRead lock(w.system.GetBodyLockInterfaceNoLock(), m.building_bodies[m.building_body]);
            if (!lock.Succeeded()) {
                ++m.building_body;
                continue;
            }
            m.context_shape = lock.GetBody().GetTransformedShape();
            m.context_shape.GetTrianglesStart(m.context, box, JPH::RVec3::sZero());
            m.context_open = true;
        }
        for (;;) {
            if (max_triangles <= 0) return RefreshResult::More;
            const int n = m.context_shape.GetTrianglesNext(m.context, kBatch, v);
            if (n <= 0) {
                m.context_open = false;
                m.context_shape = JPH::TransformedShape();
                ++m.building_body;
                break;
            }
            max_triangles -= n;
            for (int t = 0; t < n; ++t) {
                const JPH::Float3& a = v[t * 3];
                const JPH::Float3& b = v[t * 3 + 1];
                const JPH::Float3& c = v[t * 3 + 2];
                CachedTriangle tri;  // NOLINT: every field is set below
                tri.a[0] = a.x, tri.a[1] = a.y, tri.a[2] = a.z;
                tri.b[0] = b.x, tri.b[1] = b.y, tri.b[2] = b.z;
                tri.c[0] = c.x, tri.c[1] = c.y, tri.c[2] = c.z;
                const float mx = (a.x + b.x + c.x) / 3.0f, my = (a.y + b.y + c.y) / 3.0f, mz = (a.z + b.z + c.z) / 3.0f;
                const float ra = (a.x - mx) * (a.x - mx) + (a.y - my) * (a.y - my) + (a.z - mz) * (a.z - mz);
                const float rb = (b.x - mx) * (b.x - mx) + (b.y - my) * (b.y - my) + (b.z - mz) * (b.z - mz);
                const float rc = (c.x - mx) * (c.x - mx) + (c.y - my) * (c.y - my) + (c.z - mz) * (c.z - mz);
                const float r2 = ra > rb ? (ra > rc ? ra : rc) : (rb > rc ? rb : rc);
                const float radius = std::sqrt(r2);
                const float ox = mx - cx, oy = my - cy, oz = mz - cz;
                const float reach = range + radius;
                const float o2 = ox * ox + oy * oy + oz * oz;
                if (o2 > reach * reach) continue;
                if (!(radius > 1e-6f)) continue;  // degenerate
                tri.radius = radius;
                const float near = std::max(0.0f, std::sqrt(o2) - radius);
                // Tiny triangles away from the eye (ornaments, foliage) are unreadable as
                // lines and would crowd out the rest: kept only when they span at least
                // about 0.3 degrees seen from the gather centre.
                if (radius < kMinAngularSize * near) continue;
                tri.shell = std::min(kShells - 1, static_cast<std::uint32_t>(near / range * static_cast<float>(kShells)));
                if (m.building_size >= kMaxCachedTriangles) return RefreshResult::Overflow;
                m.building[m.building_size++] = tri;
                ++m.building_shell_count[tri.shell];
            }
        }
    }
    return RefreshResult::Done;
}

// Keeps the static mesh cache around the eye: rebuilds it at once when there is none or the
// static bodies changed, else re-gathers it a slice per frame once the eye has moved away.
// Returns how much work it did this frame (0 none, 1 a slice, 2 a slice and the sort), so
// the selection can do less on the same frame.
int update_mesh_cache(const PhysicsWorld::Impl& w, StaticMeshCache& m, const DebugViewParams& p) {
    auto radii = [&](float& select, float& gather) {
        select = std::max(0.5f, p.static_radius * m.radius_scale);
        gather = select + std::max(1.0f, 0.25f * select);  // the eye may move this far before a refresh
    };
    auto finish = [&] {
        std::swap(m.ready, m.building);
        m.ready_size = m.building_size;
        m.building_size = 0;
        m.ready_centre = m.building_centre;
        m.ready_select_radius = m.building_select_radius;
        m.ready_generation = m.building_generation;
        m.ready_param_radius = p.static_radius;
        m.ready_radius = m.building_radius;
        m.ready_valid = true;
        ++m.version;
        // Counting sort by shell.
        std::array<std::uint32_t, kShells> cursor{};
        std::uint32_t sum = 0;
        for (std::uint32_t i = 0; i < kShells; ++i) {
            m.ready_shell_start[i] = sum;
            cursor[i] = sum;
            sum += m.building_shell_count[i];
        }
        m.ready_shell_start[kShells] = sum;
        const CachedTriangle* tris = m.ready.data();
        std::uint32_t* order = m.ready_order.data();
        for (std::uint32_t i = 0, n = static_cast<std::uint32_t>(m.ready_size); i < n; ++i) {
            order[cursor[tris[i].shell]++] = i;
        }
        m.building_active = false;
        m.context_shape = JPH::TransformedShape();
        // Room to spare: let the radius grow back towards the requested one.
        if (m.radius_scale < 1.0f && m.ready_size < kMaxCachedTriangles / 3) {
            m.radius_scale = std::min(1.0f, m.radius_scale * 1.25f);
        }
    };
    float select = 0.0f, gather = 0.0f;
    const bool stale = !m.ready_valid || m.ready_generation != w.static_generation ||
                       m.ready_param_radius != p.static_radius;
    if (stale) {
        // At once (the view was just turned on, or the level changed).
        for (int attempt = 0; attempt < 16; ++attempt) {
            radii(select, gather);
            begin_mesh_refresh(w, m, p.eye, gather, select);
            const RefreshResult r = advance_mesh_refresh(w, m, std::numeric_limits<int>::max());
            if (r != RefreshResult::Overflow) break;
            m.radius_scale *= 0.7f;
        }
        finish();
        return 2;
    }
    if (!m.building_active) {
        const glm::vec3 d = p.eye - m.ready_centre;
        const float margin = std::max(1.0f, 0.25f * m.ready_select_radius);
        // Start early (half the margin), so the new buffer is ready before the eye leaves.
        if (glm::dot(d, d) > 0.25f * margin * margin) {
            radii(select, gather);
            begin_mesh_refresh(w, m, p.eye, gather, select);
        }
    }
    if (!m.building_active) return 0;
    const RefreshResult r = advance_mesh_refresh(w, m, kRefreshTrianglesPerFrame);
    if (r == RefreshResult::Done) {
        finish();
        return 2;
    }
    if (r == RefreshResult::Overflow) {
        m.radius_scale *= 0.7f;
        radii(select, gather);
        begin_mesh_refresh(w, m, p.eye, gather, select);
    }
    return 1;
}

// Selecting the static mesh triangles to draw: a pass over the cached triangles, nearest
// shells first, that keeps the front faces in the view cone within the radius, until the
// budget is full (whole shells). Nearest to the eye is approximate by the eye's distance
// from the gather centre (at most a quarter of the radius); the farthest are dropped at the
// end. The pass is spread over frames (at most kVisitsPerFrame triangles each), and runs
// again only when the eye has moved or turned enough: the lines are exact world-space
// triangles either way, only which ones are chosen lags (by a few frames at most).
constexpr std::uint32_t kVisitsPerFrame = 8000;
constexpr float kReselectDistance = 0.2f;
constexpr float kReselectCos = 0.99863f;  // 3 degrees; the view cone has a wider margin

bool same_selection(const DebugDrawState::SelectionKey& a, const DebugDrawState::SelectionKey& b) {
    return a.cache_version == b.cache_version && a.budget == b.budget && a.fov == b.fov && a.aspect == b.aspect &&
           a.cull == b.cull && a.radius == b.radius &&
           glm::dot(a.eye - b.eye, a.eye - b.eye) < kReselectDistance * kReselectDistance &&
           glm::dot(a.forward, b.forward) > kReselectCos;
}

void begin_selection(DebugDrawState& dd, const DebugDrawState::SelectionKey& key) {
    DebugDrawState::Selection& s = dd.selection;
    s.key = key;
    s.active = true;
    s.complete = false;
    s.shell = 0;
    s.next = dd.mesh.ready_shell_start[0];
    dd.candidates.clear();
}

// Visits up to `max_visits` triangles; true when the selection is complete.
bool advance_selection(DebugDrawState& dd, std::uint32_t max_visits) {
    DebugDrawState::Selection& s = dd.selection;
    const StaticMeshCache& m = dd.mesh;
    const DebugDrawState::SelectionKey& key = s.key;
    const float ex = key.eye.x, ey = key.eye.y, ez = key.eye.z;
    const float fx = key.forward.x, fy = key.forward.y, fz = key.forward.z;
    // The view cone covers the corners of the screen.
    const float half_y = 0.5f * std::clamp(key.fov, 0.1f, 3.0f);
    const float half_diag = std::min(1.55f, std::atan(std::tan(half_y) * std::sqrt(1.0f + key.aspect * key.aspect)) + 0.08f);
    const float cos_a = std::cos(half_diag), sin_a = std::sin(half_diag);
    const float radius = key.radius;
    const float offset = glm::length(key.eye - m.ready_centre);
    const float shell_width = m.ready_radius / static_cast<float>(kShells);
    const CachedTriangle* tris = m.ready.data();
    const std::uint32_t* order = m.ready_order.data();
    std::uint32_t visits = 0;
    for (; s.shell < kShells; ++s.shell, s.next = m.ready_shell_start[s.shell < kShells ? s.shell : kShells]) {
        if (dd.candidates.size() >= key.budget) return true;
        if (static_cast<float>(s.shell) * shell_width - offset > radius) return true;
        const std::uint32_t end = m.ready_shell_start[s.shell + 1];
        for (; s.next < end; ++s.next) {
            if (visits++ >= max_visits) return false;
            const std::uint32_t i = order[s.next];
            const CachedTriangle& t = tris[i];
            const float dx = (t.a[0] + t.b[0] + t.c[0]) * (1.0f / 3.0f) - ex;
            const float dy = (t.a[1] + t.b[1] + t.c[1]) * (1.0f / 3.0f) - ey;
            const float dz = (t.a[2] + t.b[2] + t.c[2]) * (1.0f / 3.0f) - ez;
            const float d2 = dx * dx + dy * dy + dz * dz;
            const float reach = radius + t.radius;
            if (d2 > reach * reach) continue;
            if (key.cull) {
                // Facing away from the eye (the winding's normal, unnormalized).
                const float e1x = t.b[0] - t.a[0], e1y = t.b[1] - t.a[1], e1z = t.b[2] - t.a[2];
                const float e2x = t.c[0] - t.a[0], e2y = t.c[1] - t.a[1], e2z = t.c[2] - t.a[2];
                const float nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
                if (nx * (ex - t.a[0]) + ny * (ey - t.a[1]) + nz * (ez - t.a[2]) <= 0.0f) continue;
                // Outside the view cone (bounding sphere against the cone; the eye inside it passes).
                if (d2 > t.radius * t.radius) {
                    const float along = dx * fx + dy * fy + dz * fz;
                    const float across = std::sqrt(std::max(0.0f, d2 - along * along));
                    if (across * cos_a - along * sin_a > t.radius) continue;
                }
            }
            const float k = std::max(0.0f, std::sqrt(d2) - t.radius);
            if (dd.candidates.size() < dd.candidates.capacity()) dd.candidates.push_back({k, i});
        }
    }
    return true;
}

// The selection's triangles, nearest first within the budget, as lines in the kept buffer.
// Walkable (green) when the normal is within 50 degrees of up; fading out with distance.
// Plain stores (cheap without optimization).
void finish_selection(DebugDrawState& dd) {
    const DebugDrawState::SelectionKey& key = dd.selection.key;
    const CachedTriangle* tris = dd.mesh.ready.data();
    auto nearer = [](const DebugDrawState::Candidate& a, const DebugDrawState::Candidate& b) {
        return a.key < b.key || (a.key == b.key && a.index < b.index);
    };
    dd.last_over_budget = 0;
    if (dd.candidates.size() > key.budget) {
        dd.last_over_budget = static_cast<std::uint32_t>(dd.candidates.size() - key.budget);
        std::nth_element(dd.candidates.begin(), dd.candidates.begin() + key.budget, dd.candidates.end(), nearer);
        dd.candidates.resize(key.budget);
    }
    constexpr float kWalkable = 0.6427876f;
    const float inv_radius = 1.0f / std::max(key.radius, 1e-3f);
    const std::size_t lines = dd.candidates.size() * 3;
    if (dd.static_lines.size() < lines) dd.static_lines.resize(lines);  // grows with the budget only
    DebugLine* dst = dd.static_lines.data();
    for (const DebugDrawState::Candidate& c : dd.candidates) {
        const CachedTriangle& t = tris[c.index];
        const float f = std::min(1.0f, c.key * inv_radius);
        const auto alpha = static_cast<std::uint8_t>(200.0f - 160.0f * f);
        const float e1x = t.b[0] - t.a[0], e1y = t.b[1] - t.a[1], e1z = t.b[2] - t.a[2];
        const float e2x = t.c[0] - t.a[0], e2y = t.c[1] - t.a[1], e2z = t.c[2] - t.a[2];
        const float nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
        const bool walkable = ny > kWalkable * std::sqrt(nx * nx + ny * ny + nz * nz);
        const std::uint32_t color =
            debug_color_with_alpha(walkable ? debug_colors::kStatic : debug_colors::kStaticSteep, alpha);
        const float* v[4] = {t.a, t.b, t.c, t.a};
        for (int e = 0; e < 3; ++e, ++dst) {
            dst->from.x = v[e][0], dst->from.y = v[e][1], dst->from.z = v[e][2];
            dst->to.x = v[e + 1][0], dst->to.y = v[e + 1][1], dst->to.z = v[e + 1][2];
            dst->color = color;
        }
    }
    dd.static_line_count = static_cast<std::uint32_t>(lines);
    dd.static_triangle_count = static_cast<std::uint32_t>(dd.candidates.size());
    dd.last_selection = key;
    dd.selection_valid = true;
    dd.selection.active = false;
}

// Static mesh lines for this frame: the kept selection, re-selected when the eye has moved
// or turned enough (spread over frames; the first one at once).
void static_mesh_lines(DebugDrawState& dd, const DebugViewParams& p, std::uint32_t line_limit, std::uint32_t visits,
                       DebugLineList& out) {
    const StaticMeshCache& m = dd.mesh;
    out.stats.static_radius = m.ready_select_radius;
    if (!m.ready_valid) return;
    const std::uint32_t room = line_limit > out.size() ? line_limit - out.size() : 0u;
    const DebugDrawState::SelectionKey key{p.eye,          p.forward, m.version, std::min(p.static_triangle_budget, room / 3),
                                          p.fov_y_radians, p.aspect,  m.ready_select_radius, p.cull_static_to_view};
    DebugDrawState::Selection& s = dd.selection;
    if (s.active && s.key.cache_version != m.version) s.active = false;  // the cache changed under it
    if (!s.active && (!dd.selection_valid || !same_selection(key, dd.last_selection))) begin_selection(dd, key);
    const bool first = !dd.selection_valid;
    if (s.active && first) {
        advance_selection(dd, std::numeric_limits<std::uint32_t>::max());
        finish_selection(dd);
    } else if (s.active && s.complete) {
        finish_selection(dd);  // on its own frame: sorting and writing the lines costs about a slice
    } else if (s.active && visits > 0) {
        s.complete = advance_selection(dd, visits);
    }
    out.stats.static_triangles = dd.static_triangle_count;
    out.stats.static_triangles_over_budget = dd.last_over_budget;
    const std::size_t n = std::min<std::size_t>(room, dd.static_line_count);
    out.lines.insert(out.lines.end(), dd.static_lines.data(), dd.static_lines.data() + n);
}

bool contains_sorted(const std::vector<std::uint32_t>& v, std::uint32_t x) { return std::binary_search(v.begin(), v.end(), x); }

}  // namespace

void PhysicsWorld::collect_debug_lines(DebugLineList& out, const DebugViewParams& params_in) const {
    if (!impl_) return;
    const Impl& w = *impl_;
    DebugDrawState& dd = w.debug;
    dd.reserve();
    DebugViewParams p = params_in;
    const float flen = glm::length(p.forward);
    p.forward = flen > 1e-6f ? p.forward / flen : glm::vec3(0, 0, -1);

    // Bodies in contact pairs: solid (touching) and trigger (occupied).
    dd.touching.clear();
    dd.occupied.clear();
    const JPH::BodyLockInterfaceNoLock& locks = w.system.GetBodyLockInterfaceNoLock();
    for (const PairEntry& e : w.pairs) {
        const std::uint32_t a = static_cast<std::uint32_t>(e.key >> 32) & 0x7FFFFFFFu;
        const std::uint32_t b = static_cast<std::uint32_t>(e.key);
        if (e.sensor) {
            // A trigger is occupied by a body or character that is not itself a trigger.
            const JPH::BodyID ids[2] = {JPH::BodyID(a), JPH::BodyID(b)};
            JPH::BodyLockMultiRead lock(locks, ids, 2);
            const JPH::Body* ba = lock.GetBody(0);
            const JPH::Body* bb = lock.GetBody(1);
            if (ba == nullptr || bb == nullptr || (ba->IsSensor() && bb->IsSensor())) continue;
            if (dd.occupied.size() < dd.occupied.capacity()) dd.occupied.push_back(ba->IsSensor() ? a : b);
            continue;
        }
        if (dd.touching.size() + 2 > dd.touching.capacity()) continue;
        dd.touching.push_back(a);
        dd.touching.push_back(b);
    }
    std::sort(dd.touching.begin(), dd.touching.end());
    std::sort(dd.occupied.begin(), dd.occupied.end());

    // 1. Priority: triggers, dynamic and kinematic bodies, characters, contacts.
    DebugLineList& pri = dd.priority;
    pri.clear();
    pri.max_lines = out.max_lines;
    w.system.GetBodies(w.scratch_bodies);
    std::sort(w.scratch_bodies.begin(), w.scratch_bodies.end());  // Jolt's order is not stable
    dd.static_bodies.clear();
    for (const JPH::BodyID& id : w.scratch_bodies) {
        JPH::BodyLockRead lock(locks, id);
        if (!lock.Succeeded()) continue;
        const JPH::Body& body = lock.GetBody();
        if ((body.GetUserData() & kInnerBodyFlag) != 0) continue;  // characters are drawn below
        if (!body.IsInBroadPhase()) continue;  // out of the world (pooled debris)
        if (body.IsStatic() && !body.IsSensor()) {
            if (dd.static_bodies.size() < dd.static_bodies.capacity()) dd.static_bodies.push_back(id);
            continue;
        }
        const std::uint32_t key = id.GetIndexAndSequenceNumber();
        std::uint32_t color;
        if (body.IsSensor()) {
            color = contains_sorted(dd.occupied, key) ? debug_colors::kTriggerOccupied : debug_colors::kTrigger;
        } else if (contains_sorted(dd.touching, key) && body.IsActive()) {
            color = debug_colors::kTouching;
        } else if (body.IsKinematic()) {
            color = debug_colors::kKinematic;
        } else {
            color = body.IsActive() ? debug_colors::kDynamic : debug_colors::kSleeping;
        }
        if (is_primitive(body.GetShape())) {
            draw_primitive(pri, body.GetShape(), single(body.GetWorldTransform()), p.eye, color);
        } else {
            // Convex hulls (and kinematic meshes, near the eye only).
            const glm::vec3 r(is_triangle_mesh(body.GetShape()) ? p.static_radius : 1e6f);
            draw_triangles(pri, body.GetTransformedShape(), JPH::AABox(to_jolt(p.eye - r), to_jolt(p.eye + r)), color);
        }
        ++out.stats.priority_bodies;
    }
    for (const Impl::Character& c : w.characters) {
        if (!c.live) continue;
        const JPH::CharacterVirtual& ch = *c.ch;
        // Seen from inside (a first-person camera on the character), the capsule's lines
        // would cut through the middle of the view: only its footprint is drawn then.
        const glm::vec3 feet = to_glm(JPH::Vec3(ch.GetPosition()));
        const JPH::Shape* shape = ch.GetShape();
        const JPH::AABox bounds = shape->GetWorldSpaceBounds(
            single(ch.GetWorldTransform()) * JPH::Mat44::sTranslation(shape->GetCenterOfMass()), JPH::Vec3::sOne());
        if (bounds.Contains(to_jolt(p.eye))) {
            const float r = std::min(bounds.GetExtent().GetX(), bounds.GetExtent().GetZ());  // half extent
            world_circle(pri, feet + glm::vec3(0, 0.02f, 0), glm::vec3(0, 1, 0), r, debug_colors::kCharacter);
        } else {
            draw_primitive(pri, ch.GetShape(), single(ch.GetWorldTransform()), p.eye, debug_colors::kCharacter);
        }
        ++out.stats.priority_bodies;
        for (const JPH::CharacterContact& k : ch.GetActiveContacts()) {
            if (!k.mHadCollision || k.mIsSensorB) continue;
            const glm::vec3 at = to_glm(JPH::Vec3(k.mPosition));
            cross_marker(pri, at, 0.04f, debug_colors::kContact);
            arrow(pri, at, to_glm(k.mContactNormal), 0.2f, debug_colors::kContact);
            ++out.stats.contacts;
        }
        if (ch.IsSupported()) {
            arrow(pri, to_glm(JPH::Vec3(ch.GetGroundPosition())), to_glm(ch.GetGroundNormal()), 0.6f,
                  debug_colors::kGroundNormal);
        }
    }
    for (const RecentContact& rc : w.recent_contacts) {
        if (rc.step == 0 || w.steps < rc.step || w.steps - rc.step >= p.contact_steps) continue;
        const float age = static_cast<float>(w.steps - rc.step) / static_cast<float>(std::max(1u, p.contact_steps));
        const std::uint32_t color =
            debug_color_with_alpha(debug_colors::kContact, static_cast<std::uint8_t>(255.0f - 175.0f * age));
        cross_marker(pri, rc.point, 0.06f, color);
        arrow(pri, rc.point, rc.normal, 0.35f, color);
        ++out.stats.contacts;
    }
    out.stats.priority_lines = pri.size();

    // 2. Static bodies near the eye, within what the priority lines leave.
    const std::uint32_t reserved = std::min<std::uint64_t>(out.max_lines, std::uint64_t{pri.size()} + p.reserve_lines);
    const std::uint32_t static_limit = out.max_lines - reserved;
    const std::uint32_t start = out.size();
    {
        DebugLineList& o = out;
        const std::uint32_t saved_max = o.max_lines;
        o.max_lines = std::min(saved_max, start + static_limit);
        // Primitives and convex hulls: whole, within the radius (few lines each).
        const JPH::AABox near(to_jolt(p.eye - glm::vec3(p.static_radius)), to_jolt(p.eye + glm::vec3(p.static_radius)));
        bool has_meshes = false;
        for (const JPH::BodyID& id : dd.static_bodies) {
            JPH::BodyLockRead lock(locks, id);
            if (!lock.Succeeded()) continue;
            const JPH::Body& body = lock.GetBody();
            if (is_triangle_mesh(body.GetShape())) {
                has_meshes = true;
                continue;
            }
            if (!body.GetWorldSpaceBounds().Overlaps(near)) continue;
            if (is_primitive(body.GetShape())) {
                draw_primitive(o, body.GetShape(), single(body.GetWorldTransform()), p.eye, debug_colors::kStatic);
            } else {
                draw_triangles(o, body.GetTransformedShape(), near, debug_colors::kStaticSteep);
            }
        }
        // Triangle meshes: the nearest triangles in view.
        if (has_meshes) {
            const int cache_work = update_mesh_cache(w, dd.mesh, p);
            // A frame that gathered (or sorted) the cache selects less (or nothing new).
            const std::uint32_t visits = cache_work == 0 ? kVisitsPerFrame : cache_work == 1 ? kVisitsPerFrame / 2 : 0u;
            static_mesh_lines(dd, p, o.max_lines, visits, o);
        }
        o.max_lines = saved_max;
        o.truncated = false;  // the static part is a selection within its budget, not a loss
    }
    out.stats.static_lines = out.size() - start;

    // 3. The priority lines last: drawn on top.
    const std::size_t room = out.max_lines > out.size() ? out.max_lines - out.size() : 0;
    const std::size_t n = std::min<std::size_t>(room, pri.lines.size());
    out.lines.insert(out.lines.end(), pri.lines.begin(), pri.lines.begin() + static_cast<std::ptrdiff_t>(n));
    if (n < pri.lines.size() || pri.truncated) out.truncated = true;
}

PhysicsStats PhysicsWorld::stats() const {
    PhysicsStats s;
    if (!impl_) return s;
    s.bodies = impl_->system.GetNumBodies();
    s.active_bodies = impl_->system.GetNumActiveBodies(JPH::EBodyType::RigidBody);
    for (const auto& c : impl_->characters) s.characters += c.live ? 1u : 0u;
    s.steps = impl_->steps;
    s.events_dropped = impl_->events_dropped;
    return s;
}

}  // namespace engine
