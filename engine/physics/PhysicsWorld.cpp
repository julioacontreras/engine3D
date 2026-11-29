#include "physics/PhysicsWorld.h"

#include <algorithm>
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
#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/RotatedTranslatedShape.h>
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
    ~EngineJobs() override = default;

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
        jobs_.submit(
            [job] {
                job->Execute();
                job->Release();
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
            add_event(e);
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
        impl_->bodies().RemoveBodies(ids.data(), static_cast<int>(ids.size()));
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
    const JPH::EActivation activation =
        d.type == RigidBodyType::Static ? JPH::EActivation::DontActivate : JPH::EActivation::Activate;
    impl_->bodies().AddBody(body->GetID(), activation);
    return BodyId{body->GetID().GetIndexAndSequenceNumber()};
}

void PhysicsWorld::destroy_body(BodyId id) {
    if (!valid(id)) return;
    const JPH::BodyID bid(id.value);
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

void PhysicsWorld::set_transform(BodyId id, const glm::vec3& position, const glm::quat& rotation) {
    if (!valid(id)) return;
    const JPH::BodyID bid(id.value);
    const bool is_static = impl_->bodies().GetMotionType(bid) == JPH::EMotionType::Static;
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

void PhysicsWorld::collect_debug_lines(DebugLineList& out, const glm::vec3& center, float radius) const {
    if (!impl_) return;
    const Impl& w = *impl_;
    w.system.GetBodies(w.scratch_bodies);
    const JPH::AABox around(to_jolt(center - glm::vec3(radius)), to_jolt(center + glm::vec3(radius)));
    constexpr int kBatch = 64;
    JPH::Float3 verts[kBatch * 3];
    for (const JPH::BodyID& id : w.scratch_bodies) {
        if (out.full()) {
            out.truncated = true;
            return;
        }
        JPH::BodyLockRead lock(w.system.GetBodyLockInterface(), id);
        if (!lock.Succeeded()) continue;
        const JPH::Body& body = lock.GetBody();
        std::uint32_t color = debug_colors::kStatic;
        if ((body.GetUserData() & kInnerBodyFlag) != 0) {
            color = debug_colors::kCharacter;
        } else if (body.IsSensor()) {
            color = debug_colors::kTrigger;
        } else if (body.IsKinematic()) {
            color = debug_colors::kKinematic;
        } else if (body.IsDynamic()) {
            color = body.IsActive() ? debug_colors::kDynamic : debug_colors::kSleeping;
        }
        JPH::AABox box = body.GetWorldSpaceBounds();
        if (!box.Overlaps(around)) continue;
        box = box.Intersect(around);
        const JPH::TransformedShape ts = body.GetTransformedShape();
        JPH::Shape::GetTrianglesContext ctx;
        ts.GetTrianglesStart(ctx, box, JPH::RVec3::sZero());
        for (;;) {
            const int n = ts.GetTrianglesNext(ctx, kBatch, verts);
            if (n <= 0) break;
            for (int t = 0; t < n; ++t) {
                const glm::vec3 a(verts[t * 3].x, verts[t * 3].y, verts[t * 3].z);
                const glm::vec3 b(verts[t * 3 + 1].x, verts[t * 3 + 1].y, verts[t * 3 + 1].z);
                const glm::vec3 c(verts[t * 3 + 2].x, verts[t * 3 + 2].y, verts[t * 3 + 2].z);
                out.add(a, b, color);
                out.add(b, c, color);
                out.add(c, a, color);
            }
            if (out.full()) break;
        }
    }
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
