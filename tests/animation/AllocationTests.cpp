// Checks that the per-frame animation path does not allocate. The test binary's global
// operator new / delete are replaced by versions that count calls (and forward to malloc /
// free); every other test is unaffected apart from the count.

#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <cstdlib>
#include <new>
#include <vector>

#include "AllocationCounter.h"
#include "TempGameFolder.h"
#include "animation/SceneAnimation.h"
#include "animation/TestRig.h"
#include "assets/AssetManager.h"
#include "core/JobSystem.h"
#include "scene/Scene.h"

namespace {
std::atomic<std::uint64_t> g_allocations{0};
}

std::uint64_t engine::test::allocation_count() { return g_allocations.load(std::memory_order_relaxed); }

void* operator new(std::size_t size) {
    g_allocations.fetch_add(1, std::memory_order_relaxed);
    if (void* p = std::malloc(size == 0 ? 1 : size)) return p;
    throw std::bad_alloc();
}
// GCC flags free() on memory from operator new, not seeing that this operator new is malloc.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
#endif
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

using namespace engine;

TEST_CASE("Animation evaluation does not allocate in steady state", "[animation][allocation]") {
    test::TempGameFolder game;
    test::write_test_rig(game);
    AssetManager assets;
    assets.set_game_folder(game.path());
    std::string error;
    const ModelHandle model = assets.acquire_model("assets/rig.gltf", error);
    REQUIRE(model.valid());

    Scene scene;
    for (int i = 0; i < 24; ++i) {
        const entt::entity e = scene.create_entity();
        MeshRenderer m;
        m.model = "assets/rig.gltf";
        m.handle = model;
        scene.registry().emplace<MeshRenderer>(e, m);
        Animator a;
        a.clip = i % 3 == 0 ? "Bend" : i % 3 == 1 ? "Step" : "Cubic";
        scene.registry().emplace<Animator>(e, std::move(a));
        if (i == 0) {  // a bone attachment on the first one
            const entt::entity child = scene.create_entity();
            scene.set_parent(child, e);
            scene.registry().emplace<BoneAttachment>(child).bone = "head";
        }
    }
    SceneAnimation animation;
    animation.start(scene, assets);
    anim::SkinningFrame frame;
    JobSystem jobs;
    REQUIRE(jobs.init({.worker_count = 4, .job_capacity = 64}));

    auto run_frame = [&](JobSystem* js, int n) {
        animation.update(scene, assets, 1.0f / 60.0f, js);
        // Cross-fades and events on the way.
        if (n % 20 == 0) {
            for (auto [e, a] : scene.registry().view<Animator>().each()) {
                (void)e;
                a.instance.play(static_cast<std::uint32_t>(n / 20 % 3), 0.25f, 1.0f, n % 40 == 0, true);
            }
        }
        for (auto [e, a] : scene.registry().view<Animator>().each()) {
            (void)e;
            a.instance.clear_events();
        }
        frame.clear();
        for (auto [e, a] : scene.registry().view<const Animator>().each()) {
            (void)e;
            SceneAnimation::append_skin(&a, frame);
        }
        scene.update_transforms();
    };
    for (int n = 0; n < 10; ++n) run_frame(nullptr, n);  // warm-up: buffers reach their size

    const std::uint64_t before = g_allocations.load();
    REQUIRE(before > 0);  // the counter is live: setting up the scene allocated
    {
        const std::uint64_t probe = g_allocations.load();
        // Direct operator new calls: a new-expression may be elided by the optimizer (GCC -O3
        // removes `delete new std::vector<int>(4)`), these may not.
        void* p = ::operator new(16);
        void* q = ::operator new(32);
        ::operator delete(q);
        ::operator delete(p);
        REQUIRE(g_allocations.load() - probe >= 2);
    }
    const std::uint64_t before_serial = g_allocations.load();
    for (int n = 10; n < 130; ++n) run_frame(nullptr, n);
    REQUIRE(g_allocations.load() - before_serial == 0);

    const std::uint64_t before_parallel = g_allocations.load();
    for (int n = 130; n < 250; ++n) run_frame(&jobs, n);
    REQUIRE(animation.evaluated_count() == 24);
    REQUIRE(g_allocations.load() - before_parallel == 0);
    jobs.shutdown();
}
