// Mesh-surface emission sampling (rendering/ParticleMesh.h) and the per-frame collider export
// for particle collision "shapes" (rendering/ParticleEffect.h select_colliders,
// runtime/EffectColliders.h). CPU only.

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cstdint>
#include <random>
#include <vector>

#include "AllocationCounter.h"
#include "assets/GltfLoader.h"
#include "ecs/Components.h"
#include "ecs/TransformSystem.h"
#include "physics/ScenePhysics.h"
#include "rendering/ParticleEffect.h"
#include "rendering/ParticleMesh.h"
#include "runtime/EffectColliders.h"
#include "scene/Scene.h"

using namespace engine;
using Catch::Approx;

namespace {

MeshVertex vertex(float x, float y, float z) {
    MeshVertex v{};
    v.position = {x, y, z};
    return v;
}

// Mesh 0: two triangles of areas 1 and 3 plus a degenerate one. Mesh 1: one triangle of area 2.
ModelData test_model() {
    ModelData m;
    m.vertices = {vertex(0, 0, 0), vertex(2, 0, 0), vertex(0, 1, 0),                    // area 1
                  vertex(0, 0, 1), vertex(3, 0, 1), vertex(0, 2, 1),                    // area 3
                  vertex(5, 5, 5), vertex(5, 5, 5), vertex(6, 6, 6),                    // degenerate
                  vertex(0, 0, 3), vertex(2, 0, 3), vertex(0, 2, 3)};                   // area 2
    m.indices = {9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7, 8};
    ModelPrimitive mesh1;  // listed first: the table still puts mesh 0 first
    mesh1.first_index = 0;
    mesh1.index_count = 3;
    mesh1.mesh = 1;
    ModelPrimitive mesh0;
    mesh0.first_index = 3;
    mesh0.index_count = 9;
    mesh0.mesh = 0;
    m.primitives = {mesh1, mesh0};
    return m;
}

}  // namespace

TEST_CASE("Particle mesh emission: the table groups triangles by mesh with running areas", "[particles][mesh]") {
    const fx::EmissionTable t = fx::build_emission_table(test_model());
    REQUIRE(t.triangles.size() == 4);
    REQUIRE(t.mesh_ranges.size() == 2);
    CHECK(t.mesh_ranges[0] == glm::uvec2(0, 3));
    CHECK(t.mesh_ranges[1] == glm::uvec2(3, 1));
    CHECK(t.triangles[0].cdf == Approx(1.0f));
    CHECK(t.triangles[1].cdf == Approx(4.0f));
    CHECK(t.triangles[2].cdf == Approx(4.0f));  // degenerate: no area
    CHECK(t.triangles[3].cdf == Approx(6.0f));
    CHECK(t.total_area == Approx(6.0f));
    CHECK(t.triangles[3].i0 == 9);
}

TEST_CASE("Particle mesh emission: triangles are picked in proportion to their area", "[particles][mesh]") {
    const fx::EmissionTable t = fx::build_emission_table(test_model());
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::array<int, 4> hits{};
    constexpr int kSamples = 200000;
    for (int i = 0; i < kSamples; ++i) {
        ++hits[fx::sample_emission_triangle(t.triangles, 0, 3, u01(rng))];
    }
    CHECK(static_cast<double>(hits[0]) / kSamples == Approx(0.25).margin(0.005));
    CHECK(static_cast<double>(hits[1]) / kSamples == Approx(0.75).margin(0.005));
    CHECK(hits[2] == 0);  // degenerate triangles are never picked
    CHECK(hits[3] == 0);  // outside the range (mesh 1)
    // A range of its own: mesh 1 only picks its triangle, at u = 0 and near 1 as well.
    for (float u : {0.0f, 0.5f, 0.999999f}) CHECK(fx::sample_emission_triangle(t.triangles, 3, 1, u) == 3);
    CHECK(fx::sample_emission_triangle(t.triangles, 0, 3, 0.0f) == 0);
    CHECK(fx::sample_emission_triangle(t.triangles, 0, 3, 1.0f) == 1);  // never the trailing degenerate one
}

TEST_CASE("Particle mesh emission: points are uniform inside a triangle", "[particles][mesh]") {
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    glm::dvec3 mean(0.0);
    int corner = 0;  // the sub-triangle at vertex 0 (b0 > 0.5) is a quarter of the area
    constexpr int kSamples = 200000;
    for (int i = 0; i < kSamples; ++i) {
        const glm::vec3 b = fx::sample_barycentric(u01(rng), u01(rng));
        REQUIRE(b.x >= -1e-6f);
        REQUIRE(b.y >= -1e-6f);
        REQUIRE(b.z >= -1e-6f);
        REQUIRE(b.x + b.y + b.z == Approx(1.0f).margin(1e-5));
        mean += glm::dvec3(b);
        if (b.x > 0.5f) ++corner;
    }
    mean /= kSamples;
    CHECK(mean.x == Approx(1.0 / 3.0).margin(0.003));
    CHECK(mean.y == Approx(1.0 / 3.0).margin(0.003));
    CHECK(mean.z == Approx(1.0 / 3.0).margin(0.003));
    CHECK(static_cast<double>(corner) / kSamples == Approx(0.25).margin(0.005));
}

TEST_CASE("Particle collision shapes: the nearest shapes within the radius fill the budget", "[particles][colliders]") {
    std::vector<fx::ColliderShape> candidates(200);
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        candidates[i].position = glm::vec3(static_cast<float>(i), 0.0f, 0.0f);  // i metres away
        candidates[i].bound = 0.5f;
    }
    std::array<fx::ColliderShape, fx::kMaxColliderShapes> out{};
    const std::uint64_t before = test::allocation_count();
    const std::size_t n =
        fx::select_colliders(candidates.data(), candidates.size(), glm::vec3(0.0f), 1000.0f, out.size(), out.data());
    CHECK(test::allocation_count() - before == 0);
    REQUIRE(n == fx::kMaxColliderShapes);
    for (std::size_t i = 0; i < n; ++i) CHECK(out[i].position.x == Approx(static_cast<float>(i)));  // nearest first

    // Fewer within the radius than the budget: only those (distance to the bounding sphere).
    for (std::size_t i = 0; i < candidates.size(); ++i) candidates[i].position = glm::vec3(static_cast<float>(i), 0.0f, 0.0f);
    const std::size_t near = fx::select_colliders(candidates.data(), candidates.size(), glm::vec3(0.0f), 10.0f, out.size(), out.data());
    CHECK(near == 11);  // i - 0.5 <= 10
}

TEST_CASE("Particle collision shapes: the session export keeps a fixed budget and does not allocate", "[particles][colliders]") {
    Scene scene;
    for (int i = 0; i < 150; ++i) {
        const entt::entity e = scene.create_entity();
        scene.registry().get<Transform>(e).set_local(glm::vec3(static_cast<float>(i), 0.0f, 0.0f), glm::quat(1, 0, 0, 0),
                                                     glm::vec3(2.0f));
        Collider c;
        c.shape = i % 3 == 0 ? ColliderShape::Box : (i % 3 == 1 ? ColliderShape::Sphere : ColliderShape::Capsule);
        c.size = glm::vec3(1.0f, 2.0f, 1.0f);
        c.radius = 0.25f;
        c.height = 2.0f;
        scene.registry().emplace<Collider>(e, c);
        scene.registry().emplace<PhysicsBody>(e);
    }
    {  // triggers and mesh colliders are not exported
        const entt::entity e = scene.create_entity();
        Collider trigger;
        trigger.is_trigger = true;
        scene.registry().emplace<Collider>(e, trigger);
        scene.registry().emplace<PhysicsBody>(e);
    }
    update_world_transforms(scene.registry());
    EffectColliders colliders;
    (void)colliders.fill(scene, nullptr, glm::vec3(0.0f), 1000.0f);  // first fill: views settle
    const std::uint64_t before = test::allocation_count();
    const auto shapes = colliders.fill(scene, nullptr, glm::vec3(0.0f), 1000.0f);
    CHECK(test::allocation_count() - before == 0);
    CHECK(colliders.candidates() == 150);
    REQUIRE(shapes.size() == fx::kMaxColliderShapes);
    for (const fx::ColliderShape& s : shapes) CHECK(s.position.x < 70.0f);  // the nearest 64 of 150
    CHECK(colliders.fill(scene, nullptr, glm::vec3(0.0f)).size() < fx::kMaxColliderShapes);  // default 60 m radius
    // Scale applies: box half extents, sphere radius x the largest scale, capsule radius and half segment.
    bool box = false, sphere = false, capsule = false;
    for (const fx::ColliderShape& s : shapes) {
        if (s.type == fx::ColliderType::Box) {
            box = true;
            CHECK(s.size == glm::vec3(1.0f, 2.0f, 1.0f));
        } else if (s.type == fx::ColliderType::Sphere) {
            sphere = true;
            CHECK(s.size.x == Approx(0.5f));
        } else {
            capsule = true;
            CHECK(s.size.x == Approx(0.5f));
            CHECK(s.size.y == Approx(1.5f));  // half height 2 minus the radius
        }
    }
    CHECK((box && sphere && capsule));
}
