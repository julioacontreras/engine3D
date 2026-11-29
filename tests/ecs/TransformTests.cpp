#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <glm/gtc/matrix_transform.hpp>

#include "ecs/TransformSystem.h"
#include "scene/Scene.h"

using namespace engine;
using Catch::Approx;

namespace {

bool near(const glm::vec3& a, const glm::vec3& b, float eps = 1e-4f) { return glm::all(glm::lessThan(glm::abs(a - b), glm::vec3(eps))); }

glm::vec3 world_pos(Scene& s, entt::entity e) { return s.registry().get<Transform>(e).world_position(); }

}  // namespace

TEST_CASE("World matrix = parent world * local (translation, rotation, scale)", "[transform]") {
    Scene s;
    const auto parent = s.create_entity("parent");
    const auto child = s.create_entity("child");
    REQUIRE(s.set_parent(child, parent));
    auto& pt = s.registry().get<Transform>(parent);
    pt.set_position({10, 0, 0});
    pt.set_rotation(quat_from_euler_degrees({0, 90, 0}));  // yaw 90: local +X -> world -Z
    pt.set_scale(glm::vec3(2.0f));
    s.registry().get<Transform>(child).set_position({1, 0, 0});
    s.update_transforms();
    REQUIRE(near(world_pos(s, parent), {10, 0, 0}));
    REQUIRE(near(world_pos(s, child), {10, 0, -2}));
    const glm::mat4 expected = s.registry().get<Transform>(parent).world() *
                               s.registry().get<Transform>(child).local_matrix();
    const glm::mat4& w = s.registry().get<Transform>(child).world();
    for (int c = 0; c < 4; ++c) REQUIRE(near(glm::vec3(w[c]), glm::vec3(expected[c])));
}

TEST_CASE("Dirty propagation reaches every descendant and only moved subtrees", "[transform]") {
    Scene s;
    const auto a = s.create_entity("a");
    const auto b = s.create_entity("b");
    const auto c = s.create_entity("c");
    const auto other = s.create_entity("other");
    s.set_parent(b, a);
    s.set_parent(c, b);
    s.registry().get<Transform>(c).set_position({0, 0, 1});
    s.registry().get<Transform>(other).set_position({5, 5, 5});
    s.update_transforms();
    REQUIRE(near(world_pos(s, c), {0, 0, 1}));

    // Nothing moved: nothing is dirty, matrices unchanged, previous == current.
    s.update_transforms();
    for (auto e : {a, b, c, other}) {
        const auto& t = s.registry().get<Transform>(e);
        REQUIRE_FALSE(t.dirty());
        REQUIRE(t.world() == t.previous_world());
    }

    // Moving the root moves the grandchild; previous keeps last frame's matrix.
    s.registry().get<Transform>(a).set_position({0, 3, 0});
    REQUIRE(s.registry().get<Transform>(a).dirty());
    s.update_transforms();
    REQUIRE(near(world_pos(s, c), {0, 3, 1}));
    REQUIRE(near(glm::vec3(s.registry().get<Transform>(c).previous_world()[3]), {0, 0, 1}));
    REQUIRE(near(world_pos(s, other), {5, 5, 5}));

    // Next frame without motion: previous catches up (no stale motion vectors).
    s.update_transforms();
    REQUIRE(s.registry().get<Transform>(c).previous_world() == s.registry().get<Transform>(c).world());
}

TEST_CASE("A new entity has no motion on its first frame", "[transform]") {
    Scene s;
    s.update_transforms();
    const auto e = s.create_entity("late");
    s.registry().get<Transform>(e).set_position({1, 2, 3});
    s.update_transforms();
    const auto& t = s.registry().get<Transform>(e);
    REQUIRE(t.previous_world() == t.world());
}

TEST_CASE("Reparenting keeps the local transform and rejects cycles", "[transform]") {
    Scene s;
    const auto a = s.create_entity("a");
    const auto b = s.create_entity("b");
    const auto c = s.create_entity("c");
    REQUIRE(s.set_parent(b, a));
    REQUIRE(s.set_parent(c, b));
    std::string error;
    REQUIRE_FALSE(s.set_parent(a, c, &error));
    REQUIRE(error.find("cycle") != std::string::npos);
    REQUIRE_FALSE(s.set_parent(a, a));

    s.registry().get<Transform>(a).set_position({1, 0, 0});
    s.registry().get<Transform>(c).set_position({0, 1, 0});
    s.update_transforms();
    REQUIRE(near(world_pos(s, c), {1, 1, 0}));
    REQUIRE(s.set_parent(c, entt::null));  // to the top level: local becomes world
    s.update_transforms();
    REQUIRE(near(world_pos(s, c), {0, 1, 0}));
    REQUIRE(s.parent(c) == entt::null);
    REQUIRE(s.registry().get<Hierarchy>(b).first_child == entt::null);
}

TEST_CASE("Sibling lists stay consistent when children leave", "[transform]") {
    Scene s;
    const auto p = s.create_entity("p");
    const auto c1 = s.create_entity("c1");
    const auto c2 = s.create_entity("c2");
    const auto c3 = s.create_entity("c3");
    for (auto c : {c1, c2, c3}) s.set_parent(c, p);
    s.registry().get<Transform>(p).set_position({0, 1, 0});
    s.set_parent(c2, entt::null);  // middle child
    s.update_transforms();
    REQUIRE(near(world_pos(s, c1), {0, 1, 0}));
    REQUIRE(near(world_pos(s, c3), {0, 1, 0}));
    REQUIRE(near(world_pos(s, c2), {0, 0, 0}));
    REQUIRE(s.registry().get<Hierarchy>(c1).next_sibling == c3);
    REQUIRE(s.registry().get<Hierarchy>(c3).prev_sibling == c1);
}

TEST_CASE("Euler degrees round trip (yaw Y, pitch X, roll Z)", "[transform]") {
    for (const glm::vec3 e : {glm::vec3(0, 0, 0), glm::vec3(30, -45, 10), glm::vec3(-80, 170, -20), glm::vec3(0, 90, 0)}) {
        const glm::vec3 back = euler_degrees_from_quat(quat_from_euler_degrees(e));
        REQUIRE(near(back, e, 1e-2f));
    }
    // Yaw 90 turns the forward axis (-Z) to -X.
    const glm::vec3 fwd = quat_from_euler_degrees({0, 90, 0}) * glm::vec3(0, 0, -1);
    REQUIRE(near(fwd, {-1, 0, 0}));
    // Positive pitch looks up.
    const glm::vec3 up = quat_from_euler_degrees({30, 0, 0}) * glm::vec3(0, 0, -1);
    REQUIRE(up.y > 0.0f);
}

TEST_CASE("Destroy is deferred and takes the subtree", "[scene]") {
    Scene s;
    const auto a = s.create_entity("a");
    const auto b = s.create_entity("b");
    const auto keep = s.create_entity("keep");
    s.set_parent(b, a);
    s.destroy(a);
    REQUIRE(s.valid(a));  // still there until the flush
    REQUIRE_FALSE(s.alive(a));
    REQUIRE_FALSE(s.alive(b));
    std::vector<std::string> order;
    s.flush_destroyed([&](entt::entity e) { order.push_back(s.id_of(e)); });
    REQUIRE(order == std::vector<std::string>{"b", "a"});  // children first
    REQUIRE_FALSE(s.valid(a));
    REQUIRE(s.find("a") == entt::null);
    REQUIRE(s.find("keep") == keep);
    REQUIRE(s.entity_count() == 1);
    // The id is free again.
    REQUIRE(s.create_entity("a") != entt::null);
}

TEST_CASE("Ids are unique; generated ids skip used ones; lookup by name", "[scene]") {
    Scene s;
    REQUIRE(s.create_entity("entity_1") != entt::null);
    REQUIRE(s.create_entity("entity_1") == entt::null);
    const auto gen = s.create_entity();
    REQUIRE(s.id_of(gen) == "entity_2");
    s.registry().emplace<Name>(gen, "Player");
    REQUIRE(s.find_by_name("Player") == gen);
    REQUIRE(s.find_by_name("Nobody") == entt::null);
}
