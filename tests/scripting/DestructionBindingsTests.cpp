// Lua API for destruction (engine/scripting/bindings/Destruction.cpp) against a fake control.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <unistd.h>

#include <cstdio>

#include "TempGameFolder.h"
#include "ecs/TransformSystem.h"
#include "scene/Scene.h"
#include "scripting/ScriptHost.h"
#include "simulation/FractureDesc.h"

using namespace engine;
using Catch::Matchers::ContainsSubstring;

namespace {

struct FakeControl : fracture::DestructionControl {
    entt::entity last = entt::null;
    glm::vec3 point{-1.0f}, impulse{-1.0f};
    int fracture_calls = 0, restore_calls = 0;
    bool broken = false;

    bool fracture(entt::entity e, const glm::vec3& p, const glm::vec3& i) override {
        ++fracture_calls;
        last = e;
        point = p;
        impulse = i;
        if (broken) return false;
        broken = true;
        return true;
    }
    bool pending = false;
    bool is_fractured(entt::entity) const override { return broken; }
    bool is_pending(entt::entity) const override { return pending; }
    std::uint32_t chunk_count(entt::entity) const override { return broken ? 12u : 0u; }
    bool restore(entt::entity) override {
        ++restore_calls;
        const bool was = broken;
        broken = false;
        return was;
    }
};

struct Fixture {
    test::TempGameFolder game;
    std::unique_ptr<Scene> scene = std::make_unique<Scene>();
    ScriptTime time;
    ScriptHost host;
    FakeControl control;
    entt::entity wall = entt::null;

    explicit Fixture(bool with_control) {
        wall = scene->create_entity("wall");
        scene->registry().get<Transform>(wall).set_position({1.0f, 2.0f, 3.0f});
        ScriptContext ctx;
        ctx.game_folder = game.path();
        ctx.time = &time;
        ctx.destruction = with_control ? &control : nullptr;
        ctx.instruction_budget = 5'000'000;
        REQUIRE(host.init(*scene, std::move(ctx)));
    }
};

}  // namespace

TEST_CASE("destructible: fracture, state and restore from Lua", "[scripting][destruction]") {
    Fixture f(true);
    std::string error;
    INFO(error);
    REQUIRE(f.host.run_string(
        "local w = scene.find('wall')\n"
        "assert(not destructible.is_fractured(w) and destructible.chunk_count(w) == 0)\n"
        "assert(destructible.fracture(w, vec3(4, 5, 6), vec3(0, 1, 0)))\n"
        "assert(destructible.is_fractured(w) and destructible.chunk_count(w) == 12)\n"
        "assert(not destructible.fracture(w, vec3(0, 0, 0)))\n"
        "assert(destructible.restore(w))\n"
        "assert(not destructible.is_fractured(w))",
        "=test", &error));
    CHECK(f.control.fracture_calls == 2);
    CHECK(f.control.restore_calls == 1);
    CHECK(f.control.last == f.wall);
}

TEST_CASE("destructible: arguments reach the control", "[scripting][destruction]") {
    Fixture f(true);
    std::string error;
    REQUIRE(f.host.run_string("destructible.fracture(scene.find('wall'), vec3(4, 5, 6), vec3(0, 7, 0))", "=test", &error));
    CHECK(f.control.point == glm::vec3(4.0f, 5.0f, 6.0f));
    CHECK(f.control.impulse == glm::vec3(0.0f, 7.0f, 0.0f));
    f.control.broken = false;
    REQUIRE(f.host.run_string("destructible.fracture(scene.find('wall'), vec3(1, 1, 1))", "=test", &error));
    CHECK(f.control.impulse == glm::vec3(0.0f));
}

TEST_CASE("destructible: e:fracture defaults to the entity's position and no impulse", "[scripting][destruction]") {
    Fixture f(true);
    update_world_transforms(f.scene->registry());
    std::string error;
    REQUIRE(f.host.run_string("assert(scene.find('wall'):fracture())", "=test", &error));
    CHECK(f.control.point == glm::vec3(1.0f, 2.0f, 3.0f));
    CHECK(f.control.impulse == glm::vec3(0.0f));
    f.control.broken = false;
    REQUIRE(f.host.run_string("scene.find('wall'):fracture(vec3(9, 9, 9), vec3(0, 0, 5))", "=test", &error));
    CHECK(f.control.point == glm::vec3(9.0f));
    CHECK(f.control.impulse == glm::vec3(0.0f, 0.0f, 5.0f));
}

TEST_CASE("destructible: without a destruction system the calls raise a clear error", "[scripting][destruction]") {
    Fixture f(false);
    for (const char* code : {"destructible.fracture(scene.find('wall'), vec3(0, 0, 0))", "destructible.is_fractured(scene.find('wall'))",
                             "destructible.chunk_count(scene.find('wall'))", "destructible.restore(scene.find('wall'))",
                             "scene.find('wall'):fracture()"}) {
        std::string error;
        INFO(code);
        REQUIRE_FALSE(f.host.run_string(code, "=test", &error));
        CHECK_THAT(error, ContainsSubstring("the scene has no destruction system"));
    }
}

TEST_CASE("destructible: bad arguments and destroyed entities", "[scripting][destruction]") {
    Fixture f(true);
    std::string error;
    REQUIRE_FALSE(f.host.run_string("destructible.fracture(scene.find('wall'), vec3(0/0, 0, 0))", "=test", &error));
    CHECK_THAT(error, ContainsSubstring("finite"));
    REQUIRE_FALSE(f.host.run_string("destructible.fracture(scene.find('wall'), vec3(0, 0, 0), vec3(math.huge, 0, 0))", "=test", &error));
    CHECK_THAT(error, ContainsSubstring("impulse"));
    f.scene->destroy(f.wall);
    f.scene->flush_destroyed();
    REQUIRE_FALSE(f.host.run_string("destructible.is_fractured(nil)", "=test", &error));
    CHECK(f.control.fracture_calls == 0);
}

TEST_CASE("destructible: has_component knows the component", "[scripting][destruction]") {
    Fixture f(true);
    f.scene->registry().emplace<Destructible>(f.wall);
    std::string error;
    REQUIRE(f.host.run_string("assert(scene.find('wall'):has_component('destructible'))", "=test", &error));
}

TEST_CASE("destructible.available reports the destruction system", "[scripting][destruction]") {
    std::string error;
    {
        Fixture f(true);
        REQUIRE(f.host.run_string("assert(destructible.available() == true)", "=test", &error));
    }
    {
        Fixture f(false);
        REQUIRE(f.host.run_string("assert(destructible.available() == false)", "=test", &error));
    }
}

TEST_CASE("destructible: a failing binding under pcall prints nothing from sol2", "[scripting][destruction]") {
    Fixture f(false);
    std::fflush(stderr);
    const int saved = dup(fileno(stderr));
    std::FILE* tmp = std::tmpfile();
    REQUIRE(tmp != nullptr);
    dup2(fileno(tmp), fileno(stderr));
    std::string error;
    const bool ok = f.host.run_string(
        "local ok, msg = pcall(destructible.is_fractured, scene.find('wall'))\n"
        "assert(ok == false and msg:find('no destruction system'))",
        "=test", &error);
    std::fflush(stderr);
    dup2(saved, fileno(stderr));
    close(saved);
    std::rewind(tmp);
    std::string captured;
    char buf[256];
    while (std::size_t n = std::fread(buf, 1, sizeof buf, tmp)) captured.append(buf, n);
    std::fclose(tmp);
    INFO(error);
    REQUIRE(ok);
    CHECK_THAT(captured, !ContainsSubstring("exception occurred"));
}

TEST_CASE("destructible.is_pending reports a pending impact fracture", "[scripting][destruction]") {
    Fixture f(true);
    std::string error;
    INFO(error);
    REQUIRE(f.host.run_string("assert(destructible.is_pending(scene.find('wall')) == false)", "=test", &error));
    f.control.pending = true;
    REQUIRE(f.host.run_string("assert(destructible.is_pending(scene.find('wall')) == true)", "=test", &error));
    Fixture none(false);
    REQUIRE_FALSE(none.host.run_string("destructible.is_pending(scene.find('wall'))", "=test", &error));
    CHECK_THAT(error, ContainsSubstring("the scene has no destruction system"));
}
