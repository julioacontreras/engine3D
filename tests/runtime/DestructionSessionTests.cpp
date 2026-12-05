// Destruction (Phase 11) at run time: the session's SceneDestruction precomputes the pieces of
// destructible entities while the scene loads, a heavy ball dropped on a box breaks it by contact, a
// scripted fracture() shows every piece, the pieces come to rest, expire and go back to the pool,
// and restore() brings the intact model back without creating entities.
//
// The scene is built in code with the same steps GameSession runs (prepare, activate, ScenePhysics
// init, start, then fixed steps and updates): the scene file's "destructible" component is parsed by
// another branch (tooling). The GameSession wiring itself is checked by the last test.

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "TempGameFolder.h"
#include "assets/AssetManager.h"
#include "assets/GltfLoader.h"
#include "physics/ScenePhysics.h"
#include "runtime/GameSession.h"
#include "runtime/SceneDestruction.h"
#include "scene/Scene.h"

using namespace engine;

namespace {

constexpr float kStep = 1.0f / 60.0f;

std::string base64(const std::vector<std::uint8_t>& bytes) {
    static const char* table = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    for (std::size_t i = 0; i < bytes.size(); i += 3) {
        const std::uint32_t n = (bytes[i] << 16) | ((i + 1 < bytes.size() ? bytes[i + 1] : 0) << 8) |
                                (i + 2 < bytes.size() ? bytes[i + 2] : 0);
        out += table[(n >> 18) & 63];
        out += table[(n >> 12) & 63];
        out += i + 1 < bytes.size() ? table[(n >> 6) & 63] : '=';
        out += i + 2 < bytes.size() ? table[n & 63] : '=';
    }
    return out;
}

// A 1 m cube centred on the origin: 8 shared corners, 12 triangles wound outwards.
std::string box_gltf() {
    std::array<glm::vec3, 8> p{};
    for (int i = 0; i < 8; ++i) p[i] = glm::vec3(i & 1 ? 0.5f : -0.5f, i & 2 ? 0.5f : -0.5f, i & 4 ? 0.5f : -0.5f);
    const std::uint16_t quads[6][4] = {{0, 2, 6, 4}, {1, 5, 7, 3}, {0, 4, 5, 1}, {2, 3, 7, 6}, {0, 1, 3, 2}, {4, 6, 7, 5}};
    std::vector<std::uint16_t> idx;
    for (const auto& q : quads) {
        for (const auto& t : {std::array<std::uint16_t, 3>{q[0], q[1], q[2]}, std::array<std::uint16_t, 3>{q[0], q[2], q[3]}}) {
            std::array<std::uint16_t, 3> tri = t;
            const glm::vec3 n = glm::cross(p[tri[1]] - p[tri[0]], p[tri[2]] - p[tri[0]]);
            if (glm::dot(n, p[tri[0]] + p[tri[1]] + p[tri[2]]) < 0.0f) std::swap(tri[1], tri[2]);
            idx.insert(idx.end(), tri.begin(), tri.end());
        }
    }
    std::vector<std::uint8_t> bytes(8 * 12 + idx.size() * 2);
    std::memcpy(bytes.data(), p.data(), 8 * 12);
    std::memcpy(bytes.data() + 96, idx.data(), idx.size() * 2);
    return R"({ "asset": { "version": "2.0" }, "scene": 0, "scenes": [ { "nodes": [0] } ],
      "nodes": [ { "mesh": 0 } ], "meshes": [ { "primitives": [ { "attributes": { "POSITION": 0 }, "indices": 1 } ] } ],
      "accessors": [
        { "bufferView": 0, "componentType": 5126, "count": 8, "type": "VEC3", "min": [-0.5, -0.5, -0.5], "max": [0.5, 0.5, 0.5] },
        { "bufferView": 1, "componentType": 5123, "count": 36, "type": "SCALAR" } ],
      "bufferViews": [ { "buffer": 0, "byteOffset": 0, "byteLength": 96 }, { "buffer": 0, "byteOffset": 96, "byteLength": 72 } ],
      "buffers": [ { "byteLength": 168, "uri": "data:application/octet-stream;base64,)" +
           base64(bytes) + R"(" } ] })";
}

struct World {
    test::TempGameFolder game;
    AssetManager assets;
    Scene scene;
    ScenePhysics physics;
    SceneDestruction destruction;
    entt::entity floor{}, crate{}, ball{}, wall{};

    entt::entity add_box(const char* id, glm::vec3 at, std::uint32_t chunks, float strength) {
        const entt::entity e = scene.create_entity(id);
        scene.registry().get<Transform>(e).set_position(at);
        MeshRenderer m;
        m.model = "assets/box.gltf";
        std::string error;
        m.handle = assets.acquire_model(m.model, error);
        scene.registry().emplace<MeshRenderer>(e, m);
        Collider c;
        c.shape = ColliderShape::Box;
        c.size = glm::vec3(1.0f);
        scene.registry().emplace<Collider>(e, c);
        Destructible d;
        d.desc.chunks = chunks;
        d.desc.seed = 3;
        d.desc.strength = strength;
        d.desc.debris_lifetime = 1.0f;
        scene.registry().emplace<Destructible>(e, d);
        return e;
    }

    explicit World(bool release_source = false) {
        game.write("assets/box.gltf", box_gltf());
        assets.set_game_folder(game.path());
        auto& reg = scene.registry();
        floor = scene.create_entity("floor");
        reg.get<Transform>(floor).set_position({0.0f, -0.5f, 0.0f});
        Collider fc;
        fc.shape = ColliderShape::Box;
        fc.size = glm::vec3(40.0f, 1.0f, 40.0f);
        reg.emplace<Collider>(floor, fc);
        crate = add_box("crate", {0.0f, 0.5f, 0.0f}, 12, 20.0f);
        wall = add_box("wall", {6.0f, 0.5f, 0.0f}, 32, 0.0f);  // only scripts break it
        ball = scene.create_entity("ball");
        reg.get<Transform>(ball).set_position({0.1f, 4.0f, 0.05f});
        RigidBody rb;
        rb.type = RigidBodyType::Dynamic;
        rb.mass = 50.0f;
        reg.emplace<RigidBody>(ball, rb);
        Collider bc;
        bc.shape = ColliderShape::Sphere;
        bc.radius = 0.3f;
        reg.emplace<Collider>(ball, bc);
        assets.wait_all();
        // The source was uploaded for an earlier scene: its decoded data is gone, the build reads the file.
        if (release_source) assets.release_cpu_data(reg.get<MeshRenderer>(crate).handle.index);
        // GameSession: prepare until ready, swap, physics, start.
        while (!destruction.prepare(scene, assets, nullptr)) destruction.wait();
        assets.wait_all();  // the generated models are finished like loads
        destruction.activate(assets);
        scene.update_transforms();
        physics.init(scene, nullptr, &assets, nullptr);
        destruction.start(scene, physics);
    }
    ~World() { destruction.shutdown(assets); }

    void step(int n = 1) {
        for (int i = 0; i < n; ++i) {
            physics.fixed_step(kStep);
            destruction.fixed_step(kStep);
            physics.interpolate(1.0f);
            destruction.update(kStep);
            scene.update_transforms();
        }
    }
};

}  // namespace

TEST_CASE("Destruction: pieces precomputed at load, pooled, with a generated model", "[destruction][session]") {
    World w;
    const std::vector<entt::entity> pieces = w.destruction.pieces_of(w.crate);
    REQUIRE(pieces.size() == 12);
    CHECK(w.destruction.pieces_of(w.wall).size() == 32);
    const MeshRenderer& pm = w.scene.registry().get<MeshRenderer>(pieces[0]);
    CHECK_FALSE(pm.visible);
    const AssetSlot* slot = w.assets.model(pm.handle);
    REQUIRE(slot != nullptr);
    CHECK(slot->generated);
    REQUIRE(slot->model != nullptr);
    CHECK(slot->model->meshes.size() == 12);
    CHECK(slot->model->materials.size() == 2);  // the box's default material + the interior
    CHECK_FALSE(slot->model->texture_model.valid());  // the box has no textures to share
    // Mesh i is drawn around its pivot, where the piece's body sits.
    const glm::vec3 pivot(slot->model->meshes[0].node_world[3]);
    CHECK(glm::length(w.scene.registry().get<Transform>(pieces[0]).position() - (glm::vec3(0.0f, 0.5f, 0.0f) + pivot)) <
          1e-4f);
    // Pooled bodies are out of the world: a ray through the crate hits the crate itself.
    SceneRayHit hit;
    REQUIRE(w.physics.raycast({0.0f, 3.0f, 0.0f}, {0.0f, -1.0f, 0.0f}, 10.0f, kPhysicsAllLayers, entt::null, hit));
    CHECK(hit.entity == w.crate);
    CHECK_FALSE(w.destruction.is_fractured(w.crate));
    CHECK(w.destruction.chunk_count(w.crate) == 0);
}

TEST_CASE("Destruction: a heavy ball breaks a box by contact; pieces rest, expire; restore", "[destruction][session]") {
    World w;
    const std::size_t entities = w.scene.entity_count();
    int frames = 0;
    while (!w.destruction.is_fractured(w.crate) && frames < 120) {
        w.step();
        ++frames;
    }
    INFO("frames until the fracture: " << frames);
    REQUIRE(w.destruction.is_fractured(w.crate));
    CHECK(w.scene.registry().get<Destructible>(w.crate).fractured);
    CHECK(w.destruction.chunk_count(w.crate) == 12);
    CHECK_FALSE(w.scene.registry().get<MeshRenderer>(w.crate).visible);
    CHECK_FALSE(w.destruction.is_fractured(w.wall));
    // The ball goes on through the pieces instead of bouncing off a box that is gone.
    w.step(30);
    CHECK(w.scene.registry().get<Transform>(w.ball).position().y < 0.9f);
    for (entt::entity p : w.destruction.pieces_of(w.crate)) CHECK(w.scene.registry().get<MeshRenderer>(p).visible);

    // Pieces sleep, live 1 s, shrink for 0.5 s and return to the pool.
    int t = 0;
    while (w.destruction.chunk_count(w.crate) > 0 && t < 60 * 30) {
        w.step();
        ++t;
    }
    INFO("frames until every piece expired: " << t);
    CHECK(w.destruction.chunk_count(w.crate) == 0);
    CHECK(w.destruction.is_fractured(w.crate));  // still broken, nothing left
    for (entt::entity p : w.destruction.pieces_of(w.crate)) CHECK_FALSE(w.scene.registry().get<MeshRenderer>(p).visible);

    REQUIRE(w.destruction.restore(w.crate));
    CHECK_FALSE(w.destruction.is_fractured(w.crate));
    CHECK(w.scene.registry().get<MeshRenderer>(w.crate).visible);
    CHECK(w.physics.world().body_in_world(w.physics.find(w.crate)->body));
    CHECK(w.scene.entity_count() == entities);
    CHECK_FALSE(w.destruction.restore(w.crate));  // nothing to restore
}

TEST_CASE("Destruction: scripted fracture into 32 pieces, cost, refracture from the pool", "[destruction][session]") {
    World w;
    w.step(2);
    const std::size_t entities = w.scene.entity_count();
    const std::uint64_t gen = w.destruction.generation();
    CHECK_FALSE(w.destruction.fracture(w.floor, {0, 0, 0}, {0, 0, 0}));  // not destructible
    REQUIRE(w.destruction.fracture(w.wall, {5.5f, 0.6f, 0.0f}, {300.0f, 0.0f, 0.0f}));
    const double first_ms = w.destruction.stats().last_fracture_ms;
    CHECK(w.destruction.chunk_count(w.wall) == 32);
    CHECK(w.destruction.generation() != gen);
    CHECK_FALSE(w.destruction.fracture(w.wall, {}, {}));  // already broken
    // Not hit by queries any more; its body is out of the world.
    CHECK_FALSE(w.physics.world().body_in_world(w.physics.find(w.wall)->body));
    w.step(20);
    // The push moved the pieces along +x on average.
    glm::vec3 mean(0.0f);
    for (entt::entity p : w.destruction.pieces_of(w.wall)) mean += w.scene.registry().get<Transform>(p).position();
    mean /= 32.0f;
    CHECK(mean.x > 6.05f);

    // Restore before the pieces expire, then break it again: same pool, no new entity.
    REQUIRE(w.destruction.restore(w.wall));
    CHECK(w.destruction.chunk_count(w.wall) == 0);
    w.step(2);
    double best_ms = first_ms;
    for (int i = 0; i < 5; ++i) {
        REQUIRE(w.destruction.fracture(w.wall, {6.0f, 1.0f, 0.0f}, {0.0f, -50.0f, 0.0f}));
        best_ms = std::min(best_ms, w.destruction.stats().last_fracture_ms);
        CHECK(w.destruction.chunk_count(w.wall) == 32);
        w.step(3);
        REQUIRE(w.destruction.restore(w.wall));
        w.step(1);
    }
    CHECK(w.scene.entity_count() == entities);
    std::printf("[destruction] fracture into 32 pieces on the main thread: first %.3f ms, best %.3f ms, max %.3f ms\n",
                first_ms, best_ms, w.destruction.stats().max_fracture_ms);
#ifdef NDEBUG
    CHECK(w.destruction.stats().max_fracture_ms < 1.0);
#endif
}

TEST_CASE("Destruction: the session wires its destruction system", "[destruction][session]") {
    test::TempGameFolder game;
    game.write("scenes/main.json", R"({ "entities": [ { "id": "a", "transform": { "position": [0, 0, 0] } } ] })");
    GameSessionDesc d;
    d.game_folder = game.path();
    d.start_scene = "scenes/main.json";
    d.hot_reload = false;
    GameSession session;
    REQUIRE(session.init(d));
    session.apply_pending();
    REQUIRE(session.has_started());
    session.fixed_update(kStep);
    session.update(kStep, 1.0);
    CHECK(session.destruction().stats().instances == 0);
    CHECK_FALSE(session.destruction().fracture(session.scene().find("a"), {}, {}));
}

TEST_CASE("Destruction: a source whose CPU data was released is read again", "[destruction][session]") {
    World w(true);
    REQUIRE(w.destruction.pieces_of(w.crate).size() == 12);
    REQUIRE(w.destruction.fracture(w.crate, {0.0f, 1.0f, 0.0f}, {0.0f, -10.0f, 0.0f}));
    CHECK(w.destruction.chunk_count(w.crate) == 12);
}
