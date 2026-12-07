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
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#include "TempGameFolder.h"
#include "assets/AssetManager.h"
#include "assets/GltfLoader.h"
#include "core/JobSystem.h"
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

    // `jobs`: the builds (and impact fractures) run on it. `setup` changes the scene before the
    // pools are made (impact_fracture, children, scale).
    explicit World(bool release_source = false, JobSystem* jobs = nullptr,
                   const std::function<void(World&)>& setup = {}) {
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
        if (setup) setup(*this);
        // GameSession: prepare until ready, swap, physics, start.
        while (!destruction.prepare(scene, assets, jobs)) destruction.wait();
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

// ---- Phase 11 leftovers: descendants, scale, impact fracture ----------------------------------------

namespace {

bool is_piece_of(const World& w, entt::entity owner, entt::entity e) {
    for (entt::entity p : w.destruction.pieces_of(owner)) {
        if (p == e) return true;
    }
    return false;
}

// What a downward ray at (x, z) from 5 m up hits first (entt::null for nothing).
entt::entity hit_down(World& w, float x, float z) {
    SceneRayHit hit;
    if (!w.physics.raycast({x, 5.0f, z}, {0.0f, -1.0f, 0.0f}, 20.0f, kPhysicsAllLayers, entt::null, hit)) return entt::null;
    return hit.entity;
}

// Steps until `e`'s impact fracture is no longer pending (the worker's cut takes real time).
int step_until_broken(World& w, entt::entity e, int max_steps = 4000) {
    int n = 0;
    while (w.destruction.impact_pending(e) && n < max_steps) {
        w.step();
        ++n;
        std::this_thread::sleep_for(std::chrono::microseconds(500));
    }
    return n;
}

// Pieces of `e` within `radius` of `point` (their transforms right after the break).
int pieces_near(const World& w, entt::entity e, const glm::vec3& point, float radius) {
    int n = 0;
    for (entt::entity p : w.destruction.pieces_of(e)) {
        if (!w.scene.registry().get<MeshRenderer>(p).visible) continue;
        if (glm::length(w.scene.registry().get<Transform>(p).position() - point) < radius) ++n;
    }
    return n;
}

}  // namespace

TEST_CASE("Destruction: non-destructible children disappear with their owner and come back", "[destruction][session]") {
    entt::entity lamp = entt::null, bulb = entt::null, plank = entt::null;
    World w(false, nullptr, [&](World& x) {
        auto& reg = x.scene.registry();
        // A lamp (drawn, with a static body) on the wall, a bulb under the lamp, and a destructible
        // plank on the wall that keeps its own behaviour (fracture_children is off).
        lamp = x.scene.create_entity("lamp");
        x.scene.set_parent(lamp, x.wall);
        reg.get<Transform>(lamp).set_position({0.0f, 1.0f, 0.0f});
        MeshRenderer m;
        m.model = "assets/box.gltf";
        std::string error;
        m.handle = x.assets.acquire_model(m.model, error);
        reg.emplace<MeshRenderer>(lamp, m);
        Collider c;
        c.shape = ColliderShape::Box;
        c.size = glm::vec3(0.2f);
        reg.emplace<Collider>(lamp, c);
        bulb = x.scene.create_entity("bulb");
        x.scene.set_parent(bulb, lamp);
        MeshRenderer hidden_bulb = m;
        hidden_bulb.visible = false;  // stays invisible after the restore
        reg.emplace<MeshRenderer>(bulb, hidden_bulb);
        plank = x.add_box("plank", {0.0f, 0.0f, 0.6f}, 4, 0.0f);
        x.scene.set_parent(plank, x.wall);
    });
    auto& reg = w.scene.registry();
    w.step(2);
    REQUIRE(w.physics.find(lamp) != nullptr);
    CHECK(w.physics.world().body_in_world(w.physics.find(lamp)->body));
    REQUIRE(w.destruction.fracture(w.wall, {6.0f, 0.5f, 0.0f}, {}));
    CHECK_FALSE(reg.get<MeshRenderer>(lamp).visible);
    CHECK_FALSE(reg.get<MeshRenderer>(bulb).visible);
    CHECK_FALSE(w.physics.world().body_in_world(w.physics.find(lamp)->body));
    CHECK(reg.get<MeshRenderer>(plank).visible);  // destructible: its own behaviour
    CHECK_FALSE(w.destruction.is_fractured(plank));

    REQUIRE(w.destruction.restore(w.wall));
    CHECK(reg.get<MeshRenderer>(lamp).visible);
    CHECK_FALSE(reg.get<MeshRenderer>(bulb).visible);  // as it was
    CHECK(w.physics.world().body_in_world(w.physics.find(lamp)->body));
}

TEST_CASE("Destruction: pieces take the owner's scale at the fracture (mesh and hull)", "[destruction][session]") {
    World w;
    auto& reg = w.scene.registry();
    // The wall (1 m box at x = 6) grows to 2 m after the scene started, raised so it clears the floor.
    reg.get<Transform>(w.wall).set_local({6.0f, 1.2f, 0.0f}, glm::quat(1.0f, 0.0f, 0.0f, 0.0f), glm::vec3(2.0f));
    w.step();
    REQUIRE(w.destruction.fracture(w.wall, {6.0f, 1.2f, 0.0f}, {}));
    for (entt::entity p : w.destruction.pieces_of(w.wall)) {
        CHECK(glm::length(reg.get<Transform>(p).scale() - glm::vec3(2.0f)) < 1e-4f);
    }
    // 0.8 m from the centre: inside the 2 m pieces' hulls, outside a 1 m one.
    const entt::entity hit = hit_down(w, 6.8f, 0.0f);
    CHECK(is_piece_of(w, w.wall, hit));

    // Back to 1 m: the hulls follow.
    REQUIRE(w.destruction.restore(w.wall));
    reg.get<Transform>(w.wall).set_local({6.0f, 0.5f, 0.0f}, glm::quat(1.0f, 0.0f, 0.0f, 0.0f), glm::vec3(1.0f));
    w.step();
    REQUIRE(w.destruction.fracture(w.wall, {6.0f, 0.5f, 0.0f}, {}));
    CHECK(w.physics.find(hit_down(w, 6.8f, 0.0f)) != nullptr);
    CHECK(hit_down(w, 6.8f, 0.0f) == w.floor);
    CHECK(is_piece_of(w, w.wall, hit_down(w, 6.0f, 0.0f)));
}

TEST_CASE("Destruction: impact fracture cuts the model again around the point, on a worker", "[destruction][session]") {
    JobSystem jobs;
    REQUIRE(jobs.init({2}));
    World w(false, &jobs, [](World& x) { x.scene.registry().get<Destructible>(x.wall).desc.impact_fracture = true; });
    auto& reg = w.scene.registry();
    w.destruction.set_impact_deadline(100000);  // this test waits for the run-time pieces
    w.step(2);
    const ModelHandle load_model = reg.get<MeshRenderer>(w.destruction.pieces_of(w.wall)[0]).handle;
    const glm::vec3 corner(6.45f, 0.95f, 0.45f);

    // Load-time pieces first (deadline 0: the fallback), to compare.
    w.destruction.set_impact_deadline(0);
    REQUIRE(w.destruction.fracture(w.wall, corner, {}));
    CHECK(w.destruction.impact_pending(w.wall));
    CHECK(w.destruction.is_pending(w.wall));
    w.step();
    REQUIRE(w.destruction.is_fractured(w.wall));
    CHECK(w.destruction.stats().impact_fallbacks == 1);
    CHECK(reg.get<MeshRenderer>(w.destruction.pieces_of(w.wall)[0]).handle == load_model);
    const int near_load = pieces_near(w, w.wall, corner, 0.45f);
    REQUIRE(w.destruction.restore(w.wall));
    w.destruction.wait();  // the abandoned cut
    w.step();

    w.destruction.set_impact_deadline(100000);
    const std::size_t entities = w.scene.entity_count();
    REQUIRE(w.destruction.fracture(w.wall, corner, {0.0f, 0.0f, -40.0f}));
    // Accepted, still whole: the intact wall stays and keeps its body until the pieces come.
    CHECK_FALSE(w.destruction.is_fractured(w.wall));
    CHECK(reg.get<MeshRenderer>(w.wall).visible);
    CHECK(w.physics.world().body_in_world(w.physics.find(w.wall)->body));
    CHECK_FALSE(w.destruction.fracture(w.wall, corner, {}));  // pending
    const int steps = step_until_broken(w, w.wall);
    INFO("steps until the run-time pieces: " << steps);
    REQUIRE(w.destruction.is_fractured(w.wall));
    CHECK(w.destruction.stats().impact_fractures == 1);
    CHECK_FALSE(reg.get<MeshRenderer>(w.wall).visible);
    const std::uint32_t count = w.destruction.chunk_count(w.wall);
    CHECK(count > 0);
    CHECK(count <= 32);
    const ModelHandle runtime_model = reg.get<MeshRenderer>(w.destruction.pieces_of(w.wall)[0]).handle;
    CHECK_FALSE(runtime_model == load_model);
    const AssetSlot* slot = w.assets.model(runtime_model);
    REQUIRE(slot != nullptr);
    CHECK(slot->generated);
    CHECK(slot->model->meshes.size() == count);
    // Sites cluster at the point: more (smaller) pieces there than the load-time cut has.
    const int near_impact = pieces_near(w, w.wall, corner, 0.45f);
    INFO("pieces near the corner: load time " << near_load << ", impact " << near_impact);
    CHECK(near_impact > near_load);
    CHECK(w.scene.entity_count() == entities);  // the pool's entities, re-pointed
    CHECK(w.destruction.take_upload_request());
    CHECK_FALSE(w.destruction.take_upload_request());  // once

    // Restore: the load-time model and hulls are back, the run-time model is released.
    w.step(5);
    REQUIRE(w.destruction.restore(w.wall));
    for (entt::entity p : w.destruction.pieces_of(w.wall)) CHECK(reg.get<MeshRenderer>(p).handle == load_model);
    CHECK(w.assets.slots()[runtime_model.index].references == 0);
    CHECK(w.destruction.take_upload_request());  // the renderer drops its copy
    w.step();
    // An ordinary break uses the load-time pieces again (32 of them).
    w.destruction.set_impact_deadline(0);
    REQUIRE(w.destruction.fracture(w.wall, {6.0f, 0.5f, 0.0f}, {}));
    w.step();
    CHECK(w.destruction.chunk_count(w.wall) == 32);
    w.destruction.wait();
}

TEST_CASE("Destruction: an impact fracture waits for the GPU upload, restore cancels it", "[destruction][session]") {
    JobSystem jobs;
    REQUIRE(jobs.init({2}));
    World w(false, &jobs, [](World& x) { x.scene.registry().get<Destructible>(x.crate).desc.impact_fracture = true; });
    w.destruction.set_wait_for_upload(true);
    w.destruction.set_impact_deadline(100000);
    w.step(2);
    const glm::vec3 point(0.3f, 0.9f, 0.3f);

    // Cancelled while pending: nothing of the crate changed.
    REQUIRE(w.destruction.fracture(w.crate, point, {}));
    REQUIRE(w.destruction.impact_pending(w.crate));
    REQUIRE(w.destruction.restore(w.crate));
    CHECK_FALSE(w.destruction.impact_pending(w.crate));
    CHECK_FALSE(w.destruction.is_fractured(w.crate));
    w.destruction.wait();
    w.step(3);
    CHECK_FALSE(w.destruction.is_fractured(w.crate));
    CHECK(w.scene.registry().get<MeshRenderer>(w.crate).visible);

    // Not on the GPU yet: still pending however long the cut is done.
    REQUIRE(w.destruction.fracture(w.crate, point, {}));
    w.destruction.wait();
    bool requested = false;
    for (int i = 0; i < 10; ++i) {
        w.step();
        requested = requested || w.destruction.take_upload_request();
    }
    CHECK(requested);  // the session would hand the renderer a models-only request now
    REQUIRE(w.destruction.impact_pending(w.crate));
    const ModelHandle model = w.scene.registry().get<MeshRenderer>(w.destruction.pieces_of(w.crate)[0]).handle;
    CHECK_FALSE(w.assets.model_uploaded(model));
    for (entt::entity p : w.destruction.pieces_of(w.crate)) CHECK_FALSE(w.scene.registry().get<MeshRenderer>(p).visible);
    // The renderer reports it (GameSession::render_assets_uploaded): the next update breaks it.
    w.assets.mark_uploaded(model.index, w.assets.model(model)->version + 1);  // another version: no
    CHECK_FALSE(w.assets.model_uploaded(model));
    w.assets.mark_uploaded(model.index, w.assets.model(model)->version);
    CHECK(w.assets.model_uploaded(model));
    w.step();
    CHECK_FALSE(w.destruction.impact_pending(w.crate));
    CHECK(w.destruction.is_fractured(w.crate));
    CHECK(w.destruction.stats().impact_fractures == 1);
}

TEST_CASE("Destruction: without workers an impact fracture breaks at once into the load-time pieces",
          "[destruction][session]") {
    World w(false, nullptr, [](World& x) { x.scene.registry().get<Destructible>(x.wall).desc.impact_fracture = true; });
    w.step();
    REQUIRE(w.destruction.fracture(w.wall, {6.0f, 0.5f, 0.0f}, {}));
    CHECK_FALSE(w.destruction.impact_pending(w.wall));
    CHECK(w.destruction.chunk_count(w.wall) == 32);
}

TEST_CASE("Destruction: the session uploads run-time pieces as a models-only request", "[destruction][session]") {
    test::TempGameFolder game;
    game.write("assets/box.gltf", box_gltf());
    game.write("scenes/main.json", R"({ "format_version": 1, "entities": [
        { "id": "wall", "transform": { "position": [0, 0.5, 0] }, "mesh_renderer": { "model": "assets/box.gltf" },
          "rigid_body": { "type": "static" }, "collider": { "shape": "box", "size": [1, 1, 1] },
          "destructible": { "chunks": 16, "impact_fracture": true } } ] })");
    JobSystem jobs;
    REQUIRE(jobs.init({2}));
    GameSessionDesc d;
    d.game_folder = game.path();
    d.start_scene = "scenes/main.json";
    d.hot_reload = false;
    d.jobs = &jobs;
    d.swap_after_upload = true;  // as the Application: impact fractures wait for the GPU
    GameSession session;
    REQUIRE(session.init(d));
    std::vector<SceneRenderAssets> requests;
    auto frame = [&](const std::function<bool(std::uint32_t, std::uint64_t)>& resident) {
        jobs.run_main_thread_tasks();
        if (session.apply_pending()) {
            requests.push_back(session.render_assets());
            session.render_assets_uploaded(resident);
        }
        if (session.has_started()) {
            session.fixed_update(kStep);
            session.update(kStep, 1.0);
        }
    };
    for (int i = 0; i < 2000 && !session.has_started(); ++i) {
        frame({});
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    REQUIRE(session.has_started());
    REQUIRE_FALSE(requests.empty());
    CHECK_FALSE(requests.back().models_only);
    CHECK(requests.back().reserve_batches >= 16u);  // room for the run-time model
    CHECK(requests.back().reserve_objects == 16u);
    const std::size_t first = requests.size();

    SceneDestruction& dest = session.destruction();
    dest.set_impact_deadline(100000);
    const entt::entity wall = session.scene().find("wall");
    REQUIRE(dest.fracture(wall, {0.4f, 0.9f, 0.4f}, {}));
    REQUIRE(dest.is_pending(wall));
    // A renderer that has not got it yet: no swap.
    for (int i = 0; i < 2000 && requests.size() == first; ++i) {
        frame([](std::uint32_t, std::uint64_t) { return false; });
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    REQUIRE(requests.size() > first);
    CHECK(requests.back().models_only);
    CHECK(requests.back().models.size() == 3);  // the box, the load-time pieces, the run-time pieces
    for (int i = 0; i < 5; ++i) frame({});
    CHECK(dest.is_pending(wall));
    // Re-reported as resident (the next request's upload): the wall breaks.
    REQUIRE(dest.restore(wall));
    REQUIRE(dest.fracture(wall, {0.4f, 0.9f, 0.4f}, {}));
    for (int i = 0; i < 2000 && dest.is_pending(wall); ++i) {
        frame({});
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    CHECK(dest.is_fractured(wall));
    CHECK(dest.stats().impact_fractures == 1);
    CHECK(requests.back().models_only);
    dest.wait();
}
