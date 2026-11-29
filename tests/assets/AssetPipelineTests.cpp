#include <catch2/catch_test_macros.hpp>

#include <chrono>
#include <filesystem>
#include <functional>
#include <memory>
#include <thread>

#include "TempGameFolder.h"
#include "assets/AssetManager.h"
#include "assets/EnvironmentImage.h"
#include "assets/GltfLoader.h"
#include "core/JobSystem.h"
#include "runtime/GameSession.h"

using namespace engine;

namespace {

// One triangle, buffer embedded as a data URI: loads in well under a millisecond.
constexpr const char* kTriangleGltf =
    R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0,"name":"Tri"}],)"
    R"("meshes":[{"name":"Tri","primitives":[{"attributes":{"POSITION":0},"indices":1}]}],)"
    R"("buffers":[{"byteLength":44,"uri":"data:application/octet-stream;base64,)"
    R"(AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAAAAABAAIAAAA="}],)"
    R"("bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":6}],)"
    R"("accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]},)"
    R"({"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"}]})";

void wait_until(const std::function<bool()>& done, const std::function<void()>& step) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (!done() && std::chrono::steady_clock::now() < deadline) {
        step();
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

}  // namespace

TEST_CASE("Models load on the job system, are shared, and are freed when unused", "[assets][pipeline]") {
    test::TempGameFolder game;
    game.write("assets/tri.gltf", kTriangleGltf);
    game.write("assets/bad.glb", "not a glTF");
    JobSystem jobs;
    jobs.init({.worker_count = 2});
    AssetManager am;
    am.set_game_folder(game.path());
    am.set_job_system(&jobs);

    std::string error;
    const ModelHandle a = am.acquire_model("assets/tri.gltf", error);
    const ModelHandle bad = am.acquire_model("assets/bad.glb", error);
    REQUIRE(a.valid());
    REQUIRE(bad.valid());
    REQUIRE(am.acquire_model("assets/./tri.gltf", error) == a);  // shared, not loaded twice
    REQUIRE(am.model(a)->references == 2);

    am.wait_all();
    const AssetSlot* slot = am.model(a);
    REQUIRE(slot->version == 1);
    REQUIRE(slot->model != nullptr);
    REQUIRE(slot->model->indices.size() == 3);
    REQUIRE(am.model(bad)->failed);
    REQUIRE(am.model(bad)->settled());
    const ModelHandle both[] = {a, bad};
    REQUIRE(am.settled(both, {}));
    REQUIRE(am.progress(both, {}) == 1.0f);
    REQUIRE(am.cpu_bytes() > 0);

    am.release_cpu_data(a.index);  // after the GPU upload
    REQUIRE(am.model(a)->model == nullptr);
    REQUIRE(am.model(a)->version == 1);  // still alive: the renderer keeps its copy

    // Hot reload: a new version, the old data stays usable meanwhile.
    REQUIRE(am.reload("assets/tri.gltf"));
    REQUIRE(am.model(a)->loading());
    REQUIRE(am.model(a)->settled());
    am.wait_all();
    REQUIRE(am.model(a)->version == 2);

    am.release_model(a);
    am.release_model(a);
    am.release_model(bad);
    am.collect_unused();
    REQUIRE(am.live_count() == 0);
    REQUIRE(am.model(a) == nullptr);
    REQUIRE(am.cpu_bytes() == 0);
}

TEST_CASE("Released decoded data is freed by a job, not by the caller", "[assets][pipeline]") {
    // Freeing hundreds of MB of decoded textures takes hundreds of milliseconds; the main
    // thread hands the last reference to a worker.
    test::TempGameFolder game;
    game.write("assets/tri.gltf", kTriangleGltf);
    JobSystem jobs;
    jobs.init({.worker_count = 2});
    AssetManager am;
    am.set_game_folder(game.path());
    am.set_job_system(&jobs);
    std::string error;
    const ModelHandle a = am.acquire_model("assets/tri.gltf", error);
    REQUIRE(a.valid());
    am.wait_all();
    std::weak_ptr<const ModelData> data = am.model(a)->model;
    REQUIRE_FALSE(data.expired());

    const std::uint64_t jobs_before = jobs.stats().jobs_run;
    am.release_cpu_data(a.index);
    REQUIRE(am.model(a)->model == nullptr);
    wait_until([&] { return data.expired() && jobs.stats().jobs_run > jobs_before; }, [] {});
    REQUIRE(data.expired());
    REQUIRE(jobs.stats().jobs_run > jobs_before);  // the free ran as a job

    // Without a job system the data is dropped right away.
    AssetManager inline_am;
    inline_am.set_game_folder(game.path());
    const ModelHandle b = inline_am.acquire_model("assets/tri.gltf", error);
    REQUIRE(b.valid());
    std::weak_ptr<const ModelData> inline_data = inline_am.model(b)->model;
    REQUIRE_FALSE(inline_data.expired());
    inline_am.release_cpu_data(b.index);
    REQUIRE(inline_data.expired());
    am.release_model(a);
    inline_am.release_model(b);
}

TEST_CASE("A load released before it finishes is cancelled and its slot freed", "[assets][pipeline]") {
    test::TempGameFolder game;
    game.write("assets/tri.gltf", kTriangleGltf);
    JobSystem jobs;
    jobs.init({.worker_count = 1});
    // Keep the only worker busy so the load is still queued when it is released.
    std::atomic<bool> release{false};
    jobs.submit([&] { while (!release) std::this_thread::sleep_for(std::chrono::milliseconds(1)); },
                JobPriority::Background);
    AssetManager am;
    am.set_game_folder(game.path());
    am.set_job_system(&jobs);
    std::string error;
    const ModelHandle a = am.acquire_model("assets/tri.gltf", error);
    am.release_model(a);
    am.collect_unused();
    REQUIRE(am.loads_in_flight() == 1);  // the slot waits for the worker to stop
    release = true;
    am.wait_all();
    REQUIRE(am.loads_in_flight() == 0);
    REQUIRE(am.live_count() == 0);
    REQUIRE(am.model(a) == nullptr);
}

TEST_CASE("Environments are prepared on a worker; a missing file gives the built-in sky", "[assets][pipeline]") {
    test::TempGameFolder game;
    game.write("assets/broken.hdr", "not an HDR");
    JobSystem jobs;
    jobs.init({.worker_count = 2});
    AssetManager am;
    am.set_game_folder(game.path());
    am.set_job_system(&jobs);
    std::string error;
    const EnvironmentHandle sky = am.acquire_environment("", 30.0f, error);
    const EnvironmentHandle broken = am.acquire_environment("assets/broken.hdr", 0.0f, error);
    REQUIRE(am.acquire_environment("", 30.0f, error) == sky);
    REQUIRE_FALSE(am.acquire_environment("", 31.0f, error) == sky);  // rotation is part of the key
    am.wait_all();
    REQUIRE(am.environment(sky)->environment->label == "built-in sky");
    REQUIRE(am.environment(broken)->environment->label == "built-in sky");  // with a warning in the log
    REQUIRE_FALSE(am.environment(sky)->environment->image.pixels.empty());
}

TEST_CASE("A scene switch loads in the background and swaps at a frame boundary with data",
          "[session][pipeline]") {
    test::TempGameFolder game;
    game.write("assets/tri.gltf", kTriangleGltf);
    game.write("scenes/a.json", R"({ "format_version": 1, "name": "A", "entities": [
        { "id": "go", "script": { "path": "scripts/go.lua" } } ] })");
    game.write("scenes/b.json", R"({ "format_version": 1, "name": "B", "entities": [
        { "id": "tri", "mesh_renderer": { "model": "assets/tri.gltf" } },
        { "id": "show", "script": { "path": "scripts/show.lua" } } ] })");
    game.write("scripts/go.lua", R"(
        function on_update(self, dt)
          if time.frame() == 1 then
            local t = { time = 12.5, name = "ana", list = { 1, 2, 3 }, nested = { ok = true } }
            scene.load("scenes/b.json", t)
            t.time = 99  -- copied at the call: the next scene sees 12.5
            self.was_loading = scene.loading()
          end
        end)");
    game.write("scripts/show.lua", R"(
        function on_start(self)
          local d = scene.data()
          assert(d == scene.data(), "same table every call")
          self.entity:set_position(vec3(d.time, #d.list, d.nested.ok and 1 or 0))
          assert(d.name == "ana")
        end)");

    JobSystem jobs;
    jobs.init({.worker_count = 2});
    GameSession session;
    GameSessionDesc desc;
    desc.game_folder = game.path();
    desc.start_scene = "scenes/a.json";
    desc.hot_reload = false;
    desc.jobs = &jobs;
    REQUIRE(session.init(desc));
    wait_until([&] { return session.has_started(); }, [&] { session.apply_pending(); });
    REQUIRE(session.scene().name == "A");
    session.render_assets_uploaded();

    session.update(1.0 / 60.0);  // go.lua requests the switch
    REQUIRE(session.loading());
    bool swapped = false;
    wait_until([&] { return swapped; },
               [&] {
                   swapped = session.apply_pending();
                   if (!swapped) {
                       REQUIRE(session.scene().name == "A");  // the old scene keeps running meanwhile
                       session.update(1.0 / 60.0);
                   }
               });
    REQUIRE(swapped);
    REQUIRE(session.scene().name == "B");
    REQUIRE_FALSE(session.loading());
    REQUIRE(session.load_progress() == 1.0f);
    const SceneRenderAssets assets = session.render_assets();
    REQUIRE(assets.models.size() == 1);
    REQUIRE(assets.models[0].data != nullptr);  // decoded on a worker, ready for upload
    // Both scenes use the built-in sky: shared, uploaded with scene A, so no data again.
    REQUIRE(assets.environment.data == nullptr);
    REQUIRE(assets.environment.version == 1);
    session.render_assets_uploaded();
    REQUIRE(session.assets().cpu_bytes() == 0);  // CPU copies dropped after the upload

    session.update(1.0 / 60.0);
    const auto show = session.scene().find("show");
    const glm::vec3 p = session.scene().registry().get<Transform>(show).position();
    REQUIRE(p == glm::vec3(12.5f, 3.0f, 1.0f));
    session.shutdown();
}

TEST_CASE("scene.load rejects data that is not plain", "[session][pipeline]") {
    test::TempGameFolder game;
    game.write("scenes/a.json", R"({ "format_version": 1, "name": "A", "entities": [
        { "id": "t", "script": { "path": "scripts/t.lua" } } ] })");
    game.write("scenes/b.json", R"({ "format_version": 1, "name": "B", "entities": [] })");
    game.write("scripts/t.lua", R"(
        local function fails(data, what)
          local ok, err = pcall(scene.load, "scenes/b.json", data)
          assert(not ok, "expected an error for " .. what)
          assert(string.find(tostring(err), what, 1, true), tostring(err))
        end
        function on_start(self)
          local cyclic = { a = 1 }
          cyclic.self = cyclic
          fails(cyclic, "cycle")
          fails({ f = function() end }, "function")
          fails({ v = vec3(1, 2, 3) }, "userdata")
          fails({ 1, 2, x = 3 }, "mixes keys")
          fails(42, "must be a table")
          local shared = { 1 }
          scene.load("scenes/b.json", { a = shared, b = shared })  -- shared, not cyclic: fine
          self.ok = true
        end)");
    GameSession session;
    GameSessionDesc desc;
    desc.game_folder = game.path();
    desc.start_scene = "scenes/a.json";
    desc.hot_reload = false;
    REQUIRE(session.init(desc));
    session.update(1.0 / 60.0);
    REQUIRE(session.scripts().error_count() == 0);
    REQUIRE(session.apply_pending());
    REQUIRE(session.scene().name == "B");
    const PropertyValue* a = session.scene_data().find("a");
    REQUIRE(a != nullptr);
    REQUIRE(a->as_array()->size() == 1);
}
