#include <catch2/catch_test_macros.hpp>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>

#include <nlohmann/json.hpp>

#include "TempGameFolder.h"
#include "editor/ImageBackend.h"

using namespace engine::editor;
namespace fs = std::filesystem;

namespace {

std::string read_all(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(f), {}};
}

int count_lines(const fs::path& p) {
    const std::string s = read_all(p);
    int n = 0;
    for (char c : s) n += c == '\n';
    return n;
}

// A stand-in for engine-imagegen speaking its protocol (tools/imagegen/main.cpp). `mode`:
// ok (one progress line, the image, done), error (an error answer), hang (no answer until
// cancelled), crash (exits after the request). Logs its starts and the lines it reads.
fs::path fake_imagegen(const engine::test::TempGameFolder& folder, const std::string& mode) {
    const fs::path p = folder.path() / ("imagegen-" + mode + ".sh");
    const std::string dir = folder.path().string();
    std::string s = "#!/bin/sh\n";
    s += "echo \"$@\" >> '" + dir + "/starts.log'\n";
    s += "echo '{\"ready\":true}'\n";
    s += "id=''\n";
    s += "while IFS= read -r line; do\n"
         "  echo \"$line\" >> '" + dir + "/requests.log'\n"
         "  case \"$line\" in\n"
         "    *'\"op\":\"cancel\"'*)\n"
         "      if [ -n \"$id\" ]; then echo \"{\\\"id\\\":$id,\\\"error\\\":\\\"Cancelled.\\\",\\\"cancelled\\\":true}\"; id=''; fi ;;\n"
         "    *'\"op\":\"generate\"'*)\n"
         "      id=$(printf '%s' \"$line\" | sed -n 's/.*\"id\":\\([0-9]*\\).*/\\1/p')\n"
         "      out=$(printf '%s' \"$line\" | sed -n 's/.*\"output\":\"\\([^\"]*\\)\".*/\\1/p')\n"
         "      echo \"{\\\"id\\\":$id,\\\"stage\\\":\\\"sampling\\\",\\\"completed\\\":1,\\\"total\\\":4}\"\n";
    if (mode == "ok") {
        s += "      printf 'PNGDATA' > \"$out\"; echo \"{\\\"id\\\":$id,\\\"done\\\":true}\"; id='' ;;\n";
    } else if (mode == "error") {
        s += "      echo \"{\\\"id\\\":$id,\\\"error\\\":\\\"Not enough memory for the model.\\\",\\\"cancelled\\\":false}\"; id='' ;;\n";
    } else if (mode == "crash") {
        s += "      exit 3 ;;\n";
    } else {  // hang
        s += "      ;;\n";
    }
    s += "  esac\n"
         "done\n";
    std::ofstream(p) << s;
    fs::permissions(p, fs::perms::owner_all);
    return p;
}

LocalSettings settings_for(const engine::test::TempGameFolder& folder, const fs::path& program) {
    for (const char* name : {"model.safetensors", "encoder.safetensors", "vae.safetensors"}) folder.write(name, "x");
    LocalSettings s;
    s.program = program;
    s.diffusion_model = folder.path() / "model.safetensors";
    s.text_encoder = folder.path() / "encoder.safetensors";
    s.vae = folder.path() / "vae.safetensors";
    s.steps = 4;
    return s;
}

SketchRequest request(const engine::test::TempGameFolder& folder, const std::string& name = "result.png") {
    SketchRequest r;
    r.sketch_png = folder.path() / "sketch.png";
    std::ofstream(r.sketch_png) << "png";
    r.output = folder.path() / "out" / name;
    r.prompt = "a brass key";
    r.influence = 0.8f;
    r.width = 1024;
    r.height = 768;
    r.seed = 7;
    return r;
}

GenerationJob::State wait(GenerationJob& job, int max_ms = 10000) {
    for (int i = 0; i < max_ms / 10 && job.poll() == GenerationJob::State::Running; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return job.poll();
}

// The worker is shared by the whole process: end it so the next test starts clean.
struct UnloadAtEnd {
    std::shared_ptr<LocalBackend> backend;
    ~UnloadAtEnd() { backend->unload_model(); }
};

}  // namespace

TEST_CASE("LocalBackend: the request line carries the sketch, the framed prompt and the settings", "[editor][sketch]") {
    SketchRequest r;
    r.sketch_png = "/tmp/s.png";
    r.output = "/tmp/o.png";
    r.prompt = "a brass key";
    r.influence = 0.9f;
    r.width = 768;
    r.height = 512;
    const nlohmann::json j = nlohmann::json::parse(local_generate_line(5, r, 4, 99));
    CHECK(j["op"] == "generate");
    CHECK(j["id"] == 5);
    CHECK(j["sketch"] == "/tmp/s.png");
    CHECK(j["output"] == "/tmp/o.png");
    CHECK(j["prompt"].get<std::string>().find("a brass key") != std::string::npos);
    CHECK(j["prompt"].get<std::string>().find("exactly the same shapes") != std::string::npos);
    CHECK(j["width"] == 768);
    CHECK(j["height"] == 512);
    CHECK(j["steps"] == 4);
    CHECK(j["seed"] == 99);

    LocalSettings s;
    s.program = "/opt/engine-imagegen";
    s.vae = "/models/vae.safetensors";
    const auto cmd = local_worker_command(s);
    REQUIRE(cmd.size() == 7);
    CHECK(cmd[0] == "/opt/engine-imagegen");
    CHECK(cmd[1] == "--diffusion-model");
    CHECK(fs::path(cmd[2]) == local_models_dir() / "flux-2-klein-4b-fp8.safetensors");  // a bare name: the models folder
    CHECK(cmd[6] == "/models/vae.safetensors");
}

TEST_CASE("LocalBackend: a missing model or program is explained", "[editor][sketch]") {
    engine::test::TempGameFolder folder;
    LocalSettings s = settings_for(folder, fake_imagegen(folder, "ok"));
    CHECK(LocalBackend(s).setup_problem().empty());
    s.text_encoder = folder.path() / "missing" / "qwen.safetensors";
    const std::string problem = LocalBackend(s).setup_problem();
    CHECK(problem.find("text encoder qwen.safetensors is missing") != std::string::npos);
    CHECK(problem.find((folder.path() / "missing").string()) != std::string::npos);
    s = settings_for(folder, folder.path() / "no-such-program");
    CHECK(LocalBackend(s).setup_problem().find("engine-imagegen") != std::string::npos);
}

TEST_CASE("LocalBackend: generations run through one program that stays running", "[editor][sketch]") {
    engine::test::TempGameFolder folder;
    auto backend = std::make_shared<LocalBackend>(settings_for(folder, fake_imagegen(folder, "ok")));
    UnloadAtEnd unload{backend};
    CHECK_FALSE(backend->uses_curl());
    for (const char* name : {"a.png", "b.png"}) {
        const SketchRequest req = request(folder, name);
        GenerationJob job;
        // No curl given and none needed.
        REQUIRE(job.start(backend, req, {}));
        REQUIRE(wait(job) == GenerationJob::State::Done);
        CHECK(read_all(req.output) == "PNGDATA");
    }
    CHECK(count_lines(folder.path() / "starts.log") == 1);  // the models stay loaded
    CHECK(read_all(folder.path() / "starts.log").find("--diffusion-model " + (folder.path() / "model.safetensors").string()) !=
          std::string::npos);
    CHECK(backend->model_loaded());
    backend->unload_model();
    CHECK_FALSE(backend->model_loaded());
}

TEST_CASE("LocalBackend: errors, a crash and a cancel", "[editor][sketch]") {
    engine::test::TempGameFolder folder;
    SECTION("an error answer is the job's error") {
        auto backend = std::make_shared<LocalBackend>(settings_for(folder, fake_imagegen(folder, "error")));
        UnloadAtEnd unload{backend};
        GenerationJob job;
        REQUIRE(job.start(backend, request(folder), {}));
        REQUIRE(wait(job) == GenerationJob::State::Failed);
        CHECK(job.error() == "Not enough memory for the model.");
        CHECK(backend->model_loaded());  // still running, ready for the next one
    }
    SECTION("the program ending mid-generation") {
        auto backend = std::make_shared<LocalBackend>(settings_for(folder, fake_imagegen(folder, "crash")));
        UnloadAtEnd unload{backend};
        GenerationJob job;
        REQUIRE(job.start(backend, request(folder), {}));
        REQUIRE(wait(job) == GenerationJob::State::Failed);
        CHECK(job.error().find("stopped unexpectedly") != std::string::npos);
        CHECK_FALSE(backend->model_loaded());
    }
    SECTION("cancel tells the program to stop; progress is reported meanwhile") {
        auto backend = std::make_shared<LocalBackend>(settings_for(folder, fake_imagegen(folder, "hang")));
        UnloadAtEnd unload{backend};
        GenerationJob job;
        REQUIRE(job.start(backend, request(folder), {}));
        GenerationProgress p;
        for (int i = 0; i < 500 && p.stage != "sampling"; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            p = job.progress();
        }
        CHECK(p.stage == "sampling");
        CHECK(p.completed == 1);
        CHECK(p.total == 4);
        CHECK(job.poll() == GenerationJob::State::Running);
        job.cancel();
        CHECK(job.state() == GenerationJob::State::Cancelled);
        // Cancel does not wait for the program's answer; it tells it to stop.
        for (int i = 0; i < 200 && read_all(folder.path() / "requests.log").find(R"("op":"cancel")") == std::string::npos; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        CHECK(read_all(folder.path() / "requests.log").find(R"("op":"cancel")") != std::string::npos);
        CHECK(backend->model_loaded());  // cancelling keeps the models loaded
        // The next generation collects the cancelled one's answer first, then runs (and hangs
        // too, here: cancel it again).
        GenerationJob next;
        REQUIRE(next.start(backend, request(folder, "next.png"), {}));
        GenerationProgress q;
        for (int i = 0; i < 500 && q.stage != "sampling"; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            q = next.progress();
        }
        CHECK(q.stage == "sampling");
        next.cancel();
        CHECK(next.state() == GenerationJob::State::Cancelled);
        CHECK(count_lines(folder.path() / "starts.log") == 1);
    }
}

// With the real engine-imagegen and models (hidden: `engine_tests "[imagegen-live]"`). Uses
// ~/.config/engine/imagegen.json; ENGINE_SKETCH_TEST_PNG: the sketch; ENGINE_SKETCH_TEST_OUT:
// where the result goes. Generates at 512 px to keep it short.
TEST_CASE("LocalBackend live: a sketch becomes an image", "[.][imagegen-live]") {
    const char* in = std::getenv("ENGINE_SKETCH_TEST_PNG");
    const char* out = std::getenv("ENGINE_SKETCH_TEST_OUT");
    REQUIRE(in != nullptr);
    REQUIRE(out != nullptr);
    LocalSettings s = load_local_settings();
    if (s.program.empty()) s.program = ENGINE_IMAGEGEN_TEST_PROGRAM;
    auto backend = std::make_shared<LocalBackend>(s);
    UnloadAtEnd unload{backend};
    INFO(backend->setup_problem());
    REQUIRE(backend->setup_problem().empty());
    SketchRequest r;
    r.sketch_png = in;
    r.output = out;
    r.prompt = "a brass key, low poly 3D style, flat shaded facets";
    r.influence = 0.8f;
    r.width = r.height = 512;
    r.seed = 42;
    GenerationJob job;
    REQUIRE(job.start(backend, r, {}));
    const GenerationJob::State st = wait(job, 15 * 60 * 1000);
    INFO(job.error());
    REQUIRE(st == GenerationJob::State::Done);
    CHECK(fs::file_size(r.output) > 10000);
}
