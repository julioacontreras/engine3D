#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cstdlib>
#include <chrono>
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

fs::path script(const engine::test::TempGameFolder& folder, const std::string& name, const std::string& body) {
    const fs::path p = folder.path() / (name + ".sh");
    std::ofstream(p) << "#!/bin/sh\n" << body;
    fs::permissions(p, fs::perms::owner_all);
    return p;
}

// The part of a fake curl that reads the arguments: $out (-o), $cfg (-K) and $url (the http one).
const char* kArgs =
    "out=''; cfg=''; url=''\n"
    "while [ $# -gt 0 ]; do\n"
    "  case \"$1\" in\n"
    "    -o) out=\"$2\"; shift ;;\n"
    "    -K) cfg=\"$2\"; shift ;;\n"
    "    http*) url=\"$1\" ;;\n"
    "  esac\n"
    "  shift\n"
    "done\n";

// A stand-in for curl talking to Stability: writes `body` to -o and prints `status`.
fs::path fake_stability(const engine::test::TempGameFolder& folder, const std::string& name, const std::string& body,
                        const std::string& status, int sleep_seconds = 0) {
    std::string s = kArgs;
    s += "cp \"$cfg\" \"" + (folder.path() / (name + ".cfg-seen")).string() + "\" 2>/dev/null\n";
    if (sleep_seconds > 0) s += "exec sleep " + std::to_string(sleep_seconds) + "\n";
    s += "printf '%s' '" + body + "' > \"$out\"\nprintf '\\n%s\\n' '" + status + "'\n";
    return script(folder, name, s);
}

// A stand-in for curl talking to ComfyUI: answers each endpoint like the server, logging the URLs.
// The history is empty for `pending_polls` calls (the prompt still running), then has the image.
fs::path fake_comfy(const engine::test::TempGameFolder& folder, int pending_polls, bool fail = false) {
    const std::string log = (folder.path() / "comfy.log").string();
    const std::string count = (folder.path() / "polls").string();
    std::string s = kArgs;
    s += "echo \"$url\" >> '" + log + "'\n";
    s += "case \"$url\" in\n"
         "  */upload/image) printf '%s' '{\"name\":\"engine-sketch.png\",\"subfolder\":\"\",\"type\":\"input\"}' > \"$out\" ;;\n"
         "  */prompt) printf '%s' '{\"prompt_id\":\"p1\",\"number\":1,\"node_errors\":{}}' > \"$out\" ;;\n"
         "  */history/p1)\n"
         "    n=$(cat '" + count + "' 2>/dev/null || echo 0); n=$((n+1)); echo $n > '" + count + "'\n"
         "    if [ $n -le " + std::to_string(pending_polls) + " ]; then printf '{}' > \"$out\"\n";
    if (fail) {
        s += "    else printf '%s' '{\"p1\":{\"outputs\":{},\"status\":{\"status_str\":\"error\",\"completed\":false,"
             "\"messages\":[[\"execution_error\",{\"node_type\":\"UNETLoader\",\"exception_message\":\"model not found\"}]]}}}' > \"$out\"; fi ;;\n";
    } else {
        s += "    else printf '%s' '{\"p1\":{\"outputs\":{\"19\":{\"images\":[{\"filename\":\"engine-sketch_00001_.png\","
             "\"subfolder\":\"\",\"type\":\"output\"}]}},\"status\":{\"status_str\":\"success\",\"completed\":true}}}' > \"$out\"; fi ;;\n";
    }
    s += "  */view) printf 'PNGDATA' > \"$out\" ;;\n"
         "  *) printf '{}' > \"$out\" ;;\n"
         "esac\n"
         "printf '\\n200\\n'\n";
    return script(folder, "comfy", s);
}

GenerationJob::State wait(GenerationJob& job, int max_ms = 10000) {
    for (int i = 0; i < max_ms / 10 && job.poll() == GenerationJob::State::Running; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return job.poll();
}

SketchRequest request(const engine::test::TempGameFolder& folder) {
    SketchRequest r;
    r.sketch_png = folder.path() / "in put.png";  // a space: the -F value is quoted
    std::ofstream(r.sketch_png) << "png";
    r.output = folder.path() / "out" / "result.png";
    r.prompt = "@chest; gold";
    r.influence = 0.42f;
    r.width = 1024;
    r.height = 768;
    return r;
}

std::string read_all(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(f), {}};
}

}  // namespace

TEST_CASE("ImageBackend: curl output gives the status and curl's message", "[editor][sketch]") {
    CHECK(parse_curl_output("\n200\n").status == 200);
    const CurlOutcome timeout = parse_curl_output("curl: (28) Operation timed out after 1000 ms\n\n000\n");
    CHECK(timeout.status == 0);
    CHECK(timeout.message.find("(28)") != std::string::npos);
    CHECK(parse_curl_output("").status == 0);
    CHECK(describe_curl_failure("curl: (7) Failed to connect", "X") == "Could not reach X.");
}

TEST_CASE("ImageBackend: Stability request keeps the key out of the arguments", "[editor][sketch]") {
    engine::test::TempGameFolder folder;
    StabilityBackend backend("sk-test-0123456789");
    CHECK(backend.setup_problem().empty());
    CHECK_FALSE(StabilityBackend("bad key \"x\"").setup_problem().empty());
    const CurlCommand c = backend.command(request(folder));
    CHECK(c.secrets.find("Authorization: Bearer sk-test-0123456789") != std::string::npos);
    for (const std::string& a : c.args) CHECK(a.find("sk-test") == std::string::npos);
    auto has = [&](const std::string& s) { return std::find(c.args.begin(), c.args.end(), s) != c.args.end(); };
    CHECK(has("https://api.stability.ai/v2beta/stable-image/control/sketch"));
    CHECK(has("prompt=@chest; gold"));  // sent with --form-string, as is
    CHECK(has("control_strength=0.42"));
    CHECK(has("image=@\"" + (folder.path() / "in put.png").string() + "\";type=image/png"));
}

TEST_CASE("ImageBackend: Stability errors are readable", "[editor][sketch]") {
    StabilityBackend backend("sk-test-0123456789");
    CHECK(backend.describe_error(401, R"({"name":"unauthorized","errors":["invalid key"]})") ==
          "Stability AI refused the API key: invalid key.");
    CHECK(backend.describe_error(500, "not json") == "Stability AI answered 500.");
}

TEST_CASE("GenerationJob: a successful Stability request leaves the image and removes the key file", "[editor][sketch]") {
    engine::test::TempGameFolder folder;
    auto backend = std::make_shared<StabilityBackend>("sk-test-0123456789");
    const SketchRequest req = request(folder);
    GenerationJob job;
    REQUIRE(job.start(backend, req, fake_stability(folder, "ok", "PNGDATA", "200")));
    REQUIRE(wait(job) == GenerationJob::State::Done);
    CHECK(read_all(req.output) == "PNGDATA");
    // The script saw the key in its config file; the file is gone afterwards.
    CHECK(read_all(folder.path() / "ok.cfg-seen").find("Bearer sk-test-0123456789") != std::string::npos);
    bool leftover = false;
    for (const auto& e : fs::directory_iterator(fs::temp_directory_path())) {
        leftover = leftover || e.path().filename().string().rfind("engine-sketch-" + std::to_string(::getpid()) + "-", 0) == 0;
    }
    CHECK_FALSE(leftover);
}

TEST_CASE("GenerationJob: an HTTP error is reported and the body is not kept as an image", "[editor][sketch]") {
    engine::test::TempGameFolder folder;
    auto backend = std::make_shared<StabilityBackend>("sk-test-0123456789");
    const SketchRequest req = request(folder);
    GenerationJob job;
    REQUIRE(job.start(backend, req, fake_stability(folder, "err", R"({"errors":["no credits"]})", "402")));
    REQUIRE(wait(job) == GenerationJob::State::Failed);
    CHECK(job.error() == "The Stability AI account has no credits left: no credits.");
    CHECK_FALSE(fs::exists(req.output));
}

TEST_CASE("GenerationJob: cancel ends a running request; no key, no start", "[editor][sketch]") {
    engine::test::TempGameFolder folder;
    auto backend = std::make_shared<StabilityBackend>("sk-test-0123456789");
    GenerationJob job;
    REQUIRE(job.start(backend, request(folder), fake_stability(folder, "slow", "x", "200", 30)));
    CHECK(job.poll() == GenerationJob::State::Running);
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    const auto t0 = std::chrono::steady_clock::now();
    job.cancel();
    CHECK(job.state() == GenerationJob::State::Cancelled);
    CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5));

    class NoKey : public StabilityBackend {
    public:
        std::string setup_problem() const override { return "No key."; }
    };
    GenerationJob job2;
    CHECK_FALSE(job2.start(std::make_shared<NoKey>(), request(folder), fake_stability(folder, "never", "x", "200")));
    CHECK(job2.state() == GenerationJob::State::Failed);
    CHECK(job2.error() == "No key.");
}

TEST_CASE("ComfyUI: the workflow is the FLUX.2 Klein image edit with the request's values", "[editor][sketch]") {
    ComfySettings s;
    const std::string text = comfy_sketch_workflow(s, "engine-sketch.png", "a chest", 1024, 768, 42);
    const nlohmann::json w = nlohmann::json::parse(text);
    CHECK(w["1"]["class_type"] == "LoadImage");
    CHECK(w["1"]["inputs"]["image"] == "engine-sketch.png");
    CHECK(w["2"]["inputs"]["unet_name"] == "flux-2-klein-4b-fp8.safetensors");
    CHECK(w["3"]["inputs"]["type"] == "flux2");
    CHECK(w["7"]["inputs"]["text"] == "a chest");
    CHECK(w["15"]["inputs"]["noise_seed"] == 42);
    CHECK(w["13"]["inputs"]["steps"] == 4);
    CHECK(w["5"]["inputs"]["megapixels"].get<double>() > 0.78);
    CHECK(w["5"]["inputs"]["megapixels"].get<double>() < 0.79);
    CHECK(w[kComfyOutputNode]["class_type"] == "SaveImage");
    // Every link points at a node of the graph.
    for (const auto& [id, node] : w.items()) {
        for (const auto& [name, value] : node["inputs"].items()) {
            if (value.is_array()) CHECK(w.contains(value[0].get<std::string>()));
        }
    }
    CHECK(sketch_edit_prompt("a chest", 0.9f).find("exactly the same shapes") != std::string::npos);
    CHECK(sketch_edit_prompt("a chest", 0.2f).find("loosely") != std::string::npos);
}

TEST_CASE("ComfyUI: answers are read", "[editor][sketch]") {
    CHECK(comfy_parse_upload(R"({"name":"a.png","subfolder":"","type":"input"})") == "a.png");
    CHECK(comfy_parse_upload(R"({"name":"a.png","subfolder":"x","type":"input"})") == "x/a.png");
    std::string error;
    CHECK(comfy_parse_prompt(R"({"prompt_id":"p1","number":3})", error) == "p1");
    CHECK(comfy_parse_prompt(R"({"error":{"message":"Prompt outputs failed validation","details":""},
        "node_errors":{"2":{"errors":[{"message":"Value not in list","details":"unet_name: 'x' not in []"}],"class_type":"UNETLoader"}}})",
                             error)
              .empty());
    CHECK(error.find("[UNETLoader] unet_name: 'x' not in []") != std::string::npos);

    std::string file, sub, type;
    CHECK(comfy_parse_history("{}", "p1", file, sub, type, error) == ComfyHistory::Pending);
    CHECK(comfy_parse_history(R"({"p1":{"outputs":{"19":{"images":[{"filename":"r.png","subfolder":"","type":"output"}]}},
        "status":{"status_str":"success","completed":true}}})",
                              "p1", file, sub, type, error) == ComfyHistory::Ready);
    CHECK(file == "r.png");
    CHECK(type == "output");
    CHECK(comfy_parse_history(R"({"p1":{"outputs":{},"status":{"status_str":"error","completed":false,
        "messages":[["execution_error",{"node_type":"VAEDecode","exception_message":"out of memory"}]]}}})",
                              "p1", file, sub, type, error) == ComfyHistory::Failed);
    CHECK(error == "ComfyUI could not make the image: [VAEDecode] out of memory");
}

TEST_CASE("ComfyUI: a generation uploads, queues, waits and downloads", "[editor][sketch]") {
    engine::test::TempGameFolder folder;
    auto backend = std::make_shared<ComfyBackend>(ComfySettings{});
    backend->poll_ms = 20;
    const SketchRequest req = request(folder);
    GenerationJob job;
    REQUIRE(job.start(backend, req, fake_comfy(folder, 2)));
    REQUIRE(wait(job) == GenerationJob::State::Done);
    CHECK(read_all(req.output) == "PNGDATA");
    const std::string log = read_all(folder.path() / "comfy.log");
    CHECK(log.find("http://127.0.0.1:8188/upload/image") != std::string::npos);
    CHECK(log.find("http://127.0.0.1:8188/prompt") != std::string::npos);
    CHECK(log.find("http://127.0.0.1:8188/view") != std::string::npos);
    CHECK(read_all(folder.path() / "polls") == "3\n");  // two pending polls, then the image
    // The queued workflow carried the prompt.
    const nlohmann::json sent = nlohmann::json::parse(read_all(req.output.parent_path() / "comfy-prompt.json"));
    CHECK(sent["prompt"]["7"]["inputs"]["text"].get<std::string>().find("@chest; gold") != std::string::npos);
}

TEST_CASE("ComfyUI: a failed prompt and a cancelled one", "[editor][sketch]") {
    engine::test::TempGameFolder folder;
    auto backend = std::make_shared<ComfyBackend>(ComfySettings{});
    backend->poll_ms = 20;
    {
        GenerationJob job;
        REQUIRE(job.start(backend, request(folder), fake_comfy(folder, 0, true)));
        REQUIRE(wait(job) == GenerationJob::State::Failed);
        CHECK(job.error() == "ComfyUI could not make the image: [UNETLoader] model not found");
    }
    fs::remove(folder.path() / "comfy.log");
    fs::remove(folder.path() / "polls");
    {
        GenerationJob job;
        REQUIRE(job.start(backend, request(folder), fake_comfy(folder, 1000000)));
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        CHECK(job.poll() == GenerationJob::State::Running);
        job.cancel();
        CHECK(job.state() == GenerationJob::State::Cancelled);
        // The server was told to stop.
        CHECK(read_all(folder.path() / "comfy.log").find("/interrupt") != std::string::npos);
    }
}

TEST_CASE("ComfyUI: not running is explained", "[editor][sketch]") {
    engine::test::TempGameFolder folder;
    ComfySettings s;
    s.url = "http://127.0.0.1:9";
    auto backend = std::make_shared<ComfyBackend>(s);
    const fs::path refuse = script(folder, "refuse", "echo 'curl: (7) Failed to connect to 127.0.0.1 port 9'\nprintf '\\n000\\n'\n");
    GenerationJob job;
    REQUIRE(job.start(backend, request(folder), refuse));
    REQUIRE(wait(job) == GenerationJob::State::Failed);
    CHECK(job.error() == "ComfyUI is not running (http://127.0.0.1:9). Start it with: comfy launch --background");
}

// Against a real ComfyUI (hidden: run with `engine_tests "[comfy-live]"` while ComfyUI runs, with the
// FLUX.2 Klein models). ENGINE_SKETCH_TEST_PNG: the sketch; ENGINE_SKETCH_TEST_OUT: where the result goes.
TEST_CASE("ComfyUI live: a sketch becomes an image", "[.][comfy-live]") {
    const char* in = std::getenv("ENGINE_SKETCH_TEST_PNG");
    const char* out = std::getenv("ENGINE_SKETCH_TEST_OUT");
    REQUIRE(in != nullptr);
    REQUIRE(out != nullptr);
    auto backend = std::make_shared<ComfyBackend>();
    SketchRequest r;
    r.sketch_png = in;
    r.output = out;
    r.prompt = "Fantasy RPG treasure chest, dark oak wood, golden ornaments, stylized 3D game asset, front view";
    r.influence = 0.8f;
    r.width = r.height = 1024;
    GenerationJob job;
    REQUIRE(job.start(backend, r));
    const GenerationJob::State s = wait(job, 15 * 60 * 1000);
    INFO(job.error());
    REQUIRE(s == GenerationJob::State::Done);
    CHECK(fs::file_size(r.output) > 10000);
}
