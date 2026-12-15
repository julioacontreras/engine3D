#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <chrono>
#include <fstream>
#include <functional>
#include <iterator>
#include <thread>

#include <sys/stat.h>

#include "TempGameFolder.h"
#include "editor/ChatController.h"
#include "editor/ClaudeProcess.h"
#include "editor/ProjectContext.h"

using namespace engine::editor;

namespace {

// A stand-in for `claude`: a shell script that prints the canned lines of a turn for every
// line it reads on standard input (and an init line first), so the process layer runs for real.
std::filesystem::path write_fake_claude(const engine::test::TempGameFolder& folder, const std::string& body) {
    folder.write("fake_claude.sh", "#!/bin/sh\n" + body);
    const auto path = folder.path() / "fake_claude.sh";
    ::chmod(path.c_str(), 0755);
    return path;
}

bool wait_until(const std::function<bool()>& done, double seconds = 10.0) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
    while (std::chrono::steady_clock::now() < end) {
        if (done()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return done();
}

const char* kEchoTurn = R"(echo '{"type":"system","subtype":"init","session_id":"fake-session","model":"claude-fake-1"}'
while read line; do
  echo '{"type":"stream_event","event":{"type":"content_block_delta","delta":{"type":"text_delta","text":"Hello "}},"api_message_id":"m1"}'
  echo 'a stray stderr line'
  echo '{"type":"stream_event","event":{"type":"content_block_delta","delta":{"type":"text_delta","text":"world"}},"api_message_id":"m1"}'
  echo '{"type":"result","is_error":false,"duration_ms":1234,"result":"Hello world","session_id":"fake-session"}'
done
)";

}  // namespace

TEST_CASE("ClaudeProcess: the command line", "[editor][process]") {
    ClaudeOptions o;
    o.executable = "/bin/claude";
    o.model = "opus";
    o.resume_session = "abc";
    o.system_prompt = "be helpful";
    o.allowed_tools = {"Read(//docs/**)"};
    const auto args = build_claude_args(o);
    CHECK(args[0] == "/bin/claude");
    auto has = [&](const std::string& s) { return std::find(args.begin(), args.end(), s) != args.end(); };
    CHECK(has("-p"));
    CHECK(has("stream-json"));
    CHECK(has("--include-partial-messages"));
    CHECK(has("--verbose"));
    // The permission mode is auto unless asked otherwise: never a bypass mode.
    const auto mode = std::find(args.begin(), args.end(), "--permission-mode");
    REQUIRE(mode != args.end());
    CHECK(*(mode + 1) == "auto");
    CHECK_FALSE(has("--dangerously-skip-permissions"));
    const auto model = std::find(args.begin(), args.end(), "--model");
    REQUIRE(model != args.end());
    CHECK(*(model + 1) == "opus");
    const auto resume = std::find(args.begin(), args.end(), "--resume");
    REQUIRE(resume != args.end());
    CHECK(*(resume + 1) == "abc");

    ClaudeOptions plain;
    plain.executable = "claude";
    const auto plain_args = build_claude_args(plain);
    CHECK(std::find(plain_args.begin(), plain_args.end(), "--resume") == plain_args.end());
    CHECK(std::find(plain_args.begin(), plain_args.end(), "--model") == plain_args.end());
}

TEST_CASE("ClaudeProcess: lines from a child process reach poll(), and send() reaches the child", "[editor][process]") {
    engine::test::TempGameFolder folder;
    ClaudeOptions o;
    o.executable = write_fake_claude(folder, kEchoTurn);
    o.working_dir = folder.path();
    ClaudeProcess process;
    std::string error;
    REQUIRE(process.start(o, error));
    REQUIRE(error.empty());

    std::vector<std::string> lines;
    REQUIRE(wait_until([&] {
        process.poll(lines);
        return !lines.empty();
    }));
    CHECK(lines[0].find("fake-session") != std::string::npos);

    REQUIRE(process.send(R"({"type":"user","message":{"role":"user","content":"hi"}})"));
    REQUIRE(wait_until([&] {
        process.poll(lines);
        return lines.size() >= 5;
    }));
    CHECK(lines[1].find("Hello ") != std::string::npos);
    CHECK(lines[2] == "a stray stderr line");
    CHECK(lines[4].find("\"result\"") != std::string::npos);

    process.stop();
    CHECK_FALSE(process.started());
    CHECK_FALSE(process.send("x"));
}

TEST_CASE("ClaudeProcess: a program that does not exist reports an error", "[editor][process]") {
    ClaudeOptions o;
    o.executable = "/nonexistent/claude";
    ClaudeProcess process;
    std::string error;
    CHECK_FALSE(process.start(o, error));
    CHECK_FALSE(error.empty());
}

TEST_CASE("ClaudeProcess: a child that exits ends the stream", "[editor][process]") {
    engine::test::TempGameFolder folder;
    ClaudeOptions o;
    o.executable = write_fake_claude(folder, "echo one\necho two\nexit 3\n");
    ClaudeProcess process;
    std::string error;
    REQUIRE(process.start(o, error));
    std::vector<std::string> lines;
    REQUIRE(wait_until([&] {
        process.poll(lines);
        return process.finished();
    }));
    REQUIRE(lines.size() == 2);
    CHECK(lines[1] == "two");
    CHECK(process.exit_code() == 3);
}

TEST_CASE("ChatController: a round trip through a fake Claude Code", "[editor][process][chat]") {
    engine::test::TempGameFolder folder;
    ChatControllerConfig cfg;
    cfg.game_folder = folder.path();
    cfg.claude_path = write_fake_claude(folder, kEchoTurn);
    cfg.home = folder.path();
    ChatController controller;
    controller.init(cfg);
    REQUIRE(controller.claude_available());
    // A CLAUDE.md is written once, not over one that exists.
    CHECK(controller.wrote_claude_md());
    CHECK(std::filesystem::exists(folder.path() / "CLAUDE.md"));

    CHECK(controller.send("make it red", {}, 1.0));
    CHECK_FALSE(controller.send("second request while running", {}, 1.0));
    double now = 1.0;
    REQUIRE(wait_until([&] {
        controller.update(now += 0.01);
        return !controller.chat().running();
    }));
    const auto& m = controller.chat().messages();
    REQUIRE(m.size() >= 3);
    CHECK(m[0].text == "make it red");
    CHECK(m[2].text == "Hello world");
    CHECK(m[1].duration_ms == 1234.0);
    CHECK(controller.chat().session_id() == "fake-session");
    // The stray non-JSON line did not become a message.
    CHECK(controller.store().sessions().size() == 1);
    CHECK(controller.store().sessions()[0].id == "fake-session");

    // The same process serves the next request: the conversation keeps its context.
    CHECK(controller.send("and bigger", {}, 2.0));
    REQUIRE(wait_until([&] {
        controller.update(now += 0.01);
        return !controller.chat().running();
    }));
    CHECK(controller.chat().messages().size() >= 6);

    // New chat: empty, and the history lists the old one.
    controller.new_chat();
    CHECK(controller.chat().messages().empty());
    CHECK(controller.store().sessions().size() == 1);
    controller.shutdown();

    // Existing CLAUDE.md is kept.
    ChatController second;
    second.init(cfg);
    CHECK_FALSE(second.wrote_claude_md());
}

TEST_CASE("ChatController: without Claude Code the chat says so", "[editor][chat]") {
    engine::test::TempGameFolder folder;
    ChatControllerConfig cfg;
    cfg.game_folder = folder.path();
    cfg.claude_path = "/nonexistent/claude";  // given explicitly, so the lookup does not find a real one
    cfg.write_claude_md = false;
    ChatController controller;
    controller.init(cfg);
    CHECK_FALSE(std::filesystem::exists(folder.path() / "CLAUDE.md"));
    CHECK_FALSE(controller.send("hello", {}, 0.0));
    REQUIRE_FALSE(controller.chat().messages().empty());
    CHECK(controller.chat().messages().back().kind == ChatMessage::Kind::Error);
    CHECK_FALSE(controller.chat().running());
}

TEST_CASE("ChatController: the engine's log feeds the chat and the console", "[editor][chat]") {
    engine::test::TempGameFolder folder;
    ChatControllerConfig cfg;
    cfg.game_folder = folder.path();
    cfg.claude_path = "/nonexistent/claude";
    cfg.write_claude_md = false;
    ChatController controller;
    controller.init(cfg);
    controller.on_log(engine::log::Level::Info, "Hot reload: scripts/hud.lua changed; 1 script instance reloaded");
    controller.on_log(engine::log::Level::Debug, "not shown");
    controller.on_log(engine::log::Level::Error, "Script error: scripts/hud.lua: boom");
    controller.update(0.0);
    CHECK(controller.console().size() == 2);
    const auto& m = controller.chat().messages();
    REQUIRE(m.size() == 2);
    CHECK(m[0].kind == ChatMessage::Kind::Reloaded);
    CHECK(m[0].text == "scripts/hud.lua changed; 1 script instance reloaded");
    CHECK(m[1].kind == ChatMessage::Kind::Error);
    CHECK_FALSE(m[1].fix_text.empty());
}

TEST_CASE("ProjectContext: CLAUDE.md names the engine documents", "[editor][context]") {
    engine::test::TempGameFolder docs_root;
    docs_root.write("docs/making-a-simulation.md", "# x");
    docs_root.write("docs/scene-format.md", "# x");
    docs_root.write("engine/scripting/README.md", "# x");
    const EngineDocs docs = find_engine_docs(docs_root.path() / "engine" / "scripting");  // found by walking up
    REQUIRE(docs.found());
    CHECK(docs.root == docs_root.path());
    const std::string text = claude_md_text(docs, "/games/my-game");
    CHECK(text.find("making-a-simulation.md") != std::string::npos);
    CHECK(text.find("scene-format.md") != std::string::npos);
    CHECK(text.find("README.md") != std::string::npos);
    CHECK(text.find("reloads by itself") != std::string::npos);
    CHECK_FALSE(docs_allowed_tools(docs).empty());
    CHECK(docs_allowed_tools(docs)[0].starts_with("Read(//"));

    const EngineDocs none = find_engine_docs("/nonexistent/place");
    CHECK_FALSE(none.found());
    CHECK(claude_md_text(none, "/games/g").find("not found") != std::string::npos);
    CHECK(docs_allowed_tools(none).empty());
}

TEST_CASE("ProjectContext: the fidelity choice is in the system prompt", "[editor][context]") {
    const EngineDocs none;
    const std::string faithful = system_prompt_addition(none);  // faithful by default
    CHECK(faithful.find("Fidelity: faithful") != std::string::npos);
    CHECK(faithful.find("only what the reference shows") != std::string::npos);
    const std::string free = system_prompt_addition(none, Fidelity::Free);
    CHECK(free.find("Fidelity: free") != std::string::npos);
    CHECK(free.find("Fidelity: faithful") == std::string::npos);
}

TEST_CASE("ProjectContext: the editor turns a folder that is not a game into an empty project", "[editor][context]") {
    namespace fs = std::filesystem;
    engine::test::TempGameFolder root;
    const fs::path game = root.path() / "my game";  // does not exist yet
    REQUIRE(ensure_empty_project(game));
    CHECK(fs::is_regular_file(game / "main.json"));
    CHECK(fs::is_regular_file(game / "scenes" / "main.json"));
    CHECK(fs::is_directory(game / "scripts"));
    CHECK(fs::is_directory(game / "assets"));
    std::ifstream in(game / "scenes" / "main.json");
    const std::string scene((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    CHECK(scene.find("\"entities\": []") != std::string::npos);
    CHECK_FALSE(ensure_empty_project(game));  // a project already: nothing to do

    // A folder with other files but no main.json keeps them; an existing game is never touched.
    engine::test::TempGameFolder notes;
    notes.write("plan.md", "# plan");
    REQUIRE(ensure_empty_project(notes.path()));
    CHECK(fs::is_regular_file(notes.path() / "plan.md"));
    engine::test::TempGameFolder existing;
    existing.write("main.json", "{\"name\": \"X\"}");
    std::string error;
    CHECK_FALSE(ensure_empty_project(existing.path(), &error));
    CHECK(error.empty());
    CHECK_FALSE(fs::exists(existing.path() / "scenes"));
    CHECK_FALSE(ensure_empty_project(""));
}
