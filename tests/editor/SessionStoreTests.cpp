#include <catch2/catch_test_macros.hpp>

#include <fstream>

#include "TempGameFolder.h"
#include "editor/SessionStore.h"

using namespace engine::editor;

TEST_CASE("SessionStore: sessions persist in the game folder, newest first", "[editor][sessions]") {
    engine::test::TempGameFolder folder;
    {
        SessionStore store;
        store.load(folder.path());
        CHECK(store.sessions().empty());
        store.touch("aaa", "add fireflies at night", 1000);
        store.touch("bbb", "make the HUD\nred and bigger", 2000);
        store.touch("aaa", "ignored: the title is kept", 3000);
    }
    CHECK(std::filesystem::exists(folder.path() / ".editor" / "sessions.json"));
    SessionStore again;
    again.load(folder.path());
    REQUIRE(again.sessions().size() == 2);
    CHECK(again.sessions()[0].id == "aaa");  // touched last
    CHECK(again.sessions()[0].title == "add fireflies at night");
    CHECK(again.sessions()[0].updated == 3000);
    CHECK(again.sessions()[1].title == "make the HUD red and bigger");  // one line
    REQUIRE(again.find("bbb") != nullptr);
    CHECK(again.find("zzz") == nullptr);
}

TEST_CASE("SessionStore: long titles are shortened, removal is saved, a broken file is empty", "[editor][sessions]") {
    engine::test::TempGameFolder folder;
    SessionStore store;
    store.load(folder.path());
    store.touch("a", std::string(300, 'x'), 1);
    CHECK(store.sessions()[0].title.size() < 80);
    store.touch("b", "second", 2);
    store.remove("a");
    SessionStore reloaded;
    reloaded.load(folder.path());
    REQUIRE(reloaded.sessions().size() == 1);
    CHECK(reloaded.sessions()[0].id == "b");

    folder.write(".editor/sessions.json", "{ not json");
    SessionStore broken;
    broken.load(folder.path());
    CHECK(broken.sessions().empty());
    broken.touch("c", "works again", 5);  // and it can write again
    CHECK(broken.sessions().size() == 1);
}

TEST_CASE("SessionStore: Claude Code's transcript path and reading it", "[editor][sessions]") {
    const auto path = transcript_path("/Users/me/my game", "abc-1", "/Users/me");
    CHECK(path == std::filesystem::path("/Users/me/.claude/projects/-Users-me-my-game/abc-1.jsonl"));
    CHECK(transcript_path("/x", "id", "").empty());

    engine::test::TempGameFolder folder;
    folder.write("t.jsonl",
                 R"({"type":"summary","summary":"x"})" "\n"
                 R"({"type":"user","message":{"role":"user","content":"add a door"}})" "\n"
                 R"({"type":"assistant","message":{"content":[{"type":"text","text":"On it."},{"type":"tool_use","id":"t","name":"Write","input":{"file_path":"/g/scenes/door.json"}}]}})" "\n"
                 R"({"type":"user","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"t","content":"ok"}]}})" "\n"
                 R"({"type":"user","isSidechain":true,"message":{"role":"user","content":"hidden"}})" "\n"
                 R"({"type":"assistant","message":{"content":[{"type":"text","text":"Added."}]}})" "\n");
    const auto items = load_transcript(folder.path() / "t.jsonl", "/g");
    REQUIRE(items.size() == 4);
    CHECK(items[0].kind == TranscriptItem::Kind::User);
    CHECK(items[0].text == "add a door");
    CHECK(items[1].kind == TranscriptItem::Kind::Assistant);
    CHECK(items[2].kind == TranscriptItem::Kind::Tool);
    CHECK(items[2].text == "Write scenes/door.json");
    CHECK(items[3].text == "Added.");
    CHECK(load_transcript(folder.path() / "missing.jsonl", "/g").empty());
}
