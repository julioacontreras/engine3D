#include <catch2/catch_test_macros.hpp>

#include "editor/ChatModel.h"
#include "editor/ClaudeProtocol.h"

using namespace engine::editor;
using Kind = ChatMessage::Kind;

namespace {

void feed(ChatModel& model, const char* line, double now = 0.0) {
    for (const ChatEvent& e : parse_claude_line(line, model.game_folder())) model.apply(e, now);
}

}  // namespace

TEST_CASE("ChatModel: a turn with streamed text, a tool call and a result", "[editor][chat]") {
    ChatModel chat;
    chat.set_game_folder("/games/g");
    chat.begin_turn("make the HUD red", {}, 10.0);
    REQUIRE(chat.messages().size() == 2);
    CHECK(chat.messages()[0].kind == Kind::User);
    CHECK(chat.messages()[1].kind == Kind::Work);
    CHECK(chat.running());

    feed(chat, R"({"type":"system","subtype":"init","session_id":"sess-1","model":"claude-opus-5-5"})");
    CHECK(chat.session_id() == "sess-1");

    feed(chat, R"({"type":"stream_event","event":{"type":"content_block_start","content_block":{"type":"text"}},"api_message_id":"m1"})");
    feed(chat, R"({"type":"stream_event","event":{"type":"content_block_delta","delta":{"type":"text_delta","text":"I'll change "}},"api_message_id":"m1"})");
    feed(chat, R"({"type":"stream_event","event":{"type":"content_block_delta","delta":{"type":"text_delta","text":"the color."}},"api_message_id":"m1"})");
    // The complete message repeats the streamed text: not added twice.
    feed(chat, R"({"type":"assistant","message":{"id":"m1","content":[{"type":"text","text":"I'll change the color."},{"type":"tool_use","id":"t1","name":"Edit","input":{"file_path":"/games/g/scripts/hud.lua"}}]}})");
    feed(chat, R"({"type":"user","message":{"content":[{"type":"tool_result","tool_use_id":"t1","content":"ok"}]}})");
    feed(chat, R"({"type":"stream_event","event":{"type":"content_block_start","content_block":{"type":"text"}},"api_message_id":"m2"})");
    feed(chat, R"({"type":"stream_event","event":{"type":"content_block_delta","delta":{"type":"text_delta","text":"Done."}},"api_message_id":"m2"})");
    feed(chat, R"({"type":"assistant","message":{"id":"m2","content":[{"type":"text","text":"Done."}]}})");
    feed(chat, R"({"type":"result","is_error":false,"duration_ms":352000,"result":"Done.","session_id":"sess-1","total_cost_usd":0.5})", 400.0);

    CHECK_FALSE(chat.running());
    const auto& m = chat.messages();
    REQUIRE(m.size() == 4);  // user, work, reply, changed files
    CHECK(m[1].kind == Kind::Work);
    CHECK_FALSE(m[1].running);
    CHECK(m[1].duration_ms == 352000.0);
    REQUIRE(m[1].tools.size() == 1);
    CHECK(m[1].tools[0].summary == "Edit scripts/hud.lua");
    CHECK(m[1].tools[0].done);
    CHECK(m[2].kind == Kind::Assistant);
    CHECK(m[2].text == "I'll change the color.\n\nDone.");
    CHECK(m[3].kind == Kind::Changed);
    REQUIRE(m[3].files.size() == 1);
    CHECK(m[3].files[0] == "scripts/hud.lua");
    CHECK(chat.cost_usd() == 0.5);
}

TEST_CASE("ChatModel: text without deltas comes from the complete message or the result", "[editor][chat]") {
    ChatModel chat;
    chat.begin_turn("hi", {}, 0.0);
    feed(chat, R"({"type":"assistant","message":{"id":"m1","content":[{"type":"text","text":"Hello!"}]}})");
    feed(chat, R"({"type":"result","is_error":false,"duration_ms":1000,"result":"Hello!"})");
    REQUIRE(chat.messages().size() == 3);
    CHECK(chat.messages()[2].text == "Hello!");  // not "Hello!Hello!"

    ChatModel only_result;
    only_result.begin_turn("hi", {}, 0.0);
    feed(only_result, R"({"type":"result","is_error":false,"duration_ms":10,"result":"From the result"})");
    REQUIRE(only_result.messages().size() == 3);
    CHECK(only_result.messages()[2].text == "From the result");
}

TEST_CASE("ChatModel: a failed turn shows its error", "[editor][chat]") {
    ChatModel chat;
    chat.begin_turn("hi", {}, 0.0);
    feed(chat, R"({"type":"result","is_error":true,"duration_ms":50,"result":"Not logged in"})");
    CHECK_FALSE(chat.running());
    REQUIRE(chat.messages().size() == 3);
    CHECK(chat.messages()[2].kind == Kind::Error);
    CHECK(chat.messages()[2].text == "Not logged in");
    CHECK(chat.messages()[2].fix_text.empty());  // nothing the game can fix
}

TEST_CASE("ChatModel: a tool that fails is marked", "[editor][chat]") {
    ChatModel chat;
    chat.begin_turn("x", {}, 0.0);
    feed(chat, R"({"type":"assistant","message":{"id":"m","content":[{"type":"tool_use","id":"t","name":"Read","input":{"file_path":"nope"}}]}})");
    feed(chat, R"({"type":"user","message":{"content":[{"type":"tool_result","tool_use_id":"t","is_error":true,"content":"File does not exist"}]}})");
    const ToolLine& t = chat.messages()[1].tools.at(0);
    CHECK(t.done);
    CHECK(t.error);
    CHECK(t.detail == "File does not exist");
}

TEST_CASE("ChatModel: stopping and a dying process end the turn", "[editor][chat]") {
    ChatModel chat;
    chat.begin_turn("long job", {}, 5.0);
    chat.interrupted(65.0);
    CHECK_FALSE(chat.running());
    CHECK(chat.messages()[1].duration_ms == 60000.0);
    CHECK(chat.messages().back().kind == Kind::Info);

    ChatModel dying;
    dying.begin_turn("x", {}, 0.0);
    dying.process_exited(1, "claude: not logged in");
    CHECK_FALSE(dying.running());
    CHECK(dying.messages().back().kind == Kind::Error);
    CHECK(dying.messages().back().text.find("not logged in") != std::string::npos);

    // An exit while idle is not an error: the next request starts a new process.
    ChatModel idle;
    idle.process_exited(0, "");
    CHECK(idle.messages().empty());
}

TEST_CASE("ChatModel: hot reload notices collapse, game errors are counted and can be sent to Claude", "[editor][chat]") {
    ChatModel chat;
    chat.note_reload("scripts/a.lua changed; 1 script instance reloaded");
    chat.note_reload("scripts/b.lua changed; 1 script instance reloaded");
    REQUIRE(chat.messages().size() == 1);
    CHECK(chat.messages()[0].kind == Kind::Reloaded);
    CHECK(chat.messages()[0].text.find("b.lua") != std::string::npos);

    chat.add_game_error("Script error: scripts/a.lua: attempt to index a nil value");
    chat.add_game_error("Script error: scripts/a.lua: attempt to index a nil value");
    REQUIRE(chat.messages().size() == 2);
    CHECK(chat.messages()[1].kind == Kind::Error);
    CHECK(chat.messages()[1].count == 2);
    CHECK(chat.messages()[1].fix_text.find("attempt to index a nil value") != std::string::npos);
}

TEST_CASE("ChatModel: loading a stored conversation and clearing", "[editor][chat]") {
    ChatModel chat;
    chat.load_history({{TranscriptItem::Kind::User, "add a door"},
                       {TranscriptItem::Kind::Tool, "Write scenes/door.json"},
                       {TranscriptItem::Kind::Tool, "Edit scripts/door.lua"},
                       {TranscriptItem::Kind::Assistant, "Added the door."},
                       {TranscriptItem::Kind::User, "make it blue"},
                       {TranscriptItem::Kind::Assistant, "Done."}});
    const auto& m = chat.messages();
    REQUIRE(m.size() == 5);  // user, work (2 tools), reply, user, reply
    CHECK(m[1].kind == Kind::Work);
    CHECK(m[1].tools.size() == 2);
    CHECK(m[2].kind == Kind::Assistant);
    CHECK(chat.first_request() == "add a door");
    chat.clear();
    CHECK(chat.messages().empty());
    CHECK(chat.session_id().empty());
}
