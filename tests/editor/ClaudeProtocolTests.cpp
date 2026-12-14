#include <catch2/catch_test_macros.hpp>
#include <nlohmann/json.hpp>

#include "editor/ClaudeProtocol.h"

using namespace engine::editor;
using Kind = ChatEvent::Kind;

TEST_CASE("Claude protocol: the init line gives the session id and the model", "[editor][protocol]") {
    const auto events = parse_claude_line(
        R"({"type":"system","subtype":"init","cwd":"/g","session_id":"abc-123","model":"claude-opus-5-5","tools":[]})");
    REQUIRE(events.size() == 1);
    CHECK(events[0].kind == Kind::SessionInit);
    CHECK(events[0].session_id == "abc-123");
    CHECK(events[0].model == "claude-opus-5-5");
}

TEST_CASE("Claude protocol: streamed text deltas", "[editor][protocol]") {
    const auto start = parse_claude_line(
        R"({"type":"stream_event","event":{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}},"session_id":"s","parent_tool_use_id":null,"api_message_id":"msg_1"})");
    REQUIRE(start.size() == 1);
    CHECK(start[0].kind == Kind::TextBlockStart);

    const auto delta = parse_claude_line(
        R"({"type":"stream_event","event":{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello there,"}},"session_id":"s","parent_tool_use_id":null,"api_message_id":"msg_1"})");
    REQUIRE(delta.size() == 1);
    CHECK(delta[0].kind == Kind::TextDelta);
    CHECK(delta[0].text == "Hello there,");
    CHECK(delta[0].message_id == "msg_1");

    // Other stream events (message_start, thinking, input_json_delta, ...) carry nothing for the chat.
    const auto other = parse_claude_line(
        R"({"type":"stream_event","event":{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"a\""}},"session_id":"s"})");
    REQUIRE(other.size() == 1);
    CHECK(other[0].kind == Kind::Ignored);
}

TEST_CASE("Claude protocol: a complete assistant message with text and a tool call", "[editor][protocol]") {
    const auto events = parse_claude_line(
        R"({"type":"assistant","message":{"id":"msg_2","role":"assistant","content":[{"type":"text","text":"I will edit it."},{"type":"tool_use","id":"toolu_1","name":"Edit","input":{"file_path":"/games/g/scripts/hud.lua","old_string":"a","new_string":"b"}}]},"parent_tool_use_id":null,"session_id":"s"})",
        "/games/g");
    REQUIRE(events.size() == 2);
    CHECK(events[0].kind == Kind::AssistantText);
    CHECK(events[0].text == "I will edit it.");
    CHECK(events[0].message_id == "msg_2");
    CHECK(events[1].kind == Kind::ToolUse);
    CHECK(events[1].tool_id == "toolu_1");
    CHECK(events[1].tool_name == "Edit");
    CHECK(events[1].tool_summary == "Edit scripts/hud.lua");
    CHECK(events[1].file_path == "scripts/hud.lua");
}

TEST_CASE("Claude protocol: tool summaries", "[editor][protocol]") {
    std::string file;
    CHECK(summarize_tool("Write", R"({"file_path":"/g/scenes/main.json","content":"{}"})", "/g", &file) == "Write scenes/main.json");
    CHECK(file == "scenes/main.json");
    file.clear();
    CHECK(summarize_tool("Read", R"({"file_path":"/g/main.json"})", "/g", &file) == "Read main.json");
    CHECK(file.empty());  // only tools that write report a file
    CHECK(summarize_tool("Bash", R"({"command":"ls -la\necho"})", "/g") == "Run ls -la");
    CHECK(summarize_tool("Grep", R"({"pattern":"hud"})", "/g") == "Search hud");
    CHECK(summarize_tool("SomethingNew", "{}", "/g") == "SomethingNew");
    // macOS reports /private/tmp for /tmp.
    CHECK(relative_to("/private/tmp/x/scripts/a.lua", "/tmp/x") == "scripts/a.lua");
    CHECK(relative_to("/elsewhere/a.lua", "/tmp/x") == "/elsewhere/a.lua");
}

TEST_CASE("Claude protocol: tool results, plain and with content parts", "[editor][protocol]") {
    const auto plain = parse_claude_line(
        R"({"type":"user","message":{"role":"user","content":[{"tool_use_id":"toolu_1","type":"tool_result","content":"File created"}]},"session_id":"s"})");
    REQUIRE(plain.size() == 1);
    CHECK(plain[0].kind == Kind::ToolResult);
    CHECK(plain[0].tool_id == "toolu_1");
    CHECK(plain[0].text == "File created");
    CHECK_FALSE(plain[0].is_error);

    const auto parts = parse_claude_line(
        R"({"type":"user","message":{"role":"user","content":[{"tool_use_id":"toolu_2","type":"tool_result","is_error":true,"content":[{"type":"text","text":"no such "},{"type":"text","text":"file"}]}]}})");
    REQUIRE(parts.size() == 1);
    CHECK(parts[0].is_error);
    CHECK(parts[0].text == "no such file");
}

TEST_CASE("Claude protocol: the result line ends a turn", "[editor][protocol]") {
    const auto events = parse_claude_line(
        R"({"type":"result","subtype":"success","is_error":false,"duration_ms":352100,"duration_api_ms":2274,"result":"Done.","session_id":"abc","total_cost_usd":0.31})");
    REQUIRE(events.size() == 1);
    CHECK(events[0].kind == Kind::TurnResult);
    CHECK(events[0].duration_ms == 352100.0);
    CHECK(events[0].text == "Done.");
    CHECK(events[0].session_id == "abc");
    CHECK(events[0].cost_usd == 0.31);
    CHECK_FALSE(events[0].is_error);

    const auto failed = parse_claude_line(R"({"type":"result","subtype":"error_during_execution","is_error":true,"errors":["boom","bang"]})");
    REQUIRE(failed.size() == 1);
    CHECK(failed[0].is_error);
    CHECK(failed[0].text == "boom\nbang\n");
}

TEST_CASE("Claude protocol: output of subagents and unknown lines stay out of the chat", "[editor][protocol]") {
    const auto sub = parse_claude_line(
        R"({"type":"assistant","message":{"id":"m","content":[{"type":"text","text":"inner"}]},"parent_tool_use_id":"toolu_9"})");
    REQUIRE(sub.size() == 1);
    CHECK(sub[0].kind == Kind::Ignored);
    const auto rate = parse_claude_line(R"({"type":"rate_limit_event","rate_limit_info":{}})");
    REQUIRE(rate.size() == 1);
    CHECK(rate[0].kind == Kind::Ignored);
    CHECK(parse_claude_line("").empty());
    CHECK(parse_claude_line("\n").empty());
}

TEST_CASE("Claude protocol: a line that is not JSON is kept as text", "[editor][protocol]") {
    const auto events = parse_claude_line("Error: not logged in\r\n");
    REQUIRE(events.size() == 1);
    CHECK(events[0].kind == Kind::Ignored);
    CHECK(events[0].text == "Error: not logged in");
}

TEST_CASE("Claude protocol: input lines", "[editor][protocol]") {
    const auto j = nlohmann::json::parse(make_user_message("make the sky \"orange\"", {"/tmp/ref.png"}));
    CHECK(j["type"] == "user");
    CHECK(j["message"]["role"] == "user");
    const std::string content = j["message"]["content"];
    CHECK(content.starts_with("make the sky \"orange\""));
    CHECK(content.find("/tmp/ref.png") != std::string::npos);

    const auto plain = nlohmann::json::parse(make_user_message("hi", {}));
    CHECK(plain["message"]["content"] == "hi");

    const auto stop = nlohmann::json::parse(make_interrupt_request("req_1"));
    CHECK(stop["type"] == "control_request");
    CHECK(stop["request_id"] == "req_1");
    CHECK(stop["request"]["subtype"] == "interrupt");
    // One line each: the protocol is line based.
    CHECK(make_user_message("a\nb", {}).find('\n') == std::string::npos);
}

TEST_CASE("AskUserQuestion tool calls carry their questions", "[editor][protocol]") {
    const auto events = parse_claude_line(
        R"({"type":"assistant","message":{"id":"m1","content":[{"type":"tool_use","id":"t1","name":"AskUserQuestion","input":{"questions":[{"header":"Style","question":"Which style?","multiSelect":false,"options":[{"label":"Low poly","description":"Flat colors"},{"label":"Realistic"}]}]}}]}})");
    REQUIRE(events.size() == 1);
    REQUIRE(events[0].questions.size() == 1);
    CHECK(events[0].questions[0].question == "Which style?");
    REQUIRE(events[0].questions[0].options.size() == 2);
    CHECK(events[0].questions[0].options[0].label == "Low poly");
    CHECK(events[0].questions[0].options[0].description == "Flat colors");
}
