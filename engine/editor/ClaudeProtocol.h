#pragma once

#include <string>
#include <string_view>
#include <vector>

// Claude Code's stream-json protocol (`claude -p --input-format stream-json --output-format
// stream-json --verbose --include-partial-messages`): one JSON object per line in both
// directions. This file turns the output lines into a few plain events for the chat, and
// builds the input lines. No ImGui, no process: it is tested with canned lines.
namespace engine::editor {

// One question of Claude Code's AskUserQuestion tool.
struct AskOption {
    std::string label;
    std::string description;
};
struct AskQuestion {
    std::string header;
    std::string question;
    bool multi_select = false;
    std::vector<AskOption> options;
};

struct ChatEvent {
    enum class Kind {
        SessionInit,    // system/init: session_id, model
        TextBlockStart, // a new text block of an assistant message begins (streaming)
        TextDelta,      // streamed text: text; message_id says which message
        AssistantText,  // a complete assistant message's text block (message_id): the fallback
                        // when no deltas came, and a duplicate of the deltas when they did
        ToolUse,        // a tool call: tool_id, tool_name, tool_summary, file_path
        ToolResult,     // the result of tool_id: is_error, text
        TurnResult,     // the turn ended: duration_ms, is_error, text (the final message or the error)
        Error,          // an error line (api_error, a failed request): text
        Ignored,        // anything else (hooks, rate limits, thinking, ...); `text` holds a line that was not JSON
    };
    Kind kind = Kind::Ignored;
    std::string session_id;
    std::string model;
    std::string message_id;
    std::string text;
    std::string tool_id;
    std::string tool_name;
    std::string tool_summary;  // one line: "Edit scripts/game.lua", "Run ls", "Read scenes/main.json"
    std::vector<AskQuestion> questions;  // ToolUse of AskUserQuestion
    std::string file_path;     // for tools that write a file (Write, Edit, MultiEdit, NotebookEdit)
    bool is_error = false;
    double duration_ms = 0.0;
    double cost_usd = 0.0;
};

// Parses one output line into events. A line that is not JSON (a stderr line, a banner) gives
// one Ignored event with the raw text in `text`, so the caller can keep it for diagnostics.
// `game_folder` (may be empty) makes tool summaries and file paths game-relative.
std::vector<ChatEvent> parse_claude_line(std::string_view line, std::string_view game_folder = {});

// Input lines (without the trailing newline). `attachments` are file paths the user attached
// with "+": they are named in the message so Claude Code reads them (it reads images too).
std::string make_user_message(std::string_view text, const std::vector<std::string>& attachments);
// Asks Claude Code to stop the running turn; it ends the turn with a result line.
std::string make_interrupt_request(std::string_view request_id);

// A short summary of a tool call for the work log. `file_path` (optional) receives the
// game-relative path of a file the tool writes.
std::string summarize_tool(std::string_view tool_name, std::string_view input_json, std::string_view game_folder,
                           std::string* file_path = nullptr);

// Makes `path` relative to `folder` when it is inside it (generic separators); else unchanged.
std::string relative_to(std::string_view path, std::string_view folder);

}  // namespace engine::editor
