#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "editor/ClaudeProtocol.h"
#include "editor/SessionStore.h"

// The conversation as the chat panel shows it: what Claude Code's events and the user's
// actions add up to. No ImGui and no process, so it is tested with canned events.
//
// A turn is: the user's message, a "Worked for ..." row (the tool calls), the reply text,
// and a line listing the files the turn changed.
namespace engine::editor {

struct ToolLine {
    std::string id;
    std::string summary;  // "Edit scenes/main.json"
    std::string file;     // game-relative path of a written file, else empty
    bool done = false;
    bool error = false;
    std::string detail;   // the tool's error text
};

struct ChatMessage {
    enum class Kind {
        User,       // text, attachments
        Assistant,  // text (markdown)
        Work,       // tools, duration_ms, running, expanded
        Changed,    // files: the files a turn wrote
        Reloaded,   // text: what the engine hot reloaded (one line)
        Error,      // text; fix_text non-empty = "Ask Claude to fix it" is offered
        Question,   // questions: Claude asked the user to choose (AskUserQuestion)
        Info,       // text: a plain note ("Stopped", "Resumed an earlier chat")
    };
    Kind kind = Kind::Info;
    std::string text;
    std::vector<std::string> attachments;
    std::vector<ToolLine> tools;
    std::vector<std::string> files;
    double duration_ms = 0.0;
    double started_s = 0.0;  // Work: when the turn began (the caller's clock)
    bool running = false;
    bool expanded = false;
    std::vector<AskQuestion> questions;      // Question
    std::vector<std::vector<int>> selected;  // Question: chosen option indices per question
    bool answered = false;                   // Question: the answer was sent
    std::string fix_text;    // Error: what to send to Claude Code to fix it
    int count = 1;           // Error: how often the same error was reported
};

class ChatModel {
public:
    void set_game_folder(std::string folder) { game_folder_ = std::move(folder); }
    const std::string& game_folder() const { return game_folder_; }

    // The user sent a request: adds the user's message and the work row, and the turn runs
    // until a TurnResult (or interrupted() / process_exited()).
    void begin_turn(const std::string& text, const std::vector<std::string>& attachments, double now_seconds);
    void apply(const ChatEvent& event, double now_seconds);

    // The user stopped the turn and Claude Code did not (or could not) end it itself.
    void interrupted(double now_seconds);
    // The process ended. `diagnostics` = its last non-JSON output lines.
    void process_exited(int exit_code, const std::string& diagnostics);

    // The engine's hot reload reported something about `file` ("scripts/game.lua").
    void note_reload(const std::string& line);
    // The game logged an error (a failed reload, a Lua error). The same text in a row is counted.
    void add_game_error(const std::string& text);
    void add_info(const std::string& text);
    void add_error(const std::string& text);

    // Replaces the messages with a stored conversation.
    void load_history(const std::vector<TranscriptItem>& items);
    void clear();

    bool running() const { return running_; }
    const std::string& session_id() const { return session_id_; }
    void set_session_id(std::string id) { session_id_ = std::move(id); }
    const std::string& first_request() const { return first_request_; }
    const std::string& model() const { return model_; }
    std::vector<ChatMessage>& messages() { return messages_; }
    const std::vector<ChatMessage>& messages() const { return messages_; }
    // Grows with every change (the panel scrolls to the end when it did).
    std::uint64_t revision() const { return revision_; }
    // Total cost of the turns of this chat, USD (as Claude Code reports it).
    double cost_usd() const { return cost_usd_; }
    // Files the running (or last) turn wrote.
    const std::vector<std::string>& turn_files() const { return turn_files_; }

private:
    ChatMessage* work();
    ChatMessage& assistant();
    void finish_turn(double duration_ms);

    std::string game_folder_;
    std::vector<ChatMessage> messages_;
    std::string session_id_, first_request_, model_;
    bool running_ = false;
    int work_index_ = -1;       // the running turn's Work message
    int assistant_index_ = -1;  // the running turn's Assistant message
    std::vector<std::string> streamed_ids_;
    std::vector<std::string> turn_files_;
    double turn_started_s_ = 0.0;
    double cost_usd_ = 0.0;
    std::uint64_t revision_ = 0;
};

}  // namespace engine::editor
