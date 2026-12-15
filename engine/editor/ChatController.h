#pragma once

#include <deque>
#include <filesystem>
#include <mutex>
#include <string>
#include <vector>

#include "core/Log.h"
#include "editor/ChatModel.h"
#include "editor/ClaudeProcess.h"
#include "editor/ProjectContext.h"
#include "editor/SessionStore.h"

// Connects the chat to Claude Code: owns the child process (one per conversation), turns its
// output lines into ChatModel changes, keeps the list of past conversations, and receives the
// engine's log lines (hot reload notices, errors) for the chat and the console. Everything
// runs on the UI thread except the process's reader thread (inside ClaudeProcess) and
// on_log(), which may be called from any thread.
namespace engine::editor {

struct ChatControllerConfig {
    std::filesystem::path game_folder;
    std::filesystem::path claude_path;   // empty = look for `claude` (PATH and the usual install folders)
    std::filesystem::path home;          // where ~/.claude lives; empty = $HOME
    EngineDocs docs;
    std::string permission_mode = "auto";
    bool write_claude_md = true;
};

struct LogLine {
    log::Level level = log::Level::Info;
    std::string text;
};

class ChatController {
public:
    ~ChatController() { shutdown(); }

    void init(const ChatControllerConfig& config);
    void shutdown();
    // Once per frame: drains the process's lines and the log queue, watches a stop request.
    void update(double now_seconds);

    // Sends a request (starting the process if needed). False if Claude Code is not available
    // or a turn is already running.
    bool send(const std::string& text, const std::vector<std::string>& attachments, double now_seconds);
    // Context added to the next request Claude Code receives (not shown in the chat): what is
    // selected in the Scene tab (kept until changed; empty = nothing), and notes of edits made by
    // hand (sent once). See docs/scene-editor.md.
    void set_selection_context(std::string text) { selection_context_ = std::move(text); }
    const std::string& selection_context() const { return selection_context_; }
    // The Scene tab hands its current note every frame; context_sends() counts the requests that
    // carried one, so the tab knows when to start a new note.
    void set_edit_notes(std::string text) { notes_ = std::move(text); }
    std::uint64_t context_sends() const { return context_sends_; }
    // The text sent for `text` with the context above (what send() hands to Claude Code).
    std::string with_context(const std::string& text) const;
    // Interrupts the running turn.
    void stop(double now_seconds);
    // A new conversation (a new process on the next send).
    void new_chat();
    // Continues an earlier conversation (`--resume`), showing its messages again.
    void resume(const std::string& session_id);
    // "" = Claude Code's default, else a --model value ("opus", "sonnet", "haiku" or a full id).
    void set_model_choice(const std::string& choice);
    const std::string& model_choice() const { return model_choice_; }
    // How closely references are followed (in the system prompt; a change applies from the next request).
    void set_fidelity(Fidelity fidelity);
    Fidelity fidelity() const { return fidelity_; }

    bool claude_available() const { return !claude_path_.empty(); }
    const std::filesystem::path& claude_path() const { return claude_path_; }
    ChatModel& chat() { return chat_; }
    const ChatModel& chat() const { return chat_; }
    SessionStore& store() { return store_; }
    const std::filesystem::path& game_folder() const { return config_.game_folder; }
    const EngineDocs& docs() const { return config_.docs; }
    bool wrote_claude_md() const { return wrote_claude_md_; }

    // Thread-safe: the log callback.
    void on_log(log::Level level, std::string_view text);
    // The engine's log (info and above), newest last; for the console panel.
    const std::deque<LogLine>& console() const { return console_; }
    void clear_console() { console_.clear(); }
    std::uint64_t console_revision() const { return console_revision_; }

private:
    bool ensure_process(std::string& error);
    void handle_line(const std::string& line, double now_seconds);
    void handle_log(const LogLine& line);
    void kill_process();

    ChatControllerConfig config_;
    std::filesystem::path claude_path_;
    ChatModel chat_;
    SessionStore store_;
    ClaudeProcess process_;
    std::string model_choice_;
    Fidelity fidelity_ = Fidelity::Faithful;
    std::string diagnostics_;  // the process's last non-JSON lines
    bool wrote_claude_md_ = false;
    bool restart_needed_ = false;  // the model or the fidelity changed: the next send starts a new process (resumed)
    double stop_requested_at_ = -1.0;
    std::string game_folder_text_;
    std::string selection_context_;
    std::string notes_;
    std::uint64_t context_sends_ = 0;

    std::mutex log_mutex_;
    std::vector<LogLine> log_queue_;
    std::deque<LogLine> console_;
    std::uint64_t console_revision_ = 0;
    std::uint64_t request_counter_ = 0;
};

}  // namespace engine::editor
