#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

// The list of past conversations of a game, kept in <game>/.editor/sessions.json. A
// conversation is a Claude Code session id (`claude --resume <id>`); the transcript itself
// lives in Claude Code's own store (~/.claude/projects/...), which load_transcript() reads to
// show the old messages again.
namespace engine::editor {

struct SessionInfo {
    std::string id;
    std::string title;          // the first request, shortened
    std::int64_t updated = 0;   // seconds since the epoch
};

class SessionStore {
public:
    // Reads <game_folder>/.editor/sessions.json (missing or broken = empty list).
    void load(const std::filesystem::path& game_folder);
    // Adds or updates a conversation (the title is kept once set) and saves the file.
    void touch(const std::string& id, const std::string& first_request, std::int64_t now_seconds);
    void remove(const std::string& id);
    // Most recently updated first.
    const std::vector<SessionInfo>& sessions() const { return sessions_; }
    const SessionInfo* find(const std::string& id) const;
    bool save() const;
    const std::filesystem::path& file() const { return file_; }

private:
    std::filesystem::path file_;
    std::vector<SessionInfo> sessions_;
};

// One displayed message of a stored conversation.
struct TranscriptItem {
    enum class Kind { User, Assistant, Tool };
    Kind kind = Kind::User;
    std::string text;
};

// Claude Code's transcript file of a session: ~/.claude/projects/<folder with every
// non-alphanumeric character replaced by '-'>/<id>.jsonl. Empty path if HOME is unknown.
std::filesystem::path transcript_path(const std::filesystem::path& game_folder, const std::string& session_id,
                                      const std::filesystem::path& home);
// The user and assistant messages of a transcript (text only; tool calls become one line each).
std::vector<TranscriptItem> load_transcript(const std::filesystem::path& file, std::string_view game_folder);

}  // namespace engine::editor
