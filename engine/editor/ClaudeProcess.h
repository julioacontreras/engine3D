#pragma once

#include <atomic>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "platform/Process.h"

// One long-lived `claude` child process per conversation (so the conversation keeps its
// context): started with the game folder as its working directory, fed one JSON line per
// message, read on a thread that hands complete lines to the UI thread through a queue.
// Nothing here blocks the frame loop: send() writes a short line to a pipe, poll() only takes
// a mutex that the reader holds for a push.
namespace engine::editor {

struct ClaudeOptions {
    std::filesystem::path executable;     // the `claude` binary
    std::filesystem::path working_dir;    // the game folder
    std::string model;                    // --model; empty = Claude Code's default
    std::string resume_session;           // --resume <id>; empty = a new conversation
    std::string system_prompt;            // --append-system-prompt
    std::string permission_mode = "acceptEdits";
    std::vector<std::string> allowed_tools;  // --allowedTools entries, e.g. "Read(//path/**)"
    std::vector<std::string> extra_args;
};

// The argument list for the options (args[0] is the executable).
std::vector<std::string> build_claude_args(const ClaudeOptions& options);

class ClaudeProcess {
public:
    ClaudeProcess() = default;
    ~ClaudeProcess() { stop(); }
    ClaudeProcess(const ClaudeProcess&) = delete;
    ClaudeProcess& operator=(const ClaudeProcess&) = delete;

    // Starts the process and its reader thread. False (and `error`) if it cannot start.
    bool start(const ClaudeOptions& options, std::string& error);
    // Writes `line` and a newline. False if the process is gone.
    bool send(std::string_view line);
    // Moves the complete lines received since the last call to `out`; returns how many.
    std::size_t poll(std::vector<std::string>& out);
    // True once the process closed its output (it exited or was stopped) and every line was polled.
    bool finished();
    bool started() const { return started_; }
    int exit_code() const { return exit_code_.load(); }
    // Ends the process and joins the reader thread. Safe to call twice.
    void stop();

private:
    void read_loop();

    Process process_;
    std::thread reader_;
    std::mutex mutex_;
    std::deque<std::string> lines_;
    std::atomic<bool> eof_{false};
    std::atomic<int> exit_code_{-1};
    bool started_ = false;
};

}  // namespace engine::editor
