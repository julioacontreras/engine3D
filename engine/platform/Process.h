#pragma once

#include <atomic>
#include <cstddef>
#include <filesystem>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

// A child process with its standard input and output connected to pipes (SDL's process API
// stays inside platform/Process.cpp). Used by the editor to talk to Claude Code, but generic.
//
// Threading: read() blocks, so call it from a reader thread. write(),
// running() and kill() may be called from another thread while read() blocks. destroy()
// (and the destructor) must run after the reader thread has returned: kill() makes read()
// return 0, so the order is kill(), join the reader, destroy().
namespace engine {

class Process {
public:
    struct Config {
        std::vector<std::string> args;        // args[0] is the program; looked up on PATH
        std::filesystem::path working_directory;  // empty = inherit
        // Extra environment variables (name, value); the rest is inherited.
        std::vector<std::pair<std::string, std::string>> environment;
        bool merge_stderr = true;             // standard error goes to the same pipe as output
    };

    Process() = default;
    ~Process();
    Process(const Process&) = delete;
    Process& operator=(const Process&) = delete;

    // Starts the program. Returns false (and sets `error`) if it cannot be started.
    bool start(const Config& config, std::string& error);

    // Blocks until output is available; returns the number of bytes read into `buffer`,
    // or 0 when the child closed its output (it exited or was killed).
    std::size_t read(char* buffer, std::size_t capacity);

    // Writes all of `data` to the child's standard input and flushes. False if the pipe is closed.
    bool write(std::string_view data);

    // True until the child has exited (non-blocking).
    bool running();
    // Exit code once running() is false; -1 if unknown.
    int exit_code() const { return exit_code_; }
    // Ends the child (SIGTERM; force = SIGKILL). Safe to call twice.
    void kill(bool force = false);
    void destroy();

    bool started() const { return process_ != nullptr; }

private:
    void* process_ = nullptr;  // SDL_Process*
    void* input_ = nullptr;    // SDL_IOStream*, owned by the process
    void* output_ = nullptr;
    std::mutex mutex_;         // guards input_ and the exit state
    bool input_closed_ = false;
    bool exited_ = false;
    std::atomic<bool> closing_{false};  // destroy() began: a waiting read() returns
    int exit_code_ = -1;
};

// Finds an executable by name: the PATH, then the usual install folders of user-level tools
// (~/.local/bin, /opt/homebrew/bin, /usr/local/bin) because a program started from the
// desktop does not inherit the shell's PATH. Empty if not found.
std::filesystem::path find_executable(std::string_view name);

}  // namespace engine
