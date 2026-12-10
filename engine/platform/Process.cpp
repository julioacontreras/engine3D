#include "platform/Process.h"

#include <SDL3/SDL.h>

#include <cstdlib>

#include "core/Log.h"

namespace engine {

Process::~Process() { destroy(); }

bool Process::start(const Config& config, std::string& error) {
    if (process_ != nullptr) {
        error = "process already started";
        return false;
    }
    if (config.args.empty()) {
        error = "no program given";
        return false;
    }
    std::vector<const char*> argv;
    argv.reserve(config.args.size() + 1);
    for (const std::string& a : config.args) argv.push_back(a.c_str());
    argv.push_back(nullptr);

    SDL_Environment* env = nullptr;
    const SDL_PropertiesID props = SDL_CreateProperties();
    SDL_SetPointerProperty(props, SDL_PROP_PROCESS_CREATE_ARGS_POINTER, argv.data());
    SDL_SetNumberProperty(props, SDL_PROP_PROCESS_CREATE_STDIN_NUMBER, SDL_PROCESS_STDIO_APP);
    SDL_SetNumberProperty(props, SDL_PROP_PROCESS_CREATE_STDOUT_NUMBER, SDL_PROCESS_STDIO_APP);
    if (config.merge_stderr) {
        SDL_SetBooleanProperty(props, SDL_PROP_PROCESS_CREATE_STDERR_TO_STDOUT_BOOLEAN, true);
    } else {
        SDL_SetNumberProperty(props, SDL_PROP_PROCESS_CREATE_STDERR_NUMBER, SDL_PROCESS_STDIO_NULL);
    }
    const std::string cwd = config.working_directory.string();
    if (!cwd.empty()) SDL_SetStringProperty(props, SDL_PROP_PROCESS_CREATE_WORKING_DIRECTORY_STRING, cwd.c_str());
    if (!config.environment.empty()) {
        env = SDL_CreateEnvironment(true);
        for (const auto& [k, v] : config.environment) SDL_SetEnvironmentVariable(env, k.c_str(), v.c_str(), true);
        SDL_SetPointerProperty(props, SDL_PROP_PROCESS_CREATE_ENVIRONMENT_POINTER, env);
    }
    SDL_Process* p = SDL_CreateProcessWithProperties(props);
    SDL_DestroyProperties(props);
    if (env != nullptr) SDL_DestroyEnvironment(env);
    if (p == nullptr) {
        error = SDL_GetError();
        return false;
    }
    process_ = p;
    input_ = SDL_GetProcessInput(p);
    output_ = SDL_GetProcessOutput(p);
    input_closed_ = false;
    exited_ = false;
    closing_ = false;
    exit_code_ = -1;
    return true;
}

std::size_t Process::read(char* buffer, std::size_t capacity) {
    if (output_ == nullptr) return 0;
    auto* io = static_cast<SDL_IOStream*>(output_);
    // SDL's process pipes are non-blocking: "no data yet" is a zero-byte read with the status
    // NOT_READY, so wait for data here (2 ms steps) until the child closes its output.
    for (;;) {
        const std::size_t n = SDL_ReadIO(io, buffer, capacity);
        if (n > 0) return n;
        if (closing_.load() || SDL_GetIOStatus(io) != SDL_IO_STATUS_NOT_READY) return 0;
        SDL_Delay(2);
    }
}

bool Process::write(std::string_view data) {
    std::lock_guard lock(mutex_);
    if (input_ == nullptr || input_closed_) return false;
    auto* io = static_cast<SDL_IOStream*>(input_);
    // The pipe is non-blocking too: a message larger than the pipe's buffer is written in parts.
    std::size_t done = 0;
    int idle_steps = 0;
    while (done < data.size()) {
        const std::size_t n = SDL_WriteIO(io, data.data() + done, data.size() - done);
        done += n;
        if (n > 0) {
            idle_steps = 0;
            continue;
        }
        if (SDL_GetIOStatus(io) != SDL_IO_STATUS_NOT_READY || ++idle_steps > 2500) return false;  // 5 s without progress
        SDL_Delay(2);
    }
    return true;
}

bool Process::running() {
    std::lock_guard lock(mutex_);
    if (process_ == nullptr || exited_) return false;
    int code = 0;
    if (SDL_WaitProcess(static_cast<SDL_Process*>(process_), false, &code)) {
        exited_ = true;
        exit_code_ = code;
        return false;
    }
    return true;
}

void Process::kill(bool force) {
    closing_ = true;
    std::lock_guard lock(mutex_);
    if (process_ == nullptr || exited_) return;
    SDL_KillProcess(static_cast<SDL_Process*>(process_), force);
}

void Process::destroy() {
    if (process_ == nullptr) return;
    closing_ = true;
    {
        std::lock_guard lock(mutex_);
        if (!exited_) SDL_KillProcess(static_cast<SDL_Process*>(process_), true);
        // SDL_DestroyProcess closes the pipes it owns, including the input stream.
        SDL_DestroyProcess(static_cast<SDL_Process*>(process_));
        process_ = nullptr;
        input_ = nullptr;
        output_ = nullptr;
        input_closed_ = true;
        exited_ = true;
    }
}

std::filesystem::path find_executable(std::string_view name) {
    namespace fs = std::filesystem;
    std::vector<fs::path> dirs;
    if (const char* path = std::getenv("PATH")) {
        std::string_view p = path;
#ifdef _WIN32
        constexpr char sep = ';';
#else
        constexpr char sep = ':';
#endif
        while (!p.empty()) {
            const std::size_t i = p.find(sep);
            const std::string_view part = p.substr(0, i);
            if (!part.empty()) dirs.emplace_back(part);
            if (i == std::string_view::npos) break;
            p.remove_prefix(i + 1);
        }
    }
    if (const char* home = std::getenv("HOME")) {
        dirs.emplace_back(fs::path(home) / ".local" / "bin");
        dirs.emplace_back(fs::path(home) / ".claude" / "local");
    }
    dirs.emplace_back("/opt/homebrew/bin");
    dirs.emplace_back("/usr/local/bin");
    for (const fs::path& d : dirs) {
        std::error_code ec;
        const fs::path candidate = d / std::string(name);
        if (fs::is_regular_file(candidate, ec)) return candidate;
    }
    return {};
}

}  // namespace engine
