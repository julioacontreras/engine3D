#include "editor/ClaudeProcess.h"

#include "core/Log.h"

namespace engine::editor {

std::vector<std::string> build_claude_args(const ClaudeOptions& o) {
    std::vector<std::string> args = {o.executable.string(),
                                     "-p",
                                     "--input-format", "stream-json",
                                     "--output-format", "stream-json",
                                     "--verbose",
                                     "--include-partial-messages",
                                     "--permission-mode", o.permission_mode};
    if (!o.model.empty()) {
        args.push_back("--model");
        args.push_back(o.model);
    }
    if (!o.resume_session.empty()) {
        args.push_back("--resume");
        args.push_back(o.resume_session);
    }
    if (!o.system_prompt.empty()) {
        args.push_back("--append-system-prompt");
        args.push_back(o.system_prompt);
    }
    if (!o.allowed_tools.empty()) {
        args.push_back("--allowedTools");
        for (const std::string& t : o.allowed_tools) args.push_back(t);
    }
    for (const std::string& a : o.extra_args) args.push_back(a);
    return args;
}

bool ClaudeProcess::start(const ClaudeOptions& options, std::string& error) {
    stop();
    Process::Config cfg;
    cfg.args = build_claude_args(options);
    cfg.working_directory = options.working_dir;
    cfg.merge_stderr = true;
    eof_ = false;
    exit_code_ = -1;
    {
        std::lock_guard lock(mutex_);
        lines_.clear();
    }
    if (!process_.start(cfg, error)) return false;
    started_ = true;
    reader_ = std::thread([this] { read_loop(); });
    return true;
}

void ClaudeProcess::read_loop() {
    std::string pending;
    char buffer[8192];
    for (;;) {
        const std::size_t n = process_.read(buffer, sizeof(buffer));
        if (n == 0) break;
        pending.append(buffer, n);
        std::size_t start = 0;
        std::vector<std::string> complete;
        for (std::size_t nl; (nl = pending.find('\n', start)) != std::string::npos; start = nl + 1) {
            complete.emplace_back(pending, start, nl - start);
        }
        pending.erase(0, start);
        if (!complete.empty()) {
            std::lock_guard lock(mutex_);
            for (std::string& l : complete) lines_.push_back(std::move(l));
        }
    }
    {
        std::lock_guard lock(mutex_);
        if (!pending.empty()) lines_.push_back(std::move(pending));
    }
    // The output closed: the child exited (or was killed). Reap it for its exit code.
    for (int i = 0; i < 100 && process_.running(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    exit_code_ = process_.exit_code();
    eof_ = true;
}

bool ClaudeProcess::send(std::string_view line) {
    if (!started_ || eof_) return false;
    std::string data(line);
    data += '\n';
    return process_.write(data);
}

std::size_t ClaudeProcess::poll(std::vector<std::string>& out) {
    std::lock_guard lock(mutex_);
    const std::size_t n = lines_.size();
    for (std::string& l : lines_) out.push_back(std::move(l));
    lines_.clear();
    return n;
}

bool ClaudeProcess::finished() {
    if (!started_ || !eof_) return false;
    std::lock_guard lock(mutex_);
    return lines_.empty();
}

void ClaudeProcess::stop() {
    if (!started_) return;
    process_.kill(true);
    if (reader_.joinable()) reader_.join();
    process_.destroy();
    started_ = false;
}

}  // namespace engine::editor
