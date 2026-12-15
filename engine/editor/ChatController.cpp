#include "editor/ChatController.h"

#include <chrono>
#include <cstdlib>

namespace engine::editor {
namespace {

std::int64_t epoch_seconds() {
    return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

// "Hot reload: scripts/game.lua changed; 1 script instance reloaded" -> the part after "Hot reload: ".
bool is_reload_line(std::string_view text) { return text.starts_with("Hot reload: "); }

}  // namespace

void ChatController::init(const ChatControllerConfig& config) {
    config_ = config;
    game_folder_text_ = config.game_folder.string();
    chat_.set_game_folder(game_folder_text_);
    if (config_.home.empty()) {
        if (const char* h = std::getenv("HOME")) config_.home = h;
    }
    claude_path_ = config.claude_path.empty() ? find_executable("claude") : config.claude_path;
    store_.load(config.game_folder);
    // The editor opens on the last conversation of this simulation (the history button has the older ones).
    if (!store_.sessions().empty()) resume(store_.sessions().front().id);
    if (config.write_claude_md && !config.game_folder.empty()) {
        wrote_claude_md_ = ensure_claude_md(config.docs, config.game_folder);
    }
}

void ChatController::shutdown() { kill_process(); }

void ChatController::kill_process() {
    process_.stop();
    stop_requested_at_ = -1.0;
}

bool ChatController::ensure_process(std::string& error) {
    if (process_.started() && !process_.finished() && !restart_needed_) return true;
    kill_process();
    restart_needed_ = false;
    if (claude_path_.empty()) {
        error = "Claude Code was not found";
        return false;
    }
    ClaudeOptions o;
    o.executable = claude_path_;
    o.working_dir = config_.game_folder;
    o.model = model_choice_;
    o.resume_session = chat_.session_id();
    o.system_prompt = system_prompt_addition(config_.docs, fidelity_);
    o.permission_mode = config_.permission_mode;
    o.allowed_tools = docs_allowed_tools(config_.docs);
    diagnostics_.clear();
    return process_.start(o, error);
}

bool ChatController::send(const std::string& text, const std::vector<std::string>& attachments, double now_seconds) {
    if (chat_.running() || text.empty()) return false;
    std::string error;
    if (!ensure_process(error)) {
        chat_.add_error("Could not start Claude Code: " + error);
        return false;
    }
    chat_.begin_turn(text, attachments, now_seconds);
    if (!process_.send(make_user_message(with_context(text), attachments))) {
        chat_.process_exited(process_.exit_code(), diagnostics_);
        return false;
    }
    if (!notes_.empty()) {
        notes_.clear();
        ++context_sends_;
    }
    if (!chat_.session_id().empty()) store_.touch(chat_.session_id(), chat_.first_request(), epoch_seconds());
    return true;
}

std::string ChatController::with_context(const std::string& text) const {
    if (notes_.empty() && selection_context_.empty()) return text;
    std::string out = text + "\n\n<editor-context>";
    if (!notes_.empty()) out += "\n" + notes_;
    if (!selection_context_.empty()) out += "\n" + selection_context_;
    out += "\n</editor-context>";
    return out;
}

void ChatController::stop(double now_seconds) {
    if (!chat_.running()) return;
    process_.send(make_interrupt_request("req_stop_" + std::to_string(++request_counter_)));
    stop_requested_at_ = now_seconds;
}

void ChatController::new_chat() {
    kill_process();
    chat_.clear();
    restart_needed_ = false;
}

void ChatController::resume(const std::string& session_id) {
    kill_process();
    chat_.clear();
    chat_.set_session_id(session_id);
    const std::filesystem::path file = transcript_path(config_.game_folder, session_id, config_.home);
    const std::vector<TranscriptItem> items = load_transcript(file, game_folder_text_);
    const std::string id = session_id;
    if (!items.empty()) {
        chat_.load_history(items);
        chat_.set_session_id(id);
    } else {
        chat_.add_info("Resumed an earlier chat (its messages are not available here).");
    }
}

void ChatController::set_model_choice(const std::string& choice) {
    if (choice == model_choice_) return;
    model_choice_ = choice;
    if (process_.started()) restart_needed_ = true;  // resumed with the new model at the next request
}

void ChatController::set_fidelity(Fidelity fidelity) {
    if (fidelity == fidelity_) return;
    fidelity_ = fidelity;
    if (process_.started()) restart_needed_ = true;  // resumed with the new instructions at the next request
}

void ChatController::on_log(log::Level level, std::string_view text) {
    if (level < log::Level::Info) return;
    std::lock_guard lock(log_mutex_);
    if (log_queue_.size() < 2000) log_queue_.push_back({level, std::string(text)});
}

void ChatController::handle_log(const LogLine& line) {
    console_.push_back(line);
    if (console_.size() > 1000) console_.pop_front();
    ++console_revision_;
    if (is_reload_line(line.text)) {
        chat_.note_reload(line.text.substr(std::string_view("Hot reload: ").size()));
    } else if (line.level >= log::Level::Error) {
        chat_.add_game_error(line.text);
    }
}

void ChatController::handle_line(const std::string& line, double now_seconds) {
    for (ChatEvent e : parse_claude_line(line, game_folder_text_)) {
        if (e.kind == ChatEvent::Kind::Ignored) {
            // Output that is not an event (a stderr line): kept for the error message if the process dies.
            if (!e.text.empty()) {
                diagnostics_ += e.text + "\n";
                if (diagnostics_.size() > 1200) diagnostics_.erase(0, diagnostics_.size() - 1200);
            }
            continue;
        }
        const bool was_running = chat_.running();
        const bool user_stop = stop_requested_at_ >= 0.0 && e.kind == ChatEvent::Kind::TurnResult;
        if (e.kind == ChatEvent::Kind::TurnResult && e.text.starts_with("[ede_diagnostic]")) {
            ENGINE_LOG_DEBUG("Claude Code diagnostic: {}", e.text);
            e.text.clear();
            e.is_error = false;
        }
        if (user_stop && e.is_error) { e.text.clear(); e.is_error = false; }
        chat_.apply(e, now_seconds);
        if (user_stop && was_running) chat_.add_info("Stopped.");
        if (e.kind == ChatEvent::Kind::SessionInit || e.kind == ChatEvent::Kind::TurnResult) {
            if (!chat_.session_id().empty() && !chat_.first_request().empty()) {
                store_.touch(chat_.session_id(), chat_.first_request(), epoch_seconds());
            }
        }
        if (was_running && !chat_.running()) stop_requested_at_ = -1.0;
    }
}

void ChatController::update(double now_seconds) {
    std::vector<std::string> lines;
    if (process_.started()) {
        process_.poll(lines);
        for (const std::string& l : lines) handle_line(l, now_seconds);
        if (process_.finished()) {
            const int code = process_.exit_code();
            process_.stop();
            if (chat_.running()) chat_.process_exited(code, diagnostics_);
        }
    }
    if (stop_requested_at_ >= 0.0 && now_seconds - stop_requested_at_ > 4.0) {
        // Claude Code did not end the turn after the interrupt: end the process; the next
        // request resumes the conversation in a new one.
        kill_process();
        chat_.interrupted(now_seconds);
    }
    std::vector<LogLine> logs;
    {
        std::lock_guard lock(log_mutex_);
        logs.swap(log_queue_);
    }
    for (const LogLine& l : logs) handle_log(l);
}

}  // namespace engine::editor
