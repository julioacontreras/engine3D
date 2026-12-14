#include "editor/ChatModel.h"

#include <algorithm>

namespace engine::editor {
namespace {

bool contains(const std::vector<std::string>& v, const std::string& s) {
    return std::find(v.begin(), v.end(), s) != v.end();
}

}  // namespace

ChatMessage* ChatModel::work() {
    return work_index_ >= 0 && work_index_ < static_cast<int>(messages_.size()) ? &messages_[work_index_] : nullptr;
}

ChatMessage& ChatModel::assistant() {
    if (assistant_index_ < 0 || assistant_index_ >= static_cast<int>(messages_.size())) {
        ChatMessage m;
        m.kind = ChatMessage::Kind::Assistant;
        messages_.push_back(std::move(m));
        assistant_index_ = static_cast<int>(messages_.size()) - 1;
    }
    return messages_[assistant_index_];
}

void ChatModel::begin_turn(const std::string& text, const std::vector<std::string>& attachments, double now_seconds) {
    ChatMessage user;
    user.kind = ChatMessage::Kind::User;
    user.text = text;
    user.attachments = attachments;
    messages_.push_back(std::move(user));
    ChatMessage w;
    w.kind = ChatMessage::Kind::Work;
    w.running = true;
    w.started_s = now_seconds;
    messages_.push_back(std::move(w));
    work_index_ = static_cast<int>(messages_.size()) - 1;
    assistant_index_ = -1;
    turn_files_.clear();
    streamed_ids_.clear();
    turn_started_s_ = now_seconds;
    running_ = true;
    if (first_request_.empty()) first_request_ = text;
    ++revision_;
}

void ChatModel::apply(const ChatEvent& e, double now_seconds) {
    using K = ChatEvent::Kind;
    switch (e.kind) {
        case K::SessionInit:
            if (!e.session_id.empty()) session_id_ = e.session_id;
            if (!e.model.empty()) model_ = e.model;
            break;
        case K::TextBlockStart: {
            ChatMessage& a = assistant();
            if (!a.text.empty() && !a.text.ends_with("\n\n")) a.text += "\n\n";
            break;
        }
        case K::TextDelta:
            if (!e.message_id.empty() && !contains(streamed_ids_, e.message_id)) streamed_ids_.push_back(e.message_id);
            assistant().text += e.text;
            ++revision_;
            break;
        case K::AssistantText: {
            // The complete text of a message whose deltas already came is a duplicate.
            const bool streamed = e.message_id.empty() ? !streamed_ids_.empty() : contains(streamed_ids_, e.message_id);
            if (streamed || e.text.empty()) break;
            ChatMessage& a = assistant();
            if (!a.text.empty() && !a.text.ends_with("\n\n")) a.text += "\n\n";
            a.text += e.text;
            ++revision_;
            break;
        }
        case K::ToolUse:
            if (ChatMessage* w = work()) {
                ToolLine t;
                t.id = e.tool_id;
                t.summary = e.tool_summary;
                t.file = e.file_path;
                w->tools.push_back(std::move(t));
                if (!e.file_path.empty() && !contains(turn_files_, e.file_path)) turn_files_.push_back(e.file_path);
            }
            if (!e.questions.empty()) {
                ChatMessage q;
                q.kind = ChatMessage::Kind::Question;
                q.questions = e.questions;
                q.selected.resize(e.questions.size());
                messages_.push_back(std::move(q));
                assistant_index_ = -1;  // text after the card is a new reply below it
            }
            // Text after a tool call is a new paragraph of the reply.
            if (assistant_index_ >= 0) {
                ChatMessage& a = messages_[assistant_index_];
                if (!a.text.empty() && !a.text.ends_with("\n\n")) a.text += "\n\n";
            }
            ++revision_;
            break;
        case K::ToolResult:
            if (ChatMessage* w = work()) {
                for (ToolLine& t : w->tools) {
                    if (t.id == e.tool_id) {
                        t.done = true;
                        t.error = e.is_error;
                        if (e.is_error) t.detail = e.text.substr(0, 400);
                    }
                }
            }
            ++revision_;
            break;
        case K::TurnResult:
            if (!e.session_id.empty()) session_id_ = e.session_id;
            cost_usd_ = std::max(cost_usd_, e.cost_usd);
            if (assistant_index_ < 0 && !e.text.empty() && !e.is_error) assistant().text = e.text;  // no deltas came
            if (e.is_error && !e.text.empty()) add_error(e.text);
            finish_turn(e.duration_ms > 0.0 ? e.duration_ms : (now_seconds - turn_started_s_) * 1000.0);
            break;
        case K::Error: add_error(e.text); break;
        case K::Ignored: break;
    }
}

void ChatModel::finish_turn(double duration_ms) {
    if (ChatMessage* w = work()) {
        w->running = false;
        w->duration_ms = duration_ms;
        for (ToolLine& t : w->tools) t.done = true;
    }
    if (!turn_files_.empty()) {
        ChatMessage c;
        c.kind = ChatMessage::Kind::Changed;
        c.files = turn_files_;
        messages_.push_back(std::move(c));
    }
    running_ = false;
    work_index_ = -1;
    assistant_index_ = -1;
    ++revision_;
}

void ChatModel::interrupted(double now_seconds) {
    if (!running_) return;
    finish_turn((now_seconds - turn_started_s_) * 1000.0);
    add_info("Stopped.");
}

void ChatModel::process_exited(int exit_code, const std::string& diagnostics) {
    if (running_) {
        finish_turn(0.0);
        std::string text = "Claude Code stopped unexpectedly (exit code " + std::to_string(exit_code) + ").";
        if (!diagnostics.empty()) text += "\n\n" + diagnostics;
        add_error(text);
    }
}

void ChatModel::note_reload(const std::string& line) {
    // Consecutive reload lines collapse into the last one.
    if (!messages_.empty() && messages_.back().kind == ChatMessage::Kind::Reloaded) {
        if (messages_.back().text == line) return;
        messages_.back().text = line;
        ++revision_;
        return;
    }
    ChatMessage m;
    m.kind = ChatMessage::Kind::Reloaded;
    m.text = line;
    messages_.push_back(std::move(m));
    ++revision_;
}

void ChatModel::add_game_error(const std::string& text) {
    for (auto it = messages_.rbegin(); it != messages_.rend() && std::distance(messages_.rbegin(), it) < 6; ++it) {
        if (it->kind == ChatMessage::Kind::Error && it->text == text) {
            ++it->count;
            ++revision_;
            return;
        }
    }
    ChatMessage m;
    m.kind = ChatMessage::Kind::Error;
    m.text = text;
    m.fix_text = "The simulation reported this error. Please fix it:\n\n" + text;
    messages_.push_back(std::move(m));
    ++revision_;
}

void ChatModel::add_info(const std::string& text) {
    ChatMessage m;
    m.kind = ChatMessage::Kind::Info;
    m.text = text;
    messages_.push_back(std::move(m));
    ++revision_;
}

void ChatModel::add_error(const std::string& text) {
    ChatMessage m;
    m.kind = ChatMessage::Kind::Error;
    m.text = text;
    messages_.push_back(std::move(m));
    ++revision_;
}

void ChatModel::load_history(const std::vector<TranscriptItem>& items) {
    clear();
    ChatMessage* last_work = nullptr;
    for (const TranscriptItem& it : items) {
        ChatMessage m;
        switch (it.kind) {
            case TranscriptItem::Kind::User:
                m.kind = ChatMessage::Kind::User;
                m.text = it.text;
                if (first_request_.empty()) first_request_ = it.text;
                messages_.push_back(std::move(m));
                last_work = nullptr;
                break;
            case TranscriptItem::Kind::Tool:
                if (last_work == nullptr) {
                    m.kind = ChatMessage::Kind::Work;
                    messages_.push_back(std::move(m));
                    last_work = &messages_.back();
                }
                last_work->tools.push_back({"", it.text, "", true, false, ""});
                break;
            case TranscriptItem::Kind::Assistant:
                if (!messages_.empty() && messages_.back().kind == ChatMessage::Kind::Assistant) {
                    messages_.back().text += "\n\n" + it.text;
                } else {
                    m.kind = ChatMessage::Kind::Assistant;
                    m.text = it.text;
                    messages_.push_back(std::move(m));
                }
                break;
        }
        // Pointers into the vector are only valid until the next push: refresh the work row.
        last_work = nullptr;
        for (auto r = messages_.rbegin(); r != messages_.rend(); ++r) {
            if (r->kind == ChatMessage::Kind::User) break;
            if (r->kind == ChatMessage::Kind::Work) {
                last_work = &*r;
                break;
            }
        }
    }
    ++revision_;
}

void ChatModel::clear() {
    messages_.clear();
    session_id_.clear();
    first_request_.clear();
    running_ = false;
    work_index_ = assistant_index_ = -1;
    turn_files_.clear();
    streamed_ids_.clear();
    cost_usd_ = 0.0;
    ++revision_;
}

}  // namespace engine::editor
