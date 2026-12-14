#include "editor/ClaudeProtocol.h"

#include <nlohmann/json.hpp>

namespace engine::editor {
namespace {

using Json = nlohmann::json;

std::string str(const Json& j, const char* key) {
    if (!j.is_object()) return {};
    const auto it = j.find(key);
    return it != j.end() && it->is_string() ? it->get<std::string>() : std::string{};
}

std::string first_line(std::string s, std::size_t max = 100) {
    const std::size_t nl = s.find('\n');
    if (nl != std::string::npos) s.resize(nl);
    if (s.size() > max) {
        s.resize(max);
        s += "...";
    }
    return s;
}

// The text of a tool_result's content: a string, or an array of {type:"text", text}.
std::string tool_result_text(const Json& content) {
    if (content.is_string()) return content.get<std::string>();
    std::string out;
    if (content.is_array()) {
        for (const Json& part : content) {
            if (part.is_object() && str(part, "type") == "text") out += str(part, "text");
        }
    }
    return out;
}

const Json& member(const Json& j, const char* key) {
    static const Json kEmpty = Json::object();
    if (!j.is_object()) return kEmpty;
    const auto it = j.find(key);
    return it != j.end() ? *it : kEmpty;
}

}  // namespace

std::string relative_to(std::string_view path, std::string_view folder) {
    if (folder.empty() || path.size() <= folder.size()) return std::string(path);
    // macOS: /tmp and /var are symlinks to /private/...; Claude Code reports the resolved path.
    std::string_view p = path;
    std::string_view f = folder;
    if (p.starts_with("/private/") && !f.starts_with("/private/")) p.remove_prefix(8);
    if (f.starts_with("/private/") && !p.starts_with("/private/")) f.remove_prefix(8);
    if (p.size() > f.size() && p.starts_with(f) && p[f.size()] == '/') return std::string(p.substr(f.size() + 1));
    return std::string(path);
}

std::string summarize_tool(std::string_view tool_name, std::string_view input_json, std::string_view game_folder,
                           std::string* file_path) {
    Json in = Json::parse(input_json, nullptr, false);
    if (!in.is_object()) in = Json::object();
    const std::string name(tool_name);
    const std::string raw_path = str(in, "file_path").empty() ? str(in, "path") : str(in, "file_path");
    const std::string path = relative_to(raw_path, game_folder);
    if (name == "Write" || name == "Edit" || name == "MultiEdit" || name == "NotebookEdit") {
        if (file_path != nullptr) *file_path = path;
        return std::string(name == "Write" ? "Write " : "Edit ") + path;
    }
    if (name == "Read") return "Read " + path;
    if (name == "Glob") return "Find " + str(in, "pattern");
    if (name == "Grep") return "Search " + str(in, "pattern");
    if (name == "Bash") return "Run " + first_line(str(in, "command"));
    if (name == "WebFetch" || name == "WebSearch") {
        return name + " " + first_line(str(in, "url").empty() ? str(in, "query") : str(in, "url"));
    }
    if (name == "TodoWrite") return "Update plan";
    if (name == "Task" || name == "Agent") return "Agent: " + first_line(str(in, "description"));
    return name;
}

std::vector<ChatEvent> parse_claude_line(std::string_view line, std::string_view game_folder) {
    std::vector<ChatEvent> out;
    while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.remove_suffix(1);
    if (line.empty()) return out;
    const Json j = Json::parse(line, nullptr, false);
    if (!j.is_object()) {
        ChatEvent e;
        e.text = std::string(line);
        out.push_back(std::move(e));
        return out;
    }
    const std::string type = str(j, "type");
    const std::string session = str(j, "session_id");
    const bool from_subagent = member(j, "parent_tool_use_id").is_string();

    if (type == "system") {
        if (str(j, "subtype") == "init") {
            ChatEvent e;
            e.kind = ChatEvent::Kind::SessionInit;
            e.session_id = session;
            e.model = str(j, "model");
            out.push_back(std::move(e));
        } else if (str(j, "subtype") == "api_error") {
            ChatEvent e;
            e.kind = ChatEvent::Kind::Error;
            e.text = "Claude Code reported an API error: " + member(j, "error").dump();
            out.push_back(std::move(e));
        } else {
            out.emplace_back();
        }
        return out;
    }

    if (type == "stream_event") {
        const Json& ev = member(j, "event");
        const std::string et = str(ev, "type");
        if (from_subagent) {
            out.emplace_back();  // output of a subagent: shown through its tool call only
        } else if (et == "content_block_start" && str(member(ev, "content_block"), "type") == "text") {
            ChatEvent e;
            e.kind = ChatEvent::Kind::TextBlockStart;
            e.message_id = str(j, "api_message_id");
            out.push_back(std::move(e));
        } else if (et == "content_block_delta" && str(member(ev, "delta"), "type") == "text_delta") {
            ChatEvent e;
            e.kind = ChatEvent::Kind::TextDelta;
            e.message_id = str(j, "api_message_id");
            e.text = str(member(ev, "delta"), "text");
            out.push_back(std::move(e));
        } else {
            out.emplace_back();
        }
        return out;
    }

    if (type == "assistant") {
        const Json& msg = member(j, "message");
        const std::string id = str(msg, "id");
        const Json& content = member(msg, "content");
        if (!from_subagent && content.is_array()) {
            for (const Json& block : content) {
                const std::string bt = str(block, "type");
                if (bt == "text") {
                    ChatEvent e;
                    e.kind = ChatEvent::Kind::AssistantText;
                    e.message_id = id;
                    e.text = str(block, "text");
                    out.push_back(std::move(e));
                } else if (bt == "tool_use") {
                    ChatEvent e;
                    e.kind = ChatEvent::Kind::ToolUse;
                    e.message_id = id;
                    e.tool_id = str(block, "id");
                    e.tool_name = str(block, "name");
                    e.tool_summary = summarize_tool(e.tool_name, member(block, "input").dump(), game_folder, &e.file_path);
                    if (e.tool_name == "AskUserQuestion") {
                        const Json& qs = member(member(block, "input"), "questions");
                        if (qs.is_array()) {
                            for (const Json& q : qs) {
                                AskQuestion aq;
                                aq.header = str(q, "header");
                                aq.question = str(q, "question");
                                aq.multi_select = q.value("multiSelect", false);
                                const Json& opts = member(q, "options");
                                if (opts.is_array()) {
                                    for (const Json& o : opts) aq.options.push_back({str(o, "label"), str(o, "description")});
                                }
                                if (!aq.question.empty() && !aq.options.empty()) e.questions.push_back(std::move(aq));
                            }
                        }
                    }
                    out.push_back(std::move(e));
                }
            }
        }
        if (out.empty()) out.emplace_back();
        return out;
    }

    if (type == "user") {
        const Json& content = member(member(j, "message"), "content");
        if (!from_subagent && content.is_array()) {
            for (const Json& block : content) {
                if (str(block, "type") != "tool_result") continue;
                ChatEvent e;
                e.kind = ChatEvent::Kind::ToolResult;
                e.tool_id = str(block, "tool_use_id");
                e.is_error = block.value("is_error", false);
                e.text = tool_result_text(member(block, "content"));
                out.push_back(std::move(e));
            }
        }
        if (out.empty()) out.emplace_back();
        return out;
    }

    if (type == "result") {
        ChatEvent e;
        e.kind = ChatEvent::Kind::TurnResult;
        e.session_id = session;
        e.is_error = j.value("is_error", false);
        e.duration_ms = j.value("duration_ms", 0.0);
        e.cost_usd = j.value("total_cost_usd", 0.0);
        e.text = str(j, "result");
        const Json& errors = member(j, "errors");
        if (e.text.empty() && errors.is_array()) {
            for (const Json& er : errors) e.text += (er.is_string() ? er.get<std::string>() : er.dump()) + "\n";
        }
        out.push_back(std::move(e));
        return out;
    }

    out.emplace_back();
    return out;
}

std::string make_user_message(std::string_view text, const std::vector<std::string>& attachments) {
    std::string content(text);
    if (!attachments.empty()) {
        content += "\n\nAttached files (read them):";
        for (const std::string& a : attachments) content += "\n- " + a;
    }
    const Json j = {{"type", "user"}, {"message", {{"role", "user"}, {"content", content}}}};
    return j.dump();
}

std::string make_interrupt_request(std::string_view request_id) {
    const Json j = {{"type", "control_request"}, {"request_id", std::string(request_id)}, {"request", {{"subtype", "interrupt"}}}};
    return j.dump();
}

}  // namespace engine::editor
