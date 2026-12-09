#include "editor/SessionStore.h"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <sstream>

#include <nlohmann/json.hpp>

#include "editor/ClaudeProtocol.h"

namespace engine::editor {
namespace {

using Json = nlohmann::json;

std::string shorten(std::string s) {
    for (char& c : s) {
        if (c == '\n' || c == '\r' || c == '\t') c = ' ';
    }
    constexpr std::size_t kMax = 70;
    if (s.size() > kMax) {
        std::size_t n = kMax;
        while (n > 0 && (static_cast<unsigned char>(s[n]) & 0xC0) == 0x80) --n;  // not mid-character
        s.resize(n);
        s += "...";
    }
    return s;
}

}  // namespace

void SessionStore::load(const std::filesystem::path& game_folder) {
    file_ = game_folder / ".editor" / "sessions.json";
    sessions_.clear();
    std::ifstream in(file_);
    if (!in) return;
    const Json j = Json::parse(in, nullptr, false);
    if (!j.is_object() || !j.contains("sessions") || !j["sessions"].is_array()) return;
    for (const Json& s : j["sessions"]) {
        if (!s.is_object() || !s.contains("id") || !s["id"].is_string()) continue;
        SessionInfo info;
        info.id = s["id"].get<std::string>();
        info.title = s.value("title", std::string{});
        info.updated = s.value("updated", std::int64_t{0});
        sessions_.push_back(std::move(info));
    }
    std::stable_sort(sessions_.begin(), sessions_.end(),
                     [](const SessionInfo& a, const SessionInfo& b) { return a.updated > b.updated; });
}

void SessionStore::touch(const std::string& id, const std::string& first_request, std::int64_t now_seconds) {
    if (id.empty()) return;
    auto it = std::find_if(sessions_.begin(), sessions_.end(), [&](const SessionInfo& s) { return s.id == id; });
    if (it == sessions_.end()) {
        sessions_.push_back({id, shorten(first_request), now_seconds});
        it = sessions_.end() - 1;
    } else {
        it->updated = now_seconds;
        if (it->title.empty()) it->title = shorten(first_request);
    }
    std::stable_sort(sessions_.begin(), sessions_.end(),
                     [](const SessionInfo& a, const SessionInfo& b) { return a.updated > b.updated; });
    save();
}

void SessionStore::remove(const std::string& id) {
    sessions_.erase(std::remove_if(sessions_.begin(), sessions_.end(), [&](const SessionInfo& s) { return s.id == id; }),
                    sessions_.end());
    save();
}

const SessionInfo* SessionStore::find(const std::string& id) const {
    for (const SessionInfo& s : sessions_) {
        if (s.id == id) return &s;
    }
    return nullptr;
}

bool SessionStore::save() const {
    if (file_.empty()) return false;
    std::error_code ec;
    std::filesystem::create_directories(file_.parent_path(), ec);
    Json arr = Json::array();
    for (const SessionInfo& s : sessions_) arr.push_back({{"id", s.id}, {"title", s.title}, {"updated", s.updated}});
    const Json j = {{"sessions", arr}};
    const std::filesystem::path tmp = file_.string() + ".tmp";
    {
        std::ofstream out(tmp, std::ios::trunc);
        if (!out) return false;
        out << j.dump(2) << '\n';
        if (!out) return false;
    }
    std::filesystem::rename(tmp, file_, ec);
    return !ec;
}

std::filesystem::path transcript_path(const std::filesystem::path& game_folder, const std::string& session_id,
                                      const std::filesystem::path& home) {
    if (home.empty() || session_id.empty()) return {};
    std::string encoded = game_folder.string();
    for (char& c : encoded) {
        if (!std::isalnum(static_cast<unsigned char>(c))) c = '-';
    }
    return home / ".claude" / "projects" / encoded / (session_id + ".jsonl");
}

std::vector<TranscriptItem> load_transcript(const std::filesystem::path& file, std::string_view game_folder) {
    std::vector<TranscriptItem> items;
    std::ifstream in(file);
    if (!in) return items;
    std::string line;
    while (std::getline(in, line)) {
        const Json j = Json::parse(line, nullptr, false);
        if (!j.is_object() || j.value("isSidechain", false) || j.value("isMeta", false)) continue;
        const std::string type = j.value("type", std::string{});
        if (type != "user" && type != "assistant") continue;
        if (!j.contains("message") || !j["message"].is_object()) continue;
        const Json& content = j["message"].value("content", Json());
        if (type == "user") {
            if (content.is_string()) {
                items.push_back({TranscriptItem::Kind::User, content.get<std::string>()});
            } else if (content.is_array()) {
                std::string text;
                for (const Json& b : content) {
                    if (b.is_object() && b.value("type", "") == "text") text += b.value("text", std::string{});
                }
                if (!text.empty()) items.push_back({TranscriptItem::Kind::User, text});
            }
        } else if (content.is_array()) {
            for (const Json& b : content) {
                if (!b.is_object()) continue;
                const std::string bt = b.value("type", std::string{});
                if (bt == "text") {
                    const std::string t = b.value("text", std::string{});
                    if (!t.empty()) items.push_back({TranscriptItem::Kind::Assistant, t});
                } else if (bt == "tool_use") {
                    items.push_back({TranscriptItem::Kind::Tool,
                                     summarize_tool(b.value("name", std::string{}),
                                                    b.contains("input") ? b["input"].dump() : "{}", game_folder)});
                }
            }
        }
    }
    return items;
}

}  // namespace engine::editor
