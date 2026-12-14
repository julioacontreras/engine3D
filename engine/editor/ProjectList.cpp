#include "core/GameConfig.h"
#include "editor/ProjectList.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <map>

#include <nlohmann/json.hpp>

#include "editor/ProjectContext.h"

namespace engine::editor {
namespace fs = std::filesystem;

namespace {

using Json = nlohmann::json;

fs::path recent_file(const fs::path& root) { return root / ".recent.json"; }

// Absolute, normalized: the same folder always gives the same key.
fs::path normalized(const fs::path& p) {
    std::error_code ec;
    fs::path abs = fs::weakly_canonical(fs::absolute(p, ec), ec);
    if (ec) abs = fs::absolute(p, ec).lexically_normal();
    return abs;
}

std::map<std::string, std::int64_t> load_recent(const fs::path& root) {
    std::map<std::string, std::int64_t> out;
    std::ifstream in(recent_file(root));
    if (!in) return out;
    const Json j = Json::parse(in, nullptr, false);
    if (!j.is_object() || !j.contains("projects") || !j["projects"].is_array()) return out;
    for (const Json& p : j["projects"]) {
        if (!p.is_object() || !p.contains("folder") || !p["folder"].is_string()) continue;
        const std::int64_t opened = p.contains("opened") && p["opened"].is_number_integer() ? p["opened"].get<std::int64_t>() : 0;
        out[p["folder"].get<std::string>()] = opened;
    }
    return out;
}

std::string read_name(const fs::path& folder) {
    std::ifstream in(manifest_path(folder));
    if (in) {
        const Json j = Json::parse(in, nullptr, false);
        if (j.is_object() && j.contains("name") && j["name"].is_string() && !j["name"].get<std::string>().empty()) {
            return j["name"].get<std::string>();
        }
    }
    return folder.filename().string();
}

std::int64_t write_time_seconds(const fs::path& file) {
    std::error_code ec;
    const fs::file_time_type t = fs::last_write_time(file, ec);
    if (ec) return 0;
    const auto sys = std::chrono::system_clock::now() +
                     std::chrono::duration_cast<std::chrono::system_clock::duration>(t - fs::file_time_type::clock::now());
    return std::chrono::duration_cast<std::chrono::seconds>(sys.time_since_epoch()).count();
}

bool is_project(const fs::path& folder) {
    std::error_code ec;
    return fs::is_regular_file(manifest_path(folder), ec);
}

}  // namespace

fs::path projects_root() {
    if (const char* env = std::getenv("ENGINE_EDITOR_PROJECTS_DIR"); env != nullptr && *env != '\0') return normalized(env);
    if (const char* home = std::getenv("HOME"); home != nullptr && *home != '\0') {
        return fs::path(home) / "Documents" / "EngineProjects";
    }
    return {};
}

std::string project_folder_name(const std::string& name) {
    std::string out;
    for (const char c : name) {
        const auto u = static_cast<unsigned char>(c);
        if (u >= 0x80 || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_') {
            out += c;  // UTF-8 bytes are kept whole: names in any language
        } else if (c == ' ' || c == '-') {
            if (!out.empty() && out.back() != '-') out += '-';
        }
    }
    while (!out.empty() && out.back() == '-') out.pop_back();
    constexpr std::size_t kMax = 64;
    if (out.size() > kMax) {
        std::size_t n = kMax;
        while (n > 0 && (static_cast<unsigned char>(out[n]) & 0xC0) == 0x80) --n;  // not mid-character
        out.resize(n);
    }
    return out;
}

std::vector<ProjectInfo> list_projects(const fs::path& root) {
    std::vector<ProjectInfo> out;
    if (root.empty()) return out;
    const std::map<std::string, std::int64_t> recent = load_recent(root);
    std::map<std::string, ProjectInfo> found;
    const auto add = [&](const fs::path& folder) {
        if (!is_project(folder)) return;
        const fs::path abs = normalized(folder);
        const std::string key = abs.string();
        if (found.contains(key)) return;
        ProjectInfo p;
        p.folder = abs;
        p.name = read_name(abs);
        const auto it = recent.find(key);
        p.opened = it != recent.end() && it->second > 0 ? it->second : write_time_seconds(manifest_path(abs));
        found[key] = std::move(p);
    };
    std::error_code ec;
    for (auto it = fs::directory_iterator(root, ec); !ec && it != fs::directory_iterator(); it.increment(ec)) {
        if (it->is_directory(ec)) add(it->path());
    }
    for (const auto& [folder, opened] : recent) add(folder);
    for (auto& [key, p] : found) out.push_back(std::move(p));
    std::sort(out.begin(), out.end(), [](const ProjectInfo& a, const ProjectInfo& b) {
        if (a.opened != b.opened) return a.opened > b.opened;
        return a.name < b.name;
    });
    return out;
}

fs::path create_project(const fs::path& root, const std::string& name, std::string* error) {
    std::string trimmed = name;
    while (!trimmed.empty() && (trimmed.back() == ' ' || trimmed.back() == '\t')) trimmed.pop_back();
    while (!trimmed.empty() && (trimmed.front() == ' ' || trimmed.front() == '\t')) trimmed.erase(trimmed.begin());
    const std::string folder_name = project_folder_name(trimmed);
    if (folder_name.empty()) {
        if (error) *error = "Give the project a name (letters or digits).";
        return {};
    }
    if (root.empty()) {
        if (error) *error = "No projects folder (set ENGINE_EDITOR_PROJECTS_DIR).";
        return {};
    }
    const fs::path folder = root / folder_name;
    std::error_code ec;
    if (fs::exists(folder, ec)) {
        if (error) *error = "A project named \"" + folder_name + "\" already exists. Open it from the list.";
        return {};
    }
    std::string why;
    if (!ensure_empty_project(folder, &why, trimmed)) {
        if (error) *error = why.empty() ? "Could not create the project." : why;
        return {};
    }
    return normalized(folder);
}

bool project_in_root(const fs::path& root, const fs::path& folder) {
    if (root.empty() || folder.empty() || !is_project(folder)) return false;
    const fs::path r = normalized(root), f = normalized(folder);
    return f != r && f.parent_path() == r && !f.filename().empty();
}

bool delete_project(const fs::path& root, const fs::path& folder, std::string* error) {
    if (root.empty() || folder.empty()) return false;
    const bool in_root = project_in_root(root, folder);
    if (in_root) {
        std::error_code ec;
        fs::remove_all(normalized(folder), ec);
        if (ec) {
            if (error) *error = "Could not delete the project: " + ec.message();
            return false;
        }
    }
    // Forget it (and any other project that is gone).
    std::map<std::string, std::int64_t> recent = load_recent(root);
    recent.erase(normalized(folder).string());
    Json list = Json::array();
    for (const auto& [f, opened] : recent) {
        if (is_project(f)) list.push_back({{"folder", f}, {"opened", opened}});
    }
    std::error_code ec;
    if (fs::exists(recent_file(root), ec)) {
        std::ofstream out(recent_file(root), std::ios::binary | std::ios::trunc);
        if (out) out << Json{{"projects", list}}.dump(2) << "\n";
    }
    return true;
}

void remember_project(const fs::path& root, const fs::path& folder, std::int64_t now_seconds) {
    if (root.empty() || folder.empty()) return;
    std::map<std::string, std::int64_t> recent = load_recent(root);
    recent[normalized(folder).string()] = now_seconds;
    // Forget projects that are gone.
    for (auto it = recent.begin(); it != recent.end();) {
        it = is_project(it->first) ? std::next(it) : recent.erase(it);
    }
    Json list = Json::array();
    for (const auto& [f, opened] : recent) list.push_back({{"folder", f}, {"opened", opened}});
    std::error_code ec;
    fs::create_directories(root, ec);
    std::ofstream out(recent_file(root), std::ios::binary | std::ios::trunc);
    if (out) out << Json{{"projects", list}}.dump(2) << "\n";
}

}  // namespace engine::editor
