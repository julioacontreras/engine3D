#include "editor/ReferenceStore.h"

#include <algorithm>
#include <cctype>
#include <fstream>

#include <nlohmann/json.hpp>

namespace engine::editor {
namespace fs = std::filesystem;
namespace {

using Json = nlohmann::json;

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

// A file name safe to use anywhere: letters, digits, '-', '_' and '.' kept, the rest becomes '_'.
std::string safe_name(const std::string& name) {
    std::string out;
    for (char c : name) {
        const auto u = static_cast<unsigned char>(c);
        out += (std::isalnum(u) || c == '-' || c == '_' || c == '.') ? c : '_';
    }
    return out.empty() ? "image" : out;
}

}  // namespace

bool is_reference_image(const fs::path& path) {
    static const char* kExt[] = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tga"};
    const std::string ext = lower(path.extension().string());
    return std::any_of(std::begin(kExt), std::end(kExt), [&](const char* e) { return ext == e; });
}

void ReferenceStore::load(const fs::path& game_folder) {
    game_folder_ = game_folder;
    rows_.clear();
    std::ifstream in(file());
    if (!in) return;
    const Json j = Json::parse(in, nullptr, false);
    if (!j.is_object() || !j.contains("assets") || !j["assets"].is_array()) return;
    for (const Json& r : j["assets"]) {
        if (!r.is_object()) continue;
        ReferenceRow row;
        row.name = r.value("name", std::string{});
        row.prompt = r.value("prompt", std::string{});
        row.resolved = r.value("resolved", false);
        if (r.contains("images") && r["images"].is_array()) {
            for (const Json& i : r["images"]) {
                if (i.is_string()) row.images.push_back(i.get<std::string>());
            }
        }
        rows_.push_back(std::move(row));
    }
}

bool ReferenceStore::save() const {
    if (game_folder_.empty()) return false;
    std::error_code ec;
    fs::create_directories(file().parent_path(), ec);
    Json arr = Json::array();
    for (const ReferenceRow& r : rows_) arr.push_back({{"name", r.name}, {"prompt", r.prompt}, {"images", r.images}, {"resolved", r.resolved}});
    const Json j = {{"assets", arr}};
    const fs::path tmp = file().string() + ".tmp";
    {
        std::ofstream out(tmp, std::ios::trunc);
        if (!out) return false;
        out << j.dump(2) << '\n';
        if (!out) return false;
    }
    fs::rename(tmp, file(), ec);
    return !ec;
}

void ReferenceStore::add_row() { rows_.push_back({}); }

void ReferenceStore::remove_row(std::size_t index) {
    if (index >= rows_.size()) return;
    const std::vector<std::string> images = rows_[index].images;
    rows_.erase(rows_.begin() + static_cast<std::ptrdiff_t>(index));
    for (const std::string& rel : images) delete_if_unused(rel);
}

std::string ReferenceStore::add_image(std::size_t row, const fs::path& source) {
    if (row >= rows_.size()) return "No such row.";
    std::error_code ec;
    if (!fs::is_regular_file(source, ec)) return "That file does not exist.";
    if (!is_reference_image(source)) return "Not an image (png, jpg, webp, gif, bmp or tga).";
    const fs::path dir = game_folder_ / "assets" / "references";
    fs::create_directories(dir, ec);
    const std::string stem = safe_name(source.stem().string());
    const std::string ext = lower(source.extension().string());
    fs::path target = dir / (stem + ext);
    for (int n = 2; fs::exists(target, ec); ++n) target = dir / (stem + "-" + std::to_string(n) + ext);
    fs::copy_file(source, target, ec);
    if (ec) return "Could not copy the file: " + ec.message();
    rows_[row].images.push_back(target.lexically_relative(game_folder_).generic_string());
    return {};
}

void ReferenceStore::remove_image(std::size_t row, std::size_t image) {
    if (row >= rows_.size() || image >= rows_[row].images.size()) return;
    const std::string rel = rows_[row].images[image];
    rows_[row].images.erase(rows_[row].images.begin() + static_cast<std::ptrdiff_t>(image));
    delete_if_unused(rel);
}

void ReferenceStore::delete_if_unused(const std::string& rel) {
    for (const ReferenceRow& r : rows_) {
        if (std::find(r.images.begin(), r.images.end(), rel) != r.images.end()) return;
    }
    // Only files the table copied in are deleted, never anything outside assets/references/.
    if (rel.rfind("assets/references/", 0) != 0 || rel.find("..") != std::string::npos) return;
    std::error_code ec;
    fs::remove(game_folder_ / rel, ec);
}

}  // namespace engine::editor
