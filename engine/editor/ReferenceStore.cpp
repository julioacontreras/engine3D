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

const char* reference_type_key(ReferenceType type) {
    switch (type) {
        case ReferenceType::Scene: return "scene";
        case ReferenceType::Model3D: return "model3d";
        case ReferenceType::UI: return "ui";
        case ReferenceType::Particles: return "particles";
    }
    return "scene";
}

const char* reference_type_label(ReferenceType type) {
    switch (type) {
        case ReferenceType::Scene: return "Scene";
        case ReferenceType::Model3D: return "Model 3D";
        case ReferenceType::UI: return "UI";
        case ReferenceType::Particles: return "Particles";
    }
    return "Scene";
}

ReferenceType reference_type_from_key(const std::string& key) {
    const std::string k = lower(key);
    for (ReferenceType t : kReferenceTypes) {
        if (k == reference_type_key(t)) return t;
    }
    return ReferenceType::Scene;
}

bool is_reference_image(const fs::path& path) {
    static const char* kExt[] = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tga"};
    const std::string ext = lower(path.extension().string());
    return std::any_of(std::begin(kExt), std::end(kExt), [&](const char* e) { return ext == e; });
}

std::string reference_slug(const ReferenceRow& row, std::size_t index) {
    std::string out;
    bool dash = false;
    for (char c : row.name) {
        const auto u = static_cast<unsigned char>(c);
        if (u < 128 && std::isalnum(u)) {
            if (dash && !out.empty()) out += '-';
            dash = false;
            out += static_cast<char>(std::tolower(u));
        } else {
            dash = true;
        }
    }
    if (out.size() > 48) out.resize(48);
    while (!out.empty() && out.back() == '-') out.pop_back();
    return out.empty() ? "reference-" + std::to_string(index + 1) : out;
}

std::string reference_preview_scene(const ReferenceRow& row, std::size_t index) {
    const std::string& s = row.scene;
    const bool safe = !s.empty() && s.front() != '/' && s.find("..") == std::string::npos && s.find(':') == std::string::npos &&
                      s.find('\\') == std::string::npos;
    if (safe) return s;
    const std::string slug = reference_slug(row, index);
    return row.type == ReferenceType::Scene ? "scenes/" + slug + ".json" : "scenes/references/" + slug + ".json";
}

std::string reference_build_prompt(const ReferenceRow& row, std::size_t index, bool update) {
    const std::string slug = reference_slug(row, index);
    const std::string scene = reference_preview_scene(row, index);
    const std::string where = std::string(reference_type_label(row.type)) + ", assets.json row " + std::to_string(index + 1);
    std::string t = (row.name.empty() ? "Reference (" + where : "Reference \"" + row.name + "\" (" + where) + "). " +
                    (update ? "Update what was made from it" : "Make it") + ":\n\n" + row.prompt + "\n\n";
    if (!row.images.empty()) t += "The attached images are the reference: match them.\n\n";
    t += "What to do:\n";
    switch (row.type) {
        case ReferenceType::Scene:
            t += "1. The asset is a scene: write it at `" + scene + "`. Do not change main.json's start scene.\n"
                 "2. It is also the preview, so it must work on its own: a camera, light and everything it needs.\n";
            break;
        case ReferenceType::Model3D:
            t += "1. The asset is a 3D model: put it under `assets/models/" + slug + "/`.\n";
            break;
        case ReferenceType::UI:
            t += "1. The asset is a piece of simulation UI: a Lua script `scripts/ui/" + slug +
                 ".lua` drawing it with ui.* (with any fonts or images it needs, listed in main.json \"ui\").\n";
            break;
        case ReferenceType::Particles:
            t += "1. The asset is a particle effect: `effects/" + slug + ".json`.\n";
            break;
    }
    if (row.type != ReferenceType::Scene) {
        t += "2. Write a small scene at `" + scene +
             "` that shows only this asset, so it can be checked alone: a plain ground or backdrop, light, and a camera "
             "framing it (slowly orbiting it is nice). Do not change main.json's start scene or the simulation's other scenes.\n";
    }
    if (update && !row.asset.empty()) t += "It was made before: change `" + row.asset + "` in place rather than starting a new file.\n";
    t += "3. In assets.json, on this row only, set \"asset\" to the main file you made, \"scene\" to `" + scene +
         "` and \"resolved\" to true; leave the other rows and fields as they are.\n"
         "Then tell me in one or two sentences what you made. I will look at it with the View button.";
    return t;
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
        row.type = reference_type_from_key(r.value("type", std::string{}));
        row.name = r.value("name", std::string{});
        row.prompt = r.value("prompt", std::string{});
        row.resolved = r.value("resolved", false);
        row.asset = r.value("asset", std::string{});
        row.scene = r.value("scene", std::string{});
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
    for (const ReferenceRow& r : rows_) {
        Json o = {{"type", reference_type_key(r.type)}, {"name", r.name}, {"prompt", r.prompt}, {"images", r.images}, {"resolved", r.resolved}};
        if (!r.asset.empty()) o["asset"] = r.asset;
        if (!r.scene.empty()) o["scene"] = r.scene;
        arr.push_back(std::move(o));
    }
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
    // A sketch drawn in the editor keeps its strokes next to the PNG (editor/Sketch.h).
    fs::path sidecar = game_folder_ / rel;
    sidecar.replace_extension(".sketch.json");
    fs::remove(sidecar, ec);
}

}  // namespace engine::editor
