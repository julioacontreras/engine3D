#include "assets/AssetManager.h"

#include <format>
#include <system_error>

namespace engine {

std::string normalize_game_path(std::string_view relative) {
    return std::filesystem::path(relative).lexically_normal().generic_string();
}

bool resolve_game_path(const std::filesystem::path& game_folder, std::string_view relative,
                       std::filesystem::path& out, std::string& error, bool must_exist) {
    if (relative.empty()) {
        error = "empty path";
        return false;
    }
    const std::filesystem::path rel(relative);
    if (rel.is_absolute() || rel.has_root_name() || relative.front() == '/' || relative.front() == '\\') {
        error = std::format("\"{}\" is an absolute path; paths must be relative to the game folder", relative);
        return false;
    }
    const std::filesystem::path normal = rel.lexically_normal();
    if (!normal.empty() && *normal.begin() == "..") {
        error = std::format("\"{}\" leaves the game folder; paths must stay inside it", relative);
        return false;
    }
    out = (game_folder / normal).lexically_normal();
    if (must_exist) {
        std::error_code ec;
        if (!std::filesystem::is_regular_file(out, ec)) {
            error = std::format("file not found: \"{}\" (relative to the game folder {})", relative,
                                game_folder.string());
            return false;
        }
    }
    return true;
}

ModelHandle AssetManager::acquire_model(std::string_view relative, std::string& error) {
    const std::string key = normalize_game_path(relative);
    if (ModelHandle h = find_model(key); h.valid()) {
        ++models_[h.index].references;
        return h;
    }
    std::filesystem::path absolute;
    if (!resolve_game_path(game_folder_, relative, absolute, error)) return {};
    const auto ext = absolute.extension().string();
    if (ext != ".gltf" && ext != ".glb") {
        error = std::format("\"{}\" is not a glTF file (.gltf or .glb)", relative);
        return {};
    }
    ModelAsset asset{key, absolute, 1};
    for (std::uint32_t i = 0; i < models_.size(); ++i) {
        if (models_[i].path.empty()) {
            models_[i] = std::move(asset);
            return ModelHandle{i};
        }
    }
    models_.push_back(std::move(asset));
    return ModelHandle{static_cast<std::uint32_t>(models_.size() - 1)};
}

void AssetManager::add_reference(ModelHandle h) {
    if (h.valid() && h.index < models_.size() && !models_[h.index].path.empty()) ++models_[h.index].references;
}

void AssetManager::release_model(ModelHandle h) {
    if (h.valid() && h.index < models_.size() && models_[h.index].references > 0) --models_[h.index].references;
}

ModelHandle AssetManager::find_model(std::string_view relative) const {
    const std::string key = normalize_game_path(relative);
    for (std::uint32_t i = 0; i < models_.size(); ++i) {
        if (!models_[i].path.empty() && models_[i].path == key) return ModelHandle{i};
    }
    return {};
}

const ModelAsset* AssetManager::model(ModelHandle h) const {
    if (!h.valid() || h.index >= models_.size() || models_[h.index].path.empty()) return nullptr;
    return &models_[h.index];
}

std::size_t AssetManager::live_model_count() const {
    std::size_t n = 0;
    for (const auto& m : models_) n += m.references > 0 ? 1 : 0;
    return n;
}

void AssetManager::collect_unused() {
    for (auto& m : models_) {
        if (m.references == 0) m = ModelAsset{};
    }
}

}  // namespace engine
