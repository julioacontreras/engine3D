#pragma once

// Asset registry and handles (Phase 4). Components reference assets by path; the
// manager resolves each path inside the game folder once and hands out a shared handle,
// so a model used by many entities is loaded once. Reference counts tell which assets a
// scene still uses; the renderer receives the list of live models at scene load and
// uploads them (rendering/RenderWorld.h, SceneRenderAssets).
//
// Loading is synchronous and happens at scene load only, never during a frame.
// Phase 5 replaces this with asynchronous loading on the job system; handles and the
// path rules stay.
//
// Path rules (all game files): relative to the game folder, '/' separators, no ".."
// that leaves the folder, no absolute paths.

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "assets/AssetHandle.h"

namespace engine {

// Resolves `relative` inside `game_folder`. Returns false with a message if the path is
// empty, absolute, leaves the folder, or (with must_exist) does not name a regular file.
bool resolve_game_path(const std::filesystem::path& game_folder, std::string_view relative,
                       std::filesystem::path& out, std::string& error, bool must_exist = true);

// "assets/./a/../b.glb" -> "assets/b.glb": the key under which an asset is shared.
std::string normalize_game_path(std::string_view relative);

struct ModelAsset {
    std::string path;                 // normalized, relative to the game folder
    std::filesystem::path absolute;   // resolved file
    std::uint32_t references = 0;     // 0 = unused (slot free after collect_unused)
};

class AssetManager {
public:
    void set_game_folder(const std::filesystem::path& folder) { game_folder_ = folder; }
    const std::filesystem::path& game_folder() const { return game_folder_; }

    // Returns the handle for the model at `relative` (registering it on first use) and
    // adds a reference. Invalid handle + `error` if the path is bad or the file is missing.
    ModelHandle acquire_model(std::string_view relative, std::string& error);
    // Adds a reference to an existing handle (copying a component).
    void add_reference(ModelHandle h);
    void release_model(ModelHandle h);
    // Handle of an already registered model, or invalid; adds no reference.
    ModelHandle find_model(std::string_view relative) const;

    const ModelAsset* model(ModelHandle h) const;
    // Slots by handle index; entries with references == 0 and an empty path are free.
    std::span<const ModelAsset> models() const { return models_; }
    std::size_t live_model_count() const;

    // Forgets models without references, so their slots can be reused.
    void collect_unused();

private:
    std::filesystem::path game_folder_;
    std::vector<ModelAsset> models_;
};

}  // namespace engine
