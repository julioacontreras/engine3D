#pragma once

#include <filesystem>
#include <string>
#include <vector>

// The Reference tab's table: rows with a type, a name, a prompt, reference images, whether it
// is resolved and what Claude Code made from it (an asset and a preview scene), kept in
// <game>/assets.json. Uploaded images are copied into
// <game>/assets/references/,
// so the table and its pictures live in the game folder, where Claude Code can read them.
namespace engine::editor {

// What a reference is for. Stored in assets.json as "scene", "model3d", "ui" or "particles".
enum class ReferenceType { Scene, Model3D, UI, Particles };
inline constexpr ReferenceType kReferenceTypes[] = {ReferenceType::Scene, ReferenceType::Model3D, ReferenceType::UI,
                                                    ReferenceType::Particles};
const char* reference_type_key(ReferenceType type);    // "scene", "model3d", ...
const char* reference_type_label(ReferenceType type);  // "Scene", "Model 3D", ...
// Unknown or missing keys give Scene.
ReferenceType reference_type_from_key(const std::string& key);

struct ReferenceRow {
    ReferenceType type = ReferenceType::Scene;
    std::string name;
    std::string prompt;
    std::vector<std::string> images;  // paths relative to the game folder (assets/references/...)
    bool resolved = false;            // the reference has been done in the game
    // Written by Claude Code on "Create"/"Update" (relative to the game folder; empty until then):
    std::string asset;  // the main file it made: a model, a scene, an effect, a UI script
    std::string scene;  // a small scene showing only that asset, opened by "View"
};

// A file-name-safe form of the row's name ("Castillo de Piedra" -> "castillo-de-piedra");
// "reference-<index + 1>" when the name has no letters or digits.
std::string reference_slug(const ReferenceRow& row, std::size_t index);
// The scene "View" opens: the row's `scene` when it is a safe relative path, else where
// "Create" asks for it: scenes/<slug>.json for a Scene reference (the scene is the asset),
// scenes/references/<slug>.json for the others.
std::string reference_preview_scene(const ReferenceRow& row, std::size_t index);
// The request "Create"/"Update" sends to Claude Code: make (or update) the asset from the
// prompt and the attached images, write the preview scene, and record both in assets.json.
std::string reference_build_prompt(const ReferenceRow& row, std::size_t index, bool update);

class ReferenceStore {
public:
    // Reads <game_folder>/assets.json (missing or broken = no rows).
    void load(const std::filesystem::path& game_folder);
    bool save() const;

    std::vector<ReferenceRow>& rows() { return rows_; }
    const std::vector<ReferenceRow>& rows() const { return rows_; }
    void add_row();
    // Removes the row; its images are deleted when no other row uses them.
    void remove_row(std::size_t index);

    // Copies `source` into assets/references/ (a free name is picked) and adds it to the row.
    // Returns an empty string on success, else why it failed. Does not save.
    std::string add_image(std::size_t row, const std::filesystem::path& source);
    void remove_image(std::size_t row, std::size_t image);

    const std::filesystem::path& game_folder() const { return game_folder_; }
    std::filesystem::path file() const { return game_folder_ / "assets.json"; }

private:
    void delete_if_unused(const std::string& rel);

    std::filesystem::path game_folder_;
    std::vector<ReferenceRow> rows_;
};

// The extensions accepted as reference images (lower case, with the dot).
bool is_reference_image(const std::filesystem::path& path);

}  // namespace engine::editor
