#pragma once

#include <filesystem>
#include <string>
#include <vector>

// The Reference tab's table: rows with a name, a prompt, reference images and
// whether it is resolved, kept in <game>/assets.json. Uploaded images are copied into
// <game>/assets/references/,
// so the table and its pictures live in the game folder, where Claude Code can read them.
namespace engine::editor {

struct ReferenceRow {
    std::string name;
    std::string prompt;
    std::vector<std::string> images;  // paths relative to the game folder (assets/references/...)
    bool resolved = false;            // the reference has been done in the game
};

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
