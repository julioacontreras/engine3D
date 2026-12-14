#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include <imgui.h>

#include "editor/ProjectList.h"

// The editor's start page (`engine --editor` without a game folder): a field to name a new
// project and, below it, the projects made or opened before. Choosing one returns its folder;
// the editor then opens it.
namespace engine::editor {

class StartPage {
public:
    explicit StartPage(std::filesystem::path root);

    // Draws the page over the whole rectangle. Returns the folder of the project to open, once.
    std::optional<std::filesystem::path> draw(ImVec2 pos, ImVec2 size, double now_seconds);

    // Creates the project `name`, or opens it if a project of that folder name exists
    // (ENGINE_EDITOR_OPEN_PROJECT, headless checks).
    std::optional<std::filesystem::path> create_or_open(const std::string& name);

private:
    void refresh(double now);
    std::optional<std::filesystem::path> create();

    std::filesystem::path root_;
    std::vector<ProjectInfo> projects_;
    double listed_at_ = -1.0;
    std::string name_;
    std::string error_;
    bool focus_input_ = true;
    int confirm_delete_ = -1;  // index in projects_ of the row asking "Delete?"
};

}  // namespace engine::editor
