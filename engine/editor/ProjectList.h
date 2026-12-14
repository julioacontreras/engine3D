#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

// The editor's projects: the start page (`engine --editor` without a game folder) creates a
// project from a name, in the projects folder, and lists the ones made or opened before.
//
// The projects folder is ENGINE_EDITOR_PROJECTS_DIR, else ~/Documents/EngineProjects. A project
// is a folder with a main.json. The list is every project in that folder plus the ones opened
// from elsewhere (`engine path/to/game --editor`), remembered in <projects folder>/.recent.json.
namespace engine::editor {

struct ProjectInfo {
    std::string name;              // main.json "name", else the folder's name
    std::filesystem::path folder;  // absolute
    std::int64_t opened = 0;       // seconds since the epoch: last opened, else main.json's write time
};

// The projects folder (see above). Empty if neither the variable nor HOME is set.
std::filesystem::path projects_root();

// The folder name for a project name: letters (any language), digits, '-' and '_' are kept,
// spaces become '-', everything else is dropped. Empty if nothing is left.
std::string project_folder_name(const std::string& name);

// Every project, most recently opened first. Projects that no longer have a main.json are left out.
std::vector<ProjectInfo> list_projects(const std::filesystem::path& root);

// Creates <root>/<project_folder_name(name)> as an empty project whose main.json carries `name`.
// Fails (returns an empty path, `error` set) for an empty name or when the folder exists.
std::filesystem::path create_project(const std::filesystem::path& root, const std::string& name, std::string* error = nullptr);

// True when `folder` is a project folder made in `root` (so deleting it is the editor's to do).
bool project_in_root(const std::filesystem::path& root, const std::filesystem::path& folder);

// Deletes a project: a project folder inside `root` is removed from disk with everything in it; a
// project opened from elsewhere is only forgotten (its files stay). Returns false (`error` set)
// when something could not be removed.
bool delete_project(const std::filesystem::path& root, const std::filesystem::path& folder, std::string* error = nullptr);

// Remembers that `folder` was opened at `now_seconds` (in <root>/.recent.json).
void remember_project(const std::filesystem::path& root, const std::filesystem::path& folder, std::int64_t now_seconds);

}  // namespace engine::editor
