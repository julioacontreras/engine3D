#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

// What Claude Code is told about the game it edits: a CLAUDE.md in the game folder (written
// once, if absent) and a short system prompt addition. Both point at the engine's documents.
namespace engine::editor {

struct EngineDocs {
    std::filesystem::path root;               // the engine source tree ("" = not found)
    std::filesystem::path making_a_game;      // docs/making-a-simulation.md
    std::filesystem::path scene_format;       // docs/scene-format.md
    std::filesystem::path scripting_readme;   // engine/scripting/README.md
    std::filesystem::path effects;            // docs/effects.md
    std::filesystem::path animation;          // docs/animation.md
    bool found() const { return !root.empty(); }
};

// Looks for the engine's documents starting at `hint` (the source tree the editor was built
// from) and walking up; docs/ may live in a parent of a git worktree. ENGINE_DOCS_DIR (the
// folder that holds making-a-simulation.md) overrides.
EngineDocs find_engine_docs(const std::filesystem::path& hint);

// The text of CLAUDE.md for a game folder.
std::string claude_md_text(const EngineDocs& docs, const std::filesystem::path& game_folder);
// Writes <game_folder>/CLAUDE.md unless it exists. Returns true if it wrote the file.
bool ensure_claude_md(const EngineDocs& docs, const std::filesystem::path& game_folder);

// Makes `game_folder` an empty project ready to be built on, if it is not a project yet (no
// main.json): creates the folder, main.json (start scene scenes/main.json), an empty
// scenes/main.json and the scripts/ and assets/ folders. Never overwrites a file. Returns true
// if it created the project; false if main.json already existed or on error (`error` set).
// `name` is the game's name in main.json (default: the folder's name).
bool ensure_empty_project(const std::filesystem::path& game_folder, std::string* error = nullptr,
                          const std::string& name = {});

// How closely Claude Code follows a reference (an image, a sketch, an element's picture, a
// description) when it makes something from it: the chat's Faithful / Free picker.
enum class Fidelity : std::uint8_t { Faithful, Free };

// The text added to Claude Code's system prompt for every conversation.
std::string system_prompt_addition(const EngineDocs& docs, Fidelity fidelity = Fidelity::Faithful);
// --allowedTools entries that let Claude Code read the engine docs outside the game folder.
std::vector<std::string> docs_allowed_tools(const EngineDocs& docs);

}  // namespace engine::editor
