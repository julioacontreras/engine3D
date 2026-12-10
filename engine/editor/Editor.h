#pragma once

#include <filesystem>
#include <functional>
#include <memory>

#include "core/EditorHooks.h"

// The editor (`engine <game> --editor`; without a game folder it opens on the start page, see
// StartPage.h): a chat connected to Claude Code on the left, the
// running game on the right. A separate static library linked into the executable only; the
// runtime sees it through core/EditorHooks.h.
namespace engine::editor {

struct EditorOptions {
    // The engine's source tree (to find docs/ for Claude Code); defaults to where it was built from.
    std::filesystem::path engine_root;
    // Use this program instead of looking for `claude` (tests, other installs).
    std::filesystem::path claude_path;
    // Called when the user picks another project (the start page, or "Projects" in the panels
    // menu; an empty path = back to the start page). The editor then asks the window to close;
    // the caller runs the editor again on that folder.
    std::function<void(const std::filesystem::path&)> open_project;
};

std::unique_ptr<EditorHooks> create_editor(const EditorOptions& options = {});

// The folder with the editor's fonts: ENGINE_EDITOR_FONT_DIR, "fonts" next to the executable,
// or the source tree's engine/editor/fonts.
std::filesystem::path find_font_dir();

}  // namespace engine::editor
