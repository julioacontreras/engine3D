#pragma once

#include <string>
#include <utility>

#include <entt/entity/entity.hpp>
#include <imgui.h>

#include "editor/ChatController.h"
#include "editor/GamePanel.h"

namespace engine {
class Application;
}

// The secondary panels, closed by default (opened from the panels menu or Cmd/Ctrl+Shift+
// H, I, C, P, D): scene hierarchy, entity inspector with a transform editor, console, performance
// and debug views. They are plain floating ImGui windows over the editor.
//
// Edits made in the inspector change the running scene only; the scene files are not written
// (the game is made by asking Claude Code; a scene reload brings back the file's values).
namespace engine::editor {

class ToolPanels {
public:
    ToolPanels(Application& app, ChatController& controller) : app_(app), controller_(controller) {}
    void draw(ToolPanelFlags& flags, ImVec2 area_pos, ImVec2 area_size);
    // The effect the Inspector's "Edit effect..." asked to edit (once), or empty.
    std::string take_effect_request() { return std::exchange(effect_request_, {}); }

private:
    void hierarchy(bool& open, ImVec2 pos, ImVec2 size);
    void inspector(bool& open, ImVec2 pos, ImVec2 size);
    void console(bool& open, ImVec2 pos, ImVec2 size);
    void performance(bool& open, ImVec2 pos, ImVec2 size);
    void debug_views(bool& open, ImVec2 pos, ImVec2 size);

    Application& app_;
    ChatController& controller_;
    entt::entity selected_ = entt::null;
    std::uint64_t console_seen_ = 0;
    std::string effect_request_;
};

}  // namespace engine::editor
