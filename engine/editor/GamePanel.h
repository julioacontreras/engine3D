#pragma once

#include <filesystem>
#include <set>
#include <string>
#include <vector>

#include <imgui.h>

#include "editor/ChatController.h"
#include "editor/ChatPanel.h"
#include "editor/Markdown.h"

// The right panel: the tabs Game (the running game, drawn by the renderer underneath), Design
// (the game's design document, rendered markdown) and Code (a read-only view of the game
// folder). The Design and Code views follow the files on disk, so they update while Claude
// Code writes.
namespace engine::editor {

struct ToolPanelFlags {
    bool hierarchy = false;
    bool inspector = false;
    bool console = false;
    bool performance = false;
    bool debug = false;
    bool open_projects = false;  // "Projects..." was chosen: back to the start page
};

class GamePanel {
public:
    enum class Tab { Game, Design, Code };

    GamePanel(ChatController& controller, ChatPanel&) : controller_(controller) {}

    struct Result {
        bool game_visible = false;  // the Game tab is shown: the game is drawn in the rectangle below
        ImVec2 game_pos{0, 0};      // window points
        ImVec2 game_size{0, 0};
    };

    Result draw(ImVec2 pos, ImVec2 size, double now_seconds, ToolPanelFlags& tools);
    Tab tab() const { return tab_; }
    void set_tab(Tab t) { tab_ = t; }
    // The scene has nothing in it yet: the Game tab shows a blank canvas instead of the game.
    void set_empty_scene(bool empty) { empty_scene_ = empty; }

private:
    void draw_tabs(ImVec2 pos, float width, ToolPanelFlags& tools);
    void draw_design(ImVec2 pos, ImVec2 size, double now);
    void draw_code(ImVec2 pos, ImVec2 size, double now);
    void refresh_design(double now);
    void refresh_tree(double now);
    void refresh_file(double now);

    ChatController& controller_;
    Tab tab_ = Tab::Game;
    bool empty_scene_ = false;

    // Design tab.
    std::filesystem::path design_file_;
    std::filesystem::file_time_type design_time_{};
    std::vector<MdBlock> design_blocks_;
    double design_checked_ = -10.0;
    bool design_exists_ = false;

    // Code tab.
    struct TreeEntry {
        std::string rel;
        std::string name;
        int depth = 0;
        bool dir = false;
        bool text = false;
    };
    std::vector<TreeEntry> tree_;
    std::set<std::string> collapsed_;
    bool tree_initialised_ = false;
    double tree_checked_ = -10.0;
    std::string selected_;
    std::vector<std::string> file_lines_;
    std::filesystem::file_time_type file_time_{};
    double file_checked_ = -10.0;
    std::string file_note_;
    float file_widest_ = 0.0f;
};

}  // namespace engine::editor
